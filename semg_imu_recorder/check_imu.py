"""检查并记录三台WT9011DCL-BT50，显示整条上肢相对姿态变化。"""

from __future__ import annotations

import argparse
import asyncio
import csv
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import sys
import time
from typing import Any, TextIO

from .imu_calibration import (
    DEFAULT_CALIBRATION_SECONDS,
    MAX_GYRO_P95_DEG_S,
    MAX_ORIENTATION_SPREAD_P95_DEG,
    MIN_CALIBRATION_RATE_HZ,
    POSE_VISUAL_TOLERANCES_DEG,
    CalibrationQuality,
    delta_quaternion as _delta_quaternion,
    evaluate_calibration,
    joint_change_deg as _joint_change_deg,
    orientation_change_deg as _orientation_change_deg,
    quaternion_tuple as _quat_tuple,
    rotation_angle_deg as _rotation_angle_deg,
    slerp_quaternion,
)
from .imu_roles import IMU_SEGMENTS
from .recorder import (
    DEFAULT_IMU_WARMUP_SECONDS,
    ImuRuntime,
    TimedImuSample,
    _connect_imus,
    _device_name,
    _disconnect_imus,
    _discover_devices,
    _request_imu,
)


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "data" / "imu_checks"


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


@dataclass(slots=True)
class SegmentState:
    runtime: ImuRuntime
    role_key: str
    role_display: str
    latest: TimedImuSample | None = None
    baseline: tuple[float, float, float, float] | None = None
    samples: int = 0
    first_time: float | None = None
    last_time: float | None = None
    collect_calibration: bool = False
    calibration_samples: list[TimedImuSample] | None = None
    history: deque[TimedImuSample] = field(
        default_factory=lambda: deque(maxlen=64)
    )

    def __post_init__(self) -> None:
        self.calibration_samples = []

    @property
    def rate_hz(self) -> float:
        if (
            self.first_time is None
            or self.last_time is None
            or self.samples < 2
            or self.last_time <= self.first_time
        ):
            return 0.0
        return (self.samples - 1) / (self.last_time - self.first_time)


class ImuCsvWriter:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.file: TextIO | None = None
        self.writer: Any = None
        self.rows = 0
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", newline="", encoding="utf-8-sig")
        self.writer = csv.writer(self.file)
        self.writer.writerow(
            [
                "timestamp_s",
                "imu_id",
                "segment_role",
                "segment_display_name",
                "device_name",
                "device_address",
                "acc_x_m_s2",
                "acc_y_m_s2",
                "acc_z_m_s2",
                "gyro_x_deg_s",
                "gyro_y_deg_s",
                "gyro_z_deg_s",
                "q0_w",
                "q1_x",
                "q2_y",
                "q3_z",
                "quaternion_norm",
                "dq0_w",
                "dq1_x",
                "dq2_y",
                "dq3_z",
                "delta_angle_deg",
            ]
        )

    def write(self, state: SegmentState, started: float, sample: TimedImuSample) -> None:
        if self.writer is None or self.file is None:
            return
        motion = sample.motion
        orientation = sample.orientation
        current = _quat_tuple(orientation)
        delta = _delta_quaternion(state.baseline, current) if state.baseline else None
        delta_fields: list[str] = ["", "", "", "", ""]
        if delta is not None:
            delta_fields = [
                *(f"{component:.8f}" for component in delta),
                f"{_rotation_angle_deg(delta):.6f}",
            ]
        self.writer.writerow(
            [
                f"{sample.received_monotonic - started:.6f}",
                state.runtime.label,
                state.role_key,
                state.role_display,
                _device_name(state.runtime.device),
                state.runtime.device.address,
                f"{motion.acceleration_x_m_s2:.8f}",
                f"{motion.acceleration_y_m_s2:.8f}",
                f"{motion.acceleration_z_m_s2:.8f}",
                f"{motion.angular_velocity_x_deg_s:.8f}",
                f"{motion.angular_velocity_y_deg_s:.8f}",
                f"{motion.angular_velocity_z_deg_s:.8f}",
                f"{orientation.w:.8f}",
                f"{orientation.x:.8f}",
                f"{orientation.y:.8f}",
                f"{orientation.z:.8f}",
                f"{orientation.norm:.8f}",
                *delta_fields,
            ]
        )
        self.rows += 1
        if self.rows % 25 == 0:
            self.file.flush()

    def close(self) -> None:
        if self.file is not None:
            self.file.flush()
            self.file.close()


async def _consume_state(
    state: SegmentState,
    writer: ImuCsvWriter,
    started: float,
    stop: asyncio.Event,
) -> None:
    while not stop.is_set() or not state.runtime.queue.empty():
        try:
            sample = await asyncio.wait_for(state.runtime.queue.get(), timeout=0.25)
        except TimeoutError:
            continue
        state.latest = sample
        state.history.append(sample)
        state.samples += 1
        state.first_time = (
            sample.received_monotonic if state.first_time is None else state.first_time
        )
        state.last_time = sample.received_monotonic
        if state.collect_calibration and state.calibration_samples is not None:
            state.calibration_samples.append(sample)
        writer.write(state, started, sample)


def _latest_quaternions(
    states: list[SegmentState],
) -> list[tuple[float, float, float, float]] | None:
    if any(state.latest is None for state in states):
        return None
    return [_quat_tuple(state.latest.orientation) for state in states if state.latest]


def _synchronized_quaternions(
    states: list[SegmentState],
) -> list[tuple[float, float, float, float]] | None:
    """Interpolate all IMUs to the newest timestamp available from every IMU."""
    if any(not state.history for state in states):
        return None
    target = min(state.history[-1].received_monotonic for state in states)
    synchronized: list[tuple[float, float, float, float]] = []
    for state in states:
        samples = list(state.history)
        before = samples[0]
        after = samples[-1]
        for sample in samples:
            if sample.received_monotonic <= target:
                before = sample
            if sample.received_monotonic >= target:
                after = sample
                break
        start = _quat_tuple(before.orientation)
        end = _quat_tuple(after.orientation)
        span = after.received_monotonic - before.received_monotonic
        fraction = 0.0 if span <= 1e-9 else (target - before.received_monotonic) / span
        synchronized.append(slerp_quaternion(start, end, fraction))
    return synchronized


def _print_status(states: list[SegmentState], now: float) -> None:
    print("\n设备状态：")
    for state in states:
        if state.latest is None:
            print(f"  {state.runtime.label} {state.role_display}: 等待数据")
            continue
        motion = state.latest.motion
        age = now - state.latest.received_monotonic
        acceleration_norm = math.sqrt(
            motion.acceleration_x_m_s2**2
            + motion.acceleration_y_m_s2**2
            + motion.acceleration_z_m_s2**2
        )
        gyro_norm = math.sqrt(
            motion.angular_velocity_x_deg_s**2
            + motion.angular_velocity_y_deg_s**2
            + motion.angular_velocity_z_deg_s**2
        )
        health = "正常" if age < 1.0 and state.rate_hz >= 5.0 else "检查连接/频率"
        print(
            f"  {state.runtime.label} {state.role_display}: {state.rate_hz:5.1f} Hz | "
            f"|A|={acceleration_norm:6.2f} m/s² | |G|={gyro_norm:6.1f} °/s | "
            f"Q模={state.latest.orientation.norm:.4f} | {health}"
        )

    current = _synchronized_quaternions(states)
    if current is None or any(state.baseline is None for state in states):
        print("  相对姿态：等待5秒初始姿态配准")
        return
    baselines = [state.baseline for state in states]
    assert all(value is not None for value in baselines)
    upper0, forearm0, hand0 = baselines
    upper, forearm, hand = current
    shoulder = _orientation_change_deg(upper0, upper)  # type: ignore[arg-type]
    elbow = _joint_change_deg(upper0, forearm0, upper, forearm)  # type: ignore[arg-type]
    wrist = _joint_change_deg(forearm0, hand0, forearm, hand)  # type: ignore[arg-type]
    print(
        "  中立位后的相对旋转量："
        f"肩≈{shoulder:5.1f}°  肘≈{elbow:5.1f}°  腕≈{wrist:5.1f}°"
    )


async def _list_devices(timeout: float, name_filter: str) -> None:
    from bleak import BleakScanner

    print(f"扫描BLE设备 {timeout:g} 秒……")
    devices = await BleakScanner.discover(timeout=timeout)
    selected = [
        device
        for device in devices
        if not name_filter or name_filter.casefold() in _device_name(device).casefold()
    ]
    selected.sort(key=lambda device: (_device_name(device), device.address))
    if not selected:
        print("未发现匹配设备。")
        return
    for index, device in enumerate(selected, start=1):
        print(f"{index}. {_device_name(device)} [{device.address}]")


def _default_csv_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_ROOT / f"imu_check_{stamp}.csv"


def _write_calibration_file(
    csv_path: Path | None,
    states: list[SegmentState],
    qualities: list[CalibrationQuality],
    duration_s: float,
) -> Path | None:
    if csv_path is None:
        return None
    import yaml

    path = csv_path.with_suffix(".calibration.yaml")
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "method": "delta_q = inverse(q0) * q(t)",
        "pose": "right_arm_forward_horizontal_elbow_extended_forearm_supinated_wrist_neutral",
        "duration_s": duration_s,
        "thresholds": {
            "minimum_rate_hz": MIN_CALIBRATION_RATE_HZ,
            "maximum_gyro_p95_deg_s": MAX_GYRO_P95_DEG_S,
            "maximum_orientation_spread_p95_deg": MAX_ORIENTATION_SPREAD_P95_DEG,
            "pose_visual_tolerances_deg": POSE_VISUAL_TOLERANCES_DEG,
        },
        "devices": [
            {
                "imu_id": state.runtime.label,
                "segment_role": state.role_key,
                "segment_display_name": state.role_display,
                "device_name": _device_name(state.runtime.device),
                "device_address": state.runtime.device.address,
                "q0_wxyz": list(quality.q0) if quality.q0 is not None else None,
                "sample_count": quality.sample_count,
                "observed_rate_hz": quality.observed_rate_hz,
                "gyro_p95_deg_s": quality.gyro_p95_deg_s,
                "orientation_spread_p95_deg": quality.orientation_spread_p95_deg,
            }
            for state, quality in zip(states, qualities, strict=True)
        ],
    }
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return path


async def _run_check(args: argparse.Namespace) -> None:
    devices = await _discover_devices(
        addresses=args.address,
        count=3,
        name_filter=args.name_filter,
        timeout=args.scan_timeout,
    )
    runtimes = await _connect_imus(devices)
    csv_path = None if args.no_csv else (args.csv or _default_csv_path())
    writer = ImuCsvWriter(csv_path)
    states = [
        SegmentState(runtime, role_key, display)
        for runtime, (role_key, display) in zip(runtimes, IMU_SEGMENTS, strict=True)
    ]
    visualizer = None
    if args.visual:
        from .imu_pose_visualizer import ImuPoseVisualizer

        visualizer = ImuPoseVisualizer(
            (args.upper_arm_length, args.forearm_length, args.hand_length)
        )
    print("\n固定顺序：")
    for state in states:
        print(
            f"  {state.runtime.label}={state.role_display}: "
            f"{_device_name(state.runtime.device)} [{state.runtime.device.address}]"
        )
    if not args.address:
        print("警告：本次按扫描排序临时编号。正式实验请用三个--address固定上臂、前臂、手背顺序。")
    print(f"CSV：{csv_path if csv_path is not None else '关闭'}")
    print(
        "请保持右臂向前平举、肘伸直、前臂旋后、腕中立。程序将先预热 "
        f"{args.warmup_seconds:g} 秒，再正式记录 {args.neutral_seconds:g} 秒q0……"
    )
    print("人工摆位容差：肩高/肘/腕±5°，掌心朝上（前臂旋后）±10°。")

    stop = asyncio.Event()
    started = time.monotonic()
    tasks: list[asyncio.Task[None]] = []
    for state in states:
        state.collect_calibration = args.warmup_seconds <= 0
        state.runtime.rejected_orientation_samples = 0
        state.runtime.orientation_filter_enabled = args.warmup_seconds <= 0
        tasks.append(asyncio.create_task(_request_imu(state.runtime, args.interval, stop)))
        tasks.append(asyncio.create_task(_consume_state(state, writer, started, stop)))

    warmup_until = started + args.warmup_seconds
    calibration_started = args.warmup_seconds <= 0
    baseline_at = warmup_until + args.neutral_seconds
    deadline = None if args.seconds <= 0 else started + args.seconds
    next_report = started
    baseline_saved = False
    calibration_attempt = 1
    try:
        while deadline is None or time.monotonic() < deadline:
            await asyncio.sleep(0.1)
            for task in tasks:
                if task.done() and (error := task.exception()) is not None:
                    raise error
            now = time.monotonic()
            if not calibration_started and now >= warmup_until:
                for state in states:
                    if state.calibration_samples is not None:
                        state.calibration_samples.clear()
                    state.collect_calibration = True
                    state.runtime.orientation_filter_enabled = True
                calibration_started = True
                print(
                    f"IMU预热完成；现在开始正式{args.neutral_seconds:g}秒初始姿态配准，"
                    "请继续保持不动。"
                )
            if not baseline_saved and now >= baseline_at:
                qualities = [
                    evaluate_calibration(state.calibration_samples or [], args.neutral_seconds)
                    for state in states
                ]
                for state, quality in zip(states, qualities, strict=True):
                    print(
                        f"配准检查 {state.runtime.label} {state.role_display}: "
                        f"{quality.sample_count}点, {quality.observed_rate_hz:.1f}Hz, "
                        f"角速度P95={quality.gyro_p95_deg_s:.2f}°/s, "
                        f"姿态摆动P95={quality.orientation_spread_p95_deg:.2f}°, "
                        f"累计过滤异常四元数={state.runtime.rejected_orientation_samples}点"
                    )
                if all(quality.accepted for quality in qualities):
                    for state, quality in zip(states, qualities, strict=True):
                        state.baseline = quality.q0
                        state.collect_calibration = False
                    baseline_saved = True
                    calibration_path = _write_calibration_file(
                        csv_path, states, qualities, args.neutral_seconds
                    )
                    print("初始姿态q0已记录。现在输出Δq=q0⁻¹⊗q(t)，可以活动肩、肘和腕。")
                    if calibration_path is not None:
                        print(f"配准文件：{calibration_path.resolve()}")
                    if args.calibration_only:
                        break
                elif calibration_attempt >= args.calibration_retries:
                    raise RuntimeError("初始姿态连续配准失败；请固定绑带并重新运行。")
                else:
                    calibration_attempt += 1
                    print(
                        f"稳定性未通过，请继续保持标准姿态；自动开始第"
                        f"{calibration_attempt}/{args.calibration_retries}次配准。"
                    )
                    for state in states:
                        if state.calibration_samples is not None:
                            state.calibration_samples.clear()
                    baseline_at = now + args.neutral_seconds
            if now >= next_report:
                _print_status(states, now)
                next_report = now + 1.0
            if visualizer is not None:
                if not visualizer.is_open:
                    break
                current = _synchronized_quaternions(states)
                baselines = (
                    [state.baseline for state in states]
                    if all(state.baseline is not None for state in states)
                    else None
                )
                visualizer.update(
                    baselines,  # type: ignore[arg-type]
                    current,
                    [state.rate_hz for state in states],
                )
    finally:
        stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        await _disconnect_imus(runtimes)
        if visualizer is not None:
            visualizer.close()
        print("\n三台IMU已断开。")
        if csv_path is not None:
            print(f"数据已保存：{csv_path.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="三台WT9011DCL-BT50整条上肢连接、归零和记录检查"
    )
    parser.add_argument("--list", action="store_true", help="只扫描并列出设备地址")
    parser.add_argument(
        "--address",
        action="append",
        help="按上臂、前臂、手背顺序重复三次；正式实验强烈建议使用",
    )
    parser.add_argument("--name-filter", default="WT", help="设备名筛选，默认WT")
    parser.add_argument("--scan-timeout", type=float, default=12.0)
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="四元数读取间隔；小于0.1秒时为保护设备自动按0.1秒读取",
    )
    parser.add_argument(
        "--neutral-seconds",
        type=float,
        default=DEFAULT_CALIBRATION_SECONDS,
        help="初始姿态配准时长，默认5秒",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=DEFAULT_IMU_WARMUP_SECONDS,
        help="连接后的姿态融合预热时间，默认3秒",
    )
    parser.add_argument("--calibration-retries", type=int, default=3, help="配准最多尝试次数")
    parser.add_argument(
        "--calibration-only",
        action="store_true",
        help="配准文件保存后立即退出，不继续显示姿态",
    )
    parser.add_argument("--seconds", type=float, default=0.0, help="运行时长；0表示按Ctrl+C停止")
    parser.add_argument("--visual", action="store_true", help="打开三点一线实时3D姿态窗口")
    parser.add_argument("--upper-arm-length", type=float, default=0.30, help="上臂长度，米")
    parser.add_argument("--forearm-length", type=float, default=0.26, help="前臂长度，米")
    parser.add_argument("--hand-length", type=float, default=0.12, help="手段长度，米")
    csv_group = parser.add_mutually_exclusive_group()
    csv_group.add_argument("--csv", type=Path, help="指定检查CSV保存位置")
    csv_group.add_argument("--no-csv", action="store_true", help="只检查，不保存CSV")
    return parser


def main() -> int:
    _configure_console_encoding()
    args = build_parser().parse_args()
    if (
        args.scan_timeout <= 0
        or args.warmup_seconds < 0
        or args.neutral_seconds <= 0
        or args.seconds < 0
        or args.calibration_retries <= 0
    ):
        raise SystemExit("扫描、归零和运行时长参数无效。")
    if not 0.05 <= args.interval <= 2.0:
        raise SystemExit("--interval必须在0.05到2.0秒之间。")
    if min(args.upper_arm_length, args.forearm_length, args.hand_length) <= 0:
        raise SystemExit("上臂、前臂和手段长度必须大于0。")
    if args.address and len(args.address) != 3:
        raise SystemExit("--address必须按上臂、前臂、手背顺序恰好传入三次。")
    try:
        if args.list:
            asyncio.run(_list_devices(args.scan_timeout, args.name_filter))
        else:
            asyncio.run(_run_check(args))
        return 0
    except KeyboardInterrupt:
        print("\n用户停止检查。")
        return 130
    except (RuntimeError, OSError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
