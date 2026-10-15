"""Interactive hardware runner for the recording preflight check."""

from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from multimodal_dataset_recorder.record import (
    ImuRuntime,
    _connect_imus,
    _disconnect_imus,
    _find_devices,
    _poll_quaternion,
    _rate,
)
from semg_imu_recorder.formats import parse_semg_line

from .analysis import Phase, QualityThresholds, analyze_preflight, write_reports


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "recording_preflight_check" / "results"
DEFAULT_IMU1_ADDRESS = ""
DEFAULT_IMU2_ADDRESS = ""
ACTIVE_SEMG_INDICES = (0, 1, 2, 3, 5)


@dataclass(slots=True)
class Capture:
    semg_times: list[float] = field(default_factory=list)
    semg_values: list[tuple[int, ...]] = field(default_factory=list)
    imu_times: dict[str, list[float]] = field(default_factory=lambda: {"IMU1": [], "IMU2": []})
    imu_rows: dict[str, list[tuple[float, Any]]] = field(default_factory=lambda: {"IMU1": [], "IMU2": []})


def _console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


async def _consume_semg(serial_port: Any, capture: Capture, started: float, stop: asyncio.Event) -> None:
    malformed = 0
    while not stop.is_set():
        raw = await asyncio.to_thread(serial_port.readline)
        received = time.monotonic()
        if not raw:
            continue
        try:
            sample = parse_semg_line(raw.decode("ascii").strip())
        except (UnicodeDecodeError, ValueError) as error:
            malformed += 1
            if malformed <= 5:
                print(f"忽略无效肌电数据行：{error}")
            continue
        capture.semg_times.append(received - started)
        capture.semg_values.append(tuple(sample.channels[index] for index in ACTIVE_SEMG_INDICES))


async def _consume_imu(runtime: ImuRuntime, capture: Capture, started: float, stop: asyncio.Event) -> None:
    while not stop.is_set() or not runtime.queue.empty():
        try:
            timed = await asyncio.wait_for(runtime.queue.get(), timeout=0.25)
        except TimeoutError:
            continue
        timestamp = timed.received_monotonic - started
        if timestamp >= 0:
            capture.imu_times[runtime.label].append(timestamp)
            capture.imu_rows[runtime.label].append((timestamp, timed.sample))


async def _countdown(seconds: int) -> None:
    for remaining in range(seconds, 0, -1):
        print(f"  {remaining}...", flush=True)
        await asyncio.sleep(1.0)


async def _guided_phase(
    name: str,
    instruction: str,
    duration_s: float,
    started: float,
    *,
    wait_for_enter: bool,
    countdown_s: int,
) -> Phase:
    print("\n" + "=" * 68)
    print(instruction)
    if wait_for_enter:
        await asyncio.to_thread(input, "准备好后按 Enter；随后开始倒计时：")
    await _countdown(countdown_s)
    phase_start = time.monotonic() - started
    print(f"开始：持续 {duration_s:g} 秒")
    deadline = time.monotonic() + duration_s
    last_second = -1
    while time.monotonic() < deadline:
        elapsed = int(duration_s - max(0.0, deadline - time.monotonic()))
        if elapsed != last_second:
            print(f"  已录 {elapsed:02d}/{int(duration_s):02d} 秒", end="\r", flush=True)
            last_second = elapsed
        await asyncio.sleep(0.05)
    print(f"  已录 {int(duration_s):02d}/{int(duration_s):02d} 秒")
    return Phase(name, phase_start, time.monotonic() - started, instruction)


def _write_imu_csv(directory: Path, capture: Capture) -> None:
    with (directory / "imu_raw.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "timestamp_s", "imu_id", "segment_role",
            "acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2",
            "gyro_x_deg_s", "gyro_y_deg_s", "gyro_z_deg_s",
            "roll_x_deg", "pitch_y_deg", "yaw_z_deg", "q_w", "q_x", "q_y", "q_z",
        ])
        for label in ("IMU1", "IMU2"):
            role = "forearm" if label == "IMU1" else "upper_arm"
            for timestamp, pose in capture.imu_rows[label]:
                writer.writerow([
                    f"{timestamp:.6f}", label, role,
                    pose.acc_x_m_s2, pose.acc_y_m_s2, pose.acc_z_m_s2,
                    pose.gyro_x_deg_s, pose.gyro_y_deg_s, pose.gyro_z_deg_s,
                    pose.roll_x_deg, pose.pitch_y_deg, pose.yaw_z_deg,
                    pose.q_w, pose.q_x, pose.q_y, pose.q_z,
                ])


async def run(args: argparse.Namespace) -> Path:
    try:
        import serial
    except ImportError as error:
        raise RuntimeError("缺少 pyserial，请先安装硬件依赖") from error

    directory = args.output_root.resolve() / f"preflight_{datetime.now():%Y%m%d_%H%M%S}"
    directory.mkdir(parents=True, exist_ok=False)
    print("连接设备。请确认：IMU1贴在前臂，IMU2贴在大臂；两者绑紧且不要互换。")
    devices = await _find_devices([args.imu1_address, args.imu2_address], args.scan_timeout)
    runtimes = await _connect_imus(devices)
    quaternion_stop = asyncio.Event()
    quaternion_tasks = [
        asyncio.create_task(_poll_quaternion(runtime, args.quaternion_rate, quaternion_stop))
        for runtime in runtimes
    ]
    serial_port = None
    capture = Capture()
    consumer_stop = asyncio.Event()
    consumer_tasks: list[asyncio.Task[Any]] = []
    try:
        serial_port = serial.Serial(args.serial_port, args.baud, timeout=0.2, write_timeout=1.0)
        serial_port.reset_input_buffer()
        print("设备预热 2 秒……")
        await asyncio.sleep(2.0)
        for runtime in runtimes:
            runtime.queue = asyncio.Queue(maxsize=3000)
            runtime.recent.clear()
            runtime.motion_recent.clear()
            runtime.latest = None
        serial_port.reset_input_buffer()
        started = time.monotonic()
        consumer_tasks = [asyncio.create_task(_consume_semg(serial_port, capture, started, consumer_stop))]
        consumer_tasks.extend(
            asyncio.create_task(_consume_imu(runtime, capture, started, consumer_stop)) for runtime in runtimes
        )

        print("\n本次只检查双IMU与5路有效sEMG，不检查深度相机。全程原地站立、固定躯干。")
        print("肌电顺序固定为 CH1胸大肌、CH2前臂屈肌、CH3肱二头肌、CH4肱三头肌、CH6三角肌前束；CH5忽略。")
        phases: dict[str, Phase] = {}
        phases["neutral"] = await _guided_phase(
            "neutral", "动作1/6 零位静止：右臂自然下垂、肘伸直并放松，稳定保持且不要说话。",
            args.neutral_seconds, started, wait_for_enter=not args.auto_start, countdown_s=args.countdown,
        )
        phases["shoulder"] = await _guided_phase(
            "shoulder", "动作2/6 右臂前平举90°：肘伸直，从自然下垂缓慢抬至约90°再放下，共做3次；躯干不要倾斜。",
            args.action_seconds, started, wait_for_enter=not args.auto_start, countdown_s=args.countdown,
        )
        phases["elbow"] = await _guided_phase(
            "elbow", "动作3/6 肘部90°：大臂贴近躯干保持不动，掌心向上屈肘到约90°，停1秒再伸直，共做3次；可施加轻微抗阻。",
            args.action_seconds, started, wait_for_enter=not args.auto_start, countdown_s=args.countdown,
        )
        phases["forearm_flex"] = await _guided_phase(
            "forearm_flex", "动作4/6 前臂屈肌：前臂不动，用力握拳并轻微屈腕，保持1秒后放松，共做3次。",
            args.forearm_seconds, started, wait_for_enter=not args.auto_start, countdown_s=args.countdown,
        )
        phases["chest"] = await _guided_phase(
            "chest", "动作5/6 胸大肌：双手在胸前合掌并相互用力挤压，保持1秒后放松，共做3次；肩不要耸起。",
            args.forearm_seconds, started, wait_for_enter=not args.auto_start, countdown_s=args.countdown,
        )
        phases["combined"] = await _guided_phase(
            "combined", "动作6/6 肩肘联合：在YZ平面组合0–90°肩前平举和0–90°屈肘，共做3次；躯干保持不动。",
            args.action_seconds, started, wait_for_enter=not args.auto_start, countdown_s=args.countdown,
        )
        consumer_stop.set()
        await asyncio.gather(*consumer_tasks)
        motion_rates = {runtime.label: _rate(list(runtime.motion_recent)) for runtime in runtimes}
        _write_imu_csv(directory, capture)

        imu_quaternions: dict[str, np.ndarray] = {}
        for label in ("IMU1", "IMU2"):
            imu_quaternions[label] = np.asarray([
                (sample.q_w, sample.q_x, sample.q_y, sample.q_z)
                for _timestamp, sample in capture.imu_rows[label]
            ], dtype=np.float64)
        report = analyze_preflight(
            semg_times=np.asarray(capture.semg_times),
            semg_values=np.asarray(capture.semg_values),
            imu1_times=np.asarray(capture.imu_times["IMU1"]),
            imu1_quaternions=imu_quaternions["IMU1"],
            imu2_times=np.asarray(capture.imu_times["IMU2"]),
            imu2_quaternions=imu_quaternions["IMU2"],
            phases=phases,
            motion_rates_hz=motion_rates,
            thresholds=QualityThresholds(),
        )
        bundle = write_reports(
            directory, report, np.asarray(capture.semg_times), np.asarray(capture.semg_values)
        )
        print("\n" + "=" * 68)
        print(f"预检结果：{report['overall_status']} — {report['decision_zh']}")
        print(f"中文报告：{directory / 'REPORT_ZH.md'}")
        print(f"之后发给我复核：{bundle}")
        return directory
    finally:
        consumer_stop.set()
        if consumer_tasks:
            await asyncio.gather(*consumer_tasks, return_exceptions=True)
        quaternion_stop.set()
        await asyncio.gather(*quaternion_tasks, return_exceptions=True)
        if serial_port is not None:
            serial_port.close()
        await _disconnect_imus(runtimes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="正式录制前检查双IMU和5路有效sEMG是否可用于数据集")
    parser.add_argument("--serial-port", required=True, help="sEMG串口，例如 COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument(
        "--imu1-address", default=DEFAULT_IMU1_ADDRESS,
        help=f"前臂IMU1的蓝牙地址（默认 {DEFAULT_IMU1_ADDRESS}）",
    )
    parser.add_argument(
        "--imu2-address", default=DEFAULT_IMU2_ADDRESS,
        help=f"大臂IMU2的蓝牙地址（默认 {DEFAULT_IMU2_ADDRESS}）",
    )
    parser.add_argument("--quaternion-rate", type=float, default=40.0)
    parser.add_argument("--scan-timeout", type=float, default=15.0)
    parser.add_argument("--neutral-seconds", type=float, default=6.0)
    parser.add_argument("--action-seconds", type=float, default=15.0)
    parser.add_argument("--forearm-seconds", type=float, default=12.0)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--auto-start", action="store_true", help="不等待每阶段按Enter，主要用于台架测试")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser


def main() -> int:
    _console_utf8()
    args = build_parser().parse_args()
    if args.neutral_seconds < 3 or args.action_seconds < 8 or args.forearm_seconds < 8 or args.countdown < 0:
        raise SystemExit("静止至少3秒、肩肘动作至少8秒、前臂动作至少8秒，countdown不能为负数")
    try:
        asyncio.run(run(args))
        return 0
    except KeyboardInterrupt:
        print("预检被中止；本次结果不可用于放行正式录制。")
        return 130
    except (RuntimeError, ValueError, OSError) as error:
        print(f"预检失败：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
