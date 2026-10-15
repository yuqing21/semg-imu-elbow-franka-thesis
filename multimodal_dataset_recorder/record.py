"""Record synchronized 5-channel sEMG, two WT BLE IMUs and RGB-D angles."""

from __future__ import annotations

import argparse
import asyncio
import csv
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, TextIO

import yaml

from semg_imu_recorder.formats import parse_semg_line

from .red_marker_camera import RedMarkerDepthAngleWorker
from .geometry import Quaternion, joint_angles_from_quaternions, mean_quaternion
from .protocol import (
    FRAME_FLAG_REALTIME,
    RealtimeFrameParser,
    RealtimePoseSample,
    make_quaternion_request,
    parse_direct_quaternion_frame,
    parse_realtime_pose_frame,
)


SERVICE_UUID = "0000ffe5-0000-1000-8000-00805f9a34fb"
NOTIFY_UUID = "0000ffe4-0000-1000-8000-00805f9a34fb"
WRITE_UUID = "0000ffe9-0000-1000-8000-00805f9a34fb"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "NNtrain" / "data" / "raw" / "self_recorded_shoulder_elbow"
DEFAULT_MODEL = PROJECT_ROOT / "cali" / "models" / "pose_landmarker_full.task"
DEFAULT_IMU1_ADDRESS = ""
DEFAULT_IMU2_ADDRESS = ""
IMU_ROLES = (("IMU1", "forearm", "前臂"), ("IMU2", "upper_arm", "大臂"))
ACTIVE_SEMG_SOURCE_INDICES = (0, 1, 2, 3, 5)
SEMG_CHANNELS = ("emg_1", "emg_2", "emg_3", "emg_4", "emg_6")
SEMG_CHANNEL_MUSCLES = (
    ("pectoralis_major", "胸大肌"),
    ("middle_deltoid", "三角肌中束"),
    ("brachioradialis", "肱桡肌"),
    ("triceps_brachii", "肱三头肌"),
    ("anterior_deltoid", "三角肌前束"),
)
FUSED_IMU_COLUMNS = [
    f"{name}_{sensor}"
    for sensor in (1, 2)
    for name in (
        "acc_x_m_s2",
        "acc_y_m_s2",
        "acc_z_m_s2",
        "gyro_x_deg_s",
        "gyro_y_deg_s",
        "gyro_z_deg_s",
        "q_w",
        "q_x",
        "q_y",
        "q_z",
    )
] + ["imu_shoulder_flexion_deg", "imu_elbow_flexion_deg"]

YZ_FOLLOW_PHASES = (
    ("shoulder", "肩前平举：肘伸直，抬至约90°后落回大致原位，完成3次"),
    ("elbow", "屈肘：大臂贴近躯干，屈至约90°后伸回大致原位，完成3次"),
    ("combined", "肩肘联合：肩和肘均运动至约90°后共同回到大致原位，完成3次"),
)

REPETITION_TARGET = 3
REPETITION_HIGH_DEG = 60.0
REPETITION_RETURN_DEG = 25.0


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


@dataclass(frozen=True, slots=True)
class TimedPose:
    received_monotonic: float
    sample: RealtimePoseSample


@dataclass(slots=True)
class ImuRuntime:
    label: str
    role: str
    display_role: str
    device: Any
    client: Any
    notify_char: Any
    write_char: Any
    write_with_response: bool
    parser: RealtimeFrameParser = field(default_factory=RealtimeFrameParser)
    queue: asyncio.Queue[TimedPose] = field(default_factory=lambda: asyncio.Queue(maxsize=2000))
    recent: deque[TimedPose] = field(default_factory=lambda: deque(maxlen=2000))
    motion_recent: deque[float] = field(default_factory=lambda: deque(maxlen=4000))
    latest_motion: tuple[float, RealtimePoseSample] | None = None
    latest: TimedPose | None = None
    dropped_queue_samples: int = 0


def _identifier(prefix: str, value: str) -> str:
    text = value.strip()
    if text.startswith(prefix + "_"):
        return text
    return f"{prefix}_{int(text):03d}" if text.isdigit() else f"{prefix}_{text}"


def _rate(timestamps: list[float]) -> float:
    if len(timestamps) < 2:
        return 0.0
    return (len(timestamps) - 1) / max(timestamps[-1] - timestamps[0], 1e-9)


def _latest_joint_angles(
    runtimes: list[ImuRuntime], baselines: dict[str, Quaternion]
) -> tuple[float, float] | None:
    latest = [runtime.latest for runtime in runtimes]
    if any(item is None for item in latest):
        return None
    assert latest[0] is not None and latest[1] is not None
    return joint_angles_from_quaternions(
        baselines["IMU1"], baselines["IMU2"],
        latest[0].sample.quaternion, latest[1].sample.quaternion,
    )


async def _record_three_repetitions(
    phase_name: str,
    runtimes: list[ImuRuntime],
    baselines: dict[str, Quaternion],
    camera: DepthAngleWorker,
    maximum_seconds: float,
) -> None:
    """Count complete high-position-to-start-position cycles from IMU angles."""
    count = 0
    state = "wait_start"
    started = time.monotonic()
    last_text = ""
    while count < REPETITION_TARGET:
        if camera.failure is not None:
            raise RuntimeError(f"深度相机录制失败：{camera.failure}")
        if time.monotonic() - started > maximum_seconds:
            raise RuntimeError(
                f"动作超过{maximum_seconds:g}秒仍未识别到3个完整往返；"
                "请检查IMU角度、动作幅度或使用--maximum-action-seconds增大安全超时"
            )
        angles = _latest_joint_angles(runtimes, baselines)
        if angles is None:
            await asyncio.sleep(0.02)
            continue
        shoulder, elbow = angles
        if phase_name == "shoulder":
            at_start = shoulder <= REPETITION_RETURN_DEG
            at_peak = shoulder >= REPETITION_HIGH_DEG
        elif phase_name == "elbow":
            at_start = elbow <= REPETITION_RETURN_DEG
            at_peak = elbow >= REPETITION_HIGH_DEG
        else:
            at_start = shoulder <= REPETITION_RETURN_DEG and elbow <= REPETITION_RETURN_DEG
            at_peak = shoulder >= REPETITION_HIGH_DEG and elbow >= REPETITION_HIGH_DEG
        if state == "wait_start" and at_start:
            state = "wait_peak"
        elif state == "wait_peak" and at_peak:
            state = "wait_return"
        elif state == "wait_return" and at_start:
            count += 1
            state = "wait_peak"
        state_zh = {
            "wait_start": "先回到起始位",
            "wait_peak": "抬起/屈曲到高位",
            "wait_return": "回到大致原位",
        }[state]
        text_value = (
            f"完成 {count}/{REPETITION_TARGET} 次｜IMU肩 {shoulder:5.1f}°｜"
            f"IMU肘 {elbow:5.1f}°｜{state_zh}"
        )
        if text_value != last_text:
            print("  " + text_value, end="\r", flush=True)
            last_text = text_value
        await asyncio.sleep(0.02)
    print(
        f"  完成 {REPETITION_TARGET}/{REPETITION_TARGET} 次"
        f"{' ' * 48}"
    )


def _compact_csv_to_phases(path: Path, phases: list[dict[str, float | str]]) -> None:
    """Remove operator waits without loading the complete CSV into memory."""
    temporary = path.with_suffix(path.suffix + ".compacting")
    phase_ranges: list[tuple[float, float, float]] = []
    offset = 0.0
    for phase in phases:
        start = float(phase["wall_start_s"])
        end = float(phase["wall_end_s"])
        phase_ranges.append((start, end, offset))
        phase["start_s"] = offset
        offset += end - start
        phase["end_s"] = offset
    with path.open("r", newline="", encoding="utf-8-sig") as source, temporary.open(
        "w", newline="", encoding="utf-8-sig"
    ) as destination:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "timestamp_s" not in reader.fieldnames:
            raise ValueError(f"{path}缺少timestamp_s")
        writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
        writer.writeheader()
        phase_index = 0
        for row in reader:
            timestamp = float(row["timestamp_s"])
            while (
                phase_index < len(phase_ranges)
                and timestamp >= phase_ranges[phase_index][1]
            ):
                phase_index += 1
            if phase_index >= len(phase_ranges):
                break
            start, end, compacted_offset = phase_ranges[phase_index]
            # Half-open phase ranges prevent duplicate timestamps exactly at
            # the seam between two concatenated action groups.
            if start <= timestamp < end:
                row["timestamp_s"] = f"{compacted_offset + timestamp - start:.6f}"
                writer.writerow(row)
    temporary.replace(path)


def _gyro_norm(sample: RealtimePoseSample) -> float:
    return math.sqrt(
        sample.gyro_x_deg_s**2 + sample.gyro_y_deg_s**2 + sample.gyro_z_deg_s**2
    )


def _notification_handler(runtime: ImuRuntime):
    def handler(_sender: Any, data: bytearray) -> None:
        now = time.monotonic()
        for frame in runtime.parser.feed(data):
            if frame[1] == FRAME_FLAG_REALTIME:
                motion = parse_realtime_pose_frame(frame)
                if motion is not None:
                    runtime.latest_motion = (now, motion)
                    runtime.motion_recent.append(now)
                continue
            quaternion = parse_direct_quaternion_frame(frame)
            if quaternion is None or runtime.latest_motion is None:
                continue
            motion_time, motion = runtime.latest_motion
            if now - motion_time > 0.10:
                continue
            sample = replace(
                motion,
                q_w=quaternion[0], q_x=quaternion[1],
                q_y=quaternion[2], q_z=quaternion[3],
            )
            timed = TimedPose(now, sample)
            runtime.latest = timed
            runtime.recent.append(timed)
            try:
                runtime.queue.put_nowait(timed)
            except asyncio.QueueFull:
                runtime.dropped_queue_samples += 1
    return handler


async def _find_devices(
    addresses: list[str],
    timeout: float,
    attempts: int = 3,
    progress: Callable[[str], None] | None = None,
) -> list[Any]:
    try:
        from bleak import BleakScanner
    except ImportError as error:
        raise RuntimeError(
            "缺少BLE依赖，请安装multimodal_dataset_recorder/requirements-hardware.txt"
        ) from error
    by_address: dict[str, Any] = {}
    last_discovered: list[Any] = []
    for attempt in range(1, attempts + 1):
        if progress is not None:
            progress(f"正在进行第{attempt}/{attempts}次BLE扫描（最长{timeout:.0f}秒）……")
        last_discovered = await BleakScanner.discover(timeout=timeout)
        by_address.update({item.address.casefold(): item for item in last_discovered})
        missing = [address for address in addresses if address.casefold() not in by_address]
        if progress is not None:
            progress(
                f"BLE扫描{attempt}/{attempts}：已找到{len(addresses) - len(missing)}/{len(addresses)}枚IMU"
                + (f"；仍缺少 {', '.join(missing)}" if missing else "；正在连接……")
            )
        if not missing:
            break
        if attempt < attempts:
            print(f"第{attempt}次BLE扫描未找到 {missing}，自动重试……")
    else:
        found = ", ".join(f"{item.name}[{item.address}]" for item in last_discovered)
        raise RuntimeError(
            f"连续{attempts}次扫描仍找不到IMU地址 {missing}。最后一次扫描结果：{found or '无'}"
        )
    return [by_address[address.casefold()] for address in addresses]


async def _connect_imus(devices: list[Any]) -> list[ImuRuntime]:
    runtimes: list[ImuRuntime] = []
    try:
        for device, imu_role in zip(devices, IMU_ROLES, strict=True):
            runtime = await _connect_imu(device, imu_role)
            runtimes.append(runtime)
        return runtimes
    except BaseException:
        await _disconnect_imus(runtimes)
        raise


async def _connect_imu(
    device: Any,
    imu_role: tuple[str, str, str],
) -> ImuRuntime:
    """Connect one IMU without disconnecting any already connected peer."""
    from bleak import BleakClient

    label, role, display = imu_role
    client = BleakClient(device, services=[SERVICE_UUID], timeout=30.0)
    try:
        await client.connect()
        notify_char = client.services.get_characteristic(NOTIFY_UUID)
        write_char = client.services.get_characteristic(WRITE_UUID)
        if notify_char is None or write_char is None:
            raise RuntimeError(f"{label}缺少FFE4/FFE9特征")
        properties = write_char.properties
        if "write-without-response" in properties:
            write_with_response = False
        elif "write" in properties:
            write_with_response = True
        else:
            raise RuntimeError(f"{label}的FFE9特征不可写")
        runtime = ImuRuntime(
            label, role, display, device, client, notify_char,
            write_char, write_with_response,
        )
        await client.start_notify(notify_char, _notification_handler(runtime))
        print(f"已连接 {label}={display}: {device.name} [{device.address}]")
        return runtime
    except BaseException:
        try:
            if client.is_connected:
                await client.disconnect()
        except Exception:
            pass
        raise


async def _disconnect_imus(runtimes: list[ImuRuntime]) -> None:
    for runtime in runtimes:
        try:
            if runtime.client.is_connected:
                await runtime.client.stop_notify(runtime.notify_char)
                await runtime.client.disconnect()
        except Exception:
            pass


async def _calibrate_and_check_imus(
    runtimes: list[ImuRuntime],
    seconds: float,
    minimum_rate_hz: float,
    minimum_quaternion_rate_hz: float,
) -> tuple[dict[str, Quaternion], dict[str, dict[str, float]]]:
    print(f"保持标准起始姿势不动 {seconds:g} 秒：躯干直立、右臂自然下垂、肘伸直。")
    for runtime in runtimes:
        runtime.recent.clear()
        runtime.motion_recent.clear()
    await asyncio.sleep(seconds)
    baselines: dict[str, Quaternion] = {}
    quality: dict[str, dict[str, float]] = {}
    for runtime in runtimes:
        samples = list(runtime.recent)
        quaternion_rate = _rate([item.received_monotonic for item in samples])
        motion_rate = _rate(list(runtime.motion_recent))
        gyro_p95 = float(sorted(_gyro_norm(item.sample) for item in samples)[max(0, math.ceil(0.95 * len(samples)) - 1)]) if samples else float("inf")
        if motion_rate < minimum_rate_hz:
            raise RuntimeError(
                f"{runtime.label}默认运动包实测只有{motion_rate:.1f}Hz，硬性要求≥{minimum_rate_hz:.1f}Hz。"
                "请在维特上位机把回传速率设为50Hz、保存配置并重连。"
            )
        if quaternion_rate < minimum_quaternion_rate_hz:
            raise RuntimeError(
                f"{runtime.label}直接四元数实测只有{quaternion_rate:.1f}Hz，"
                f"硬性要求≥{minimum_quaternion_rate_hz:.1f}Hz。请降低--quaternion-rate或检查BLE链路。"
            )
        if gyro_p95 > 5.0:
            raise RuntimeError(f"{runtime.label}标定期间移动过大：角速度P95={gyro_p95:.2f}°/s")
        baselines[runtime.label] = mean_quaternion(item.sample.quaternion for item in samples)
        quality[runtime.label] = {
            "motion_rate_hz": motion_rate,
            "direct_quaternion_rate_hz": quaternion_rate,
            "gyro_p95_deg_s": gyro_p95,
        }
        print(
            f"{runtime.label}标定通过：运动包{motion_rate:.1f}Hz，"
            f"直接四元数{quaternion_rate:.1f}Hz，角速度P95={gyro_p95:.2f}°/s"
        )
    return baselines, quality


def _synchronize_imu_zero_from_recent(runtimes: list[ImuRuntime]) -> dict[str, Quaternion]:
    """Create final IMU zeros from the same neutral hold used by the camera."""
    baselines: dict[str, Quaternion] = {}
    for runtime in runtimes:
        samples = list(runtime.recent)
        if len(samples) < 20:
            raise RuntimeError(
                f"{runtime.label}同步置零四元数仅{len(samples)}帧，至少需要20帧"
            )
        gyro_values = sorted(_gyro_norm(item.sample) for item in samples)
        gyro_p95 = float(gyro_values[max(0, math.ceil(0.95 * len(gyro_values)) - 1)])
        if gyro_p95 > 5.0:
            raise RuntimeError(
                f"{runtime.label}同步置零期间移动过大：角速度P95={gyro_p95:.2f}°/s"
            )
        baselines[runtime.label] = mean_quaternion(
            item.sample.quaternion for item in samples
        )
        print(
            f"{runtime.label}已与相机同步置零：四元数{len(samples)}帧，"
            f"角速度P95={gyro_p95:.2f}°/s"
        )
    return baselines


async def _poll_quaternion(runtime: ImuRuntime, rate_hz: float, stop: asyncio.Event) -> None:
    command = make_quaternion_request()
    interval = 1.0 / rate_hz
    loop = asyncio.get_running_loop()
    while not stop.is_set():
        cycle_started = loop.time()
        if not runtime.client.is_connected:
            raise RuntimeError(f"{runtime.label}蓝牙连接中断")
        await runtime.client.write_gatt_char(
            runtime.write_char, command, response=runtime.write_with_response
        )
        remaining = interval - (loop.time() - cycle_started)
        if remaining > 0:
            try:
                await asyncio.wait_for(stop.wait(), timeout=remaining)
            except TimeoutError:
                pass


class TrialSink:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=False)
        self.directory = directory
        self.semg_handle = (directory / "semg.csv").open("w", newline="", encoding="utf-8-sig")
        self.imu_handle = (directory / "imu_raw.csv").open("w", newline="", encoding="utf-8-sig")
        self.fused_handle = (directory / "imu_fused.csv").open("w", newline="", encoding="utf-8-sig")
        self.semg_writer = csv.writer(self.semg_handle)
        self.imu_writer = csv.writer(self.imu_handle)
        self.fused_writer = csv.writer(self.fused_handle)
        self.semg_writer.writerow(["timestamp_s", "device_time_us", *SEMG_CHANNELS])
        self.imu_writer.writerow(
            [
                "timestamp_s", "imu_id", "segment_role",
                "acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2",
                "gyro_x_deg_s", "gyro_y_deg_s", "gyro_z_deg_s",
                "roll_x_deg", "pitch_y_deg", "yaw_z_deg", "q_w", "q_x", "q_y", "q_z",
            ]
        )
        self.fused_writer.writerow(["timestamp_s", *FUSED_IMU_COLUMNS])
        # Headers and subsequently collected samples are made visible on disk
        # throughout recording.  This keeps an interrupted trial recoverable.
        self.semg_handle.flush()
        self.imu_handle.flush()
        self.fused_handle.flush()
        # Only recent timestamps stay in RAM.  Full counts and time bounds are
        # tracked separately, so memory usage is independent of trial length.
        self.semg_times: deque[float] = deque(maxlen=2000)
        self.imu_times: dict[str, deque[float]] = {
            label: deque(maxlen=2000) for label, *_ in IMU_ROLES
        }
        self.fused_times: deque[float] = deque(maxlen=2000)
        self._semg_count = 0
        self._semg_first: float | None = None
        self._semg_last: float | None = None
        self._imu_count = {label: 0 for label, *_ in IMU_ROLES}
        self._imu_first: dict[str, float | None] = {label: None for label, *_ in IMU_ROLES}
        self._imu_last: dict[str, float | None] = {label: None for label, *_ in IMU_ROLES}
        self._fused_count = 0
        self._fused_first: float | None = None
        self._fused_last: float | None = None
        self._imu_since_flush = 0
        self._fused_since_flush = 0
        self.closed = False

    def write_semg(self, timestamp_s: float, line: str) -> None:
        sample = parse_semg_line(line)
        active_channels = tuple(sample.channels[index] for index in ACTIVE_SEMG_SOURCE_INDICES)
        self.semg_writer.writerow([f"{timestamp_s:.6f}", sample.device_time_us, *active_channels])
        self.semg_times.append(timestamp_s)
        self._semg_count += 1
        if self._semg_first is None:
            self._semg_first = timestamp_s
        self._semg_last = timestamp_s
        if self._semg_count % 50 == 0:
            self.semg_handle.flush()

    def write_imu(self, timestamp_s: float, runtime: ImuRuntime, pose: RealtimePoseSample) -> None:
        self.imu_writer.writerow(
            [
                f"{timestamp_s:.6f}", runtime.label, runtime.role,
                f"{pose.acc_x_m_s2:.8f}", f"{pose.acc_y_m_s2:.8f}", f"{pose.acc_z_m_s2:.8f}",
                f"{pose.gyro_x_deg_s:.8f}", f"{pose.gyro_y_deg_s:.8f}", f"{pose.gyro_z_deg_s:.8f}",
                f"{pose.roll_x_deg:.8f}", f"{pose.pitch_y_deg:.8f}", f"{pose.yaw_z_deg:.8f}",
                f"{pose.q_w:.8f}", f"{pose.q_x:.8f}", f"{pose.q_y:.8f}", f"{pose.q_z:.8f}",
            ]
        )
        self.imu_times[runtime.label].append(timestamp_s)
        self._imu_count[runtime.label] += 1
        if self._imu_first[runtime.label] is None:
            self._imu_first[runtime.label] = timestamp_s
        self._imu_last[runtime.label] = timestamp_s
        self._imu_since_flush += 1
        if self._imu_since_flush >= 50:
            self.imu_handle.flush()
            self._imu_since_flush = 0

    def write_fused(
        self,
        timestamp_s: float,
        forearm: RealtimePoseSample,
        upper_arm: RealtimePoseSample,
        baselines: dict[str, Quaternion],
    ) -> None:
        shoulder, elbow = joint_angles_from_quaternions(
            baselines["IMU1"], baselines["IMU2"], forearm.quaternion, upper_arm.quaternion
        )
        row: list[float | str] = [f"{timestamp_s:.6f}"]
        for pose in (forearm, upper_arm):
            row.extend(
                [
                    pose.acc_x_m_s2, pose.acc_y_m_s2, pose.acc_z_m_s2,
                    pose.gyro_x_deg_s, pose.gyro_y_deg_s, pose.gyro_z_deg_s,
                    pose.q_w, pose.q_x, pose.q_y, pose.q_z,
                ]
            )
        row.extend((shoulder, elbow))
        self.fused_writer.writerow(row)
        self.fused_times.append(timestamp_s)
        self._fused_count += 1
        if self._fused_first is None:
            self._fused_first = timestamp_s
        self._fused_last = timestamp_s
        self._fused_since_flush += 1
        if self._fused_since_flush >= 40:
            self.fused_handle.flush()
            self._fused_since_flush = 0

    def summary(self) -> dict[str, Any]:
        def observed_rate(count: int, first: float | None, last: float | None) -> float:
            if count < 2 or first is None or last is None:
                return 0.0
            return (count - 1) / max(last - first, 1e-9)

        return {
            "semg_samples": self._semg_count,
            "semg_observed_rate_hz": observed_rate(
                self._semg_count, self._semg_first, self._semg_last
            ),
            "imu_observed_rate_hz": {
                label: observed_rate(
                    self._imu_count[label], self._imu_first[label], self._imu_last[label]
                )
                for label in self.imu_times
            },
            "imu_samples": dict(self._imu_count),
            "fused_samples": self._fused_count,
            "fused_observed_rate_hz": observed_rate(
                self._fused_count, self._fused_first, self._fused_last
            ),
        }

    def retain_and_compact_phases(self, phases: list[dict[str, float | str]]) -> None:
        del phases  # CSV files have already been compacted at this point.
        self.semg_times.clear()
        for values in self.imu_times.values():
            values.clear()
        self.fused_times.clear()
        self._semg_count = 0
        self._semg_first = self._semg_last = None
        self._imu_count = {label: 0 for label in self.imu_times}
        self._imu_first = {label: None for label in self.imu_times}
        self._imu_last = {label: None for label in self.imu_times}
        self._fused_count = 0
        self._fused_first = self._fused_last = None

        def update_bounds(
            timestamp: float, count: int, first: float | None
        ) -> tuple[int, float, float]:
            return count + 1, timestamp if first is None else first, timestamp

        with (self.directory / "semg.csv").open(
            "r", newline="", encoding="utf-8-sig"
        ) as handle:
            for row in csv.DictReader(handle):
                timestamp = float(row["timestamp_s"])
                self.semg_times.append(timestamp)
                self._semg_count, self._semg_first, self._semg_last = update_bounds(
                    timestamp, self._semg_count, self._semg_first
                )
        with (self.directory / "imu_raw.csv").open(
            "r", newline="", encoding="utf-8-sig"
        ) as handle:
            for row in csv.DictReader(handle):
                label = row["imu_id"]
                timestamp = float(row["timestamp_s"])
                self.imu_times[label].append(timestamp)
                (
                    self._imu_count[label],
                    self._imu_first[label],
                    self._imu_last[label],
                ) = update_bounds(timestamp, self._imu_count[label], self._imu_first[label])
        with (self.directory / "imu_fused.csv").open(
            "r", newline="", encoding="utf-8-sig"
        ) as handle:
            for row in csv.DictReader(handle):
                timestamp = float(row["timestamp_s"])
                self.fused_times.append(timestamp)
                self._fused_count, self._fused_first, self._fused_last = update_bounds(
                    timestamp, self._fused_count, self._fused_first
                )

    def close(self) -> None:
        if self.closed:
            return
        for handle in (self.semg_handle, self.imu_handle, self.fused_handle):
            handle.flush()
            handle.close()
        self.closed = True


async def _consume_semg(serial_port: Any, sink: TrialSink, started: float, stop: asyncio.Event) -> None:
    malformed = 0
    while not stop.is_set():
        raw = await asyncio.to_thread(serial_port.readline)
        received = time.monotonic()
        if not raw:
            continue
        try:
            sink.write_semg(received - started, raw.decode("ascii").strip())
        except (UnicodeDecodeError, ValueError) as error:
            malformed += 1
            if malformed <= 5:
                print(f"忽略无效sEMG行：{error}")


async def _consume_imu(runtime: ImuRuntime, sink: TrialSink, started: float, stop: asyncio.Event) -> None:
    while not stop.is_set() or not runtime.queue.empty():
        try:
            timed = await asyncio.wait_for(runtime.queue.get(), timeout=0.25)
        except TimeoutError:
            continue
        timestamp = timed.received_monotonic - started
        if timestamp >= 0:
            sink.write_imu(timestamp, runtime, timed.sample)


async def _fuse_imus(
    runtimes: list[ImuRuntime], sink: TrialSink, baselines: dict[str, Quaternion],
    started: float, rate_hz: float, maximum_age_s: float, stop: asyncio.Event,
) -> None:
    loop = asyncio.get_running_loop()
    tick = 0
    while not stop.is_set():
        scheduled = started + tick / rate_hz
        delay = scheduled - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        now = loop.time()
        latest = [runtime.latest for runtime in runtimes]
        if all(item is not None and now - item.received_monotonic <= maximum_age_s for item in latest):
            sink.write_fused(
                scheduled - started,
                latest[0].sample,  # type: ignore[union-attr]
                latest[1].sample,  # type: ignore[union-attr]
                baselines,
            )
        tick += 1


def _append_manifest(root: Path, row: dict[str, str]) -> None:
    path = root / "dataset_manifest.csv"
    fieldnames = ["subject_id", "session_id", "trial_id", "split", "use"]
    existing: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            existing = list(csv.DictReader(handle))
    key = tuple(row[name] for name in fieldnames[:3])
    if any(tuple(item[name] for name in fieldnames[:3]) == key for item in existing):
        raise ValueError(f"manifest已存在trial：{key}")
    subject_splits = {item["split"] for item in existing if item["subject_id"] == row["subject_id"]}
    if subject_splits and row["split"] not in subject_splits:
        raise ValueError(f"同一受试者不能跨split：已有{subject_splits}，新值{row['split']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not existing:
            writer.writeheader()
        writer.writerow(row)


async def record(args: argparse.Namespace) -> Path:
    try:
        import serial
    except ImportError as error:
        raise RuntimeError("缺少pyserial，请安装硬件依赖") from error
    devices = await _find_devices(
        [args.imu1_address, args.imu2_address], args.scan_timeout, args.scan_attempts
    )
    runtimes = await _connect_imus(devices)
    quaternion_stop = asyncio.Event()
    quaternion_tasks = [
        asyncio.create_task(_poll_quaternion(runtime, args.quaternion_rate, quaternion_stop))
        for runtime in runtimes
    ]
    serial_port = None
    sink: TrialSink | None = None
    camera: RedMarkerDepthAngleWorker | None = None
    subject = _identifier("subject", args.subject)
    session = _identifier("session", args.session)
    trial = _identifier("trial", args.trial)
    directory = args.output_root.resolve() / subject / session / trial
    try:
        baselines, calibration_quality = await _calibrate_and_check_imus(
            runtimes, args.calibration_seconds, args.minimum_imu_rate,
            args.minimum_quaternion_rate,
        )
        serial_port = serial.Serial(args.serial_port, args.baud, timeout=0.2, write_timeout=1.0)
        serial_port.reset_input_buffer()
        sink = TrialSink(directory)
        camera = RedMarkerDepthAngleWorker(
            directory / "depth_angles.csv", 0.0, args.pose_model, args.camera_fps,
            args.camera_serial, show_preview=not args.no_camera_preview,
        )
        camera.start()
        ready = await asyncio.to_thread(camera.ready_event.wait, 20.0)
        if not ready or camera.failure is not None:
            raise RuntimeError(f"深度相机启动失败：{camera.failure or '20秒内未就绪'}")

        if args.protocol == "yz_follow_repetitions":
            print("\n本次按完整往返次数录制YZ平面肩肘跟随数据：")
            for _phase_name, instruction in YZ_FOLLOW_PHASES:
                print(f"  {instruction}")
            print(
                f"计数条件：到达≥{REPETITION_HIGH_DEG:g}°后回到"
                f"≤{REPETITION_RETURN_DEG:g}°算1次；每组完成{REPETITION_TARGET}次。"
            )
            print(
                "\n相机预览已打开。请先在RGB预览中依次点击肩、肘、腕三个红点；"
                "选满三个点以前程序不会开始置零。"
            )
            markers_ready = await asyncio.to_thread(camera.markers_ready_event.wait, 180.0)
            if not markers_ready or camera.failure is not None:
                raise RuntimeError(
                    f"红点选择未完成：{camera.failure or '180秒内没有依次选满肩、肘、腕'}"
                )
            await asyncio.to_thread(
                input,
                "三个红点ID已经建立。确认骨架稳定且quality=ok，"
                "右臂自然下垂、肘伸直后按 Enter 开始3秒置零：",
            )
            # The first hold verifies IMU health. Capture the actual IMU baseline
            # again now, together with the camera, after marker clicking is over.
            for runtime in runtimes:
                runtime.recent.clear()
            if args.no_camera_preview:
                for count in (3, 2, 1):
                    print(f"{count}...")
                    await asyncio.sleep(1.0)
            else:
                camera.request_zero_calibration()
                for count in (3, 2, 1):
                    print(f"{count}...")
                    await asyncio.sleep(1.0)
                zero_ready = await asyncio.to_thread(camera.zero_ready_event.wait, 10.0)
                if not zero_ready or camera.failure is not None:
                    raise RuntimeError(
                        "深度相机置零失败："
                        f"{camera.failure or '10秒内未累计到足够有效零位帧'}；"
                        f"最近状态={camera.latest_quality_reason}，"
                        f"红点候选={camera.latest_candidate_count}，"
                        f"来源={camera.latest_marker_sources}"
                    )
            baselines = _synchronize_imu_zero_from_recent(runtimes)

        for runtime in runtimes:
            runtime.queue = asyncio.Queue(maxsize=2000)
            runtime.recent.clear()
            runtime.motion_recent.clear()
            runtime.latest = None
            runtime.latest_motion = None
        serial_port.reset_input_buffer()
        started = time.monotonic()
        camera.begin(started)
        stop = asyncio.Event()
        tasks = [asyncio.create_task(_consume_semg(serial_port, sink, started, stop))]
        tasks.extend(asyncio.create_task(_consume_imu(runtime, sink, started, stop)) for runtime in runtimes)
        tasks.append(
            asyncio.create_task(
                _fuse_imus(
                    runtimes, sink, baselines, started, args.fusion_rate,
                    args.maximum_imu_age, stop,
                )
            )
        )
        if args.protocol == "yz_follow_repetitions":
            print("开始同步录制：sEMG + IMU1前臂 + IMU2大臂 + 深度相机Ground Truth")
        else:
            print(f"开始同步录制 {args.duration:g} 秒：sEMG + IMU1前臂 + IMU2大臂 + 深度相机Ground Truth")
        recorded_protocol_phases: list[dict[str, float | str]] = []
        if args.protocol == "yz_follow_repetitions":
            for phase_index, (phase_name, instruction) in enumerate(YZ_FOLLOW_PHASES):
                prompt = (
                    f"\n准备好第一组动作“{instruction}”后按 Enter："
                    if phase_index == 0
                    else f"\n上一组完成。准备好下一组动作“{instruction}”后按 Enter："
                )
                await asyncio.to_thread(input, prompt)
                for count in (3, 2, 1):
                    print(f"{count}...")
                    await asyncio.sleep(1.0)
                phase_started = time.monotonic()
                print(f"[{phase_started - started:05.1f}s] 开始：{instruction}")
                await _record_three_repetitions(
                    phase_name, runtimes, baselines, camera, args.maximum_action_seconds
                )
                phase_ended = time.monotonic()
                recorded_protocol_phases.append(
                    {
                        "name": phase_name,
                        "instruction": instruction,
                        "wall_start_s": phase_started - started,
                        "wall_end_s": phase_ended - started,
                    }
                )
        else:
            deadline = started + args.duration
            while time.monotonic() < deadline:
                if camera.failure is not None:
                    raise RuntimeError(f"深度相机录制失败：{camera.failure}")
                await asyncio.sleep(0.1)
        stop.set()
        camera.stop()
        await asyncio.gather(*tasks, return_exceptions=False)
        await asyncio.to_thread(camera.join, 10.0)
        if camera.is_alive():
            raise RuntimeError("深度相机线程未能及时停止")
        if args.protocol == "yz_follow_repetitions":
            # 采集线程在操作者按键期间保持设备连接，但等待段不属于训练动作。
            # 将三组动作裁出并重排为连续时间轴，避免网络学到按键等待姿势。
            sink.close()
            for filename in ("semg.csv", "imu_raw.csv", "imu_fused.csv", "depth_angles.csv"):
                _compact_csv_to_phases(directory / filename, recorded_protocol_phases)
            sink.retain_and_compact_phases(recorded_protocol_phases)
        summary = sink.summary()
        summary["imu_motion_observed_rate_hz"] = {
            runtime.label: _rate(list(runtime.motion_recent)) for runtime in runtimes
        }
        depth_rows: list[dict[str, str]] = []
        with (directory / "depth_angles.csv").open("r", newline="", encoding="utf-8-sig") as handle:
            depth_rows = list(csv.DictReader(handle))
        depth_times = [float(row["timestamp_s"]) for row in depth_rows]
        depth_valid = [row.get("valid") == "1" for row in depth_rows]
        valid_indices = [index for index, value in enumerate(depth_valid) if value]
        quality_span = (
            0 if not valid_indices else valid_indices[-1] - valid_indices[0] + 1
        )
        valid_in_span = (
            0 if not valid_indices else sum(depth_valid[valid_indices[0]:valid_indices[-1] + 1])
        )
        valid_depth_times = [
            timestamp for timestamp, valid in zip(depth_times, depth_valid, strict=True) if valid
        ]
        maximum_valid_gap_s = (
            float("inf") if len(valid_depth_times) < 2
            else max(
                second - first
                for first, second in zip(valid_depth_times, valid_depth_times[1:])
            )
        )
        camera_summary = {
            "samples": len(depth_rows),
            "valid_samples": sum(depth_valid),
            "quality_span_samples": quality_span,
            "valid_ratio": valid_in_span / max(quality_span, 1),
            "observed_rate_hz": _rate(depth_times),
            "maximum_valid_gap_s": maximum_valid_gap_s,
        }
        summary["depth"] = camera_summary
        quality_passed = (
            summary["semg_observed_rate_hz"] >= args.minimum_semg_rate
            and all(value >= args.minimum_quaternion_rate for value in summary["imu_observed_rate_hz"].values())
            and all(value >= args.minimum_imu_rate for value in summary["imu_motion_observed_rate_hz"].values())
            and summary["fused_observed_rate_hz"] >= 0.95 * args.fusion_rate
            and camera_summary["observed_rate_hz"] >= args.minimum_camera_rate
            and camera_summary["valid_ratio"] >= args.minimum_camera_valid_ratio
            and camera_summary["maximum_valid_gap_s"] <= args.maximum_camera_gap
        )
        metadata = {
            "schema": "shoulder_elbow_multimodal_recording_v4",
            "status": "complete" if quality_passed else "quality_failed",
            "created_at": datetime.now().astimezone().isoformat(),
            "subject_id": subject, "session_id": session, "trial_id": trial,
            "split": args.split, "movement": args.movement, "protocol": args.protocol,
            "protocol_phases_s": recorded_protocol_phases,
            "transition_waits_recorded": False,
            "phase_stitching": "three_action_groups_concatenated_without_operator_waits",
            "arm": "right",
            "timestamps": "seconds_from_one_pc_monotonic_clock",
            "semg": {
                "mode": "envelope", "configured_total_rate_hz": 450.0,
                "effective_per_channel_rate_hz": 75.0,
                "minimum_rate_hz": args.minimum_semg_rate,
                "channels": list(SEMG_CHANNELS),
                "muscles": {channel: key for channel, (key, _display) in zip(SEMG_CHANNELS, SEMG_CHANNEL_MUSCLES, strict=True)},
            },
            "imu": {
                "model": "WT9011DCL-BT50", "configured_rate_hz": 50.0,
                "minimum_rate_hz": args.minimum_imu_rate,
                "orientation_source": "direct_device_quaternion_register_0x51_wxyz",
                "joint_angle_method": "planar_segment_inclination_difference_excluding_axial_twist_and_heading",
                "quaternion_requested_rate_hz": args.quaternion_rate,
                "minimum_quaternion_rate_hz": args.minimum_quaternion_rate,
                "maximum_orientation_age_s": args.maximum_imu_age,
                "roles": {"IMU1": "forearm", "IMU2": "upper_arm"},
                "baselines_wxyz": {key: list(value) for key, value in baselines.items()},
                "calibration_quality": calibration_quality,
                "fused_rate_hz": args.fusion_rate,
                "feature_columns": FUSED_IMU_COLUMNS,
            },
            "depth": {
                "camera": "Intel RealSense D435f", "configured_rate_hz": args.camera_fps,
                "minimum_rate_hz": args.minimum_camera_rate,
                "minimum_valid_ratio": args.minimum_camera_valid_ratio,
                "maximum_valid_gap_s": args.maximum_camera_gap,
                "recorded_video": "depth_video.mp4",
                "recorded_video_content": "aligned_depth_colormap_with_joint_and_angle_overlay",
                "rgb_saved": False,
                "rgb_usage": "manual red-marker ID tracking only; RGB is not saved",
                "target_columns": ["depth_shoulder_flexion_deg", "depth_elbow_flexion_deg"],
                "raw_angle_columns": [
                    "depth_shoulder_flexion_raw_deg", "depth_elbow_flexion_raw_deg"
                ],
                "anatomical_angle_columns": [
                    "depth_shoulder_flexion_anatomical_deg",
                    "depth_elbow_flexion_anatomical_deg",
                ],
                "zero_baseline_deg": {
                    "shoulder": camera.baseline_shoulder_deg,
                    "elbow": camera.baseline_elbow_deg,
                    "pose": "right_arm_down_and_elbow_extended",
                    "method": "3d_segment_direction_relative_to_calibrated_baseline",
                    "upper_arm_direction_camera": camera.baseline_upper_direction.tolist(),
                    "forearm_direction_camera": camera.baseline_forearm_direction.tolist(),
                },
                "point_filter": {
                    "type": "OneEuroVectorFilter", "min_cutoff_hz": 1.2,
                    "beta": 0.03, "derivative_cutoff_hz": 1.0,
                },
                "angle_filter": {
                    "type": "OneEuroScalarFilter", "min_cutoff_hz": 1.2,
                    "beta": 0.03, "derivative_cutoff_hz": 1.0,
                },
                "quality_guards": {
                    "maximum_joint_step_m": 0.15,
                    "maximum_segment_length_change_ratio": 0.25,
                    "depth_selection": "prefer_local_depth_within_0.15m_of_previous_valid_frame",
                    "short_gap_policy": "interpolate_at_most_about_0.15s_during_dataset_packaging",
                    "long_gap_policy": "retain_invalid_and_reject_trial_during_dataset_packaging",
                    "edge_policy": "crop_leading_and_trailing_invalid_frames",
                },
                "tracker": "three manually initialized persistent red-marker IDs + aligned RealSense depth",
            },
            "summary": summary,
        }
        (directory / "metadata.yaml").write_text(
            yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        if not quality_passed:
            raise RuntimeError(
                "录制完成但未通过硬性质量门槛，trial已标记quality_failed，不会加入manifest："
                + json.dumps(summary, ensure_ascii=False)
            )
        _append_manifest(
            args.output_root.resolve(),
            {"subject_id": subject, "session_id": session, "trial_id": trial, "split": args.split, "use": "1"},
        )
        print(f"录制并验收通过：{directory}")
        return directory
    finally:
        quaternion_stop.set()
        await asyncio.gather(*quaternion_tasks, return_exceptions=True)
        if camera is not None and camera.is_alive():
            camera.stop()
            await asyncio.to_thread(camera.join, 5.0)
        if sink is not None:
            sink.close()
        if serial_port is not None:
            serial_port.close()
        await _disconnect_imus(runtimes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="同步录制肩肘sEMG、双IMU与深度相机角度")
    parser.add_argument("--serial-port", required=True, help="sEMG Arduino串口，例如COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument(
        "--imu1-address", default=DEFAULT_IMU1_ADDRESS,
        help=f"前臂IMU1的BLE地址（默认 {DEFAULT_IMU1_ADDRESS}）",
    )
    parser.add_argument(
        "--imu2-address", default=DEFAULT_IMU2_ADDRESS,
        help=f"大臂IMU2的BLE地址（默认 {DEFAULT_IMU2_ADDRESS}）",
    )
    parser.add_argument("--subject", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--movement", default="yz_planar_shoulder_elbow_follow")
    parser.add_argument(
        "--protocol", choices=("yz_follow_repetitions", "free"),
        default="yz_follow_repetitions",
        help="默认按三组、每组3个完整往返录制；free为定时自由录制",
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument(
        "--maximum-action-seconds", type=float, default=180.0,
        help="单组动作的安全超时；只用于发现无法计数，不作为动作结束标准",
    )
    parser.add_argument("--calibration-seconds", type=float, default=3.0)
    parser.add_argument("--fusion-rate", type=float, default=40.0)
    parser.add_argument("--quaternion-rate", type=float, default=40.0)
    parser.add_argument(
        "--maximum-imu-age", type=float, default=0.08,
        help="40Hz融合时允许沿用的最近四元数年龄；默认80ms适配双BLE实测约33–37Hz",
    )
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-serial")
    parser.add_argument(
        "--no-camera-preview", action="store_true",
        help="固定红点ID模式需要手动点击，正式录制时不可关闭预览",
    )
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--scan-timeout", type=float, default=15.0)
    parser.add_argument("--scan-attempts", type=int, default=3)
    parser.add_argument("--minimum-semg-rate", type=float, default=420.0)
    parser.add_argument("--minimum-imu-rate", type=float, default=45.0)
    parser.add_argument("--minimum-quaternion-rate", type=float, default=20.0)
    parser.add_argument("--minimum-camera-rate", type=float, default=20.0)
    parser.add_argument("--minimum-camera-valid-ratio", type=float, default=0.90)
    parser.add_argument(
        "--maximum-camera-gap", type=float, default=0.15,
        help="相邻有效深度关节点的最大间隔，默认0.15秒",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RAW_ROOT)
    return parser


def main() -> int:
    _configure_console_encoding()
    args = build_parser().parse_args()
    if args.duration <= 1 or args.calibration_seconds <= 0 or args.maximum_action_seconds <= 1:
        raise SystemExit("duration、maximum-action-seconds必须>1秒，calibration-seconds必须>0")
    if args.maximum_camera_gap <= 0:
        raise SystemExit("maximum-camera-gap必须>0")
    if args.scan_attempts < 1:
        raise SystemExit("scan-attempts必须≥1")
    if args.no_camera_preview:
        raise SystemExit("手动红点ID模式必须显示相机预览，不能使用--no-camera-preview")
    try:
        asyncio.run(record(args))
        return 0
    except KeyboardInterrupt:
        print("录制已停止；不完整trial不会加入manifest。")
        return 130
    except (RuntimeError, ValueError, OSError) as error:
        print(f"错误：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
