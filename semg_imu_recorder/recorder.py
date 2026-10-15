"""Synchronously record six-channel sEMG and three WT9011DCL-BT50 IMUs."""

from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import sys
import time
from typing import Any, TextIO

import yaml

from .channel_config import RECORDING_SCHEMA_VERSION, SEMG_CHANNEL_MUSCLES
from .formats import SEMG_CHANNELS, parse_semg_line
from .imu_calibration import (
    DEFAULT_CALIBRATION_SECONDS,
    MAX_GYRO_P95_DEG_S,
    MAX_ORIENTATION_SPREAD_P95_DEG,
    MIN_CALIBRATION_RATE_HZ,
    POSE_VISUAL_TOLERANCES_DEG,
    CalibrationQuality,
    QuaternionTuple,
    delta_quaternion,
    evaluate_calibration,
    orientation_change_deg,
    quaternion_tuple,
)
from .imu_roles import IMU_SEGMENTS
from .witmotion import (
    FrameStreamParser,
    MotionSample,
    QUATERNION_REGISTER,
    QuaternionSample,
    make_read_register_command,
    parse_motion_frame,
    parse_quaternion_frame,
)


SERVICE_UUID = "0000ffe5-0000-1000-8000-00805f9a34fb"
NOTIFY_UUID = "0000ffe4-0000-1000-8000-00805f9a34fb"
WRITE_UUID = "0000ffe9-0000-1000-8000-00805f9a34fb"
PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "data" / "raw"
MIN_QUATERNION_POLL_INTERVAL_S = 0.1
DEFAULT_IMU_WARMUP_SECONDS = 3.0
MAX_STATIC_QUATERNION_STEP_DEG = 5.0
QUATERNION_GYRO_ALLOWANCE = 3.0


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


@dataclass(frozen=True, slots=True)
class TimedImuSample:
    received_monotonic: float
    motion: MotionSample
    orientation: QuaternionSample


@dataclass(slots=True)
class ImuRuntime:
    label: str
    device: Any
    client: Any
    notify_char: Any
    write_char: Any
    write_with_response: bool
    parser: FrameStreamParser = field(default_factory=FrameStreamParser)
    queue: asyncio.Queue[TimedImuSample] = field(
        default_factory=lambda: asyncio.Queue(maxsize=500)
    )
    latest_motion: MotionSample | None = None
    latest_motion_sequence: int = 0
    emitted_motion_sequence: int = 0
    latest_orientation: QuaternionSample | None = None
    latest_orientation_monotonic: float | None = None
    rejected_orientation_samples: int = 0
    orientation_filter_enabled: bool = False


def _orientation_is_outlier(
    previous: QuaternionSample | None,
    current: QuaternionSample,
    motion: MotionSample,
    elapsed_s: float,
) -> bool:
    """Reject quaternion resets that are impossible given the gyroscope.

    Several captured WT901 streams briefly returned values near (1, 0, 0, 0)
    while the gyroscope reported an almost stationary sensor.  A real fast
    movement remains accepted because its angular velocity increases the
    permitted quaternion step.
    """
    if not 0.8 <= current.norm <= 1.2:
        return True
    if previous is None:
        return False
    gyro_deg_s = math.sqrt(
        motion.angular_velocity_x_deg_s**2
        + motion.angular_velocity_y_deg_s**2
        + motion.angular_velocity_z_deg_s**2
    )
    bounded_elapsed = min(max(elapsed_s, 0.0), 0.25)
    allowed_step = (
        MAX_STATIC_QUATERNION_STEP_DEG
        + QUATERNION_GYRO_ALLOWANCE * gyro_deg_s * bounded_elapsed
    )
    measured_step = orientation_change_deg(
        quaternion_tuple(previous), quaternion_tuple(current)
    )
    return measured_step > allowed_step


def _device_name(device: Any) -> str:
    return device.name or "(unnamed)"


def _trial_directory(
    root: Path, subject: int, session: int, trial: int
) -> Path:
    return (
        root
        / f"subject_{subject:03d}"
        / f"session_{session:03d}"
        / f"trial_{trial:03d}"
    )


class CsvSink:
    def __init__(
        self, directory: Path, imu_baselines: dict[str, QuaternionTuple]
    ) -> None:
        self.imu_baselines = imu_baselines
        directory.mkdir(parents=True, exist_ok=False)
        self.semg_file: TextIO = (directory / "semg.csv").open(
            "w", newline="", encoding="utf-8-sig"
        )
        self.imu_file: TextIO = (directory / "imu.csv").open(
            "w", newline="", encoding="utf-8-sig"
        )
        self.semg_writer = csv.writer(self.semg_file)
        self.imu_writer = csv.writer(self.imu_file)
        self.semg_writer.writerow(["timestamp_s", "device_time_us", *SEMG_CHANNELS])
        self.imu_writer.writerow(
            [
                "timestamp_s",
                "imu_id",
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
            ]
        )
        self.semg_count = 0
        self.imu_count = 0
        self.imu_counts: dict[str, int] = {}
        self.semg_first_time: float | None = None
        self.semg_last_time: float | None = None
        self.imu_first_time: dict[str, float] = {}
        self.imu_last_time: dict[str, float] = {}

    def write_semg(self, timestamp_s: float, line: str) -> None:
        sample = parse_semg_line(line)
        self.semg_writer.writerow(
            [f"{timestamp_s:.6f}", sample.device_time_us, *sample.channels]
        )
        self.semg_count += 1
        self.semg_first_time = (
            timestamp_s if self.semg_first_time is None else self.semg_first_time
        )
        self.semg_last_time = timestamp_s
        if self.semg_count % 25 == 0:
            self.semg_file.flush()

    def write_imu(
        self, timestamp_s: float, runtime: ImuRuntime, sample: TimedImuSample
    ) -> None:
        motion = sample.motion
        orientation = sample.orientation
        delta = delta_quaternion(
            self.imu_baselines[runtime.label], quaternion_tuple(orientation)
        )
        self.imu_writer.writerow(
            [
                f"{timestamp_s:.6f}",
                runtime.label,
                _device_name(runtime.device),
                runtime.device.address,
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
                *(f"{component:.8f}" for component in delta),
            ]
        )
        self.imu_count += 1
        self.imu_counts[runtime.label] = self.imu_counts.get(runtime.label, 0) + 1
        self.imu_first_time.setdefault(runtime.label, timestamp_s)
        self.imu_last_time[runtime.label] = timestamp_s
        if self.imu_count % 25 == 0:
            self.imu_file.flush()

    def close(self) -> None:
        self.semg_file.flush()
        self.imu_file.flush()
        self.semg_file.close()
        self.imu_file.close()

    @staticmethod
    def _observed_rate(first: float | None, last: float | None, count: int) -> float | None:
        if first is None or last is None or count < 2 or last <= first:
            return None
        return (count - 1) / (last - first)

    def summary(self, imu_labels: list[str]) -> dict[str, Any]:
        return {
            "semg_samples": self.semg_count,
            "imu_rows": self.imu_count,
            "semg_observed_rate_hz": self._observed_rate(
                self.semg_first_time, self.semg_last_time, self.semg_count
            ),
            "imu_observed_rate_hz": {
                label: self._observed_rate(
                    self.imu_first_time.get(label),
                    self.imu_last_time.get(label),
                    self.imu_counts.get(label, 0),
                )
                for label in imu_labels
            },
        }


def _notification_handler(runtime: ImuRuntime):
    def on_notification(_sender: object, data: bytearray) -> None:
        for frame in runtime.parser.feed(data):
            motion = parse_motion_frame(frame)
            if motion is not None:
                runtime.latest_motion = motion
                runtime.latest_motion_sequence += 1
                continue
            orientation = parse_quaternion_frame(frame)
            if (
                orientation is None
                or runtime.latest_motion is None
                or runtime.latest_motion_sequence == runtime.emitted_motion_sequence
            ):
                continue
            received = time.monotonic()
            elapsed = (
                0.0
                if runtime.latest_orientation_monotonic is None
                else received - runtime.latest_orientation_monotonic
            )
            if _orientation_is_outlier(
                runtime.latest_orientation if runtime.orientation_filter_enabled else None,
                orientation,
                runtime.latest_motion,
                elapsed,
            ):
                runtime.rejected_orientation_samples += 1
                continue
            normalized_orientation = orientation.normalized()
            sample = TimedImuSample(
                received_monotonic=received,
                motion=runtime.latest_motion,
                orientation=normalized_orientation,
            )
            runtime.latest_orientation = normalized_orientation
            runtime.latest_orientation_monotonic = received
            runtime.emitted_motion_sequence = runtime.latest_motion_sequence
            if runtime.queue.full():
                try:
                    runtime.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            runtime.queue.put_nowait(sample)

    return on_notification


async def _discover_devices(
    *, addresses: list[str] | None, count: int, name_filter: str, timeout: float
) -> list[Any]:
    from bleak import BleakScanner

    discovered_by_address: dict[str, Any] = {}
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            discovered = await BleakScanner.discover(timeout=timeout)
            for device in discovered:
                discovered_by_address[device.address.casefold()] = device
        except Exception as error:  # pragma: no cover - Windows BLE driver dependent
            last_error = error
            print(f"第{attempt}/3次BLE扫描失败：{error}")
        if addresses:
            if all(address.casefold() in discovered_by_address for address in addresses):
                break
        else:
            matching_count = sum(
                name_filter.casefold() in _device_name(device).casefold()
                for device in discovered_by_address.values()
            )
            if matching_count >= count:
                break
        if attempt < 3:
            print(f"BLE设备尚未找齐，准备第{attempt + 1}/3次扫描……")
            await asyncio.sleep(1.0)

    discovered = list(discovered_by_address.values())
    if not discovered and last_error is not None:
        raise RuntimeError(f"BLE扫描失败：{last_error}") from last_error
    if addresses:
        by_address = {device.address.casefold(): device for device in discovered}
        missing = [address for address in addresses if address.casefold() not in by_address]
        if missing:
            raise RuntimeError("找不到指定IMU：" + ", ".join(missing))
        return [by_address[address.casefold()] for address in addresses]

    candidates = [
        device
        for device in discovered
        if name_filter.casefold() in _device_name(device).casefold()
    ]
    candidates.sort(key=lambda device: (_device_name(device), device.address))
    if len(candidates) != count:
        found = ", ".join(
            f"{_device_name(device)}[{device.address}]" for device in candidates
        )
        raise RuntimeError(
            f"按名称找到{len(candidates)}台IMU，但需要{count}台。"
            f"请用--imu-address固定地址。当前候选：{found or '无'}"
        )
    return candidates


async def _connect_imus(devices: list[Any]) -> list[ImuRuntime]:
    from bleak import BleakClient

    runtimes: list[ImuRuntime] = []
    try:
        for index, device in enumerate(devices, start=1):
            client = None
            last_error: Exception | None = None
            for attempt in range(1, 4):
                candidate = BleakClient(device, services=[SERVICE_UUID], timeout=30.0)
                try:
                    await candidate.connect()
                    client = candidate
                    break
                except Exception as error:  # pragma: no cover - BLE driver dependent
                    last_error = error
                    try:
                        if candidate.is_connected:
                            await candidate.disconnect()
                    except Exception:
                        pass
                    if attempt < 3:
                        print(
                            f"IMU{index}第{attempt}/3次连接失败：{error}；准备重试……"
                        )
                        await asyncio.sleep(1.0)
            if client is None:
                raise RuntimeError(
                    f"IMU{index}连续连接失败：{last_error}"
                ) from last_error
            notify_char = client.services.get_characteristic(NOTIFY_UUID)
            write_char = client.services.get_characteristic(WRITE_UUID)
            if notify_char is None or write_char is None:
                raise RuntimeError(f"IMU{index}缺少FFE4/FFE9特征")
            properties = write_char.properties
            if "write-without-response" in properties:
                write_with_response = False
            elif "write" in properties:
                write_with_response = True
            else:
                raise RuntimeError(f"IMU{index}的FFE9特征不可写")
            runtime = ImuRuntime(
                label=f"IMU{index}",
                device=device,
                client=client,
                notify_char=notify_char,
                write_char=write_char,
                write_with_response=write_with_response,
            )
            await client.start_notify(notify_char, _notification_handler(runtime))
            runtimes.append(runtime)
            print(f"已连接 {runtime.label}: {_device_name(device)} [{device.address}]")
        return runtimes
    except Exception:
        await _disconnect_imus(runtimes)
        raise


async def _disconnect_imus(runtimes: list[ImuRuntime]) -> None:
    for runtime in runtimes:
        try:
            if runtime.client.is_connected:
                await runtime.client.stop_notify(runtime.notify_char)
                await runtime.client.disconnect()
        except Exception:
            pass


async def _request_imu(
    runtime: ImuRuntime, interval: float, stop: asyncio.Event
) -> None:
    # Acceleration and angular velocity already arrive in the device's 0x61
    # real-time notifications.  Polling register 0x34 as well only overloads
    # the BLE/register path and was associated with false quaternion resets.
    orientation_request = make_read_register_command(QUATERNION_REGISTER)
    poll_interval = max(interval, MIN_QUATERNION_POLL_INTERVAL_S)
    loop = asyncio.get_running_loop()
    while not stop.is_set():
        if not runtime.client.is_connected:
            raise RuntimeError(f"{runtime.label}蓝牙连接中断")
        cycle_started = loop.time()
        await runtime.client.write_gatt_char(
            runtime.write_char,
            orientation_request,
            response=runtime.write_with_response,
        )
        remaining = poll_interval - (loop.time() - cycle_started)
        if remaining > 0:
            try:
                await asyncio.wait_for(stop.wait(), timeout=remaining)
            except TimeoutError:
                pass


async def _consume_imu(
    runtime: ImuRuntime, sink: CsvSink, started: float, stop: asyncio.Event
) -> None:
    while not stop.is_set() or not runtime.queue.empty():
        try:
            sample = await asyncio.wait_for(runtime.queue.get(), timeout=0.25)
        except TimeoutError:
            continue
        timestamp_s = sample.received_monotonic - started
        if timestamp_s >= 0:
            sink.write_imu(timestamp_s, runtime, sample)


async def _consume_semg(
    serial_port: Any, sink: CsvSink, started: float, stop: asyncio.Event
) -> None:
    malformed = 0
    while not stop.is_set():
        raw = await asyncio.to_thread(serial_port.readline)
        received = time.monotonic()
        if not raw:
            continue
        try:
            line = raw.decode("ascii").strip()
            sink.write_semg(received - started, line)
        except (UnicodeDecodeError, ValueError) as error:
            malformed += 1
            if malformed <= 5:
                print(f"忽略无效sEMG串口行：{error}")


async def _collect_calibration_samples(
    runtime: ImuRuntime,
    samples: list[TimedImuSample],
    stop: asyncio.Event,
) -> None:
    while not stop.is_set() or not runtime.queue.empty():
        try:
            sample = await asyncio.wait_for(runtime.queue.get(), timeout=0.25)
        except TimeoutError:
            continue
        samples.append(sample)


async def _warm_up_imus(
    runtimes: list[ImuRuntime], *, interval: float, duration_s: float
) -> None:
    """Let each device's attitude solution converge before filtering begins."""
    print(f"先预热IMU姿态融合 {duration_s:g} 秒，请保持标准姿态……")
    stop = asyncio.Event()
    discarded: dict[str, list[TimedImuSample]] = {
        runtime.label: [] for runtime in runtimes
    }
    tasks: list[asyncio.Task[None]] = []
    for runtime in runtimes:
        runtime.orientation_filter_enabled = False
        runtime.rejected_orientation_samples = 0
        tasks.append(asyncio.create_task(_request_imu(runtime, interval, stop)))
        tasks.append(
            asyncio.create_task(
                _collect_calibration_samples(runtime, discarded[runtime.label], stop)
            )
        )
    await asyncio.sleep(duration_s)
    stop.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    for runtime in runtimes:
        runtime.orientation_filter_enabled = True
        while not runtime.queue.empty():
            runtime.queue.get_nowait()
    print("预热完成，异常四元数过滤已开启。")


async def _calibrate_imus(
    runtimes: list[ImuRuntime],
    *,
    interval: float,
    duration_s: float,
    countdown_s: int,
    retries: int,
) -> tuple[dict[str, QuaternionTuple], dict[str, CalibrationQuality]]:
    print(
        "IMU初始姿态：身体坐直，右臂向前平举至肩高，肘伸直，"
        "前臂旋后（掌心向上），腕保持中立。"
    )
    print("人工摆位容差：肩高/肘/腕±5°，掌心朝上（前臂旋后）±10°。")
    await _warm_up_imus(
        runtimes,
        interval=interval,
        duration_s=DEFAULT_IMU_WARMUP_SECONDS,
    )
    print("开始正式配准。")
    for attempt in range(1, retries + 1):
        print(f"准备第{attempt}/{retries}次配准：")
        for remaining in range(countdown_s, 0, -1):
            print(f"  {remaining}……")
            await asyncio.sleep(1.0)
        print(f"请保持不动 {duration_s:g} 秒……")

        for runtime in runtimes:
            runtime.latest_motion = None
            runtime.latest_motion_sequence = 0
            runtime.emitted_motion_sequence = 0
            while not runtime.queue.empty():
                runtime.queue.get_nowait()

        sample_groups: dict[str, list[TimedImuSample]] = {
            runtime.label: [] for runtime in runtimes
        }
        stop = asyncio.Event()
        tasks: list[asyncio.Task[None]] = []
        for runtime in runtimes:
            tasks.append(asyncio.create_task(_request_imu(runtime, interval, stop)))
            tasks.append(
                asyncio.create_task(
                    _collect_calibration_samples(runtime, sample_groups[runtime.label], stop)
                )
            )
        await asyncio.sleep(duration_s)
        stop.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

        qualities = {
            runtime.label: evaluate_calibration(
                sample_groups[runtime.label], duration_s
            )
            for runtime in runtimes
        }
        for runtime in runtimes:
            quality = qualities[runtime.label]
            print(
                f"  {runtime.label}: {quality.sample_count}点, "
                f"{quality.observed_rate_hz:.1f}Hz, "
                f"角速度P95={quality.gyro_p95_deg_s:.2f}°/s, "
                f"姿态摆动P95={quality.orientation_spread_p95_deg:.2f}°, "
                f"累计过滤异常四元数={runtime.rejected_orientation_samples}点"
            )
        if all(quality.accepted for quality in qualities.values()):
            baselines = {
                label: quality.q0
                for label, quality in qualities.items()
                if quality.q0 is not None
            }
            if len(baselines) != len(runtimes):
                raise RuntimeError("IMU配准结果缺少q0。")
            print("IMU初始姿态配准通过；后续保存Δq=q0⁻¹⊗q(t)。")
            return baselines, qualities
        print("本次配准稳定性未通过。请固定绑带并重新保持标准姿态。")

    raise RuntimeError("IMU初始姿态连续配准失败。")


def _load_imu_calibration(
    path: Path,
    runtimes: list[ImuRuntime],
) -> tuple[dict[str, QuaternionTuple], dict[str, CalibrationQuality]]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload.get("method") != "delta_q = inverse(q0) * q(t)":
        raise ValueError(f"不支持的IMU配准文件：{path}")
    entries = {str(item.get("imu_id")): item for item in payload.get("devices", [])}
    baselines: dict[str, QuaternionTuple] = {}
    qualities: dict[str, CalibrationQuality] = {}
    for runtime, (role_key, _role_display) in zip(runtimes, IMU_SEGMENTS, strict=True):
        entry = entries.get(runtime.label)
        if entry is None:
            raise ValueError(f"配准文件缺少{runtime.label}：{path}")
        if str(entry.get("device_address", "")).casefold() != runtime.device.address.casefold():
            raise ValueError(f"{runtime.label}设备地址与配准文件不一致。")
        if entry.get("segment_role") != role_key:
            raise ValueError(f"{runtime.label}安装部位与配准文件不一致。")
        q0_values = entry.get("q0_wxyz")
        if not isinstance(q0_values, list) or len(q0_values) != 4:
            raise ValueError(f"{runtime.label}配准文件中的q0无效。")
        q0 = quaternion_tuple(QuaternionSample(*(float(value) for value in q0_values)))
        quality = CalibrationQuality(
            accepted=True,
            q0=q0,
            sample_count=int(entry.get("sample_count", 0)),
            observed_rate_hz=float(entry.get("observed_rate_hz", 0.0)),
            gyro_p95_deg_s=float(entry.get("gyro_p95_deg_s", 0.0)),
            orientation_spread_p95_deg=float(
                entry.get("orientation_spread_p95_deg", 0.0)
            ),
        )
        baselines[runtime.label] = q0
        qualities[runtime.label] = quality
    print(f"已加载IMU初始姿态：{path.resolve()}")
    return baselines, qualities


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


async def record(args: argparse.Namespace) -> Path:
    try:
        import serial
    except ImportError as error:
        raise RuntimeError(
            "缺少硬件依赖；请运行："
            ".\\.venv\\Scripts\\python.exe -m pip install "
            "-r semg_imu_recorder\\requirements-hardware.txt"
        ) from error

    if args.imu_address and len(args.imu_address) != args.imu_count:
        raise ValueError("--imu-address的数量必须等于--imu-count")
    devices = await _discover_devices(
        addresses=args.imu_address,
        count=args.imu_count,
        name_filter=args.imu_name_filter,
        timeout=args.scan_timeout,
    )
    runtimes = await _connect_imus(devices)
    serial_port = None
    sink = None
    directory = _trial_directory(
        args.output_root, args.subject, args.session, args.trial
    )
    try:
        if args.imu_calibration_file is not None:
            await _warm_up_imus(
                runtimes,
                interval=args.imu_interval,
                duration_s=DEFAULT_IMU_WARMUP_SECONDS,
            )
            imu_baselines, calibration_qualities = _load_imu_calibration(
                args.imu_calibration_file, runtimes
            )
            calibration_source = str(args.imu_calibration_file.resolve())
        else:
            imu_baselines, calibration_qualities = await _calibrate_imus(
                runtimes,
                interval=args.imu_interval,
                duration_s=args.imu_calibration_seconds,
                countdown_s=args.calibration_countdown,
                retries=args.calibration_retries,
            )
            calibration_source = "live_before_trial"
        serial_port = serial.Serial(
            args.serial_port,
            args.baud,
            timeout=0.2,
            write_timeout=1.0,
        )
        serial_port.reset_input_buffer()
        print(f"已连接sEMG串口 {args.serial_port} @ {args.baud}")
        sink = CsvSink(directory, imu_baselines)
        metadata: dict[str, Any] = {
            "status": "recording",
            "created_at": datetime.now().astimezone().isoformat(),
            "subject_id": f"subject_{args.subject:03d}",
            "session_id": f"session_{args.session:03d}",
            "trial_id": f"trial_{args.trial:03d}",
            "task": args.task,
            "recording_schema": RECORDING_SCHEMA_VERSION,
            "duration_s": args.duration,
            "semg": {
                "mode": "envelope",
                "serial_port": args.serial_port,
                "baud": args.baud,
                "rate_estimation": "derived_from_shared_pc_timestamps",
                "channels": list(SEMG_CHANNELS),
                "channel_muscles": {
                    channel: {"key": muscle_key, "display_name": display_name}
                    for channel, (muscle_key, display_name) in zip(
                        SEMG_CHANNELS, SEMG_CHANNEL_MUSCLES, strict=True
                    )
                },
            },
            "imu": {
                "model": "WT9011DCL-BT50",
                "requested_rate_hz": 1.0 / args.imu_interval,
                "calibration": {
                    "method": "delta_q = inverse(q0) * q(t)",
                    "source": calibration_source,
                    "pose": "right_arm_forward_horizontal_elbow_extended_forearm_supinated_wrist_neutral",
                    "duration_s": args.imu_calibration_seconds,
                    "minimum_rate_hz": MIN_CALIBRATION_RATE_HZ,
                    "maximum_gyro_p95_deg_s": MAX_GYRO_P95_DEG_S,
                    "maximum_orientation_spread_p95_deg": MAX_ORIENTATION_SPREAD_P95_DEG,
                    "pose_visual_tolerances_deg": POSE_VISUAL_TOLERANCES_DEG,
                },
                "devices": [
                    {
                        "imu_id": runtime.label,
                        "segment_role": role_key,
                        "segment_display_name": role_display,
                        "name": _device_name(runtime.device),
                        "address": runtime.device.address,
                        "q0_wxyz": list(imu_baselines[runtime.label]),
                        "calibration_quality": {
                            "sample_count": calibration_qualities[runtime.label].sample_count,
                            "observed_rate_hz": calibration_qualities[runtime.label].observed_rate_hz,
                            "gyro_p95_deg_s": calibration_qualities[runtime.label].gyro_p95_deg_s,
                            "orientation_spread_p95_deg": calibration_qualities[runtime.label].orientation_spread_p95_deg,
                        },
                    }
                    for runtime, (role_key, role_display) in zip(
                        runtimes, IMU_SEGMENTS, strict=True
                    )
                ],
            },
            "synchronization": "shared_pc_monotonic_clock_software_sync",
        }
        _write_metadata(directory / "metadata.yaml", metadata)

        for remaining in range(args.countdown, 0, -1):
            print(f"{remaining}...")
            await asyncio.sleep(1.0)
        print(f"开始录制任务：{args.task}，记录 {args.duration:g} 秒")
        serial_port.reset_input_buffer()
        for runtime in runtimes:
            runtime.latest_motion = None
            runtime.latest_motion_sequence = 0
            runtime.emitted_motion_sequence = 0
            while not runtime.queue.empty():
                runtime.queue.get_nowait()

        started = time.monotonic()
        stop = asyncio.Event()
        tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(_consume_semg(serial_port, sink, started, stop))
        ]
        for runtime in runtimes:
            tasks.append(
                asyncio.create_task(_request_imu(runtime, args.imu_interval, stop))
            )
            tasks.append(asyncio.create_task(_consume_imu(runtime, sink, started, stop)))
        timer = asyncio.create_task(asyncio.sleep(args.duration))
        done, _ = await asyncio.wait([timer, *tasks], return_when=asyncio.FIRST_COMPLETED)
        if timer not in done:
            failed = next(task for task in done if task is not timer)
            exception = failed.exception()
            raise exception or RuntimeError("采集任务意外提前结束")
        stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        metadata["status"] = "complete"
        metadata["completed_at"] = datetime.now().astimezone().isoformat()
        metadata["summary"] = sink.summary([runtime.label for runtime in runtimes])
        _write_metadata(directory / "metadata.yaml", metadata)
        print(f"记录完成：{directory}")
        return directory
    except BaseException:
        if sink is not None and directory.exists():
            metadata_path = directory / "metadata.yaml"
            if metadata_path.exists():
                metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
                metadata["status"] = "incomplete"
                metadata["stopped_at"] = datetime.now().astimezone().isoformat()
                _write_metadata(metadata_path, metadata)
        raise
    finally:
        if sink is not None:
            sink.close()
        if serial_port is not None:
            serial_port.close()
        await _disconnect_imus(runtimes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="录制同步的6通道包络sEMG与三台WT9011DCL-BT50数据"
    )
    parser.add_argument("--serial-port", required=True, help="Arduino串口，例如COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument(
        "--task",
        required=True,
        help="自由填写的录制任务名称，仅写入metadata.yaml，不参与分类或训练",
    )
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--imu-count", type=int, default=3)
    parser.add_argument(
        "--imu-address",
        action="append",
        help="按IMU1上臂、IMU2前臂、IMU3手背的顺序重复传入设备地址",
    )
    parser.add_argument("--imu-name-filter", default="WT")
    parser.add_argument("--imu-interval", type=float, default=0.1)
    parser.add_argument(
        "--imu-calibration-seconds", type=float, default=DEFAULT_CALIBRATION_SECONDS
    )
    parser.add_argument(
        "--imu-calibration-file",
        type=Path,
        help="复用check_imu生成的q0文件；仅限设备未重启且绑带未移动的同一session",
    )
    parser.add_argument("--calibration-countdown", type=int, default=3)
    parser.add_argument("--calibration-retries", type=int, default=3)
    parser.add_argument("--scan-timeout", type=float, default=12.0)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser


def main() -> int:
    _configure_console_encoding()
    args = build_parser().parse_args()
    if min(args.subject, args.session, args.trial) <= 0:
        raise SystemExit("subject/session/trial必须为正整数")
    if not args.task.strip():
        raise SystemExit("task不能为空")
    if args.duration <= 0 or args.countdown < 0:
        raise SystemExit("duration必须大于0，countdown不能为负数")
    if not 0.05 <= args.imu_interval <= 2.0:
        raise SystemExit("imu-interval必须在0.05到2.0秒之间")
    if (
        args.imu_calibration_seconds <= 0
        or args.calibration_countdown < 0
        or args.calibration_retries <= 0
    ):
        raise SystemExit("IMU配准时长、倒计时或重试次数无效")
    try:
        asyncio.run(record(args))
        return 0
    except KeyboardInterrupt:
        print("采集已由用户停止；本trial标记为incomplete。")
        return 130
    except (RuntimeError, ValueError, OSError) as error:
        print(f"错误：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
