"""Record motion and orientation from three WT9011DCL-BT50 IMUs over BLE."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import TextIO

from bleak import BleakClient, BleakScanner
from bleak.backends.characteristic import BleakGATTCharacteristic
from bleak.backends.device import BLEDevice
from bleak.exc import BleakError

from protocol import (
    FrameStreamParser,
    MOTION_REGISTER,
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
DEFAULT_NAME_FILTER = "WT"
DEFAULT_DEVICE_COUNT = 3


@dataclass(frozen=True, slots=True)
class ImuSample:
    motion: MotionSample
    orientation: QuaternionSample
    received_monotonic: float


def configure_console_encoding() -> None:
    """Make Chinese messages safe in Windows terminals using a legacy code page."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def device_name(device: BLEDevice) -> str:
    return device.name or "(未广播名称)"


@dataclass(slots=True)
class ImuSession:
    label: str
    device: BLEDevice
    client: BleakClient
    notify_char: BleakGATTCharacteristic
    write_char: BleakGATTCharacteristic
    write_with_response: bool
    disconnected: asyncio.Event
    parser: FrameStreamParser = field(default_factory=FrameStreamParser)
    latest_motion: MotionSample | None = None
    latest_motion_sequence: int = 0
    emitted_motion_sequence: int = 0
    queue: asyncio.Queue[ImuSample] = field(
        default_factory=lambda: asyncio.Queue(maxsize=500)
    )


class CsvRecorder:
    def __init__(self, path: Path | None) -> None:
        self._file: TextIO | None = None
        self._writer: csv.writer | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("w", newline="", encoding="utf-8-sig")
            self._writer = csv.writer(self._file)
            self._writer.writerow(
                [
                    "time_iso",
                    "elapsed_s",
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
                    "norm",
                ]
            )
            self._file.flush()

    def write(
        self,
        session: ImuSession,
        elapsed: float,
        sample: ImuSample,
    ) -> None:
        if self._writer is None or self._file is None:
            return
        self._writer.writerow(
            [
                datetime.now().astimezone().isoformat(timespec="milliseconds"),
                f"{elapsed:.6f}",
                session.label,
                device_name(session.device),
                session.device.address,
                f"{sample.motion.acceleration_x_m_s2:.8f}",
                f"{sample.motion.acceleration_y_m_s2:.8f}",
                f"{sample.motion.acceleration_z_m_s2:.8f}",
                f"{sample.motion.angular_velocity_x_deg_s:.8f}",
                f"{sample.motion.angular_velocity_y_deg_s:.8f}",
                f"{sample.motion.angular_velocity_z_deg_s:.8f}",
                f"{sample.orientation.w:.8f}",
                f"{sample.orientation.x:.8f}",
                f"{sample.orientation.y:.8f}",
                f"{sample.orientation.z:.8f}",
                f"{sample.orientation.norm:.8f}",
            ]
        )
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


async def scan_devices(timeout: float, name_filter: str) -> list[BLEDevice]:
    print(f"正在扫描蓝牙设备，等待 {timeout:g} 秒……")
    discovered = await BleakScanner.discover(timeout=timeout)
    name_filter_lower = name_filter.lower()
    matching = [
        device
        for device in discovered
        if not name_filter or name_filter_lower in device_name(device).lower()
    ]
    matching.sort(key=lambda device: (device_name(device).lower(), device.address))
    return matching


def print_devices(devices: list[BLEDevice], heading: str = "扫描到以下设备：") -> None:
    print(f"\n{heading}")
    for index, device in enumerate(devices, start=1):
        print(f"  {index}. {device_name(device)}  [{device.address}]")


def choose_devices(devices: list[BLEDevice], count: int) -> list[BLEDevice]:
    if len(devices) < count:
        raise RuntimeError(
            f"只找到 {len(devices)} 台匹配设备，但需要 {count} 台。"
            "请确认三台 IMU 均已开机、未被其他软件连接，并尝试 --name-filter \"\"。"
        )

    print_devices(devices, "扫描到以下候选设备：")
    if len(devices) == count:
        print(f"候选设备正好为 {count} 台，自动全部选择。")
        return devices

    while True:
        answer = input(
            f"请按 IMU1→IMU{count} 的顺序输入 {count} 个设备序号，"
            "用逗号分隔（例如 1,2,3）："
        ).strip()
        parts = answer.replace(",", " ").split()
        try:
            indices = [int(part) - 1 for part in parts]
        except ValueError:
            print("输入中含有非数字内容，请重新输入。")
            continue
        if len(indices) != count:
            print(f"必须选择恰好 {count} 台设备。")
            continue
        if len(set(indices)) != count:
            print("同一台设备不能重复选择。")
            continue
        if any(index < 0 or index >= len(devices) for index in indices):
            print("设备序号超出范围，请重新输入。")
            continue
        return [devices[index] for index in indices]


async def find_devices(args: argparse.Namespace) -> list[BLEDevice]:
    if args.list:
        devices = await scan_devices(args.scan_timeout, args.name_filter)
        if devices:
            print_devices(devices, "匹配设备：")
        else:
            print("没有找到匹配设备。")
        raise SystemExit(0)

    if args.address:
        if len(args.address) != args.count:
            raise ValueError(
                f"指定地址时必须使用 --address 恰好 {args.count} 次，"
                f"当前收到 {len(args.address)} 个地址。"
            )
        discovered = await scan_devices(args.scan_timeout, "")
        by_address = {device.address.casefold(): device for device in discovered}
        selected: list[BLEDevice] = []
        missing: list[str] = []
        for address in args.address:
            device = by_address.get(address.casefold())
            if device is None:
                missing.append(address)
            else:
                selected.append(device)
        if missing:
            raise RuntimeError("扫描不到以下指定设备：" + ", ".join(missing))
        if len({device.address.casefold() for device in selected}) != args.count:
            raise ValueError("--address 中存在重复设备。")
        return selected

    devices = await scan_devices(args.scan_timeout, args.name_filter)
    return choose_devices(devices, args.count)


def select_write_mode(properties: list[str]) -> bool:
    """Return True for write-with-response, False for write-without-response."""

    if "write-without-response" in properties:
        return False
    if "write" in properties:
        return True
    raise RuntimeError("FFE9 特征不支持写入，设备协议可能与 WT9011DCL-BT50 不一致。")


def make_notification_handler(
    session: ImuSession,
    *,
    normalize: bool,
    show_raw: bool,
):
    def on_notification(_sender: object, data: bytearray) -> None:
        if show_raw:
            print(f"RAW [{session.label}] {bytes(data).hex(' ').upper()}")
        for frame in session.parser.feed(data):
            motion = parse_motion_frame(frame)
            if motion is not None:
                session.latest_motion = motion
                session.latest_motion_sequence += 1
                continue

            orientation = parse_quaternion_frame(frame)
            if (
                orientation is None
                or session.latest_motion is None
                or session.latest_motion_sequence == session.emitted_motion_sequence
            ):
                continue
            if normalize:
                orientation = orientation.normalized()
            sample = ImuSample(
                motion=session.latest_motion,
                orientation=orientation,
                received_monotonic=time.monotonic(),
            )
            session.emitted_motion_sequence = session.latest_motion_sequence
            if session.queue.full():
                try:
                    session.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            session.queue.put_nowait(sample)

    return on_notification


async def connect_one(
    stack: AsyncExitStack,
    label: str,
    device: BLEDevice,
    *,
    normalize: bool,
    show_raw: bool,
) -> ImuSession:
    disconnected = asyncio.Event()

    def on_disconnect(_client: BleakClient) -> None:
        disconnected.set()

    print(f"正在连接 {label}: {device_name(device)} [{device.address}]……")
    client = BleakClient(
        device,
        disconnected_callback=on_disconnect,
        services=[SERVICE_UUID],
        timeout=30.0,
    )
    await stack.enter_async_context(client)

    notify_char = client.services.get_characteristic(NOTIFY_UUID)
    write_char = client.services.get_characteristic(WRITE_UUID)
    if notify_char is None or write_char is None:
        raise RuntimeError(
            f"{label} 连接成功，但未找到 FFE4/FFE9 特征。"
            "请确认设备型号和固件版本。"
        )

    session = ImuSession(
        label=label,
        device=device,
        client=client,
        notify_char=notify_char,
        write_char=write_char,
        write_with_response=select_write_mode(write_char.properties),
        disconnected=disconnected,
    )
    await client.start_notify(
        notify_char,
        make_notification_handler(session, normalize=normalize, show_raw=show_raw),
    )
    print(f"{label} 连接成功。")
    return session


async def request_loop(session: ImuSession, interval: float) -> None:
    motion_request = make_read_register_command(MOTION_REGISTER)
    orientation_request = make_read_register_command(QUATERNION_REGISTER)
    loop = asyncio.get_running_loop()
    while session.client.is_connected and not session.disconnected.is_set():
        cycle_started = loop.time()
        await session.client.write_gatt_char(
            session.write_char,
            motion_request,
            response=session.write_with_response,
        )
        await asyncio.sleep(min(0.02, interval / 4.0))
        await session.client.write_gatt_char(
            session.write_char,
            orientation_request,
            response=session.write_with_response,
        )
        remaining = interval - (loop.time() - cycle_started)
        if remaining > 0:
            await asyncio.sleep(remaining)
    raise RuntimeError(f"{session.label} 蓝牙连接已断开。")


async def record_loop(
    session: ImuSession,
    recorder: CsvRecorder,
    started: float,
) -> None:
    while session.client.is_connected and not session.disconnected.is_set():
        try:
            sample = await asyncio.wait_for(session.queue.get(), timeout=3.0)
        except TimeoutError:
            print(f"[{session.label}] 尚未收到完整的加速度、角速度和四元数响应，继续等待……")
            continue

        elapsed = sample.received_monotonic - started
        recorder.write(session, elapsed, sample)
        clock = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        motion = sample.motion
        orientation = sample.orientation
        print(
            f"{clock} [{session.label}] "
            f"A=({motion.acceleration_x_m_s2:+.3f},"
            f"{motion.acceleration_y_m_s2:+.3f},"
            f"{motion.acceleration_z_m_s2:+.3f}) m/s²  "
            f"G=({motion.angular_velocity_x_deg_s:+.2f},"
            f"{motion.angular_velocity_y_deg_s:+.2f},"
            f"{motion.angular_velocity_z_deg_s:+.2f}) °/s  "
            f"Q=({orientation.w:+.5f},{orientation.x:+.5f},"
            f"{orientation.y:+.5f},{orientation.z:+.5f})"
        )
    raise RuntimeError(f"{session.label} 蓝牙连接已断开。")


async def disconnect_monitor(session: ImuSession) -> None:
    await session.disconnected.wait()
    raise RuntimeError(f"{session.label} 蓝牙连接已断开。")


async def record_multiple_imus(
    devices: list[BLEDevice],
    *,
    interval: float,
    normalize: bool,
    csv_path: Path | None,
    show_raw: bool,
) -> None:
    async with AsyncExitStack() as stack:
        sessions: list[ImuSession] = []
        for index, device in enumerate(devices, start=1):
            session = await connect_one(
                stack,
                f"IMU{index}",
                device,
                normalize=normalize,
                show_raw=show_raw,
            )
            sessions.append(session)

        for session in sessions:
            session.latest_motion = None
            session.latest_motion_sequence = 0
            session.emitted_motion_sequence = 0
            while not session.queue.empty():
                session.queue.get_nowait()

        print(
            f"\n{len(sessions)} 台 IMU 已全部连接，开始并发记录。按 Ctrl+C 停止。"
        )
        print("映射关系：")
        for session in sessions:
            print(
                f"  {session.label} = {device_name(session.device)} "
                f"[{session.device.address}]"
            )
        if csv_path is not None:
            print(f"CSV 保存位置：{csv_path.resolve()}")
        else:
            print("CSV 保存已关闭，本次只在终端显示数据。")
        print("\n       时间      设备       加速度(m/s²)       角速度(°/s)       四元数(w,x,y,z)")

        recorder = CsvRecorder(csv_path)
        started = time.monotonic()
        tasks: list[asyncio.Task[None]] = []
        for session in sessions:
            tasks.extend(
                [
                    asyncio.create_task(
                        request_loop(session, interval),
                        name=f"{session.label}-request",
                    ),
                    asyncio.create_task(
                        record_loop(session, recorder, started),
                        name=f"{session.label}-record",
                    ),
                    asyncio.create_task(
                        disconnect_monitor(session),
                        name=f"{session.label}-disconnect",
                    ),
                ]
            )

        try:
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

            for task in done:
                if task.cancelled():
                    continue
                error = task.exception()
                if error is not None:
                    raise error
            raise RuntimeError("采集任务意外结束。")
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            recorder.close()


def default_csv_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data") / f"three_imus_{timestamp}.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="同时连接三台 WT9011DCL-BT50，并记录加速度、角速度和四元数。"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_DEVICE_COUNT,
        help="同时连接的 IMU 数量，默认 3",
    )
    parser.add_argument(
        "--address",
        action="append",
        help="指定设备地址；连接三台时重复使用三次，顺序对应 IMU1/2/3",
    )
    parser.add_argument(
        "--name-filter",
        default=DEFAULT_NAME_FILTER,
        help="扫描时按设备名筛选，默认 WT；传入空字符串显示全部设备",
    )
    parser.add_argument(
        "--scan-timeout", type=float, default=12.0, help="扫描秒数，默认 12"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="每台 IMU 的完整运动/姿态读取间隔（秒），默认 0.1，即约 10 Hz",
    )
    csv_group = parser.add_mutually_exclusive_group()
    csv_group.add_argument(
        "--csv",
        type=Path,
        help="把三台 IMU 数据保存到指定 CSV；默认自动保存到 data 目录",
    )
    csv_group.add_argument(
        "--no-csv", action="store_true", help="不保存 CSV，只在终端显示"
    )
    parser.add_argument(
        "--raw", action="store_true", help="同时显示带 IMU 编号的原始十六进制数据"
    )
    parser.add_argument(
        "--list", action="store_true", help="只扫描并列出设备，不连接"
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="不对设备返回的四元数做单位化处理",
    )
    return parser


async def async_main(args: argparse.Namespace) -> None:
    if args.count <= 0:
        raise ValueError("--count 必须大于 0")
    if args.scan_timeout <= 0:
        raise ValueError("--scan-timeout 必须大于 0")
    if not 0.05 <= args.interval <= 10.0:
        raise ValueError("--interval 必须在 0.05 到 10 秒之间")

    devices = await find_devices(args)
    csv_path = None if args.no_csv else (args.csv or default_csv_path())
    await record_multiple_imus(
        devices,
        interval=args.interval,
        normalize=not args.no_normalize,
        csv_path=csv_path,
        show_raw=args.raw,
    )


def main() -> int:
    configure_console_encoding()
    args = build_parser().parse_args()
    try:
        asyncio.run(async_main(args))
        return 0
    except KeyboardInterrupt:
        print("\n已停止记录并断开全部 IMU。")
        return 0
    except (BleakError, RuntimeError, ValueError) as error:
        print(f"\n错误：{error}", file=sys.stderr)
        print("请查看 README.md 的“常见问题”章节。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
