"""Minimal standalone readers for the deployed Arduino and WT901 BLE hardware."""

from __future__ import annotations

from collections import deque
import asyncio
from dataclasses import dataclass
import math
import struct
import time
from typing import Any


SERVICE_UUID = "0000ffe5-0000-1000-8000-00805f9a34fb"
NOTIFY_UUID = "0000ffe4-0000-1000-8000-00805f9a34fb"
WRITE_UUID = "0000ffe9-0000-1000-8000-00805f9a34fb"
FRAME_HEADER = 0x55
FRAME_FLAG_REALTIME = 0x61
FRAME_LENGTH = 20
STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True, slots=True)
class MotionSample:
    acc_x_m_s2: float
    acc_y_m_s2: float
    acc_z_m_s2: float
    gyro_x_deg_s: float
    gyro_y_deg_s: float
    gyro_z_deg_s: float


def parse_semg_line(line: str) -> tuple[int, int, int, int, int, int]:
    parts = [part.strip() for part in line.strip().split(",")]
    while parts and not parts[-1]:
        parts.pop()
    if len(parts) not in (6, 7):
        raise ValueError("expected six channels, optionally preceded by device_time_us")
    values = tuple(int(part) for part in parts[-6:])
    if any(value < 0 or value > 1023 for value in values):
        raise ValueError("Arduino ADC value outside 0..1023")
    return values  # type: ignore[return-value]


class FrameParser:
    def __init__(self) -> None:
        self.buffer = bytearray()

    def feed(self, data: bytes | bytearray) -> list[bytes]:
        self.buffer.extend(data)
        frames: list[bytes] = []
        while True:
            header = self.buffer.find(FRAME_HEADER)
            if header < 0:
                self.buffer.clear()
                return frames
            if header:
                del self.buffer[:header]
            if len(self.buffer) < FRAME_LENGTH:
                return frames
            if self.buffer[1] not in (FRAME_FLAG_REALTIME, 0x71):
                del self.buffer[0]
                continue
            frames.append(bytes(self.buffer[:FRAME_LENGTH]))
            del self.buffer[:FRAME_LENGTH]


def parse_motion_frame(frame: bytes) -> MotionSample:
    if len(frame) != FRAME_LENGTH or frame[0] != FRAME_HEADER or frame[1] != FRAME_FLAG_REALTIME:
        raise ValueError("invalid WT901 realtime frame")
    ax, ay, az, gx, gy, gz = struct.unpack_from("<hhhhhh", frame, 2)
    acceleration_scale = 16.0 * STANDARD_GRAVITY_M_S2 / 32768.0
    gyro_scale = 2000.0 / 32768.0
    return MotionSample(
        ax * acceleration_scale,
        ay * acceleration_scale,
        az * acceleration_scale,
        gx * gyro_scale,
        gy * gyro_scale,
        gz * gyro_scale,
    )


def observed_rate(timestamps: list[float]) -> float:
    if len(timestamps) < 2:
        return 0.0
    return (len(timestamps) - 1) / max(timestamps[-1] - timestamps[0], 1e-9)


class UpperArmImu:
    def __init__(self, address: str) -> None:
        self.address = address
        self.client: Any = None
        self.parser = FrameParser()
        self.latest_motion: tuple[float, MotionSample] | None = None
        self.latest_orientation = None
        self.poll_task = None
        self.motion_times: deque[float] = deque(maxlen=4000)

    async def connect(self, scan_timeout_s: float, attempts: int = 3) -> None:
        try:
            from bleak import BleakClient, BleakScanner
        except ImportError as exc:
            raise RuntimeError("BLE dependency missing: install bleak") from exc
        device = None
        for _attempt in range(attempts):
            discovered = await BleakScanner.discover(timeout=scan_timeout_s)
            device = next(
                (item for item in discovered if item.address.casefold() == self.address.casefold()),
                None,
            )
            if device is not None:
                break
        if device is None:
            raise RuntimeError(f"cannot find upper-arm IMU2 at {self.address}")
        self.client = BleakClient(device, services=[SERVICE_UUID], timeout=30.0)
        await self.client.connect()
        notify_char = self.client.services.get_characteristic(NOTIFY_UUID)
        if notify_char is None:
            await self.client.disconnect()
            raise RuntimeError("IMU2 does not expose the FFE4 notification characteristic")

        def notification(_sender: Any, data: bytearray) -> None:
            now = time.monotonic()
            for frame in self.parser.feed(data):
                if frame[1] == 0x71:
                    if frame[2:4] == bytes((0x51, 0)):
                        q = tuple(value / 32768.0 for value in struct.unpack_from('<hhhh', frame, 4))
                        norm = math.sqrt(sum(value * value for value in q))
                        if .8 <= norm <= 1.2:
                            self.latest_orientation = (now, tuple(value / norm for value in q))
                    continue
                try:
                    sample = parse_motion_frame(frame)
                except ValueError:
                    continue
                self.latest_motion = (now, sample)
                self.motion_times.append(now)

        await self.client.start_notify(notify_char, notification)
        self.notify_char = notify_char
        write_char = self.client.services.get_characteristic(WRITE_UUID)
        if write_char is None:
            raise RuntimeError('IMU2 missing FFE9 quaternion request characteristic')
        # Pace register reads with GATT acknowledgements when available. On the
        # WT901, rapid unacknowledged writes can crowd out the motion stream.
        write_with_response = 'write' in write_char.properties

        async def poll():
            while self.connected:
                await self.client.write_gatt_char(
                    write_char, bytes((0xff, 0xaa, 0x27, 0x51, 0)),
                    response=write_with_response,
                )
                await asyncio.sleep(.025)
        self.poll_task = asyncio.create_task(poll())

    @property
    def connected(self) -> bool:
        return bool(self.client is not None and self.client.is_connected)

    async def disconnect(self) -> None:
        if self.poll_task is not None:
            self.poll_task.cancel()
            await asyncio.gather(self.poll_task, return_exceptions=True)
        if self.client is None:
            return
        try:
            if self.client.is_connected:
                await self.client.stop_notify(self.notify_char)
                await self.client.disconnect()
        except Exception:
            pass
