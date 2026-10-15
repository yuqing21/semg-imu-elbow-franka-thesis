"""Read-only WT9011DCL-BT50 BLE protocol helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct


FRAME_HEADER = 0x55
FRAME_LENGTH = 20
FLAG_REALTIME = 0x61
FLAG_REGISTER = 0x71
MOTION_REGISTER = 0x34
QUATERNION_REGISTER = 0x51
SUPPORTED_FLAGS = {FLAG_REALTIME, FLAG_REGISTER}
STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True, slots=True)
class MotionSample:
    acceleration_x_m_s2: float
    acceleration_y_m_s2: float
    acceleration_z_m_s2: float
    angular_velocity_x_deg_s: float
    angular_velocity_y_deg_s: float
    angular_velocity_z_deg_s: float


@dataclass(frozen=True, slots=True)
class QuaternionSample:
    w: float
    x: float
    y: float
    z: float

    @property
    def norm(self) -> float:
        return math.sqrt(self.w**2 + self.x**2 + self.y**2 + self.z**2)

    def normalized(self) -> "QuaternionSample":
        length = self.norm
        if length < 1e-12:
            return self
        return QuaternionSample(
            self.w / length,
            self.x / length,
            self.y / length,
            self.z / length,
        )


def make_read_register_command(register: int) -> bytes:
    if not 0 <= register <= 0xFF:
        raise ValueError("register must fit in one byte")
    return bytes((0xFF, 0xAA, 0x27, register, 0x00))


def parse_motion_frame(frame: bytes) -> MotionSample | None:
    if len(frame) != FRAME_LENGTH:
        raise ValueError(f"expected {FRAME_LENGTH} bytes, received {len(frame)}")
    if frame[0] != FRAME_HEADER:
        return None
    if frame[1] == FLAG_REALTIME:
        offset = 2
    elif frame[1] == FLAG_REGISTER:
        register = frame[2] | (frame[3] << 8)
        if register != MOTION_REGISTER:
            return None
        offset = 4
    else:
        return None

    ax, ay, az, gx, gy, gz = struct.unpack_from("<hhhhhh", frame, offset)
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


def parse_quaternion_frame(frame: bytes) -> QuaternionSample | None:
    if len(frame) != FRAME_LENGTH:
        raise ValueError(f"expected {FRAME_LENGTH} bytes, received {len(frame)}")
    if frame[0] != FRAME_HEADER or frame[1] != FLAG_REGISTER:
        return None
    register = frame[2] | (frame[3] << 8)
    if register != QUATERNION_REGISTER:
        return None
    q0, q1, q2, q3 = struct.unpack_from("<hhhh", frame, 4)
    scale = 32768.0
    return QuaternionSample(q0 / scale, q1 / scale, q2 / scale, q3 / scale)


class FrameStreamParser:
    """Reassemble fragmented and combined 20-byte BLE notifications."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes | bytearray) -> list[bytes]:
        self._buffer.extend(data)
        frames: list[bytes] = []
        while True:
            header_index = self._buffer.find(FRAME_HEADER)
            if header_index < 0:
                self._buffer.clear()
                break
            if header_index:
                del self._buffer[:header_index]
            if len(self._buffer) < 2:
                break
            if self._buffer[1] not in SUPPORTED_FLAGS:
                del self._buffer[0]
                continue
            if len(self._buffer) < FRAME_LENGTH:
                break
            frames.append(bytes(self._buffer[:FRAME_LENGTH]))
            del self._buffer[:FRAME_LENGTH]
        return frames
