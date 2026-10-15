"""WT9011DCL-BT50 realtime BLE packet parsing.

The default 0x61 notification contains acceleration, angular velocity and
AngleX/AngleY/AngleZ.  The recorder retains those RPY values for diagnostics,
but joint rotations use the device's direct 0x51 quaternion register response.
The RPY conversion helper remains available only for protocol tests/diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct


FRAME_HEADER = 0x55
FRAME_FLAG_REALTIME = 0x61
FRAME_FLAG_REGISTER = 0x71
FRAME_LENGTH = 20
QUATERNION_REGISTER = 0x51
STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True, slots=True)
class RealtimePoseSample:
    acc_x_m_s2: float
    acc_y_m_s2: float
    acc_z_m_s2: float
    gyro_x_deg_s: float
    gyro_y_deg_s: float
    gyro_z_deg_s: float
    roll_x_deg: float
    pitch_y_deg: float
    yaw_z_deg: float
    q_w: float
    q_x: float
    q_y: float
    q_z: float

    @property
    def quaternion(self) -> tuple[float, float, float, float]:
        return self.q_w, self.q_x, self.q_y, self.q_z


def rpy_zyx_to_quaternion(
    roll_x_deg: float,
    pitch_y_deg: float,
    yaw_z_deg: float,
) -> tuple[float, float, float, float]:
    """Convert device AngleX/Y/Z to a normalized sensor-to-world quaternion."""
    roll = math.radians(roll_x_deg) * 0.5
    pitch = math.radians(pitch_y_deg) * 0.5
    yaw = math.radians(yaw_z_deg) * 0.5
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    quaternion = (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )
    norm = math.sqrt(sum(component * component for component in quaternion))
    return tuple(component / norm for component in quaternion)  # type: ignore[return-value]


def parse_realtime_pose_frame(frame: bytes) -> RealtimePoseSample | None:
    if len(frame) != FRAME_LENGTH:
        raise ValueError(f"expected {FRAME_LENGTH} bytes, received {len(frame)}")
    if frame[0] != FRAME_HEADER or frame[1] != FRAME_FLAG_REALTIME:
        return None
    ax, ay, az, gx, gy, gz, roll, pitch, yaw = struct.unpack_from("<hhhhhhhhh", frame, 2)
    acceleration_scale = 16.0 * STANDARD_GRAVITY_M_S2 / 32768.0
    gyro_scale = 2000.0 / 32768.0
    angle_scale = 180.0 / 32768.0
    angles = (roll * angle_scale, pitch * angle_scale, yaw * angle_scale)
    quaternion = rpy_zyx_to_quaternion(*angles)
    return RealtimePoseSample(
        ax * acceleration_scale,
        ay * acceleration_scale,
        az * acceleration_scale,
        gx * gyro_scale,
        gy * gyro_scale,
        gz * gyro_scale,
        *angles,
        *quaternion,
    )


class RealtimeFrameParser:
    """Reassemble fragmented/combined 0x61 and 0x71 BLE notifications."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes | bytearray) -> list[bytes]:
        self._buffer.extend(data)
        frames: list[bytes] = []
        while True:
            header = self._buffer.find(FRAME_HEADER)
            if header < 0:
                self._buffer.clear()
                return frames
            if header:
                del self._buffer[:header]
            if len(self._buffer) < 2:
                return frames
            if self._buffer[1] not in (FRAME_FLAG_REALTIME, FRAME_FLAG_REGISTER):
                del self._buffer[0]
                continue
            if len(self._buffer) < FRAME_LENGTH:
                return frames
            frames.append(bytes(self._buffer[:FRAME_LENGTH]))
            del self._buffer[:FRAME_LENGTH]


def make_quaternion_request() -> bytes:
    return bytes((0xFF, 0xAA, 0x27, QUATERNION_REGISTER, 0x00))


def parse_direct_quaternion_frame(frame: bytes) -> tuple[float, float, float, float] | None:
    """Parse the WT 0x51 quaternion register response in documented wxyz order."""
    if len(frame) != FRAME_LENGTH:
        raise ValueError(f"expected {FRAME_LENGTH} bytes, received {len(frame)}")
    if frame[0] != FRAME_HEADER or frame[1] != FRAME_FLAG_REGISTER:
        return None
    register = frame[2] | (frame[3] << 8)
    if register != QUATERNION_REGISTER:
        return None
    raw = struct.unpack_from("<hhhh", frame, 4)
    values = tuple(value / 32768.0 for value in raw)
    norm = math.sqrt(sum(value * value for value in values))
    if not 0.8 <= norm <= 1.2:
        return None
    return tuple(value / norm for value in values)  # type: ignore[return-value]
