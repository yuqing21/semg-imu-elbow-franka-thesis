"""IMU中立位配准与相对四元数计算。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from .witmotion import QuaternionSample


QuaternionTuple = tuple[float, float, float, float]
DEFAULT_CALIBRATION_SECONDS = 5.0
MIN_CALIBRATION_RATE_HZ = 5.0
MAX_GYRO_P95_DEG_S = 5.0
MAX_ORIENTATION_SPREAD_P95_DEG = 4.0
POSE_VISUAL_TOLERANCES_DEG = {
    "shoulder_forward_elevation": 5.0,
    "elbow_extension": 5.0,
    "wrist_neutral": 5.0,
    "forearm_supination": 10.0,
}


def quaternion_tuple(value: QuaternionSample) -> QuaternionTuple:
    normalized = value.normalized()
    return normalized.w, normalized.x, normalized.y, normalized.z


def quaternion_multiply(left: QuaternionTuple, right: QuaternionTuple) -> QuaternionTuple:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def quaternion_conjugate(value: QuaternionTuple) -> QuaternionTuple:
    w, x, y, z = value
    return w, -x, -y, -z


def slerp_quaternion(
    start: QuaternionTuple,
    end: QuaternionTuple,
    fraction: float,
) -> QuaternionTuple:
    """Spherically interpolate normalized quaternions with q/-q alignment."""
    amount = max(0.0, min(1.0, fraction))
    dot = sum(left * right for left, right in zip(start, end, strict=True))
    aligned_end = tuple(-item for item in end) if dot < 0 else end
    dot = abs(dot)
    if dot > 0.9995:
        blended = tuple(
            left + amount * (right - left)
            for left, right in zip(start, aligned_end, strict=True)
        )
        length = math.sqrt(sum(component * component for component in blended))
        return tuple(component / length for component in blended)  # type: ignore[return-value]
    angle = math.acos(max(-1.0, min(1.0, dot)))
    scale = math.sin(angle)
    start_weight = math.sin((1.0 - amount) * angle) / scale
    end_weight = math.sin(amount * angle) / scale
    return tuple(
        start_weight * left + end_weight * right
        for left, right in zip(start, aligned_end, strict=True)
    )  # type: ignore[return-value]


def relative_quaternion(parent: QuaternionTuple, child: QuaternionTuple) -> QuaternionTuple:
    """Return parent^-1 * child for normalized quaternions."""
    return quaternion_multiply(quaternion_conjugate(parent), child)


def delta_quaternion(baseline: QuaternionTuple, current: QuaternionTuple) -> QuaternionTuple:
    """Return q0^-1*q(t), first resolving the equivalent q/-q representation."""
    dot = sum(left * right for left, right in zip(baseline, current, strict=True))
    aligned = tuple(-item for item in current) if dot < 0 else current
    return relative_quaternion(baseline, aligned)  # type: ignore[arg-type]


def world_delta_quaternion(
    baseline: QuaternionTuple, current: QuaternionTuple
) -> QuaternionTuple:
    """Return the WIT sensor's initial-to-current rotation in the world frame.

    Recorded quaternion increments align with the sensor-frame gyroscope under
    the sensor-to-world convention.  The world-frame segment change is thus
    q(t)*inverse(q0).  Model features remain q0^-1*q(t) in
    :func:`delta_quaternion`.
    """
    dot = sum(left * right for left, right in zip(baseline, current, strict=True))
    aligned = tuple(-item for item in current) if dot < 0 else current
    return quaternion_multiply(aligned, quaternion_conjugate(baseline))  # type: ignore[arg-type]


def joint_delta_quaternion(
    parent_baseline: QuaternionTuple,
    child_baseline: QuaternionTuple,
    parent_current: QuaternionTuple,
    child_current: QuaternionTuple,
) -> QuaternionTuple:
    """Return a child's full 3-D rotation relative to its parent since q0.

    Each IMU is first aligned to the same calibrated world pose.  The child's
    rotation is then expressed in the moving parent frame, which makes elbow
    and wrist motion independent of a common shoulder rotation.
    """
    parent_world = world_delta_quaternion(parent_baseline, parent_current)
    child_world = world_delta_quaternion(child_baseline, child_current)
    return relative_quaternion(parent_world, child_world)


def rotate_vector(
    rotation: QuaternionTuple, vector: tuple[float, float, float]
) -> tuple[float, float, float]:
    pure = (0.0, *vector)
    rotated = quaternion_multiply(
        quaternion_multiply(rotation, pure), quaternion_conjugate(rotation)
    )
    return rotated[1], rotated[2], rotated[3]


def rotation_angle_deg(value: QuaternionTuple) -> float:
    length = math.sqrt(sum(component * component for component in value))
    if length < 1e-12:
        return float("nan")
    w = max(-1.0, min(1.0, value[0] / length))
    # q和-q表示同一个旋转；取abs得到最短旋转角。
    return math.degrees(2.0 * math.acos(abs(w)))


def orientation_change_deg(baseline: QuaternionTuple, current: QuaternionTuple) -> float:
    return rotation_angle_deg(delta_quaternion(baseline, current))


def joint_change_deg(
    parent_baseline: QuaternionTuple,
    child_baseline: QuaternionTuple,
    parent_current: QuaternionTuple,
    child_current: QuaternionTuple,
) -> float:
    return rotation_angle_deg(
        joint_delta_quaternion(
            parent_baseline,
            child_baseline,
            parent_current,
            child_current,
        )
    )


def mean_quaternion(values: Sequence[QuaternionTuple]) -> QuaternionTuple:
    """Average nearby quaternions after resolving q/-q sign ambiguity."""
    if not values:
        raise ValueError("cannot average an empty quaternion sequence")
    reference = values[0]
    aligned: list[QuaternionTuple] = []
    for value in values:
        dot = sum(left * right for left, right in zip(reference, value, strict=True))
        aligned.append(tuple(-item for item in value) if dot < 0 else value)  # type: ignore[arg-type]
    summed = tuple(sum(value[index] for value in aligned) for index in range(4))
    length = math.sqrt(sum(component * component for component in summed))
    if length < 1e-12:
        raise ValueError("calibration quaternions cancel to zero")
    return tuple(component / length for component in summed)  # type: ignore[return-value]


def _percentile95(values: Sequence[float]) -> float:
    if not values:
        return float("inf")
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


@dataclass(frozen=True, slots=True)
class CalibrationQuality:
    accepted: bool
    q0: QuaternionTuple | None
    sample_count: int
    observed_rate_hz: float
    gyro_p95_deg_s: float
    orientation_spread_p95_deg: float


def evaluate_calibration(
    samples: Sequence[Any],
    duration_s: float = DEFAULT_CALIBRATION_SECONDS,
) -> CalibrationQuality:
    minimum_samples = max(10, math.ceil(duration_s * MIN_CALIBRATION_RATE_HZ))
    if len(samples) < minimum_samples:
        return CalibrationQuality(False, None, len(samples), 0.0, float("inf"), float("inf"))

    first_time = float(samples[0].received_monotonic)
    last_time = float(samples[-1].received_monotonic)
    rate = (len(samples) - 1) / max(last_time - first_time, 1e-9)
    quaternions = [quaternion_tuple(sample.orientation) for sample in samples]
    q0 = mean_quaternion(quaternions)
    spreads = [orientation_change_deg(q0, value) for value in quaternions]
    gyro_norms = [
        math.sqrt(
            sample.motion.angular_velocity_x_deg_s**2
            + sample.motion.angular_velocity_y_deg_s**2
            + sample.motion.angular_velocity_z_deg_s**2
        )
        for sample in samples
    ]
    gyro_p95 = _percentile95(gyro_norms)
    spread_p95 = _percentile95(spreads)
    accepted = (
        rate >= MIN_CALIBRATION_RATE_HZ
        and gyro_p95 <= MAX_GYRO_P95_DEG_S
        and spread_p95 <= MAX_ORIENTATION_SPREAD_P95_DEG
    )
    return CalibrationQuality(accepted, q0 if accepted else None, len(samples), rate, gyro_p95, spread_p95)
