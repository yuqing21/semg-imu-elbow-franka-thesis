"""Quaternion joint angles and RGB-D reference-angle geometry."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


Quaternion = tuple[float, float, float, float]


def normalize_quaternion(value: Iterable[float]) -> Quaternion:
    items = tuple(float(item) for item in value)
    if len(items) != 4:
        raise ValueError("quaternion must contain four values in wxyz order")
    norm = math.sqrt(sum(item * item for item in items))
    if norm < 1e-12:
        raise ValueError("zero quaternion is invalid")
    return tuple(item / norm for item in items)  # type: ignore[return-value]


def quaternion_conjugate(value: Quaternion) -> Quaternion:
    w, x, y, z = value
    return w, -x, -y, -z


def quaternion_multiply(left: Quaternion, right: Quaternion) -> Quaternion:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return normalize_quaternion(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        )
    )


def align_sign(reference: Quaternion, value: Quaternion) -> Quaternion:
    return tuple(-item for item in value) if np.dot(reference, value) < 0 else value  # type: ignore[return-value]


def mean_quaternion(values: Iterable[Quaternion]) -> Quaternion:
    items = list(values)
    if not items:
        raise ValueError("cannot average an empty quaternion sequence")
    reference = normalize_quaternion(items[0])
    aligned = np.asarray([align_sign(reference, normalize_quaternion(item)) for item in items])
    return normalize_quaternion(aligned.mean(axis=0))


def world_delta(baseline: Quaternion, current: Quaternion) -> Quaternion:
    """Initial-to-current segment rotation for sensor-to-world quaternions."""
    baseline = normalize_quaternion(baseline)
    current = align_sign(baseline, normalize_quaternion(current))
    return quaternion_multiply(current, quaternion_conjugate(baseline))


def relative_rotation(parent: Quaternion, child: Quaternion) -> Quaternion:
    return quaternion_multiply(quaternion_conjugate(parent), child)


def rotation_angle_deg(value: Quaternion) -> float:
    value = normalize_quaternion(value)
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, abs(value[0])))))


def rotate_vector(value: Quaternion, vector: Iterable[float]) -> np.ndarray:
    """Rotate a 3-D vector by a sensor-to-world quaternion."""
    quaternion = normalize_quaternion(value)
    source = np.asarray(tuple(vector), dtype=np.float64)
    if source.shape != (3,) or not np.isfinite(source).all():
        raise ValueError("vector must be a finite 3-vector")
    scalar = quaternion[0]
    imaginary = np.asarray(quaternion[1:], dtype=np.float64)
    return (
        source
        + 2.0 * scalar * np.cross(imaginary, source)
        + 2.0 * np.cross(imaginary, np.cross(imaginary, source))
    )


def calibrated_segment_direction(
    baseline: Quaternion,
    current: Quaternion,
) -> np.ndarray:
    """Return the limb direction while ignoring rotation about the limb itself.

    During neutral calibration both arm segments point approximately downward,
    so they share one known world reference direction. Applying the current
    orientation recovers segment motion relative to that reference while
    suppressing sensor mounting offsets.
    """
    world_down = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    local_segment = rotate_vector(quaternion_conjugate(normalize_quaternion(baseline)), world_down)
    return rotate_vector(current, local_segment)


def joint_angles_from_quaternions(
    forearm_baseline: Quaternion,
    upper_arm_baseline: Quaternion,
    forearm_current: Quaternion,
    upper_arm_current: Quaternion,
) -> tuple[float, float]:
    """Return shoulder displacement and elbow flexion from two calibrated IMUs.

    Physical mapping is intentionally fixed to the user's setup:
    IMU1=forearm and IMU2=upper arm.  Neutral calibration establishes the local
    long axis of each arm segment.  Because this experiment is intentionally
    restricted to fixed-trunk planar flexion, elbow flexion is the absolute
    difference between the two segment inclinations relative to the calibrated
    arm-down neutral pose.
    This excludes forearm pronation/supination, axial rotation, and differential
    magnetic-heading error from the shoulder/elbow flexion channels.
    """
    neutral_down = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    upper_direction = calibrated_segment_direction(upper_arm_baseline, upper_arm_current)
    forearm_direction = calibrated_segment_direction(forearm_baseline, forearm_current)
    shoulder_flexion = _angle_between_deg(neutral_down, upper_direction)
    forearm_inclination = _angle_between_deg(neutral_down, forearm_direction)
    elbow_flexion = abs(forearm_inclination - shoulder_flexion)
    return shoulder_flexion, elbow_flexion


def _angle_between_deg(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-12:
        raise ValueError("joint segments must have non-zero length")
    cosine = float(np.dot(first, second) / denominator)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def camera_flexion_angles_deg(
    left_shoulder: Iterable[float],
    right_shoulder: Iterable[float],
    left_hip: Iterable[float],
    right_hip: Iterable[float],
    right_elbow: Iterable[float],
    right_wrist: Iterable[float],
) -> tuple[float, float]:
    """Compute fixed-trunk shoulder elevation and elbow flexion from 3-D points."""
    ls, rs, lh, rh, elbow, wrist = (
        np.asarray(value, dtype=np.float64)
        for value in (left_shoulder, right_shoulder, left_hip, right_hip, right_elbow, right_wrist)
    )
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (ls, rs, lh, rh, elbow, wrist)):
        raise ValueError("camera joints must be finite 3-vectors")
    shoulder_midpoint = 0.5 * (ls + rs)
    hip_midpoint = 0.5 * (lh + rh)
    trunk_down = hip_midpoint - shoulder_midpoint
    upper_arm_down = elbow - rs
    forearm_from_elbow = wrist - elbow
    elbow_to_shoulder = rs - elbow
    shoulder_flexion = _angle_between_deg(trunk_down, upper_arm_down)
    elbow_included = _angle_between_deg(elbow_to_shoulder, forearm_from_elbow)
    elbow_flexion = 180.0 - elbow_included
    return shoulder_flexion, elbow_flexion
