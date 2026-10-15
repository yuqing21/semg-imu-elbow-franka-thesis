from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _points(name: str, values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape [frames, 3], got {array.shape}")
    if len(array) == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite calibration points")
    return array


def _unit(name: str, vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError(f"Cannot define body frame: {name} has near-zero length")
    return vector / norm


@dataclass(frozen=True)
class BodyFrame:
    """A fixed, right-handed body frame expressed in camera coordinates."""

    origin: np.ndarray
    camera_from_body: np.ndarray

    def transform_points(self, camera_points: np.ndarray) -> np.ndarray:
        points = np.asarray(camera_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"camera_points must have shape [frames, 3], got {points.shape}")
        return ((points - self.origin) @ self.camera_from_body).astype(np.float32)


def dynamic_body_coordinates(
    wrist: np.ndarray,
    left_shoulder: np.ndarray,
    right_shoulder: np.ndarray,
    torso: np.ndarray,
) -> np.ndarray:
    """Express each wrist frame in the anatomical frame from that same frame."""
    wrist_points = _points("wrist", wrist)
    left = _points("left_shoulder", left_shoulder)
    right = _points("right_shoulder", right_shoulder)
    torso_points = _points("torso", torso)
    lengths = {len(wrist_points), len(left), len(right), len(torso_points)}
    if len(lengths) != 1:
        raise ValueError(
            "Dynamic body-frame markers must share frame count, got "
            f"wrist={len(wrist_points)}, left={len(left)}, right={len(right)}, "
            f"torso={len(torso_points)}"
        )

    x_axis = right - left
    x_norm = np.linalg.norm(x_axis, axis=1, keepdims=True)
    if np.any(x_norm < 1e-8):
        raise ValueError("Cannot define dynamic body frame: shoulder axis has zero length")
    x_axis = x_axis / x_norm

    shoulder_center = 0.5 * (left + right)
    up = shoulder_center - torso_points
    up_orthogonal = up - np.sum(up * x_axis, axis=1, keepdims=True) * x_axis
    up_norm = np.linalg.norm(up_orthogonal, axis=1, keepdims=True)
    if np.any(up_norm < 1e-8):
        raise ValueError("Cannot define dynamic body frame: torso up axis has zero length")
    y_axis = up_orthogonal / up_norm

    z_axis = np.cross(x_axis, y_axis)
    z_norm = np.linalg.norm(z_axis, axis=1, keepdims=True)
    if np.any(z_norm < 1e-8):
        raise ValueError("Cannot define dynamic body frame: front/back axis has zero length")
    z_axis = z_axis / z_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis, axis=1, keepdims=True)

    relative = wrist_points - right
    return np.column_stack(
        (
            np.sum(relative * x_axis, axis=1),
            np.sum(relative * y_axis, axis=1),
            np.sum(relative * z_axis, axis=1),
        )
    ).astype(np.float32)


def estimate_static_body_frame(
    left_shoulder: np.ndarray,
    right_shoulder: np.ndarray,
    torso: np.ndarray,
    arm: str = "right",
) -> BodyFrame:
    """Estimate one stable session/trial frame from a short stationary calibration."""
    left = np.median(_points("left_shoulder", left_shoulder), axis=0)
    right = np.median(_points("right_shoulder", right_shoulder), axis=0)
    torso_point = np.median(_points("torso", torso), axis=0)

    x_axis = _unit("left-to-right shoulder axis", right - left)
    shoulder_center = (left + right) / 2.0
    up = shoulder_center - torso_point
    up_orthogonal = up - np.dot(up, x_axis) * x_axis
    y_axis = _unit("torso-to-shoulder axis", up_orthogonal)
    z_axis = _unit("front/back axis", np.cross(x_axis, y_axis))
    y_axis = _unit("orthogonal up axis", np.cross(z_axis, x_axis))

    side = arm.lower()
    if side not in {"left", "right"}:
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
    origin = right if side == "right" else left
    camera_from_body = np.column_stack((x_axis, y_axis, z_axis))
    return BodyFrame(origin=origin.astype(np.float64), camera_from_body=camera_from_body)
