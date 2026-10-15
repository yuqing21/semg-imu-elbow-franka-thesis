from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .ball_detection import CameraIntrinsics


class CheckerboardNotFoundError(RuntimeError):
    pass


@dataclass(frozen=True)
class CheckerboardConfig:
    columns: int = 9
    rows: int = 6
    square_size_m: float = 0.024

    def __post_init__(self) -> None:
        if self.columns < 2 or self.rows < 2:
            raise ValueError("checkerboard must contain at least 2x2 internal corners")
        if not np.isfinite(self.square_size_m) or self.square_size_m <= 0.0:
            raise ValueError("square_size_m must be positive and finite")

    @property
    def pattern_size(self) -> tuple[int, int]:
        return self.columns, self.rows

    def object_points_m(self) -> np.ndarray:
        points = np.zeros((self.columns * self.rows, 3), dtype=np.float64)
        grid_x, grid_y = np.meshgrid(
            np.arange(self.columns, dtype=np.float64),
            np.arange(self.rows, dtype=np.float64),
        )
        points[:, 0] = grid_x.reshape(-1) * self.square_size_m
        points[:, 1] = grid_y.reshape(-1) * self.square_size_m
        return points


@dataclass(frozen=True)
class CheckerboardDetection:
    corners_uv: np.ndarray
    transform_camera_board: np.ndarray
    reprojection_rmse_px: float
    minimum_margin_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "corners_uv": self.corners_uv.tolist(),
            "C_T_board_row_major": self.transform_camera_board.reshape(16).tolist(),
            "reprojection_rmse_px": self.reprojection_rmse_px,
            "minimum_margin_px": self.minimum_margin_px,
        }


def camera_matrix(intrinsics: CameraIntrinsics) -> np.ndarray:
    return np.asarray(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def detect_checkerboard_pose(
    rgb: np.ndarray,
    intrinsics: CameraIntrinsics,
    config: CheckerboardConfig | None = None,
) -> CheckerboardDetection:
    config = config or CheckerboardConfig()
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (height, width, 3)")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, config.pattern_size, flags=flags)
    if not found or corners is None or len(corners) != config.columns * config.rows:
        raise CheckerboardNotFoundError(
            f"expected {config.columns}x{config.rows} internal corners"
        )
    corners_uv = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    object_points = config.object_points_m()
    success, rotation_vector, translation_vector = cv2.solvePnP(
        object_points,
        corners_uv,
        camera_matrix(intrinsics),
        np.zeros(5, dtype=np.float64),
        flags=cv2.SOLVEPNP_IPPE,
    )
    if not success:
        raise CheckerboardNotFoundError("solvePnP failed for detected checkerboard")
    rotation, _ = cv2.Rodrigues(rotation_vector)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(translation_vector).reshape(3)
    if transform[2, 3] <= 0.0:
        raise CheckerboardNotFoundError("checkerboard pose lies behind the camera")
    projected, _ = cv2.projectPoints(
        object_points,
        rotation_vector,
        translation_vector,
        camera_matrix(intrinsics),
        np.zeros(5, dtype=np.float64),
    )
    residual = projected.reshape(-1, 2) - corners_uv
    reprojection_rmse_px = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    height, width = gray.shape
    margins = np.concatenate(
        (
            corners_uv[:, 0],
            width - 1.0 - corners_uv[:, 0],
            corners_uv[:, 1],
            height - 1.0 - corners_uv[:, 1],
        )
    )
    return CheckerboardDetection(
        corners_uv=corners_uv,
        transform_camera_board=transform,
        reprojection_rmse_px=reprojection_rmse_px,
        minimum_margin_px=float(np.min(margins)),
    )


def draw_checkerboard_detection(
    rgb: np.ndarray,
    detection: CheckerboardDetection,
    config: CheckerboardConfig | None = None,
) -> np.ndarray:
    config = config or CheckerboardConfig()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.drawChessboardCorners(
        bgr,
        config.pattern_size,
        detection.corners_uv.astype(np.float32).reshape(-1, 1, 2),
        True,
    )
    origin = tuple(np.round(detection.corners_uv[0]).astype(int))
    cv2.putText(
        bgr,
        "origin",
        (origin[0] + 8, origin[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
