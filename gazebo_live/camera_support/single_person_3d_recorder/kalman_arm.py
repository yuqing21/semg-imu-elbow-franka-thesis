"""Constant-velocity Kalman smoothing for the COCO right arm."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


RIGHT_ARM_INDICES = (6, 8, 10)  # shoulder, elbow, wrist


class PointKalman:
    def __init__(self, process_noise: float = 3500.0, measurement_noise: float = 2.0) -> None:
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.state: np.ndarray | None = None
        self.covariance = np.eye(4, dtype=np.float64) * 100.0

    def update(self, measurement: np.ndarray | None, dt: float, confidence: float = 1.0) -> np.ndarray | None:
        dt = float(np.clip(dt, 1.0 / 120.0, 0.2))
        transition = np.asarray(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt],
             [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64,
        )
        if self.state is None:
            if measurement is None:
                return None
            self.state = np.asarray([measurement[0], measurement[1], 0.0, 0.0])
            return self.state[:2].copy()
        acceleration = self.process_noise
        q = acceleration * np.asarray(
            [[dt**4 / 4, 0, dt**3 / 2, 0], [0, dt**4 / 4, 0, dt**3 / 2],
             [dt**3 / 2, 0, dt**2, 0], [0, dt**3 / 2, 0, dt**2]], dtype=np.float64,
        )
        self.state = transition @ self.state
        # A small fading-memory factor prevents the filter from becoming
        # overconfident after a few seconds, which otherwise creates visible lag.
        self.covariance = 1.25 * (transition @ self.covariance @ transition.T) + q
        if measurement is not None:
            observation = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
            # Low-confidence detections still influence the result, but gently.
            noise = self.measurement_noise / max(float(confidence), 0.08)
            innovation_covariance = observation @ self.covariance @ observation.T + np.eye(2) * noise
            gain = self.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
            innovation = np.asarray(measurement, dtype=np.float64) - observation @ self.state
            self.state += gain @ innovation
            self.covariance = (np.eye(4) - gain @ observation) @ self.covariance
        return self.state[:2].copy()


@dataclass(frozen=True)
class KalmanArmResult:
    points: np.ndarray
    measured: np.ndarray
    valid: np.ndarray
    person_index: int | None


class KalmanArmTracker:
    def __init__(self, *, minimum_confidence: float = 0.20, maximum_prediction_frames: int = 6) -> None:
        self.minimum_confidence = minimum_confidence
        self.maximum_prediction_frames = maximum_prediction_frames
        self.filters = [PointKalman() for _ in RIGHT_ARM_INDICES]
        self.missing = np.zeros(3, dtype=np.int32)
        self.last_timestamp_s: float | None = None

    def _select_person(self, poses: np.ndarray) -> int | None:
        if len(poses) == 0:
            return None
        predicted = np.asarray([
            item.state[:2] if item.state is not None else (np.nan, np.nan)
            for item in self.filters
        ])
        if not np.isfinite(predicted).all():
            scores = np.mean(poses[:, RIGHT_ARM_INDICES, 2], axis=1)
            return int(np.argmax(scores))
        costs = []
        for pose in poses:
            confidence = pose[RIGHT_ARM_INDICES, 2]
            visible = confidence >= self.minimum_confidence
            costs.append(
                float(np.mean(np.linalg.norm(pose[RIGHT_ARM_INDICES, :2][visible] - predicted[visible], axis=1)))
                if np.any(visible) else float("inf")
            )
        best = int(np.argmin(costs))
        return None if not np.isfinite(costs[best]) else best

    def update(self, keypoints: Any, timestamp_s: float) -> KalmanArmResult:
        poses = np.asarray(keypoints, dtype=np.float64)
        if poses.size == 0:
            poses = np.empty((0, 17, 3), dtype=np.float64)
        selected = self._select_person(poses)
        now = float(timestamp_s)
        dt = 1.0 / 30.0 if self.last_timestamp_s is None else now - self.last_timestamp_s
        self.last_timestamp_s = now
        points = np.full((3, 2), np.nan, dtype=np.float64)
        measured = np.zeros(3, dtype=bool)
        valid = np.zeros(3, dtype=bool)
        for row, index in enumerate(RIGHT_ARM_INDICES):
            confidence = 0.0 if selected is None else float(poses[selected, index, 2])
            measurement = None
            if selected is not None and confidence >= self.minimum_confidence:
                measurement = poses[selected, index, :2]
                measured[row] = True
                self.missing[row] = 0
            else:
                self.missing[row] += 1
            estimate = self.filters[row].update(measurement, dt, confidence)
            if estimate is not None and self.missing[row] <= self.maximum_prediction_frames:
                points[row] = estimate
                valid[row] = True
        return KalmanArmResult(points, measured, valid, selected)


# COCO keypoints produced by YOLO Pose -> MediaPipe indices consumed by the
# existing RGB-D recorder.  The right arm uses the exact Kalman tracker above;
# the three torso anchors use identical point filters so the anatomical frame
# does not jitter independently of the arm.
COCO_TO_MEDIAPIPE = {
    5: 11,   # left shoulder
    6: 12,   # right shoulder
    8: 14,   # right elbow
    10: 16,  # right wrist
    11: 23,  # left hip
    12: 24,  # right hip
}


class YoloPoseLandmarker:
    """Adapt the tested YOLO26/Kalman preview to ``DepthAngleWorker``.

    Predicted points remain visible for at most ``maximum_prediction_frames``
    but receive zero confidence, so they can preserve identity on screen while
    never being written as valid Ground Truth.
    """

    def __init__(
        self,
        model_path: Path,
        *,
        minimum_confidence: float = 0.20,
        maximum_prediction_frames: int = 6,
        image_size: int = 320,
        device: int = 0,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root / "Ultralytics"))
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "YOLO Pose依赖加载失败；请执行bash scripts/setup_camera.sh并使用包内.venv。"
                f"底层错误：{type(error).__name__}: {error}"
            ) from error
        if not model_path.is_file():
            raise RuntimeError(f"YOLO Pose模型不存在：{model_path}")
        self.model = YOLO(str(model_path.resolve()))
        self.minimum_confidence = float(minimum_confidence)
        self.maximum_prediction_frames = int(maximum_prediction_frames)
        self.image_size = int(image_size)
        requested = os.environ.get("YOLO_DEVICE", "auto")
        self.device = (int(device) if torch.cuda.is_available() else "cpu") if requested == "auto" else ("cpu" if requested == "cpu" else int(requested))
        self.precision = 32 if self.device == "cpu" else 16
        self.arm = KalmanArmTracker(
            minimum_confidence=self.minimum_confidence,
            maximum_prediction_frames=self.maximum_prediction_frames,
        )
        self.torso_filters = {index: PointKalman() for index in (5, 11, 12)}
        self.torso_missing = {index: 0 for index in self.torso_filters}

    def __enter__(self) -> "YoloPoseLandmarker":
        # One warm-up inference prevents the first visible frame from stalling.
        self.model.predict(
            np.zeros((480, 640, 3), dtype=np.uint8),
            imgsz=self.image_size, device=self.device, quantize=self.precision, verbose=False,
        )
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    @staticmethod
    def _landmark(x: float, y: float, confidence: float) -> SimpleNamespace:
        return SimpleNamespace(
            x=float(x), y=float(y),
            visibility=float(confidence), presence=float(confidence),
        )

    def detect_for_video(self, rgb: np.ndarray, _timestamp_ms: int) -> Any:
        height, width = rgb.shape[:2]
        result = self.model.predict(
            np.ascontiguousarray(rgb[:, :, ::-1]),
            imgsz=self.image_size,
            device=self.device,
            quantize=self.precision,
            conf=0.25,
            iou=0.65,
            max_det=4,
            verbose=False,
        )[0]
        if result.keypoints is None:
            keypoints = np.empty((0, 17, 3), dtype=np.float64)
        else:
            keypoints = result.keypoints.data.detach().cpu().numpy()

        timestamp_s = float(_timestamp_ms) / 1000.0
        stable = self.arm.update(keypoints, timestamp_s)
        landmarks = [self._landmark(0.0, 0.0, 0.0) for _ in range(33)]
        all_available = bool(np.all(stable.valid))
        all_measured = bool(np.all(stable.measured))

        for row, coco_index in enumerate(RIGHT_ARM_INDICES):
            if not stable.valid[row]:
                continue
            x_px, y_px = stable.points[row]
            confidence = (
                float(keypoints[stable.person_index, coco_index, 2])
                if stable.measured[row] and stable.person_index is not None else 0.0
            )
            landmarks[COCO_TO_MEDIAPIPE[coco_index]] = self._landmark(
                x_px / max(width - 1, 1), y_px / max(height - 1, 1), confidence,
            )

        dt = 1.0 / 30.0
        for coco_index, filter_ in self.torso_filters.items():
            confidence = 0.0
            measurement = None
            if stable.person_index is not None and len(keypoints) > stable.person_index:
                confidence = float(keypoints[stable.person_index, coco_index, 2])
                if confidence >= self.minimum_confidence:
                    measurement = keypoints[stable.person_index, coco_index, :2]
            if measurement is None:
                self.torso_missing[coco_index] += 1
            else:
                self.torso_missing[coco_index] = 0
            estimate = filter_.update(measurement, dt, confidence)
            valid = estimate is not None and self.torso_missing[coco_index] <= self.maximum_prediction_frames
            all_available = all_available and valid
            measured = measurement is not None
            all_measured = all_measured and measured
            if valid:
                landmarks[COCO_TO_MEDIAPIPE[coco_index]] = self._landmark(
                    estimate[0] / max(width - 1, 1),
                    estimate[1] / max(height - 1, 1),
                    confidence if measured else 0.0,
                )

        if not all_available:
            return SimpleNamespace(pose_landmarks=[], quality_reason="pose_not_found")
        return SimpleNamespace(
            pose_landmarks=[landmarks],
            quality_reason="ok" if all_measured else "pose_predicted",
        )
