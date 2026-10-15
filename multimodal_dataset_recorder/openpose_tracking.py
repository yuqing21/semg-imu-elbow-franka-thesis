"""Small OpenPose adapter with conservative temporal keypoint stabilisation.

OpenPose itself is imported lazily by :class:`OpenPoseLandmarker`; the pure
NumPy stabiliser is intentionally testable on machines without OpenPose/CUDA.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


# BODY_25 -> MediaPipe indices used by the existing RGB-D pipeline.
BODY25_TO_MEDIAPIPE = {5: 11, 2: 12, 3: 14, 4: 16, 12: 23, 9: 24}


@dataclass(frozen=True)
class StabilizedPose:
    points: np.ndarray
    confidence: np.ndarray
    valid: bool
    reason: str


class StableOpenPoseSelector:
    """Lock one subject and reject implausible frame-to-frame joint jumps."""

    def __init__(
        self,
        *,
        minimum_confidence: float = 0.35,
        maximum_jump_px: float = 90.0,
        median_window: int = 5,
        relock_after_frames: int = 10,
    ) -> None:
        if not 0.0 <= minimum_confidence <= 1.0 or maximum_jump_px <= 0:
            raise ValueError("invalid OpenPose stabiliser parameters")
        if median_window < 1 or median_window % 2 == 0 or relock_after_frames < 1:
            raise ValueError("median_window must be odd and relock_after_frames positive")
        self.minimum_confidence = minimum_confidence
        self.maximum_jump_px = maximum_jump_px
        self.relock_after_frames = relock_after_frames
        self._history: deque[np.ndarray] = deque(maxlen=median_window)
        self._last: np.ndarray | None = None
        self._velocity: np.ndarray | None = None
        self._lost = 0

    def reset(self) -> None:
        self._history.clear()
        self._last = None
        self._velocity = None
        self._lost = 0

    @staticmethod
    def _arm(person: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        indices = np.asarray(list(BODY25_TO_MEDIAPIPE), dtype=np.int64)
        return person[indices, :2], person[indices, 2]

    def _select(self, people: np.ndarray) -> tuple[np.ndarray | None, str]:
        candidates: list[tuple[float, np.ndarray]] = []
        prediction = None if self._last is None else self._last + self._velocity
        for person in people:
            points, confidence = self._arm(person)
            if np.any(confidence < self.minimum_confidence) or not np.all(np.isfinite(points)):
                continue
            if prediction is None:
                # Confidence first, then prefer the visually larger/closer arm.
                span = np.linalg.norm(points[1] - points[3])
                score = -1000.0 * float(np.mean(confidence)) - float(span)
            else:
                score = float(np.mean(np.linalg.norm(points - prediction, axis=1)))
            candidates.append((score, person))
        if not candidates:
            return None, "low_confidence_or_pose_not_found"
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1], "ok"

    def update(self, pose_keypoints: Any) -> StabilizedPose:
        people = np.asarray(pose_keypoints, dtype=np.float64)
        if people.size == 0:
            people = np.empty((0, 25, 3), dtype=np.float64)
        if people.ndim != 3 or people.shape[1] < 25 or people.shape[2] < 3:
            raise ValueError("OpenPose keypoints must have shape (people, >=25, >=3)")
        person, reason = self._select(people)
        if person is None:
            self._lost += 1
            if self._lost >= self.relock_after_frames:
                self.reset()
            return StabilizedPose(np.empty((0, 2)), np.empty(0), False, reason)

        points, confidence = self._arm(person)
        if self._last is not None:
            prediction = self._last + self._velocity
            jumps = np.linalg.norm(points - prediction, axis=1)
            if np.any(jumps > self.maximum_jump_px):
                self._lost += 1
                if self._lost >= self.relock_after_frames:
                    self.reset()
                return StabilizedPose(points, confidence, False, "keypoint_jump")

        self._lost = 0
        self._history.append(points.copy())
        filtered = np.median(np.stack(tuple(self._history)), axis=0)
        velocity = np.zeros_like(filtered) if self._last is None else filtered - self._last
        self._velocity = velocity if self._velocity is None else 0.65 * self._velocity + 0.35 * velocity
        self._last = filtered
        return StabilizedPose(filtered.copy(), confidence.copy(), True, "ok")


class OpenPoseLandmarker:
    """Expose OpenPose BODY_25 results in the tiny interface used by camera.py."""

    def __init__(self, model_folder: Path, **stabilizer_options: Any) -> None:
        try:
            from openpose import pyopenpose as op
        except ImportError:
            try:
                import pyopenpose as op  # type: ignore[no-redef]
            except ImportError as error:
                raise RuntimeError(
                    "未找到OpenPose Python接口。请编译OpenPose的BUILD_PYTHON，并把"
                    "pyopenpose及其DLL目录加入PYTHONPATH/PATH。"
                ) from error
        if not model_folder.is_dir():
            raise RuntimeError(f"OpenPose模型目录不存在：{model_folder}")
        self._op = op
        self._wrapper = op.WrapperPython()
        self._wrapper.configure({
            "model_folder": str(model_folder.resolve()),
            "model_pose": "BODY_25",
            "number_people_max": 4,
            "render_pose": 0,
            "display": 0,
        })
        self._wrapper.start()
        self._selector = StableOpenPoseSelector(**stabilizer_options)

    def __enter__(self) -> "OpenPoseLandmarker":
        return self

    def __exit__(self, *_args: object) -> None:
        self._wrapper.stop()

    def detect_for_video(self, rgb: np.ndarray, _timestamp_ms: int) -> Any:
        datum = self._op.Datum()
        datum.cvInputData = np.ascontiguousarray(rgb[:, :, ::-1])
        self._wrapper.emplaceAndPop(self._op.VectorDatum([datum]))
        stable = self._selector.update(datum.poseKeypoints)
        if not stable.valid:
            return SimpleNamespace(pose_landmarks=[], quality_reason=stable.reason)
        height, width = rgb.shape[:2]
        landmarks = [SimpleNamespace(x=0.0, y=0.0, visibility=0.0, presence=0.0) for _ in range(33)]
        for row, (_, mediapipe_index) in enumerate(BODY25_TO_MEDIAPIPE.items()):
            confidence = float(stable.confidence[row])
            landmarks[mediapipe_index] = SimpleNamespace(
                x=float(stable.points[row, 0] / max(width - 1, 1)),
                y=float(stable.points[row, 1] / max(height - 1, 1)),
                visibility=confidence,
                presence=confidence,
            )
        return SimpleNamespace(pose_landmarks=[landmarks], quality_reason="ok")
