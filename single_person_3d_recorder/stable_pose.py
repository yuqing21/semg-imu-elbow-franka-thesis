"""Conservative temporal stabilisation for a single COCO pose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StablePoseResult:
    points: np.ndarray
    held: np.ndarray
    valid: np.ndarray
    person_index: int | None


class StablePoseTracker:
    """Lock one person; freeze joints on low confidence or implausible jumps."""

    def __init__(
        self,
        *,
        minimum_confidence: float = 0.35,
        maximum_speed_px_s: float = 900.0,
        minimum_jump_gate_px: float = 28.0,
        hold_frames: int = 30,
        reacquire_frames: int = 3,
    ) -> None:
        self.minimum_confidence = minimum_confidence
        self.maximum_speed_px_s = maximum_speed_px_s
        self.minimum_jump_gate_px = minimum_jump_gate_px
        self.hold_frames = hold_frames
        self.reacquire_frames = reacquire_frames
        self.points: np.ndarray | None = None
        self.missing: np.ndarray | None = None
        self.candidates: np.ndarray | None = None
        self.candidate_counts: np.ndarray | None = None
        self.timestamp_s: float | None = None

    def _choose_person(self, keypoints: np.ndarray, boxes: np.ndarray) -> int | None:
        if len(keypoints) == 0:
            return None
        if self.points is None:
            scores = np.mean(keypoints[:, :, 2], axis=1)
            if len(boxes):
                scores *= np.sqrt(np.maximum(1.0, boxes[:, 2] * boxes[:, 3]))
            return int(np.argmax(scores))
        reliable = np.isfinite(self.points).all(axis=1)
        if not np.any(reliable):
            return 0
        costs = []
        for pose in keypoints:
            visible = reliable & (pose[:, 2] >= self.minimum_confidence)
            costs.append(
                float(np.mean(np.linalg.norm(pose[visible, :2] - self.points[visible], axis=1)))
                if np.any(visible) else float("inf")
            )
        best = int(np.argmin(costs))
        return None if not np.isfinite(costs[best]) else best

    def update(self, keypoints: Any, boxes_xywh: Any, timestamp_s: float) -> StablePoseResult:
        poses = np.asarray(keypoints, dtype=np.float64)
        boxes = np.asarray(boxes_xywh, dtype=np.float64)
        if poses.size == 0:
            poses = np.empty((0, 17, 3), dtype=np.float64)
        if poses.ndim != 3 or poses.shape[1:] != (17, 3):
            raise ValueError("keypoints must have shape (people, 17, 3)")
        selected = self._choose_person(poses, boxes)
        now = float(timestamp_s)
        if self.points is None:
            if selected is None:
                return StablePoseResult(np.full((17, 2), np.nan), np.ones(17, bool), np.zeros(17, bool), None)
            pose = poses[selected]
            valid = pose[:, 2] >= self.minimum_confidence
            self.points = np.where(valid[:, None], pose[:, :2], np.nan)
            self.missing = np.where(valid, 0, self.hold_frames + 1)
            self.candidates = self.points.copy()
            self.candidate_counts = np.zeros(17, dtype=np.int32)
            self.timestamp_s = now
            return StablePoseResult(self.points.copy(), np.zeros(17, bool), valid, selected)

        dt = max(1.0 / 120.0, min(0.2, now - (self.timestamp_s or now)))
        self.timestamp_s = now
        held = np.zeros(17, dtype=bool)
        observed = np.zeros(17, dtype=bool)
        pose = None if selected is None else poses[selected]
        gate = max(self.minimum_jump_gate_px, self.maximum_speed_px_s * dt)
        for joint in range(17):
            good = pose is not None and pose[joint, 2] >= self.minimum_confidence
            current_valid = np.isfinite(self.points[joint]).all()
            if good and (not current_valid or np.linalg.norm(pose[joint, :2] - self.points[joint]) <= gate):
                measurement = pose[joint, :2]
                if current_valid:
                    distance = float(np.linalg.norm(measurement - self.points[joint]))
                    alpha = 0.18 if distance < 4.0 else min(0.65, 0.22 + distance / max(2.0 * gate, 1.0))
                    self.points[joint] += alpha * (measurement - self.points[joint])
                else:
                    self.points[joint] = measurement
                self.missing[joint] = 0
                self.candidate_counts[joint] = 0
                observed[joint] = True
                continue

            # A repeated far-away observation is accepted only after several
            # consistent frames; isolated jumps simply hold the stable point.
            if good:
                measurement = pose[joint, :2]
                if np.linalg.norm(measurement - self.candidates[joint]) <= gate * 0.5:
                    self.candidate_counts[joint] += 1
                else:
                    self.candidates[joint] = measurement
                    self.candidate_counts[joint] = 1
                if self.candidate_counts[joint] >= self.reacquire_frames:
                    self.points[joint] = self.candidates[joint]
                    self.missing[joint] = 0
                    self.candidate_counts[joint] = 0
                    observed[joint] = True
                    continue
            self.missing[joint] += 1
            held[joint] = current_valid and self.missing[joint] <= self.hold_frames
            if not held[joint]:
                self.points[joint] = np.nan
        valid = np.isfinite(self.points).all(axis=1)
        return StablePoseResult(self.points.copy(), held, valid, selected)
