"""Manual-initialized RealSense shoulder/elbow/wrist red-marker tracker.

The operator clicks shoulder, elbow and wrist once. Tracking then combines
local red-blob reacquisition, pyramidal Lucas-Kanade optical flow, one Kalman
filter per marker and stable limb-length constraints. MediaPipe is not used.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
from itertools import permutations, product
import math
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

from msc_cali.pose_depth import OneEuroVectorFilter, deproject_pixel, robust_depth_at
from msc_cali.realsense import RealSenseConfig, RealSenseD435f

from .camera import (
    ArmGeometryValidator,
    OneEuroScalarFilter,
    baseline_relative_flexion_angles_deg,
    temporally_consistent_depth_m,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "multimodal_dataset_recorder" / "results" / "red_marker"
MARKER_NAMES = ("shoulder", "elbow", "wrist")
DISPLAY_NAMES = {"shoulder": "SHOULDER", "elbow": "ELBOW", "wrist": "WRIST"}
COLORS = {"shoulder": (255, 255, 0), "elbow": (0, 255, 255), "wrist": (255, 0, 255)}


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


@dataclass(frozen=True, slots=True)
class Candidate:
    center_uv: tuple[int, int]
    area_px: float
    circularity: float


def blue_mask(
    bgr: np.ndarray,
    *,
    hue_min: int = 80,
    hue_max: int = 145,
    saturation_min: int = 40,
    value_min: int = 20,
) -> np.ndarray:
    """在HSV颜色空间中提取高饱和蓝色，并清除小块噪声、填补标记点空洞。"""
    # HSV将颜色与亮度分开，比直接比较RGB更能适应室内光照变化。
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.asarray((hue_min, saturation_min, value_min), dtype=np.uint8),
        np.asarray((hue_max, 255, 255), dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def red_mask(
    bgr: np.ndarray,
    *,
    hue_low_max: int = 12,
    hue_high_min: int = 168,
    saturation_min: int = 80,
    value_min: int = 45,
) -> np.ndarray:
    """Extract red across both ends of OpenCV's circular HSV hue range."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low_red = cv2.inRange(
        hsv,
        np.asarray((0, saturation_min, value_min), dtype=np.uint8),
        np.asarray((hue_low_max, 255, 255), dtype=np.uint8),
    )
    high_red = cv2.inRange(
        hsv,
        np.asarray((hue_high_min, saturation_min, value_min), dtype=np.uint8),
        np.asarray((179, 255, 255), dtype=np.uint8),
    )
    mask = cv2.bitwise_or(low_red, high_red)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def marker_candidates(
    mask: np.ndarray,
    *,
    minimum_area_px: float = 35.0,
    maximum_area_px: float = 3500.0,
    minimum_circularity: float = 0.25,
) -> list[Candidate]:
    # 每个连通区域必须满足面积和圆度要求，排除蓝色细线及零散背景噪声。
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found: list[Candidate] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        if not minimum_area_px <= area <= maximum_area_px or perimeter <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < minimum_circularity:
            continue
        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-9:
            continue
        center = (
            int(round(moments["m10"] / moments["m00"])),
            int(round(moments["m01"] / moments["m00"])),
        )
        found.append(Candidate(center, area, circularity))
    return sorted(found, key=lambda item: item.area_px, reverse=True)


class ThreeMarkerTracker:
    """利用MediaPipe区域及相邻帧连续性保持三个同色标记点的身份。"""

    def __init__(self, maximum_step_px: float = 45.0) -> None:
        self.maximum_step_px = maximum_step_px
        self.positions: dict[str, tuple[int, int]] | None = None
        self.reference_lengths_px: tuple[float, float] | None = None

    def reset(self) -> None:
        self.positions = None
        self.reference_lengths_px = None

    @staticmethod
    def _segment_lengths(positions: dict[str, tuple[int, int]]) -> tuple[float, float]:
        shoulder = np.asarray(positions["shoulder"], dtype=np.float64)
        elbow = np.asarray(positions["elbow"], dtype=np.float64)
        wrist = np.asarray(positions["wrist"], dtype=np.float64)
        return float(np.linalg.norm(elbow - shoulder)), float(np.linalg.norm(wrist - elbow))

    def initialize(self, candidates: list[Candidate]) -> dict[str, tuple[int, int]] | None:
        if len(candidates) < 3:
            return None
        # 兼容纯蓝点模式：手臂下垂时，画面从上到下依次为肩、肘、腕。
        selected = sorted(candidates[:3], key=lambda item: item.center_uv[1])
        self.positions = {
            name: candidate.center_uv
            for name, candidate in zip(MARKER_NAMES, selected, strict=True)
        }
        self.reference_lengths_px = self._segment_lengths(self.positions)
        return dict(self.positions)

    def update(
        self,
        candidates: list[Candidate],
        guides: dict[str, tuple[int, int]] | None = None,
        guide_radius_px: float | None = None,
    ) -> dict[str, tuple[int, int]] | None:
        if self.positions is None or len(candidates) < 3:
            return None
        previous = [np.asarray(self.positions[name], dtype=np.float64) for name in MARKER_NAMES]
        # 锁定后先围绕上一帧三个蓝点筛选，避免全画面较大的背景蓝块占满候选列表。
        usable = [
            candidate
            for candidate in candidates
            if any(
                np.linalg.norm(np.asarray(candidate.center_uv, dtype=np.float64) - point)
                <= self.maximum_step_px
                for point in previous
            )
        ][:12]
        if len(usable) < 3:
            return None
        best: tuple[float, tuple[Candidate, Candidate, Candidate]] | None = None
        for assignment in permutations(usable, 3):
            current = [np.asarray(item.center_uv, dtype=np.float64) for item in assignment]
            steps = [float(np.linalg.norm(now - before)) for now, before in zip(current, previous)]
            if max(steps) > self.maximum_step_px:
                continue
            if guides is not None and guide_radius_px is not None:
                guide_distances = [
                    float(np.linalg.norm(point - np.asarray(guides[name], dtype=np.float64)))
                    for name, point in zip(MARKER_NAMES, current, strict=True)
                ]
                if max(guide_distances) > guide_radius_px:
                    continue
            previous_lengths = (
                float(np.linalg.norm(previous[1] - previous[0])),
                float(np.linalg.norm(previous[2] - previous[1])),
            )
            current_lengths = (
                float(np.linalg.norm(current[1] - current[0])),
                float(np.linalg.norm(current[2] - current[1])),
            )
            if self.reference_lengths_px is not None:
                ratios = [
                    now / max(reference, 1e-9)
                    for now, reference in zip(current_lengths, self.reference_lengths_px)
                ]
                if any(ratio < 0.60 or ratio > 1.40 for ratio in ratios):
                    continue
            length_change = sum((now - before) ** 2 for now, before in zip(current_lengths, previous_lengths))
            cost = sum(step * step for step in steps) + 0.35 * length_change
            if best is None or cost < best[0]:
                best = (cost, assignment)
        if best is None:
            return None
        self.positions = {
            name: candidate.center_uv
            for name, candidate in zip(MARKER_NAMES, best[1], strict=True)
        }
        return dict(self.positions)

    def update_guided(
        self,
        candidates: list[Candidate],
        guides: dict[str, tuple[int, int]],
        roi_radius_px: float,
    ) -> dict[str, tuple[int, int]] | None:
        """为每个MediaPipe关节搜索区域分配唯一的蓝色连通区域。"""
        if len(candidates) < 3 or any(name not in guides for name in MARKER_NAMES):
            return None
        # 必须先按三个关节ROI排除背景，再限制候选数量。若先按全画面面积取前10个，
        # 背景中的大块蓝色可能把皮肤上的小圆点挤出候选列表。
        nearby_candidates = [
            candidate
            for candidate in candidates
            if any(
                np.linalg.norm(
                    np.asarray(candidate.center_uv, dtype=np.float64)
                    - np.asarray(guide, dtype=np.float64)
                ) <= roi_radius_px
                for guide in guides.values()
            )
        ][:12]
        if len(nearby_candidates) < 3:
            return None
        best: tuple[float, tuple[Candidate, Candidate, Candidate]] | None = None
        # 三点颜色相同，因此枚举少量候选点排列，寻找总代价最小的唯一对应。
        # 即使屈肘后腕点高于肘点，也不会重新按画面高低交换身份。
        for assignment in permutations(nearby_candidates, 3):
            guide_distances = [
                float(
                    np.linalg.norm(
                        np.asarray(candidate.center_uv, dtype=np.float64)
                        - np.asarray(guides[name], dtype=np.float64)
                    )
                )
                for name, candidate in zip(MARKER_NAMES, assignment, strict=True)
            ]
            # 超出MediaPipe关节邻域的蓝色通常来自背景或电极导线，直接拒绝。
            if max(guide_distances) > roi_radius_px:
                continue
            cost = sum(distance * distance for distance in guide_distances)
            if self.positions is not None:
                previous_distances = [
                    float(
                        np.linalg.norm(
                            np.asarray(candidate.center_uv, dtype=np.float64)
                            - np.asarray(self.positions[name], dtype=np.float64)
                        )
                    )
                    for name, candidate in zip(MARKER_NAMES, assignment, strict=True)
                ]
                # 单帧跳跃过大视为误匹配，保留上一帧身份等待下一帧恢复。
                if max(previous_distances) > self.maximum_step_px:
                    continue
                cost += 0.30 * sum(distance * distance for distance in previous_distances)
            if best is None or cost < best[0]:
                best = (cost, assignment)
        if best is None:
            return None
        self.positions = {
            name: candidate.center_uv
            for name, candidate in zip(MARKER_NAMES, best[1], strict=True)
        }
        self.reference_lengths_px = self._segment_lengths(self.positions)
        return dict(self.positions)

@dataclass(frozen=True, slots=True)
class TrackResult:
    positions: dict[str, tuple[int, int]] | None
    sources: dict[str, str]
    missed_frames: int
    requires_reinitialize: bool = False


class ManualFlowKalmanTracker:
    """Track three manually identified red markers without a body-pose model."""

    def __init__(
        self, search_radius_px: float, maximum_step_px: float, flow_hold_frames: int,
        tracker_box_size_px: int = 52,
    ) -> None:
        self.search_radius_px = search_radius_px
        self.maximum_step_px = maximum_step_px
        self.flow_hold_frames = flow_hold_frames
        self.tracker_box_size_px = tracker_box_size_px
        self.positions: dict[str, tuple[int, int]] | None = None
        self.reference_lengths_px: tuple[float, float] | None = None
        self.reference_areas_px: dict[str, float] = {}
        self.reference_circularities: dict[str, float] = {}
        self.previous_gray: np.ndarray | None = None
        self.filters: dict[str, Any] = {}
        self.object_trackers: dict[str, Any] = {}
        self.object_tracker_pool = ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="red-marker-csrt"
        )
        self.missed_frames = 0
        self.marker_missed_frames = {name: 0 for name in MARKER_NAMES}
        self.identity_lost = False

    def close(self) -> None:
        self.object_tracker_pool.shutdown(wait=True, cancel_futures=True)

    def reset(self) -> None:
        self.positions = None
        self.reference_lengths_px = None
        self.reference_areas_px = {}
        self.reference_circularities = {}
        self.previous_gray = None
        self.filters = {}
        self.object_trackers = {}
        self.missed_frames = 0
        self.marker_missed_frames = {name: 0 for name in MARKER_NAMES}
        self.identity_lost = False

    @staticmethod
    def _new_filter(point: tuple[int, int]) -> Any:
        kalman = cv2.KalmanFilter(4, 2)
        kalman.transitionMatrix = np.asarray(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kalman.measurementMatrix = np.asarray(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        kalman.errorCovPost = np.eye(4, dtype=np.float32)
        kalman.statePost = np.asarray([[point[0]], [point[1]], [0], [0]], dtype=np.float32)
        return kalman

    def _new_object_tracker(self, image: np.ndarray, point: tuple[int, int]) -> Any:
        height, width = image.shape[:2]
        half = self.tracker_box_size_px // 2
        u, v = point
        x = max(0, min(width - self.tracker_box_size_px, u - half))
        y = max(0, min(height - self.tracker_box_size_px, v - half))
        box_width = min(self.tracker_box_size_px, width - x)
        box_height = min(self.tracker_box_size_px, height - y)
        # CSRT is slower than KCF but substantially more stable for the rotating,
        # partially occluded electrode/plug patches in this experiment.
        object_tracker = cv2.TrackerCSRT_create()
        object_tracker.init(image, (x, y, box_width, box_height))
        return object_tracker

    def initialize(
        self, clicks: list[tuple[int, int]], candidates: list[Candidate], image: np.ndarray,
        snap_radius_px: float,
    ) -> dict[str, tuple[int, int]]:
        if len(clicks) != 3:
            raise ValueError("必须依次点击肩、肘、腕三个点")
        used: set[int] = set()
        snapped: list[tuple[int, int]] = []
        snapped_candidates: list[Candidate | None] = []
        for click in clicks:
            choices = [
                (index, candidate)
                for index, candidate in enumerate(candidates)
                if index not in used
            ]
            if choices:
                index, candidate = min(
                    choices,
                    key=lambda item: np.linalg.norm(
                        np.asarray(item[1].center_uv) - np.asarray(click)
                    ),
                )
                distance = float(np.linalg.norm(np.asarray(candidate.center_uv) - np.asarray(click)))
                if distance <= snap_radius_px:
                    used.add(index)
                    snapped.append(candidate.center_uv)
                    snapped_candidates.append(candidate)
                    continue
            snapped.append(click)
            snapped_candidates.append(None)
        self.positions = dict(zip(MARKER_NAMES, snapped, strict=True))
        self.reference_lengths_px = ThreeMarkerTracker._segment_lengths(self.positions)
        self.reference_areas_px = {
            name: candidate.area_px
            for name, candidate in zip(MARKER_NAMES, snapped_candidates, strict=True)
            if candidate is not None
        }
        self.reference_circularities = {
            name: candidate.circularity
            for name, candidate in zip(MARKER_NAMES, snapped_candidates, strict=True)
            if candidate is not None
        }
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        self.previous_gray = gray.copy()
        self.filters = {name: self._new_filter(point) for name, point in self.positions.items()}
        self.object_trackers = {}
        if image.ndim == 3:
            for name, point in self.positions.items():
                self.object_trackers[name] = self._new_object_tracker(image, point)
        self.missed_frames = 0
        self.marker_missed_frames = {name: 0 for name in MARKER_NAMES}
        self.identity_lost = False
        return dict(self.positions)

    def _candidate_allowed(
        self, name: str, candidate: Candidate, anchor: np.ndarray, radius_px: float
    ) -> bool:
        """Hard identity gates: a missing marker must not become another red object."""
        point = np.asarray(candidate.center_uv, dtype=np.float64)
        if np.linalg.norm(point - anchor) > radius_px:
            return False
        assert self.positions is not None
        if np.linalg.norm(point - np.asarray(self.positions[name], dtype=np.float64)) > self.maximum_step_px:
            return False
        # 面积和圆度只参与软评分，不再作为硬门槛。红色插头旋转、被导线
        # 部分遮挡时轮廓会突然分裂，硬门槛会把肉眼可见的正确候选点误删。
        return True

    def update(self, image: np.ndarray, candidates: list[Candidate]) -> TrackResult:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if self.positions is None or self.previous_gray is None:
            self.previous_gray = gray.copy()
            return TrackResult(None, {}, 0)
        previous_array = np.asarray(
            [self.positions[name] for name in MARKER_NAMES], dtype=np.float32
        ).reshape(-1, 1, 2)
        flow, status, _errors = cv2.calcOpticalFlowPyrLK(
            self.previous_gray, gray, previous_array, None,
            winSize=(25, 25), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        backward = backward_status = None
        if flow is not None:
            backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.previous_gray, flow, None,
                winSize=(25, 25), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
            )
        self.previous_gray = gray.copy()
        predicted = {
            name: np.asarray(self.filters[name].predict()[:2, 0], dtype=np.float64)
            for name in MARKER_NAMES
        }
        flow_points: dict[str, np.ndarray] = {}
        if flow is not None and status is not None:
            for index, name in enumerate(MARKER_NAMES):
                backward_ok = (
                    backward is not None
                    and backward_status is not None
                    and int(backward_status[index, 0]) == 1
                    and np.linalg.norm(backward[index, 0] - previous_array[index, 0]) <= 8.0
                )
                if int(status[index, 0]) == 1 and backward_ok:
                    point = np.asarray(flow[index, 0], dtype=np.float64)
                    if np.linalg.norm(point - np.asarray(self.positions[name])) <= self.maximum_step_px:
                        flow_points[name] = point
        object_points: dict[str, np.ndarray] = {}
        if image.ndim == 3:
            tracker_items = list(self.object_trackers.items())
            updates = self.object_tracker_pool.map(
                lambda item: (item[0], *item[1].update(image)), tracker_items
            )
            for name, ok, box in updates:
                if not ok:
                    continue
                x, y, width, height = box
                point = np.asarray((x + width / 2.0, y + height / 2.0), dtype=np.float64)
                # CSRT owns the persistent ID. The generous check rejects only a
                # catastrophic tracker jump, not normal fast arm motion.
                if np.linalg.norm(point - np.asarray(self.positions[name])) <= 95.0:
                    object_points[name] = point

        # Two independent appearance trackers can converge on the same visible
        # red patch during elbow/wrist occlusion.  Treat that as an identity
        # collision, never as a real zero-length limb segment.  The less
        # plausible tracker is discarded; that anatomical point is held as an
        # invalid prediction until its own red patch separates and is locally
        # reacquired.
        forced_prediction: set[str] = set()
        if self.reference_lengths_px is not None:
            adjacent = (
                ("shoulder", "elbow", self.reference_lengths_px[0]),
                ("elbow", "wrist", self.reference_lengths_px[1]),
            )
            for first, second, reference_length in adjacent:
                if first not in object_points or second not in object_points:
                    continue
                minimum_separation = min(28.0, max(14.0, 0.20 * reference_length))
                if np.linalg.norm(object_points[first] - object_points[second]) >= minimum_separation:
                    continue
                first_error = float(np.linalg.norm(object_points[first] - predicted[first]))
                second_error = float(np.linalg.norm(object_points[second] - predicted[second]))
                loser = first if first_error > second_error else second
                forced_prediction.add(loser)
                object_points.pop(loser, None)
                flow_points.pop(loser, None)
                # Do not let the corrupted CSRT identity remain alive and steal
                # the same patch again on the following frame.
                self.object_trackers.pop(loser, None)
        anchors = {}
        radii = {}
        for name in MARKER_NAMES:
            if name in object_points:
                secondary = flow_points.get(name, predicted[name])
                anchors[name] = 0.70 * object_points[name] + 0.30 * secondary
                # A live persistent tracker owns this anatomical ID completely.
                # Global red candidates are not allowed to replace it.
                radii[name] = 0.0
            elif name in flow_points:
                anchors[name] = 0.90 * flow_points[name] + 0.10 * predicted[name]
                radii[name] = min(self.search_radius_px, 20.0)
            else:
                anchors[name] = predicted[name]
                radii[name] = min(self.search_radius_px, 18.0)
        nearby = candidates[:24]
        options: dict[str, list[tuple[int | None, Candidate | None, np.ndarray, str, float]]] = {}
        for name in MARKER_NAMES:
            choices: list[tuple[int | None, Candidate | None, np.ndarray, str, float]] = []
            # Once CSRT has the clicked patch, it is the sole owner of the ID.
            # Red candidates are used only for local recovery after that exact
            # tracker is temporarily unavailable; the rest of the image is ignored.
            if name not in object_points and name not in forced_prediction:
                for index, candidate in enumerate(nearby):
                    if not self._candidate_allowed(name, candidate, anchors[name], radii[name]):
                        continue
                    point = np.asarray(candidate.center_uv, dtype=np.float64)
                    distance = float(np.linalg.norm(point - anchors[name]))
                    appearance_cost = 0.0
                    reference_area = self.reference_areas_px.get(name)
                    if reference_area is not None:
                        ratio = candidate.area_px / max(reference_area, 1e-9)
                        if not 0.35 <= ratio <= 2.8:
                            continue
                        appearance_cost += 180.0 * math.log(ratio) ** 2
                    reference_circularity = self.reference_circularities.get(name)
                    if (
                        reference_circularity is not None
                        and abs(candidate.circularity - reference_circularity) > 0.50
                    ):
                        continue
                    if reference_circularity is not None:
                        appearance_cost += 80.0 * (
                            candidate.circularity - reference_circularity
                        ) ** 2
                    choices.append((
                        index, candidate, point, "red",
                        distance * distance + appearance_cost,
                    ))
            if name in flow_points and name not in forced_prediction:
                # Red detection is preferred; optical flow fills only the missing marker.
                choices.append((None, None, flow_points[name], "optical_flow", 2000.0))
            if name in object_points and name not in forced_prediction:
                # This option is the persistent shoulder/elbow/wrist ID established
                # by the user's three clicks. It remains available when red masking
                # momentarily breaks because of glare or cable occlusion.
                identity_point = anchors[name]
                choices.append((None, None, identity_point, "object_id", 225.0))
            # Prediction keeps this marker's state moving even when another marker
            # is temporarily hidden. It is drawn for continuity but excluded from
            # valid ground-truth samples below.
            frozen = np.asarray(self.positions[name], dtype=np.float64)
            choices.append((None, None, frozen, "predicted", 5000.0))
            options[name] = choices

        best: tuple[float, tuple[tuple[int | None, Candidate | None, np.ndarray, str, float], ...]] | None = None
        if all(options[name] for name in MARKER_NAMES):
            for assignment in product(*(options[name] for name in MARKER_NAMES)):
                used = [item[0] for item in assignment if item[0] is not None]
                if len(used) != len(set(used)):
                    continue
                points = [item[2] for item in assignment]
                if self.reference_lengths_px is not None:
                    upper_length = float(np.linalg.norm(points[0] - points[1]))
                    forearm_length = float(np.linalg.norm(points[1] - points[2]))
                    minimum_upper = min(
                        28.0, max(14.0, 0.20 * self.reference_lengths_px[0])
                    )
                    minimum_forearm = min(
                        28.0, max(14.0, 0.20 * self.reference_lengths_px[1])
                    )
                    if upper_length < minimum_upper or forearm_length < minimum_forearm:
                        continue
                cost = sum(item[4] for item in assignment)
                if best is None or cost < best[0]:
                    best = (cost, assignment)

        sources: dict[str, str] = {}
        if best is not None:
            positions = {
                name: tuple(int(round(value)) for value in item[2])
                for name, item in zip(MARKER_NAMES, best[1], strict=True)
            }
            sources = {
                name: item[3] for name, item in zip(MARKER_NAMES, best[1], strict=True)
            }
            for name, item in zip(MARKER_NAMES, best[1], strict=True):
                candidate = item[1]
                if candidate is None:
                    if item[3] == "object_id":
                        self.marker_missed_frames[name] = 0
                        continue
                    self.marker_missed_frames[name] += 1
                    continue
                self.marker_missed_frames[name] = 0
                if image.ndim == 3:
                    object_point = object_points.get(name)
                    if (
                        object_point is None
                        or np.linalg.norm(
                            np.asarray(candidate.center_uv, dtype=np.float64) - object_point
                        ) > 8.0
                    ):
                        # The red observation corrects this ID tracker locally; it
                        # never changes which anatomical ID the tracker represents.
                        self.object_trackers[name] = self._new_object_tracker(
                            image, candidate.center_uv
                        )
                if name in self.reference_areas_px:
                    self.reference_areas_px[name] = (
                        0.98 * self.reference_areas_px[name] + 0.02 * candidate.area_px
                    )
                if name in self.reference_circularities:
                    self.reference_circularities[name] = (
                        0.98 * self.reference_circularities[name] + 0.02 * candidate.circularity
                    )
            self.missed_frames = max(self.marker_missed_frames.values())
        else:  # Defensive only: each marker always has a Kalman prediction option.
            return TrackResult(None, {}, self.missed_frames, False)
        self.positions = positions
        for name, point in positions.items():
            self.filters[name].correct(np.asarray([[point[0]], [point[1]]], dtype=np.float32))
        return TrackResult(dict(positions), sources, self.missed_frames)


def _default_output() -> Path:
    return DEFAULT_OUTPUT_ROOT / f"manual_red_markers_{datetime.now():%Y%m%d_%H%M%S}.csv"


def _header() -> list[str]:
    columns = ["timestamp_s", "camera_timestamp_ms", "frame_number", "valid", "quality_reason"]
    for name in MARKER_NAMES:
        columns.extend(
            [f"{name}_u_px", f"{name}_v_px", f"{name}_source",
             f"{name}_x_m", f"{name}_y_m", f"{name}_z_m",
             f"{name}_x_filtered_m", f"{name}_y_filtered_m", f"{name}_z_filtered_m"]
        )
    columns.extend(("shoulder_delta_deg", "elbow_delta_deg"))
    return columns


def run(args: argparse.Namespace) -> Path:
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tracker = ManualFlowKalmanTracker(
        args.search_radius, args.maximum_step_px, args.flow_hold_frames,
        args.tracker_box_size,
    )
    point_filters = {name: OneEuroVectorFilter() for name in MARKER_NAMES}
    angle_filters = {name: OneEuroScalarFilter() for name in ("shoulder", "elbow")}
    geometry = ArmGeometryValidator(maximum_step_m=0.15, maximum_length_change_ratio=0.25)
    baseline_upper: np.ndarray | None = None
    baseline_forearm: np.ndarray | None = None
    clicks: list[tuple[int, int]] = []
    started = time.monotonic()
    window = "Manual red markers | click SHOULDER ELBOW WRIST | R zero | C reset | Q quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 600)
    cv2.createTrackbar("H low max", window, args.hue_low_max, 30, lambda _value: None)
    cv2.createTrackbar("H high min", window, args.hue_high_min, 179, lambda _value: None)
    cv2.createTrackbar("S min", window, args.saturation_min, 255, lambda _value: None)
    cv2.createTrackbar("V min", window, args.value_min, 255, lambda _value: None)

    def mouse(event: int, x: int, y: int, _flags: int, _parameter: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 3:
            clicks.append((x, y))
            print(f"已选择 {DISPLAY_NAMES[MARKER_NAMES[len(clicks) - 1]]}: ({x}, {y})")
        elif event == cv2.EVENT_RBUTTONDOWN:
            clicks.clear()
            tracker.reset()
            print("已清除选择，请重新依次点击肩、肘、腕。")

    cv2.setMouseCallback(window, mouse)
    print("请在左侧RGB画面依次点击：肩红色标记 → 肘红色标记 → 腕红色标记。")
    print("自然下垂并追踪稳定后按R置零；C或鼠标右键重选；Q退出。")
    config = RealSenseConfig(serial=args.camera_serial, fps=args.fps, warmup_frames=args.fps)
    with output.open("w", newline="", encoding="utf-8-sig") as handle, RealSenseD435f(config) as camera:
        writer = csv.writer(handle)
        writer.writerow(_header())
        while True:
            frame = camera.capture()
            now = time.monotonic()
            bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            mask = red_mask(
                bgr,
                hue_low_max=cv2.getTrackbarPos("H low max", window),
                hue_high_min=cv2.getTrackbarPos("H high min", window),
                saturation_min=cv2.getTrackbarPos("S min", window),
                value_min=cv2.getTrackbarPos("V min", window),
            )
            candidates = marker_candidates(
                mask, minimum_area_px=args.minimum_area,
                maximum_area_px=args.maximum_area,
                minimum_circularity=args.minimum_circularity,
            )
            if tracker.positions is None and len(clicks) == 3:
                tracker.initialize(clicks, candidates, bgr, args.snap_radius)
                geometry = ArmGeometryValidator(
                    maximum_step_m=0.15, maximum_length_change_ratio=0.25
                )
                for point_filter in point_filters.values():
                    point_filter.reset()
                for angle_filter in angle_filters.values():
                    angle_filter.reset()
                baseline_upper = None
                baseline_forearm = None
                print("三个红色标记身份已锁定；现在完全不使用MediaPipe。")
            result = tracker.update(bgr, candidates)
            positions = result.positions
            raw: dict[str, np.ndarray] = {}
            filtered: dict[str, np.ndarray] = {}
            quality_reason = (
                "marker_not_initialized" if tracker.positions is None
                else "marker_identity_lost_reclick" if result.requires_reinitialize
                else "marker_lost"
            )
            prediction_only = positions is not None and any(
                result.sources.get(name) == "predicted" for name in MARKER_NAMES
            )
            if prediction_only:
                quality_reason = "marker_predicted"
            if positions is not None and not prediction_only:
                for name, (u, v) in positions.items():
                    depth = robust_depth_at(frame.depth_m, u, v, radius_px=args.depth_radius)
                    if depth is None:
                        quality_reason = f"{name}_no_depth"
                        break
                    previous = geometry.previous.get(f"right_{name}")
                    selected = temporally_consistent_depth_m(
                        frame.depth_m, u, v, depth.depth_m,
                        None if previous is None else float(previous[2]), radius_px=args.depth_radius,
                    )
                    if selected is None:
                        quality_reason = f"{name}_depth_jump"
                        break
                    raw[name] = deproject_pixel(u, v, selected, frame.intrinsics)
                if len(raw) == 3:
                    named_raw = {f"right_{name}": point for name, point in raw.items()}
                    reason = geometry.check(named_raw)
                    if reason in ("upper_arm_length_outlier", "forearm_length_outlier"):
                        named_raw = geometry.repair_segment_lengths(
                            named_raw,
                            {f"right_{name}": positions[name] for name in MARKER_NAMES},
                            frame.intrinsics,
                        )
                        reason = geometry.check(named_raw)
                    if reason is None:
                        geometry.accept(named_raw)
                        raw = {name: named_raw[f"right_{name}"] for name in MARKER_NAMES}
                        filtered = {
                            name: point_filters[name].update(raw[name], now) for name in MARKER_NAMES
                        }
                        quality_reason = "ok"
                    else:
                        quality_reason = reason
            valid = len(filtered) == 3
            shoulder = elbow = float("nan")
            if valid and baseline_upper is not None and baseline_forearm is not None:
                named_filtered = {f"right_{name}": point for name, point in filtered.items()}
                shoulder_raw, elbow_raw = baseline_relative_flexion_angles_deg(
                    named_filtered, baseline_upper, baseline_forearm
                )
                shoulder = angle_filters["shoulder"].update(shoulder_raw, now)
                elbow = angle_filters["elbow"].update(elbow_raw, now)
            row: list[Any] = [
                f"{now - started:.6f}", f"{frame.camera_timestamp_ms:.3f}",
                frame.frame_number, int(valid), quality_reason,
            ]
            for name in MARKER_NAMES:
                pixel = positions.get(name) if positions else None
                row.extend(pixel if pixel else ("", ""))
                row.append(result.sources.get(name, ""))
                row.extend(raw.get(name, np.asarray(["", "", ""])).tolist())
                row.extend(filtered.get(name, np.asarray(["", "", ""])).tolist())
            row.extend((
                "" if not np.isfinite(shoulder) else f"{shoulder:.8f}",
                "" if not np.isfinite(elbow) else f"{elbow:.8f}",
            ))
            writer.writerow(row)

            if tracker.positions is None:
                for candidate in candidates:
                    cv2.circle(bgr, candidate.center_uv, 4, (255, 120, 0), 1)
            # 初始化完成后不再绘制固定的点击圆圈，避免把起始位置误认为
            # 当前追踪位置；画面上只保留会随三个持久ID移动的实心点。
            if tracker.positions is None:
                for index, click in enumerate(clicks):
                    cv2.circle(bgr, click, 10, COLORS[MARKER_NAMES[index]], 2)
            if positions:
                skeleton_color = (0, 165, 255) if prediction_only else (0, 255, 0)
                cv2.line(bgr, positions["shoulder"], positions["elbow"], skeleton_color, 3)
                cv2.line(bgr, positions["elbow"], positions["wrist"], skeleton_color, 3)
                for name, pixel in positions.items():
                    cv2.circle(bgr, pixel, 7, COLORS[name], -1)
                    cv2.putText(bgr, f"{DISPLAY_NAMES[name]}:{result.sources.get(name, '?')}",
                                (pixel[0] + 8, pixel[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                                0.48, COLORS[name], 1)
            status = "TRACK OK" if valid else quality_reason.upper()
            angle_text = (
                "R ZERO REQUIRED" if baseline_upper is None
                else f"shoulder={shoulder:.1f} elbow={elbow:.1f} deg"
                if valid else "angles unavailable"
            )
            cv2.putText(bgr, f"{status} | lost={result.missed_frames}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 220, 0) if valid else (0, 0, 255), 2)
            if result.requires_reinitialize:
                cv2.putText(bgr, "IDENTITY LOST - PRESS C AND RECLICK 3 MARKERS", (12, 84),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 2)
            cv2.putText(bgr, angle_text, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 220, 0) if valid else (0, 0, 255), 2)
            mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            cv2.putText(mask_view, "RED MASK", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)
            cv2.imshow(window, np.hstack((bgr, mask_view)))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                clicks.clear()
                tracker.reset()
                geometry = ArmGeometryValidator()
                baseline_upper = None
                baseline_forearm = None
                print("已清除，请重新依次点击肩、肘、腕。")
            if key == ord("r"):
                if not valid:
                    print("置零失败：三个标记点及深度必须同时有效。")
                else:
                    baseline_upper = filtered["elbow"] - filtered["shoulder"]
                    baseline_forearm = filtered["wrist"] - filtered["elbow"]
                    for angle_filter in angle_filters.values():
                        angle_filter.reset()
                    print("已用当前自然下垂姿势置零，肩肘DELTA从0°开始。")
            if frame.frame_number % args.fps == 0:
                handle.flush()
    tracker.close()
    cv2.destroyAllWindows()
    print(f"追踪数据已保存：{output}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="手动初始化的RealSense红色肩肘腕追踪")
    parser.add_argument("--camera-serial")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hue-low-max", type=int, default=12)
    parser.add_argument("--hue-high-min", type=int, default=168)
    parser.add_argument("--saturation-min", type=int, default=80)
    parser.add_argument("--value-min", type=int, default=45)
    parser.add_argument("--minimum-area", type=float, default=20.0)
    parser.add_argument("--maximum-area", type=float, default=3500.0)
    parser.add_argument("--minimum-circularity", type=float, default=0.12)
    parser.add_argument("--maximum-step-px", type=float, default=45.0)
    parser.add_argument("--search-radius", type=float, default=45.0)
    parser.add_argument("--snap-radius", type=float, default=35.0)
    parser.add_argument("--flow-hold-frames", type=int, default=12)
    parser.add_argument("--tracker-box-size", type=int, default=52)
    parser.add_argument("--depth-radius", type=int, default=8)
    return parser


def main() -> int:
    _configure_console_encoding()
    args = build_parser().parse_args()
    args.output = args.output or _default_output()
    if not 0 <= args.hue_low_max < args.hue_high_min <= 179:
        raise SystemExit("红色色相范围必须满足 0≤hue-low-max<hue-high-min≤179")
    if args.flow_hold_frames < 0:
        raise SystemExit("flow-hold-frames必须≥0")
    try:
        run(args)
        return 0
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
        print("追踪已停止。")
        return 130
    except (RuntimeError, OSError, ValueError) as error:
        cv2.destroyAllWindows()
        print(f"错误：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
