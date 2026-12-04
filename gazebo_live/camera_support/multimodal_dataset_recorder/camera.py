"""Headless RealSense D435f + MediaPipe shoulder/elbow reference recorder.

This reuses the tested RealSense acquisition and depth-backed landmark tracker
from ``cali/src/msc_cali``.  Imports are lazy so dataset packaging and unit
tests do not require camera drivers.
"""

from __future__ import annotations

import csv
import math
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from math import pi
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from .geometry import camera_flexion_angles_deg


JOINT_INDICES = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "right_elbow": 14,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}

# The training target is the right-arm chain.  Torso landmarks improve the
# optional anatomical angle, but must not invalidate an otherwise measured
# shoulder/elbow/wrist Ground Truth frame when a hip has no RealSense depth.
ARM_JOINT_NAMES = ("right_shoulder", "right_elbow", "right_wrist")
TORSO_JOINT_NAMES = ("left_shoulder", "left_hip", "right_hip")

POINT_COLUMNS = [
    f"{name}_{axis}_m"
    for name in JOINT_INDICES
    for axis in "xyz"
]

@contextmanager
def camera_frame_source(camera, rgb_recorder, stop_event):
    """Record every captured RGB frame and give pose inference the newest RGB-D pair."""
    if rgb_recorder is None:
        def read_frame():
            frame = camera.capture()
            return frame, time.monotonic()
        yield read_frame
        return

    available = threading.Condition()
    closing = threading.Event()
    latest = None
    failure = None

    def stopped():
        return closing.is_set() or stop_event.is_set()

    def capture():
        nonlocal latest, failure
        try:
            while not stopped():
                frame = camera.capture()
                received = time.monotonic()
                if stopped():
                    return
                rgb_recorder.add(frame.rgb, received, frame.frame_number, frame.camera_timestamp_ms)
                with available:
                    latest = (frame, received)
                    available.notify()
        except Exception as exc:
            with available:
                failure = exc
                available.notify()

    def read_frame():
        nonlocal latest
        with available:
            while latest is None and failure is None and not stopped():
                available.wait(.1)
            if failure is not None:
                raise failure
            if stopped():
                return None
            item, latest = latest, None
            return item

    producer = threading.Thread(target=capture, name="realsense-rgb-capture", daemon=True)
    producer.start()
    try:
        yield read_frame
    finally:
        closing.set()
        producer.join()


def _unit_direction(first: Any, second: Any) -> np.ndarray:
    direction = np.asarray(second, dtype=np.float64) - np.asarray(first, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length <= 1e-9 or not np.isfinite(direction).all():
        raise ValueError("segment direction must be finite and non-zero")
    return direction / length


def arm_segment_directions(points: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """返回肩到肘、肘到腕的相机三维单位方向。"""
    return (
        _unit_direction(points["right_shoulder"], points["right_elbow"]),
        _unit_direction(points["right_elbow"], points["right_wrist"]),
    )


def baseline_relative_flexion_angles_deg(
    points: dict[str, Any],
    baseline_upper: Any,
    baseline_forearm: Any,
) -> tuple[float, float]:
    """用三维肢段向量计算相对三秒标定姿势的肩角和肘角。"""
    upper, forearm = arm_segment_directions(points)
    baseline_upper_direction = _unit_direction((0.0, 0.0, 0.0), baseline_upper)
    baseline_forearm_direction = _unit_direction((0.0, 0.0, 0.0), baseline_forearm)

    def angle(first: np.ndarray, second: np.ndarray) -> float:
        cosine = float(np.dot(first, second))
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    # 肩角：当前大臂三维方向相对置零大臂三维方向的夹角。
    shoulder = angle(baseline_upper_direction, upper)
    # 肘角先由当前两个三维肢段的夹角得到，再扣除零位时由深度/关节点
    # 带来的固定夹角偏差；因此标定姿势严格为0°，仍不是二维Euler角相减。
    baseline_elbow = angle(baseline_upper_direction, baseline_forearm_direction)
    elbow = abs(angle(upper, forearm) - baseline_elbow)
    return shoulder, elbow


def temporally_consistent_depth_m(
    depth_m: Any,
    u: int,
    v: int,
    proposed_depth_m: float,
    previous_depth_m: float | None,
    *,
    radius_px: int = 6,
    maximum_change_m: float = 0.25,
    minimum_samples: int = 5,
) -> float | None:
    """优先选择接近上一有效帧的局部深度，避免腕点瞬间吸附到背景。"""
    proposed = float(proposed_depth_m)
    if previous_depth_m is None or abs(proposed - previous_depth_m) <= maximum_change_m:
        return proposed
    depth = np.asarray(depth_m, dtype=np.float64)
    height, width = depth.shape
    x0, x1 = max(0, u - radius_px), min(width, u + radius_px + 1)
    y0, y1 = max(0, v - radius_px), min(height, v + radius_px + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx - u) ** 2 + (yy - v) ** 2 <= radius_px**2
    values = depth[y0:y1, x0:x1][disk]
    valid = (
        np.isfinite(values)
        & (values >= 0.3)
        & (values <= 4.0)
        & (np.abs(values - previous_depth_m) <= maximum_change_m)
    )
    candidates = values[valid]
    if len(candidates) < minimum_samples:
        return None
    return float(np.median(candidates))


def point_on_camera_ray_with_segment_length(
    pixel_uv: tuple[int, int],
    parent_xyz_m: Any,
    segment_length_m: float,
    intrinsics: Any,
    preferred_depth_m: float,
) -> np.ndarray | None:
    """Recover an occluded joint depth using its 2-D ray and stable limb length."""
    u, v = pixel_uv
    ray = np.asarray(
        [
            (float(u) - float(intrinsics.cx)) / float(intrinsics.fx),
            (float(v) - float(intrinsics.cy)) / float(intrinsics.fy),
            1.0,
        ],
        dtype=np.float64,
    )
    parent = np.asarray(parent_xyz_m, dtype=np.float64)
    length = float(segment_length_m)
    if parent.shape != (3,) or not np.isfinite(parent).all() or length <= 0.0:
        return None
    # Solve ||z*ray-parent||^2=length^2. The two roots are the intersections
    # between the landmark pixel ray and a sphere around the parent joint.
    a = float(np.dot(ray, ray))
    b = -2.0 * float(np.dot(ray, parent))
    c = float(np.dot(parent, parent) - length * length)
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    root = float(np.sqrt(discriminant))
    depths = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    candidates = [depth * ray for depth in depths if 0.3 <= depth <= 4.0]
    if not candidates:
        return None
    return min(candidates, key=lambda point: abs(float(point[2]) - preferred_depth_m))


def depth_colormap_bgr(
    cv2: Any,
    depth_m: Any,
    *,
    near_m: float = 0.3,
    far_m: float = 3.0,
) -> np.ndarray:
    """把米制深度转换成固定量程伪彩画面；无效深度显示为黑色。"""
    depth = np.asarray(depth_m, dtype=np.float64)
    valid = np.isfinite(depth) & (depth >= near_m) & (depth <= far_m)
    scaled = np.zeros(depth.shape, dtype=np.uint8)
    scaled[valid] = np.clip(
        255.0 * (far_m - depth[valid]) / (far_m - near_m), 0.0, 255.0
    ).astype(np.uint8)
    colored = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


class ArmGeometryValidator:
    """拒绝不可能的单帧三维跳变和肩肘/肘腕长度突变。"""

    def __init__(
        self,
        maximum_step_m: float = 0.25,
        maximum_length_change_ratio: float = 0.35,
        history_size: int = 90,
    ) -> None:
        self.maximum_step_m = maximum_step_m
        self.maximum_length_change_ratio = maximum_length_change_ratio
        self.previous: dict[str, np.ndarray] = {}
        self.upper_lengths: deque[float] = deque(maxlen=history_size)
        self.forearm_lengths: deque[float] = deque(maxlen=history_size)

    def reset_position(self) -> None:
        self.previous = {}

    def check(self, points: dict[str, np.ndarray]) -> str | None:
        for name, point in points.items():
            previous = self.previous.get(name)
            if previous is not None and float(np.linalg.norm(point - previous)) > self.maximum_step_m:
                return f"{name}_step_outlier"
        upper = float(np.linalg.norm(points["right_elbow"] - points["right_shoulder"]))
        forearm = float(np.linalg.norm(points["right_wrist"] - points["right_elbow"]))
        for name, value, history in (
            ("upper_arm", upper, self.upper_lengths),
            ("forearm", forearm, self.forearm_lengths),
        ):
            if len(history) >= 10:
                reference = float(np.median(history))
                if abs(value - reference) / max(reference, 1e-9) > self.maximum_length_change_ratio:
                    return f"{name}_length_outlier"
        return None

    def repair_segment_lengths(
        self,
        points: dict[str, np.ndarray],
        pixels: dict[str, tuple[int, int]],
        intrinsics: Any,
    ) -> dict[str, np.ndarray]:
        """Repair elbow/wrist depth only when a mature length history exists."""
        repaired = {name: point.copy() for name, point in points.items()}
        if len(self.upper_lengths) >= 10:
            expected = float(np.median(self.upper_lengths))
            measured = float(np.linalg.norm(repaired["right_elbow"] - repaired["right_shoulder"]))
            if abs(measured - expected) / max(expected, 1e-9) > self.maximum_length_change_ratio:
                point = point_on_camera_ray_with_segment_length(
                    pixels["right_elbow"], repaired["right_shoulder"], expected,
                    intrinsics,
                    float(self.previous.get("right_elbow", repaired["right_elbow"])[2]),
                )
                if point is not None:
                    repaired["right_elbow"] = point
        if len(self.forearm_lengths) >= 10:
            expected = float(np.median(self.forearm_lengths))
            measured = float(np.linalg.norm(repaired["right_wrist"] - repaired["right_elbow"]))
            if abs(measured - expected) / max(expected, 1e-9) > self.maximum_length_change_ratio:
                point = point_on_camera_ray_with_segment_length(
                    pixels["right_wrist"], repaired["right_elbow"], expected,
                    intrinsics,
                    float(self.previous.get("right_wrist", repaired["right_wrist"])[2]),
                )
                if point is not None:
                    repaired["right_wrist"] = point
        return repaired

    def accept(self, points: dict[str, np.ndarray]) -> None:
        self.previous = {name: point.copy() for name, point in points.items()}
        self.upper_lengths.append(
            float(np.linalg.norm(points["right_elbow"] - points["right_shoulder"]))
        )
        self.forearm_lengths.append(
            float(np.linalg.norm(points["right_wrist"] - points["right_elbow"]))
        )


class OneEuroScalarFilter:
    """Low-lag scalar One-Euro filter used after filtered 3-D angle geometry."""

    def __init__(
        self,
        min_cutoff_hz: float = 1.2,
        beta: float = 0.03,
        derivative_cutoff_hz: float = 1.0,
    ) -> None:
        if min_cutoff_hz <= 0 or derivative_cutoff_hz <= 0 or beta < 0:
            raise ValueError("invalid One-Euro angle filter parameters")
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.derivative_cutoff_hz = derivative_cutoff_hz
        self._timestamp_s: float | None = None
        self._value: float | None = None
        self._derivative = 0.0

    @staticmethod
    def _alpha(cutoff_hz: float, dt_s: float) -> float:
        tau = 1.0 / (2.0 * pi * cutoff_hz)
        return 1.0 / (1.0 + tau / dt_s)

    def reset(self) -> None:
        self._timestamp_s = None
        self._value = None
        self._derivative = 0.0

    def update(self, value: float, timestamp_s: float) -> float:
        sample = float(value)
        timestamp = float(timestamp_s)
        if self._timestamp_s is None or self._value is None:
            self._timestamp_s = timestamp
            self._value = sample
            return sample
        dt_s = timestamp - self._timestamp_s
        if dt_s <= 0:
            return self._value
        raw_derivative = (sample - self._value) / dt_s
        derivative_alpha = self._alpha(self.derivative_cutoff_hz, dt_s)
        self._derivative += derivative_alpha * (raw_derivative - self._derivative)
        cutoff_hz = self.min_cutoff_hz + self.beta * abs(self._derivative)
        value_alpha = self._alpha(cutoff_hz, dt_s)
        self._value += value_alpha * (sample - self._value)
        self._timestamp_s = timestamp
        return self._value


@dataclass(frozen=True)
class CameraSummary:
    total_frames: int
    valid_frames: int
    quality_total_frames: int
    first_timestamp_s: float | None
    last_timestamp_s: float | None

    @property
    def observed_rate_hz(self) -> float:
        if self.total_frames < 2 or self.first_timestamp_s is None or self.last_timestamp_s is None:
            return 0.0
        return (self.total_frames - 1) / max(self.last_timestamp_s - self.first_timestamp_s, 1e-9)

    @property
    def valid_ratio(self) -> float:
        # 质量比例只计算首个至末个有效帧，自动排除入镜前和离场后的无效首尾。
        return self.valid_frames / max(self.quality_total_frames, 1)


def _camera_dependencies(pose_backend: str = "mediapipe") -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    try:
        import cv2
        mp = None
        if pose_backend == "mediapipe":
            import mediapipe as mp
        from msc_cali.pose_depth import OneEuroVectorFilter, PoseDepthTracker, deproject_pixel
        from msc_cali.realsense import RealSenseConfig, RealSenseD435f
    except ImportError as error:
        raise RuntimeError(
            "缺少深度相机依赖，请在迁移包根目录执行："
            "bash scripts/setup_camera.sh"
        ) from error
    return cv2, mp, PoseDepthTracker, OneEuroVectorFilter, deproject_pixel, RealSenseConfig, RealSenseD435f


class DepthAngleWorker(threading.Thread):
    def __init__(
        self,
        output_path: Path,
        started_monotonic: float,
        model_path: Path,
        fps: int = 30,
        serial: str | None = None,
        show_preview: bool = True,
        pose_backend: str = "mediapipe",
        openpose_model_folder: Path | None = None,
        openpose_minimum_confidence: float = 0.35,
        openpose_maximum_jump_px: float = 90.0,
        yolo_model_path: Path | None = None,
        yolo_minimum_confidence: float = 0.20,
        yolo_maximum_prediction_frames: int = 6,
        yolo_image_size: int = 320,
        embedded_preview: bool = False,
        video_fps: int = 10,
        preview_fps: float = 3.0,
        sample_callback: Any = None,
        save_rgb: bool = False,
        use_zero_calibration: bool = True,
    ) -> None:
        super().__init__(name="depth-angle-recorder", daemon=True)
        self.output_path = output_path
        self.depth_video_path = output_path.with_name("depth_video.mp4")
        self.save_rgb = bool(save_rgb)
        self.use_zero_calibration = bool(use_zero_calibration)
        self.started_monotonic = started_monotonic
        self.model_path = model_path
        self.fps = fps
        self.serial = serial
        self.show_preview = show_preview
        self.pose_backend = pose_backend.strip().lower()
        if self.pose_backend not in {"mediapipe", "openpose", "yolo_pose"}:
            raise ValueError("pose_backend must be 'mediapipe', 'openpose' or 'yolo_pose'")
        self.openpose_model_folder = openpose_model_folder
        self.openpose_minimum_confidence = openpose_minimum_confidence
        self.openpose_maximum_jump_px = openpose_maximum_jump_px
        self.yolo_model_path = yolo_model_path
        self.yolo_minimum_confidence = yolo_minimum_confidence
        self.yolo_maximum_prediction_frames = yolo_maximum_prediction_frames
        self.yolo_image_size = yolo_image_size
        self.embedded_preview = embedded_preview
        self.video_fps = max(1, min(int(video_fps), int(fps)))
        self.preview_fps = max(0.5, min(float(preview_fps), float(fps)))
        self.sample_callback = sample_callback
        self.preview_title = "Dataset recording | right shoulder-elbow-wrist"
        self._preview_lock = threading.Lock()
        self._latest_preview_bgr: np.ndarray | None = None
        self._last_preview_publish_monotonic = float("-inf")
        # The live GUI preview is useful only while the subject finds the
        # correct standing/zero pose.  It can be disabled after calibration
        # without stopping RGB-D inference, CSV labels, or the audit video.
        self._live_preview_enabled = threading.Event()
        self._live_preview_enabled.set()
        self.stop_event = threading.Event()
        self.recording_event = threading.Event()
        self.ready_event = threading.Event()
        # Same readiness contract as the manual-marker worker.  For automatic
        # pose engines it means that a complete, stable skeleton was observed.
        self.markers_ready_event = threading.Event()
        self.zero_request_event = threading.Event()
        self.zero_ready_event = threading.Event()
        self.failure: BaseException | None = None
        self.latest_quality_reason = "camera_starting"
        self.latest_frame_monotonic = 0.0
        self.recent_frame_monotonic: deque[float] = deque(maxlen=max(90, 4 * fps))
        self.baseline_shoulder_deg = 0.0
        self.baseline_elbow_deg = 0.0
        self.preview_start_reference = None
        self.baseline_upper_direction = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        self.baseline_forearm_direction = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        self.summary = CameraSummary(0, 0, 0, None, None)

    def stop(self) -> None:
        self.stop_event.set()
        self.recording_event.set()

    def begin(self, started_monotonic: float) -> None:
        self.started_monotonic = started_monotonic
        self.recording_event.set()

    def request_zero_calibration(self) -> None:
        """要求预览线程在右臂自然下垂、肘伸直姿势下采集三秒相机零位。"""
        if not self.use_zero_calibration:
            raise RuntimeError('Camera zero is disabled for this reference session')
        self.zero_ready_event.clear()
        self.zero_request_event.set()

    def set_preview_start_reference(self,shoulder_deg,elbow_deg):
        """Display-only subtraction; measurement output and raw RGB stay intact."""
        values=(float(shoulder_deg),float(elbow_deg))
        if any(not math.isfinite(v) for v in values):raise ValueError('Nonfinite camera preview reference')
        self.preview_start_reference=values

    def preview_angles(self,shoulder,elbow):
        reference=self.preview_start_reference
        if reference is None:return shoulder,elbow,'RAW'
        return shoulder-reference[0],elbow-reference[1],'START-REL'

    def reference_angles(self,points):
        if self.use_zero_calibration:
            return baseline_relative_flexion_angles_deg(points,self.baseline_upper_direction,self.baseline_forearm_direction)
        return baseline_relative_flexion_angles_deg(points,(0.,1.,0.),(0.,1.,0.))

    def disable_live_preview(self) -> None:
        """Stop GUI frame copies while keeping camera recording active."""
        self._live_preview_enabled.clear()
        with self._preview_lock:
            self._latest_preview_bgr = None

    def _publish_preview(self, frame_bgr: Any) -> None:
        if not self._live_preview_enabled.is_set():
            return
        now = time.monotonic()
        if now - self._last_preview_publish_monotonic < 1.0 / self.preview_fps:
            return
        with self._preview_lock:
            self._latest_preview_bgr = np.asarray(frame_bgr).copy()
            self._last_preview_publish_monotonic = now

    def get_preview_frame(self) -> np.ndarray | None:
        """Return a thread-safe copy for embedding in the Tk recorder UI."""
        if not self._live_preview_enabled.is_set():
            return None
        with self._preview_lock:
            return (
                None if self._latest_preview_bgr is None
                else self._latest_preview_bgr.copy()
            )

    def run(self) -> None:  # pragma: no cover - hardware integration
        total = valid_count = 0
        first_valid_position: int | None = None
        last_valid_position: int | None = None
        first_time: float | None = None
        last_time: float | None = None
        cv2: Any | None = None
        depth_writer: Any | None = None
        last_video_frame_monotonic = float("-inf")
        rgb_recorder = None
        try:
            (
                cv2, mp, PoseDepthTracker, OneEuroVectorFilter, deproject_pixel,
                RealSenseConfig, RealSenseD435f,
            ) = _camera_dependencies(self.pose_backend)
            if self.save_rgb:
                from .rgb_video import RgbVideoRecorder
                rgb_recorder = RgbVideoRecorder(self.output_path.parent,cv2,self.video_fps)
            if self.pose_backend == "mediapipe":
                options = mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path.resolve())),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.65,
                    min_pose_presence_confidence=0.70,
                    min_tracking_confidence=0.75,
                    output_segmentation_masks=False,
                )
                landmarker_context = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            elif self.pose_backend == "openpose":
                from .openpose_tracking import OpenPoseLandmarker

                if self.openpose_model_folder is None:
                    raise RuntimeError("pose_backend=openpose时必须设置openpose_model_folder")
                landmarker_context = OpenPoseLandmarker(
                    self.openpose_model_folder,
                    minimum_confidence=self.openpose_minimum_confidence,
                    maximum_jump_px=self.openpose_maximum_jump_px,
                )
            else:
                from single_person_3d_recorder.kalman_arm import YoloPoseLandmarker

                if self.yolo_model_path is None:
                    raise RuntimeError("pose_backend=yolo_pose时必须设置yolo_model_path")
                landmarker_context = YoloPoseLandmarker(
                    self.yolo_model_path,
                    minimum_confidence=self.yolo_minimum_confidence,
                    maximum_prediction_frames=self.yolo_maximum_prediction_frames,
                    image_size=self.yolo_image_size,
                )

            def detect_pose(landmarker: Any, rgb: np.ndarray, timestamp_ms: int) -> Any:
                if self.pose_backend in {"openpose", "yolo_pose"}:
                    return landmarker.detect_for_video(rgb, timestamp_ms)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                return landmarker.detect_for_video(mp_image, timestamp_ms)
            tracker = PoseDepthTracker(
                # During elbow flexion the wrist/elbow can be partially occluded.
                # Accept medium-confidence 2-D landmarks, then let temporal depth
                # and rigid limb-length checks reject or repair bad 3-D points.
                minimum_visibility=(0.20 if self.pose_backend == "yolo_pose" else 0.45),
                minimum_presence=(0.20 if self.pose_backend == "yolo_pose" else 0.50),
                depth_radius_px=8,
                joint_indices=JOINT_INDICES,
            )
            shoulder_angle_filter = OneEuroScalarFilter()
            elbow_angle_filter = OneEuroScalarFilter()
            point_filters = {name: OneEuroVectorFilter() for name in JOINT_INDICES}
            validator = ArmGeometryValidator()
            invalid_streak = 0
            preview_angle_history: deque[tuple[float, float]] = deque(
                maxlen=max(30, 3 * self.fps)
            )
            preview_direction_history: deque[np.ndarray] = deque(
                maxlen=max(30, 3 * self.fps)
            )
            zero_started: float | None = None
            config = RealSenseConfig(serial=self.serial, fps=self.fps, warmup_frames=self.fps)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "timestamp_s",
                        "camera_timestamp_ms",
                        "frame_number",
                        "valid",
                        "quality_reason",
                        "minimum_confidence",
                        *POINT_COLUMNS,
                        "depth_shoulder_flexion_anatomical_deg",
                        "depth_elbow_flexion_anatomical_deg",
                        "depth_shoulder_flexion_raw_deg",
                        "depth_elbow_flexion_raw_deg",
                        "depth_shoulder_flexion_deg",
                        "depth_elbow_flexion_deg",
                    ]
                )
                with landmarker_context as landmarker:
                    with (RealSenseD435f(config) as camera,
                          camera_frame_source(camera, rgb_recorder, self.stop_event) as read_frame):
                        previous_timestamp_ms = -1
                        if self.show_preview:
                            # Keep the camera visible while the terminal waits for Enter, so
                            # the subject can correct camera placement before timestamps start.
                            while not self.recording_event.is_set() and not self.stop_event.is_set():
                                sample = read_frame()
                                if sample is None:
                                    break
                                preview_frame, received = sample
                                self.latest_frame_monotonic = received
                                self.recent_frame_monotonic.append(received)
                                timestamp_ms = max(
                                    previous_timestamp_ms + 1, int(received * 1000.0)
                                )
                                previous_timestamp_ms = timestamp_ms
                                preview_result = detect_pose(landmarker, preview_frame.rgb, timestamp_ms)
                                preview = depth_colormap_bgr(cv2, preview_frame.depth_m)
                                preview_shoulder = preview_elbow = None
                                preview_points: dict[str, Any] | None = None
                                if preview_result.pose_landmarks:
                                    preview_landmarks = preview_result.pose_landmarks[0]
                                    observations = tracker.process(
                                        preview_landmarks,
                                        preview_frame.depth_m,
                                        preview_frame.intrinsics,
                                        received,
                                    )
                                    arm_valid = all(
                                        observations[name].valid for name in ARM_JOINT_NAMES
                                    )
                                    if arm_valid:
                                        self.markers_ready_event.set()
                                        self.latest_quality_reason = "ok"
                                        preview_points = {
                                            name: item.filtered_camera_xyz_m
                                            for name, item in observations.items()
                                            if item.valid
                                        }
                                        if all(name in preview_points for name in JOINT_INDICES):
                                            preview_shoulder, preview_elbow = camera_flexion_angles_deg(
                                                preview_points["left_shoulder"],
                                                preview_points["right_shoulder"],
                                                preview_points["left_hip"],
                                                preview_points["right_hip"],
                                                preview_points["right_elbow"],
                                                preview_points["right_wrist"],
                                            )
                                        else:
                                            upper, forearm = arm_segment_directions(preview_points)
                                            preview_shoulder = 0.0
                                            preview_elbow = float(np.degrees(np.arccos(
                                                np.clip(float(np.dot(upper, forearm)), -1.0, 1.0)
                                            )))
                                    else:
                                        bad_name, bad_item = next(
                                            (name, observations[name])
                                            for name in ARM_JOINT_NAMES
                                            if not observations[name].valid
                                        )
                                        self.latest_quality_reason = (
                                            f"{bad_name}_{bad_item.reason}"
                                        )
                                else:
                                    self.latest_quality_reason = getattr(
                                        preview_result, "quality_reason", "pose_not_found"
                                    )
                                # Start zero capture independently of pose success.  The old
                                # indentation placed this inside the "pose not found" branch,
                                # which meant a healthy skeleton could never start calibration.
                                if self.zero_request_event.is_set() and zero_started is None:
                                    zero_started = received
                                    preview_angle_history.clear()
                                    preview_direction_history.clear()
                                if (
                                    zero_started is not None
                                    and not self.zero_ready_event.is_set()
                                    and preview_shoulder is not None
                                    and preview_elbow is not None
                                    and preview_points is not None
                                ):
                                    preview_angle_history.append(
                                        (preview_shoulder, preview_elbow)
                                    )
                                    upper_direction, forearm_direction = arm_segment_directions(
                                        preview_points
                                    )
                                    preview_direction_history.append(
                                        np.concatenate((upper_direction, forearm_direction))
                                    )
                                if preview_result.pose_landmarks:
                                    height, width = preview.shape[:2]
                                    pixels = {
                                        index: (
                                            int(preview_landmarks[index].x * width),
                                            int(preview_landmarks[index].y * height),
                                        )
                                        for index in (12, 14, 16)
                                    }
                                    color = (
                                        (0, 220, 0)
                                        if preview_shoulder is not None
                                        else (0, 0, 255)
                                    )
                                    cv2.line(preview, pixels[12], pixels[14], color, 3)
                                    cv2.line(preview, pixels[14], pixels[16], color, 3)
                                    for pixel in pixels.values():
                                        cv2.circle(preview, pixel, 6, color, -1)
                                if zero_started is not None and not self.zero_ready_event.is_set():
                                    zero_elapsed = received - zero_started
                                    zero_remaining = max(0.0, 3.0 - zero_elapsed)
                                    status_text = (
                                        f"ZEROING {zero_remaining:3.1f}s - arm down, elbow straight"
                                    )
                                    if zero_elapsed >= 3.0:
                                        # Pose inference, rather than the RealSense source
                                        # stream, determines the valid-label rate.  Do not
                                        # double the zeroing requirement merely because the
                                        # camera is requested at 60 FPS.  Three seconds at
                                        # 15 valid RGB-D pose samples/s is sufficient for a
                                        # robust median while still rejecting poor tracking.
                                        minimum_samples = 45
                                        if len(preview_angle_history) < minimum_samples:
                                            raise RuntimeError(
                                                "相机置零失败：3秒内有效肩肘帧不足，请调整站位后重试"
                                            )
                                        baseline = np.asarray(
                                            preview_angle_history, dtype=np.float64
                                        )
                                        medians = np.median(baseline, axis=0)
                                        spread_p95 = np.percentile(
                                            np.abs(baseline - medians), 95, axis=0
                                        )
                                        if (
                                            medians[0] > 40.0
                                            or medians[1] > 40.0
                                            or spread_p95[0] > 8.0
                                            or spread_p95[1] > 8.0
                                        ):
                                            raise RuntimeError(
                                                "相机置零失败：请保持右臂自然下垂、肘伸直且身体静止"
                                            )
                                        self.baseline_shoulder_deg = float(medians[0])
                                        self.baseline_elbow_deg = float(medians[1])
                                        direction_medians = np.median(
                                            np.asarray(preview_direction_history), axis=0
                                        )
                                        self.baseline_upper_direction = _unit_direction(
                                            (0.0, 0.0, 0.0), direction_medians[:3]
                                        )
                                        self.baseline_forearm_direction = _unit_direction(
                                            (0.0, 0.0, 0.0), direction_medians[3:]
                                        )
                                        self.zero_ready_event.set()
                                        status_text = "ZERO READY - return to terminal"
                                        print(
                                            "相机零位已锁定："
                                            f"肩={self.baseline_shoulder_deg:.1f}°，"
                                            f"肘={self.baseline_elbow_deg:.1f}°；正式角度从0°开始"
                                        )
                                elif self.zero_ready_event.is_set():
                                    status_text = "ZERO READY - starting recording"
                                else:
                                    status_text = (
                                        "PREVIEW - arm down, then press Enter in terminal"
                                    )
                                cv2.putText(
                                    preview, status_text,
                                    (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                    (0, 220, 0) if self.zero_ready_event.is_set() else (0, 255, 255),
                                    2,
                                )
                                if self.zero_ready_event.is_set():
                                    if preview_points is None:
                                        display_shoulder = display_elbow = None
                                    else:
                                        display_shoulder, display_elbow = (
                                            baseline_relative_flexion_angles_deg(
                                                preview_points,
                                                self.baseline_upper_direction,
                                                self.baseline_forearm_direction,
                                            )
                                        )
                                    angle_prefix = "DELTA"
                                else:
                                    display_shoulder = preview_shoulder
                                    display_elbow = preview_elbow
                                    angle_prefix = "ABS"
                                angle_text = (
                                    f"{angle_prefix} Shoulder: -- | Elbow: --"
                                    if display_shoulder is None or display_elbow is None
                                    else f"{angle_prefix} Shoulder: {display_shoulder:5.1f} deg | Elbow: {display_elbow:5.1f} deg"
                                )
                                cv2.putText(
                                    preview, angle_text, (16, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                                    (0, 220, 0) if preview_shoulder is not None else (0, 0, 255),
                                    2,
                                )
                                self._publish_preview(preview)
                                if not self.embedded_preview:
                                    cv2.imshow(self.preview_title, preview)
                                    cv2.waitKey(1)
                                self.ready_event.set()
                        else:
                            self.ready_event.set()
                        self.recording_event.wait()
                        # 预览滤波状态不能带入正式数据，按下Enter后从当前姿态重新开始。
                        for tracker_filter in tracker.filters.values():
                            tracker_filter.reset()
                        while not self.stop_event.is_set():
                            sample = read_frame()
                            if sample is None:
                                break
                            frame, received = sample
                            self.latest_frame_monotonic = received
                            self.recent_frame_monotonic.append(received)
                            timestamp_s = received - self.started_monotonic
                            first_time = timestamp_s if first_time is None else first_time
                            last_time = timestamp_s
                            total += 1
                            timestamp_ms = max(previous_timestamp_ms + 1, int(received * 1000.0))
                            previous_timestamp_ms = timestamp_ms
                            result = detect_pose(landmarker, frame.rgb, timestamp_ms)
                            valid = False
                            quality_reason = "pose_not_found"
                            confidence = 0.0
                            points: dict[str, list[float]] = {}
                            shoulder_anatomical = elbow_anatomical = float("nan")
                            shoulder_raw = elbow_raw = float("nan")
                            shoulder = elbow = float("nan")
                            if result.pose_landmarks:
                                observations = tracker.process(
                                    result.pose_landmarks[0],
                                    frame.depth_m,
                                    frame.intrinsics,
                                    received,
                                )
                                valid = all(
                                    observations[name].valid for name in ARM_JOINT_NAMES
                                )
                                if valid:
                                    quality_reason = "ok"
                                else:
                                    bad_name, bad_item = next(
                                        (name, observations[name])
                                        for name in ARM_JOINT_NAMES
                                        if not observations[name].valid
                                    )
                                    quality_reason = f"{bad_name}_{bad_item.reason}"
                                confidence = min(
                                    min(observations[name].visibility, observations[name].presence)
                                    for name in ARM_JOINT_NAMES
                                )
                                if valid:
                                    raw_points: dict[str, np.ndarray] = {}
                                    for name in ARM_JOINT_NAMES:
                                        item = observations[name]
                                        previous = validator.previous.get(name)
                                        selected_depth = temporally_consistent_depth_m(
                                            frame.depth_m,
                                            item.pixel_uv[0], item.pixel_uv[1],
                                            item.depth.depth_m,
                                            None if previous is None else float(previous[2]),
                                        )
                                        if selected_depth is None:
                                            quality_reason = f"{name}_depth_jump"
                                            valid = False
                                            break
                                        raw_points[name] = deproject_pixel(
                                            item.pixel_uv[0], item.pixel_uv[1],
                                            selected_depth, frame.intrinsics,
                                        )
                                    if valid:
                                        geometry_reason = validator.check(raw_points)
                                        if geometry_reason in (
                                            "upper_arm_length_outlier",
                                            "forearm_length_outlier",
                                        ):
                                            raw_points = validator.repair_segment_lengths(
                                                raw_points,
                                                {
                                                    name: item.pixel_uv
                                                    for name, item in observations.items()
                                                },
                                                frame.intrinsics,
                                            )
                                            geometry_reason = validator.check(raw_points)
                                            if geometry_reason is None:
                                                quality_reason = "ok_kinematic_repair"
                                        if geometry_reason is not None:
                                            quality_reason = geometry_reason
                                            valid = False
                                    if valid:
                                        validator.accept(raw_points)
                                        points = {
                                            name: point_filters[name].update(point, received).tolist()
                                            for name, point in raw_points.items()
                                        }
                                        # Torso points are optional metadata.  Preserve them when
                                        # measured, but never reject the right-arm chain because a
                                        # hip is occluded or lacks depth.
                                        for name in TORSO_JOINT_NAMES:
                                            item = observations[name]
                                            if item.valid:
                                                points[name] = point_filters[name].update(
                                                    item.filtered_camera_xyz_m, received
                                                ).tolist()
                                        if all(name in points for name in JOINT_INDICES):
                                            shoulder_anatomical, elbow_anatomical = camera_flexion_angles_deg(
                                                points["left_shoulder"],
                                                points["right_shoulder"],
                                                points["left_hip"],
                                                points["right_hip"],
                                                points["right_elbow"],
                                                points["right_wrist"],
                                            )
                                        shoulder_raw, elbow_raw = self.reference_angles(points)
                                        shoulder = shoulder_angle_filter.update(shoulder_raw, received)
                                        elbow = elbow_angle_filter.update(elbow_raw, received)
                                        valid_count += 1
                                        first_valid_position = (
                                            total if first_valid_position is None else first_valid_position
                                        )
                                        last_valid_position = total
                            if valid:
                                invalid_streak = 0
                                self.latest_quality_reason = "ok"
                            else:
                                self.latest_quality_reason = quality_reason
                                invalid_streak += 1
                                # 1–2帧短缺失保留滤波状态；长缺失后解除位置约束重新捕获。
                                if invalid_streak > max(15, self.yolo_maximum_prediction_frames):
                                    validator.reset_position()
                                    for point_filter in point_filters.values():
                                        point_filter.reset()
                                    shoulder_angle_filter.reset()
                                    elbow_angle_filter.reset()
                            if depth_writer is None:
                                video_height, video_width = np.asarray(frame.depth_m).shape
                                depth_writer = cv2.VideoWriter(
                                    str(self.depth_video_path),
                                    cv2.VideoWriter_fourcc(*"mp4v"),
                                    float(self.video_fps),
                                    (video_width, video_height),
                                )
                                if not depth_writer.isOpened():
                                    raise RuntimeError(
                                        f"无法创建深度视频：{self.depth_video_path}"
                                    )
                            render_preview = (
                                received - last_video_frame_monotonic
                                >= 1.0 / float(self.video_fps)
                            )
                            if self.show_preview and render_preview:
                                preview = depth_colormap_bgr(cv2, frame.depth_m)
                                if result.pose_landmarks:
                                    landmarks = result.pose_landmarks[0]
                                    height, width = preview.shape[:2]
                                    pixels = {
                                        index: (int(landmarks[index].x * width), int(landmarks[index].y * height))
                                        for index in (12, 14, 16)
                                    }
                                    color = (0, 220, 0) if valid else (0, 0, 255)
                                    cv2.line(preview, pixels[12], pixels[14], color, 3)
                                    cv2.line(preview, pixels[14], pixels[16], color, 3)
                                    for pixel in pixels.values():
                                        cv2.circle(preview, pixel, 6, color, -1)
                                cv2.putText(
                                    preview,
                                    f"REC | skeleton={'OK' if valid else 'LOST'}",
                                    (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                                    (0, 220, 0) if valid else (0, 0, 255), 2,
                                )
                                display_shoulder,display_elbow,display_basis=self.preview_angles(shoulder,elbow) if valid else (0.,0.,'ANGLE')
                                angle_text = (
                                    "Shoulder: -- | Elbow: --"
                                    if not valid
                                    else f"{display_basis} Shoulder: {display_shoulder:5.1f} | Elbow: {display_elbow:5.1f} deg"
                                )
                                if self.preview_start_reference is not None and valid:
                                    cv2.putText(preview,f"RAW Shoulder: {shoulder:.1f} | Elbow: {elbow:.1f}",
                                        (16,86),cv2.FONT_HERSHEY_SIMPLEX,.52,(220,220,220),1)
                                cv2.putText(
                                    preview, angle_text, (16, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                                    (0, 220, 0) if valid else (0, 0, 255), 2,
                                )
                                depth_writer.write(preview)
                                last_video_frame_monotonic = received
                                self._publish_preview(preview)
                                if not self.embedded_preview:
                                    cv2.imshow(self.preview_title, preview)
                                    cv2.waitKey(1)
                            elif not self.show_preview and render_preview:
                                depth_writer.write(depth_colormap_bgr(cv2, frame.depth_m))
                                last_video_frame_monotonic = received
                            values: list[object] = []
                            if self.sample_callback is not None:
                                self.sample_callback({
                                    "event": "gt_sample", "timestamp_s": received,
                                    "valid": bool(valid), "quality_reason": quality_reason,
                                    "shoulder_deg": float(shoulder) if valid else None,
                                    "elbow_deg": float(elbow) if valid else None,
                                    "shoulder_raw_deg": float(shoulder_raw) if valid else None,
                                    "elbow_raw_deg": float(elbow_raw) if valid else None,
                                    "wrist_rel_xyz_m": [float(points['right_wrist'][i]-points['right_shoulder'][i]) for i in range(3)] if valid else None,
                                    "reference": "depth_baseline_relative_filtered" if self.use_zero_calibration else "depth_camera_axes_no_zero_filtered",
                                })
                            for name in JOINT_INDICES:
                                values.extend(points.get(name, ["", "", ""]))
                            writer.writerow(
                                [
                                    f"{timestamp_s:.6f}",
                                    f"{frame.camera_timestamp_ms:.3f}",
                                    frame.frame_number,
                                    int(valid),
                                    quality_reason,
                                    f"{confidence:.6f}",
                                    *values,
                                    "" if not valid else f"{shoulder_anatomical:.8f}",
                                    "" if not valid else f"{elbow_anatomical:.8f}",
                                    "" if not valid else f"{shoulder_raw:.8f}",
                                    "" if not valid else f"{elbow_raw:.8f}",
                                    "" if not valid else f"{shoulder:.8f}",
                                    "" if not valid else f"{elbow:.8f}",
                                ]
                            )
                            if total % self.fps == 0:
                                handle.flush()
        except BaseException as error:
            self.failure = error
            self.ready_event.set()
        finally:
            if rgb_recorder is not None:
                try:
                    rgb_recorder.close()
                except Exception as error:
                    if self.failure is None:
                        self.failure = error
            if depth_writer is not None:
                depth_writer.release()
            if self.show_preview and not self.embedded_preview and cv2 is not None:
                try:
                    cv2.destroyWindow(self.preview_title)
                except Exception:
                    pass
            quality_total = (
                0 if first_valid_position is None or last_valid_position is None
                else last_valid_position - first_valid_position + 1
            )
            self.summary = CameraSummary(
                total, valid_count, quality_total, first_time, last_time
            )
