"""Formal RealSense ground-truth worker with three manually assigned red-marker IDs."""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from msc_cali.pose_depth import OneEuroVectorFilter, deproject_pixel, robust_depth_at
from msc_cali.realsense import RealSenseConfig, RealSenseD435f

from .blue_marker_tracker import (
    COLORS,
    DISPLAY_NAMES,
    MARKER_NAMES,
    ManualFlowKalmanTracker,
    marker_candidates,
    red_mask,
)
from .camera import (
    ArmGeometryValidator,
    CameraSummary,
    JOINT_INDICES,
    OneEuroScalarFilter,
    POINT_COLUMNS,
    arm_segment_directions,
    baseline_relative_flexion_angles_deg,
    depth_colormap_bgr,
    temporally_consistent_depth_m,
)


class RedMarkerDepthAngleWorker(threading.Thread):
    """Record shoulder/elbow/wrist 3-D points from three persistent manual IDs."""

    def __init__(
        self,
        output_path: Path,
        started_monotonic: float,
        _model_path: Path,
        fps: int = 30,
        serial: str | None = None,
        show_preview: bool = True,
    ) -> None:
        super().__init__(name="red-marker-depth-recorder", daemon=True)
        self.output_path = output_path
        self.depth_video_path = output_path.with_name("depth_video.mp4")
        self.started_monotonic = started_monotonic
        self.fps = fps
        self.serial = serial
        self.show_preview = show_preview
        self.preview_title = "Dataset recording | click RED shoulder elbow wrist"
        self.stop_event = threading.Event()
        self.recording_event = threading.Event()
        self.ready_event = threading.Event()
        self.markers_ready_event = threading.Event()
        self.zero_request_event = threading.Event()
        self.zero_ready_event = threading.Event()
        self.failure: BaseException | None = None
        self.baseline_shoulder_deg = 0.0
        self.baseline_elbow_deg = 0.0
        self.baseline_upper_direction = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        self.baseline_forearm_direction = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        self.latest_quality_reason = "camera_starting"
        self.latest_marker_sources: dict[str, str] = {}
        self.latest_candidate_count = 0
        # Read by the recorder GUI to show a live camera heartbeat.  A deque is
        # sufficient here: appends happen in this worker and snapshot reads in
        # the Tk thread are atomic under CPython.
        self.latest_frame_monotonic = 0.0
        self.recent_frame_monotonic: deque[float] = deque(maxlen=max(90, 4 * fps))
        self.summary = CameraSummary(0, 0, 0, None, None)

    def stop(self) -> None:
        self.stop_event.set()
        self.recording_event.set()

    def begin(self, started_monotonic: float) -> None:
        self.started_monotonic = started_monotonic
        self.recording_event.set()

    def request_zero_calibration(self) -> None:
        self.zero_ready_event.clear()
        self.zero_request_event.set()

    def run(self) -> None:  # pragma: no cover - hardware integration
        import cv2

        total = valid_count = 0
        first_valid_position: int | None = None
        last_valid_position: int | None = None
        first_time: float | None = None
        last_time: float | None = None
        depth_writer: Any | None = None
        clicks: list[tuple[int, int]] = []
        tracker = ManualFlowKalmanTracker(45.0, 45.0, 12, 52)
        point_filters = {name: OneEuroVectorFilter() for name in MARKER_NAMES}
        angle_filters = {name: OneEuroScalarFilter() for name in ("shoulder", "elbow")}
        validator = ArmGeometryValidator(maximum_step_m=0.15, maximum_length_change_ratio=0.30)
        zero_directions: deque[np.ndarray] = deque(maxlen=max(45, 4 * self.fps))
        zero_started: float | None = None

        def reset_selection() -> None:
            nonlocal zero_started, validator
            clicks.clear()
            tracker.reset()
            zero_started = None
            zero_directions.clear()
            self.zero_ready_event.clear()
            self.zero_request_event.clear()
            self.markers_ready_event.clear()
            validator = ArmGeometryValidator(
                maximum_step_m=0.15, maximum_length_change_ratio=0.30
            )
            for item in point_filters.values():
                item.reset()
            for item in angle_filters.values():
                item.reset()

        def mouse(event: int, x: int, y: int, _flags: int, _parameter: Any) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and tracker.positions is None and len(clicks) < 3:
                clicks.append((x, y))
                print(f"已选择 {DISPLAY_NAMES[MARKER_NAMES[len(clicks) - 1]]}: ({x}, {y})")
            elif event == cv2.EVENT_RBUTTONDOWN:
                reset_selection()
                print("已清除红点ID，请重新依次点击肩、肘、腕。")

        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            config = RealSenseConfig(serial=self.serial, fps=self.fps, warmup_frames=self.fps)
            if self.show_preview:
                cv2.namedWindow(self.preview_title, cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(self.preview_title, mouse)
            with self.output_path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                marker_columns = [
                    column
                    for name in MARKER_NAMES
                    for column in (f"{name}_u_px", f"{name}_v_px", f"{name}_source")
                ]
                writer.writerow([
                    "timestamp_s", "camera_timestamp_ms", "frame_number", "valid",
                    "quality_reason", "minimum_confidence", *marker_columns, *POINT_COLUMNS,
                    "depth_shoulder_flexion_anatomical_deg",
                    "depth_elbow_flexion_anatomical_deg",
                    "depth_shoulder_flexion_raw_deg", "depth_elbow_flexion_raw_deg",
                    "depth_shoulder_flexion_deg", "depth_elbow_flexion_deg",
                ])
                with RealSenseD435f(config) as camera:
                    while not self.stop_event.is_set():
                        frame = camera.capture()
                        received = time.monotonic()
                        self.latest_frame_monotonic = received
                        self.recent_frame_monotonic.append(received)
                        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                        mask = red_mask(bgr)
                        candidates = marker_candidates(
                            mask, minimum_area_px=20.0, maximum_area_px=3500.0,
                            minimum_circularity=0.08,
                        )
                        self.latest_candidate_count = len(candidates)
                        if tracker.positions is None and len(clicks) == 3:
                            tracker.initialize(clicks, candidates, bgr, 35.0)
                            self.markers_ready_event.set()
                            print(
                                "正式相机已锁定固定ID：shoulder / elbow / wrist；"
                                "请回到自然下垂零位后在终端按Enter。"
                            )
                        result = tracker.update(bgr, candidates)
                        positions = result.positions
                        sources = result.sources
                        raw: dict[str, np.ndarray] = {}
                        filtered: dict[str, np.ndarray] = {}
                        quality_reason = "marker_not_initialized"
                        prediction_only = positions is not None and any(
                            sources.get(name) == "predicted" for name in MARKER_NAMES
                        )
                        if positions is not None:
                            quality_reason = "marker_predicted" if prediction_only else "ok"
                        self.latest_marker_sources = dict(sources)
                        if positions is not None and not prediction_only:
                            for name, (u, v) in positions.items():
                                depth = robust_depth_at(frame.depth_m, u, v, radius_px=8)
                                if depth is None:
                                    quality_reason = f"{name}_no_depth"
                                    break
                                previous = validator.previous.get(f"right_{name}")
                                selected = temporally_consistent_depth_m(
                                    frame.depth_m, u, v, depth.depth_m,
                                    None if previous is None else float(previous[2]), radius_px=8,
                                )
                                if selected is None:
                                    quality_reason = f"{name}_depth_jump"
                                    break
                                raw[name] = deproject_pixel(u, v, selected, frame.intrinsics)
                            if len(raw) == 3:
                                named = {f"right_{name}": raw[name] for name in MARKER_NAMES}
                                reason = validator.check(named)
                                if reason in ("upper_arm_length_outlier", "forearm_length_outlier"):
                                    named = validator.repair_segment_lengths(
                                        named,
                                        {f"right_{name}": positions[name] for name in MARKER_NAMES},
                                        frame.intrinsics,
                                    )
                                    reason = validator.check(named)
                                if reason is None:
                                    validator.accept(named)
                                    raw = {name: named[f"right_{name}"] for name in MARKER_NAMES}
                                    filtered = {
                                        name: point_filters[name].update(raw[name], received)
                                        for name in MARKER_NAMES
                                    }
                                    quality_reason = "ok"
                                else:
                                    quality_reason = reason
                        valid = len(filtered) == 3
                        shoulder_raw = elbow_raw = shoulder = elbow = float("nan")
                        if self.zero_request_event.is_set() and zero_started is None:
                            # Start the calibration window immediately. Valid samples
                            # are accumulated within it instead of requiring an exact
                            # 30-fps processing rate from three object-ID trackers.
                            zero_started = received
                            zero_directions.clear()
                        if valid:
                            upper, forearm = arm_segment_directions({
                                "right_shoulder": filtered["shoulder"],
                                "right_elbow": filtered["elbow"],
                                "right_wrist": filtered["wrist"],
                            })
                            if zero_started is not None and not self.zero_ready_event.is_set():
                                zero_directions.append(np.concatenate((upper, forearm)))
                                if received - zero_started >= 3.0 and len(zero_directions) >= 12:
                                    medians = np.median(np.asarray(zero_directions), axis=0)
                                    self.baseline_upper_direction = medians[:3]
                                    self.baseline_forearm_direction = medians[3:]
                                    self.zero_ready_event.set()
                                    print("红点相机零位已锁定；肩肘角从0°开始。")
                            if self.zero_ready_event.is_set():
                                shoulder_raw, elbow_raw = baseline_relative_flexion_angles_deg(
                                    {
                                        "right_shoulder": filtered["shoulder"],
                                        "right_elbow": filtered["elbow"],
                                        "right_wrist": filtered["wrist"],
                                    },
                                    self.baseline_upper_direction,
                                    self.baseline_forearm_direction,
                                )
                                shoulder = angle_filters["shoulder"].update(shoulder_raw, received)
                                elbow = angle_filters["elbow"].update(elbow_raw, received)
                        if (
                            zero_started is not None
                            and not self.zero_ready_event.is_set()
                            and received - zero_started >= 10.0
                        ):
                            raise RuntimeError(
                                "红点相机置零超时："
                                f"有效帧={len(zero_directions)}，最近状态={quality_reason}，"
                                f"红点候选={len(candidates)}，来源={sources}"
                            )
                        self.latest_quality_reason = quality_reason

                        recording = self.recording_event.is_set()
                        depth_preview = depth_colormap_bgr(cv2, frame.depth_m)
                        if positions is not None:
                            line_color = (0, 165, 255) if prediction_only else (0, 220, 0)
                            cv2.line(depth_preview, positions["shoulder"], positions["elbow"], line_color, 3)
                            cv2.line(depth_preview, positions["elbow"], positions["wrist"], line_color, 3)
                            for name, pixel in positions.items():
                                cv2.circle(depth_preview, pixel, 6, COLORS[name], -1)
                        status = (
                            "CLICK RED: SHOULDER -> ELBOW -> WRIST" if tracker.positions is None
                            else "ZERO READY" if self.zero_ready_event.is_set()
                            else "ID LOCKED - arm down, press Enter in terminal"
                        )
                        cv2.putText(depth_preview, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.58, (0, 220, 0) if valid else (0, 200, 255), 2)
                        angle_text = (
                            "Shoulder: -- | Elbow: --" if not valid or not self.zero_ready_event.is_set()
                            else f"Shoulder: {shoulder:5.1f} deg | Elbow: {elbow:5.1f} deg"
                        )
                        cv2.putText(depth_preview, angle_text, (12, 56), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65, (0, 220, 0) if valid else (0, 0, 255), 2)

                        # RGB is previewed only to support precise clicking. The saved
                        # experiment video remains the aligned depth colormap requested.
                        if self.show_preview:
                            display = bgr.copy()
                            # 全局候选只在初始化前显示。三个身份锁定后，界面只画
                            # shoulder/elbow/wrist，避免把背景红物体误解为已选目标。
                            if tracker.positions is None:
                                for candidate in candidates:
                                    cv2.circle(display, candidate.center_uv, 5, (255, 120, 0), 1)
                            if tracker.positions is None:
                                for index, click in enumerate(clicks):
                                    cv2.circle(display, click, 10, COLORS[MARKER_NAMES[index]], 2)
                            elif positions is not None:
                                color = (0, 165, 255) if prediction_only else (0, 220, 0)
                                cv2.line(display, positions["shoulder"], positions["elbow"], color, 3)
                                cv2.line(display, positions["elbow"], positions["wrist"], color, 3)
                                for name, pixel in positions.items():
                                    cv2.circle(display, pixel, 6, COLORS[name], -1)
                            cv2.putText(display, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.58, (0, 220, 0) if valid else (0, 200, 255), 2)
                            cv2.putText(
                                display,
                                f"quality={quality_reason} candidates={len(candidates)}",
                                (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                                (0, 220, 0) if valid else (0, 0, 255), 2,
                            )
                            cv2.imshow(self.preview_title, display)
                            key = cv2.waitKey(1) & 0xFF
                            if key == ord("c"):
                                reset_selection()
                                print("已清除红点ID，请重新点击。")
                        self.ready_event.set()

                        if not recording:
                            continue
                        timestamp_s = received - self.started_monotonic
                        first_time = timestamp_s if first_time is None else first_time
                        last_time = timestamp_s
                        total += 1
                        if valid and self.zero_ready_event.is_set():
                            valid_count += 1
                            first_valid_position = total if first_valid_position is None else first_valid_position
                            last_valid_position = total
                        if depth_writer is None:
                            height, width = frame.depth_m.shape
                            depth_writer = cv2.VideoWriter(
                                str(self.depth_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                float(self.fps), (width, height),
                            )
                            if not depth_writer.isOpened():
                                raise RuntimeError(f"无法创建深度视频：{self.depth_video_path}")
                        depth_writer.write(depth_preview)
                        point_values: dict[str, list[float]] = {
                            f"right_{name}": value.tolist() for name, value in filtered.items()
                        }
                        values: list[object] = []
                        for name in JOINT_INDICES:
                            values.extend(point_values.get(name, ["", "", ""]))
                        marker_values: list[object] = []
                        for name in MARKER_NAMES:
                            pixel = positions.get(name) if positions is not None else None
                            marker_values.extend((
                                "" if pixel is None else pixel[0],
                                "" if pixel is None else pixel[1],
                                sources.get(name, ""),
                            ))
                        output_valid = valid and self.zero_ready_event.is_set()
                        writer.writerow([
                            f"{timestamp_s:.6f}", f"{frame.camera_timestamp_ms:.3f}",
                            frame.frame_number, int(output_valid),
                            quality_reason if not output_valid else "ok", 1.0 if output_valid else 0.0,
                            *marker_values, *values,
                            "" if not output_valid else f"{shoulder_raw:.8f}",
                            "" if not output_valid else f"{elbow_raw:.8f}",
                            "" if not output_valid else f"{shoulder_raw:.8f}",
                            "" if not output_valid else f"{elbow_raw:.8f}",
                            "" if not output_valid else f"{shoulder:.8f}",
                            "" if not output_valid else f"{elbow:.8f}",
                        ])
                        if total % self.fps == 0:
                            handle.flush()
        except BaseException as error:
            self.failure = error
            self.ready_event.set()
        finally:
            tracker.close()
            if depth_writer is not None:
                depth_writer.release()
            if self.show_preview:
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
