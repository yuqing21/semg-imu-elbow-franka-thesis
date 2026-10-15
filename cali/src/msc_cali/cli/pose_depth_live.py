from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from msc_cali.cli.realsense_live import depth_to_rgb
from msc_cali.experiment_recording import RgbExperimentRecorder
from msc_cali.follow_execution import RemoteFollowExecutor
from msc_cali.pose_depth import (
    RIGHT_ARM_CONNECTIONS,
    RIGHT_ARM_JOINTS,
    DwellPointRecorder,
    JointObservation,
    PoseDepthTracker,
    joint_angle_deg,
    wrist_standoff_target_base,
)
from msc_cali.realsense import RealSenseConfig, RealSenseD435f


@dataclass(frozen=True)
class RenderedFrame:
    image: np.ndarray
    status: str


@dataclass(frozen=True)
class WorkerFailure:
    message: str


def _load_mediapipe() -> Any:
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is not installed. Run: .venv\\Scripts\\python.exe -m pip install mediapipe"
        ) from exc
    return mp


def _draw_observations(
    rgb: np.ndarray,
    depth_visual: np.ndarray,
    observations: dict[str, JointObservation],
) -> tuple[np.ndarray, np.ndarray]:
    rgb_image = Image.fromarray(rgb, mode="RGB")
    depth_image = Image.fromarray(depth_visual, mode="RGB")
    rgb_draw = ImageDraw.Draw(rgb_image)
    depth_draw = ImageDraw.Draw(depth_image)
    for first, second in RIGHT_ARM_CONNECTIONS:
        a, b = observations[first], observations[second]
        if a.valid and b.valid:
            rgb_draw.line((a.pixel_uv, b.pixel_uv), fill=(0, 255, 80), width=5)
            depth_draw.line((a.pixel_uv, b.pixel_uv), fill=(255, 255, 255), width=4)
    for name, observation in observations.items():
        u, v = observation.pixel_uv
        colour = (0, 255, 80) if observation.valid else (255, 70, 50)
        radius = 9
        for draw in (rgb_draw, depth_draw):
            draw.ellipse((u - radius, v - radius, u + radius, v + radius), outline=colour, width=4)
        short_name = name.replace("left_", "L-").replace("right_", "R-")
        if observation.valid and observation.depth is not None:
            label = f"{short_name} {observation.depth.depth_m:.2f}m"
        else:
            label = f"{short_name} {observation.reason}"
        rgb_draw.text((u + 12, v - 16), label, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(rgb_image), np.asarray(depth_image)


class PoseWorker(threading.Thread):
    def __init__(
        self,
        config: RealSenseConfig,
        model_path: Path,
        minimum_depth_m: float,
        maximum_depth_m: float,
        status_file: Path,
        calibration_file: Path,
        standoff_m: float,
        points_file: Path,
        dwell_seconds: float,
        stable_radius_m: float,
        rearm_distance_m: float,
        maximum_points: int,
        record_root: Path | None,
        follow_executor: RemoteFollowExecutor | None,
    ) -> None:
        super().__init__(name="pose-depth-worker", daemon=True)
        self.config = config
        self.model_path = model_path
        self.minimum_depth_m = minimum_depth_m
        self.maximum_depth_m = maximum_depth_m
        self.status_file = status_file
        self.calibration_file = calibration_file
        self.standoff_m = standoff_m
        self.points_file = points_file
        self.dwell_recorder = DwellPointRecorder(
            dwell_s=dwell_seconds,
            stable_radius_m=stable_radius_m,
            rearm_distance_m=rearm_distance_m,
            maximum_points=maximum_points,
        )
        self.point_records: list[dict[str, Any]] = []
        self.record_root = record_root
        self.follow_executor = follow_executor
        self.last_status_write_s = 0.0
        self.stop_event = threading.Event()
        self.frames: queue.Queue[RenderedFrame | WorkerFailure] = queue.Queue(maxsize=1)

    def publish(self, item: RenderedFrame | WorkerFailure) -> None:
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        try:
            self.frames.put_nowait(item)
        except queue.Full:
            pass

    def write_status(self, payload: dict[str, Any]) -> None:
        now_s = time.monotonic()
        if now_s - self.last_status_write_s < 0.5:
            return
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.status_file.with_suffix(self.status_file.suffix + ".tmp")
        temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(self.status_file)
        self.last_status_write_s = now_s

    def write_points(self, calibration_file: Path) -> None:
        payload = {
            "schema": "wrist-dwell-points/v1",
            "mode": "preview_only_no_robot_motion",
            "calibration_file": str(calibration_file.resolve()),
            "standoff_m": self.standoff_m,
            "dwell_s": self.dwell_recorder.dwell_s,
            "stable_radius_m": self.dwell_recorder.stable_radius_m,
            "rearm_distance_m": self.dwell_recorder.rearm_distance_m,
            "maximum_points": self.dwell_recorder.maximum_points,
            "recorded_count": len(self.point_records),
            "points": self.point_records,
        }
        self.points_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.points_file.with_suffix(self.points_file.suffix + ".tmp")
        temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(self.points_file)

    def run(self) -> None:
        recorder: RgbExperimentRecorder | None = None
        try:
            calibration = json.loads(self.calibration_file.read_text(encoding="utf-8"))
            transform_base_camera = np.asarray(
                calibration["O_T_C_row_major"], dtype=np.float64
            ).reshape((4, 4))
            self.write_points(self.calibration_file)
            mp = _load_mediapipe()
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path.resolve())),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.65,
                min_pose_presence_confidence=0.70,
                min_tracking_confidence=0.75,
                output_segmentation_masks=False,
            )
            tracker = PoseDepthTracker(
                minimum_visibility=0.70,
                minimum_presence=0.70,
                joint_indices=RIGHT_ARM_JOINTS,
            )
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
                with RealSenseD435f(self.config) as camera:
                    if self.record_root is not None:
                        recorder = RgbExperimentRecorder(
                            self.record_root,
                            self.config.color_width,
                            self.config.color_height,
                            self.config.fps,
                        )
                    previous_timestamp_ms = -1
                    while not self.stop_event.is_set():
                        frame = camera.capture()
                        timestamp_ms = max(previous_timestamp_ms + 1, int(time.monotonic() * 1000.0))
                        previous_timestamp_ms = timestamp_ms
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.rgb)
                        result = landmarker.detect_for_video(mp_image, timestamp_ms)
                        depth_visual = depth_to_rgb(
                            frame.depth_m,
                            self.minimum_depth_m,
                            self.maximum_depth_m,
                        )
                        if not result.pose_landmarks:
                            if recorder is not None:
                                recorder.write(frame.rgb, frame.host_timestamp_s, {
                                    "verdict": "NO_PERSON",
                                    "wrist_base_xyz_m": None,
                                    "follow": self.follow_executor.snapshot() if self.follow_executor else None,
                                })
                            combined = np.concatenate((frame.rgb, depth_visual), axis=1)
                            self.publish(RenderedFrame(combined, "NO PERSON: move the upper body into RGB view"))
                            self.write_status({
                                "schema": "pose-depth-layout/v1",
                                "timestamp_s": time.time(),
                                "verdict": "NO_PERSON",
                                "valid_joint_count": 0,
                                "joints": {},
                            })
                            continue
                        observations = tracker.process(
                            result.pose_landmarks[0],
                            frame.depth_m,
                            frame.intrinsics,
                            frame.host_timestamp_s,
                        )
                        annotated_rgb, annotated_depth = _draw_observations(frame.rgb, depth_visual, observations)
                        combined = np.concatenate((annotated_rgb, annotated_depth), axis=1)
                        valid_count = sum(item.valid for item in observations.values())
                        right_wrist_valid = observations["right_wrist"].valid
                        elbow_angle_deg = None
                        if valid_count == 3:
                            elbow_angle_deg = joint_angle_deg(
                                observations["right_shoulder"].filtered_camera_xyz_m,
                                observations["right_elbow"].filtered_camera_xyz_m,
                                observations["right_wrist"].filtered_camera_xyz_m,
                            )
                        verdict = "LAYOUT PASS" if valid_count == 3 else "LAYOUT NOT READY"
                        angle_text = f" | elbow angle: {elbow_angle_deg:.1f} deg" if elbow_angle_deg is not None else ""
                        target_base_xyz_m = None
                        target_text = ""
                        if right_wrist_valid:
                            wrist_camera_xyz_m = observations["right_wrist"].filtered_camera_xyz_m
                            target_base_xyz_m = wrist_standoff_target_base(
                                wrist_camera_xyz_m,
                                transform_base_camera,
                                self.standoff_m,
                            )
                            target_text = (
                                f" | SAFE TARGET O: [{target_base_xyz_m[0]:.3f}, "
                                f"{target_base_xyz_m[1]:.3f}, {target_base_xyz_m[2]:.3f}] m"
                            )
                        dwell = self.dwell_recorder.update(
                            observations["right_wrist"].filtered_camera_xyz_m
                            if valid_count == 3
                            else None,
                            frame.host_timestamp_s,
                        )
                        if dwell.captured_camera_xyz_m is not None:
                            captured_camera = dwell.captured_camera_xyz_m
                            captured_base = (
                                transform_base_camera[:3, :3] @ captured_camera
                                + transform_base_camera[:3, 3]
                            )
                            captured_target = wrist_standoff_target_base(
                                captured_camera, transform_base_camera, self.standoff_m
                            )
                            self.point_records.append({
                                "index": dwell.recorded_count,
                                "captured_at_s": time.time(),
                                "wrist_camera_xyz_m": captured_camera.tolist(),
                                "wrist_base_xyz_m": captured_base.tolist(),
                                "target_base_xyz_m": captured_target.tolist(),
                            })
                            self.write_points(self.calibration_file)
                            if self.follow_executor is not None:
                                self.follow_executor.submit(captured_base, time.time())
                        dwell_text = (
                            f" | DWELL {dwell.recorded_count}/{self.dwell_recorder.maximum_points}: "
                            f"{dwell.state} {min(dwell.hold_s, self.dwell_recorder.dwell_s):.1f}/"
                            f"{self.dwell_recorder.dwell_s:.1f}s"
                            + (
                                f" p95={dwell.spread_p95_m * 1000.0:.0f}mm"
                                if dwell.spread_p95_m is not None else ""
                            )
                        )
                        status = (
                            f"PREVIEW ONLY | {verdict} | RIGHT shoulder/elbow/wrist: "
                            f"{valid_count}/3{angle_text}{target_text}{dwell_text}"
                        )
                        self.publish(RenderedFrame(combined, status))
                        self.write_status({
                            "schema": "pose-depth-layout/v1",
                            "timestamp_s": time.time(),
                            "verdict": "PASS" if valid_count == 3 else "NOT_READY",
                            "valid_joint_count": valid_count,
                            "right_wrist_valid": right_wrist_valid,
                            "right_elbow_angle_deg": elbow_angle_deg,
                            "standoff_m": self.standoff_m,
                            "target_base_xyz_m": (
                                target_base_xyz_m.tolist() if target_base_xyz_m is not None else None
                            ),
                            "dwell_state": dwell.state,
                            "dwell_hold_s": dwell.hold_s,
                            "recorded_point_count": dwell.recorded_count,
                            "dwell_spread_p95_m": dwell.spread_p95_m,
                            "joints": {
                                name: {
                                    "valid": item.valid,
                                    "reason": item.reason,
                                    "pixel_uv": list(item.pixel_uv),
                                    "visibility": item.visibility,
                                    "presence": item.presence,
                                    "depth_m": item.depth.depth_m if item.depth is not None else None,
                                    "depth_valid_ratio": item.depth.valid_ratio if item.depth is not None else 0.0,
                                    "filtered_camera_xyz_m": (
                                        item.filtered_camera_xyz_m.tolist()
                                        if item.filtered_camera_xyz_m is not None
                                        else None
                                    ),
                                }
                                for name, item in observations.items()
                            },
                        })
                        if recorder is not None:
                            recorder.write(frame.rgb, frame.host_timestamp_s, {
                                "verdict": "PASS" if valid_count == 3 else "NOT_READY",
                                "right_wrist_valid": right_wrist_valid,
                                "wrist_base_xyz_m": (
                                    (
                                        transform_base_camera[:3, :3]
                                        @ observations["right_wrist"].filtered_camera_xyz_m
                                        + transform_base_camera[:3, 3]
                                    ).tolist()
                                    if right_wrist_valid else None
                                ),
                                "dwell_state": dwell.state,
                                "dwell_hold_s": dwell.hold_s,
                                "follow": self.follow_executor.snapshot() if self.follow_executor else None,
                            })
        except Exception as exc:
            self.publish(WorkerFailure(f"{type(exc).__name__}: {exc}"))
        finally:
            if recorder is not None:
                recorder.close()
            if self.follow_executor is not None:
                self.follow_executor.close()

    def stop(self) -> None:
        self.stop_event.set()


class PoseDepthViewer:
    def __init__(self, root: tk.Tk, worker: PoseWorker) -> None:
        self.root = root
        self.worker = worker
        self.closed = False
        self.photo: ImageTk.PhotoImage | None = None
        root.title("D435f shoulder-elbow-wrist depth check (left RGB | right aligned depth)")
        root.configure(background="#181818")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.close())
        self.image_label = tk.Label(root, background="#181818")
        self.image_label.pack(padx=8, pady=(8, 2))
        self.status = tk.StringVar(value="Starting D435f and MediaPipe Pose Landmarker Full...")
        tk.Label(
            root,
            textvariable=self.status,
            foreground="white",
            background="#181818",
            font=("Segoe UI", 12, "bold"),
        ).pack(fill="x", padx=10, pady=(2, 8))
        self.worker.start()
        root.after(30, self.refresh)

    def refresh(self) -> None:
        if self.closed:
            return
        newest: RenderedFrame | WorkerFailure | None = None
        while True:
            try:
                newest = self.worker.frames.get_nowait()
            except queue.Empty:
                break
        if isinstance(newest, WorkerFailure):
            self.status.set(f"ERROR: {newest.message}")
        elif newest is not None:
            image = Image.fromarray(newest.image, mode="RGB")
            maximum_width = max(960, self.root.winfo_screenwidth() - 80)
            maximum_height = max(540, self.root.winfo_screenheight() - 160)
            scale = min(maximum_width / image.width, maximum_height / image.height, 1.0)
            if scale < 1.0:
                image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.photo)
            self.status.set(newest.status)
        self.root.after(30, self.refresh)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.worker.stop()
        self.root.after(100, self._finish_close)

    def _finish_close(self) -> None:
        if self.worker.is_alive():
            self.root.after(100, self._finish_close)
            return
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Stable shoulder/elbow/wrist RGB-D layout check.")
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_full.task"))
    parser.add_argument("--serial", default="242322072812")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--min-depth-m", type=float, default=0.3)
    parser.add_argument("--max-depth-m", type=float, default=4.0)
    parser.add_argument("--status-file", type=Path, default=Path("outputs/pose_depth_status.json"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration_session_20260825_checkerboard01/calibration_result_final.json"),
    )
    parser.add_argument("--standoff-m", type=float, default=0.10)
    parser.add_argument("--points-file", type=Path, default=Path("outputs/wrist_dwell_points.json"))
    parser.add_argument("--dwell-seconds", type=float, default=5.0)
    parser.add_argument("--stable-radius-m", type=float, default=0.040)
    parser.add_argument("--rearm-distance-m", type=float, default=0.060)
    parser.add_argument("--maximum-points", type=int, default=5)
    parser.add_argument("--record-root", type=Path)
    parser.add_argument("--follow-dry-run", action="store_true")
    parser.add_argument("--execute-follow", action="store_true")
    parser.add_argument("--confirm", default="")
    parser.add_argument("--follow-standoff-m", type=float, default=0.15)
    parser.add_argument("--follow-max-speed-m-s", type=float, default=0.03)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"pose model not found: {args.model}")
    if not args.calibration.is_file():
        parser.error(f"calibration file not found: {args.calibration}")
    if args.standoff_m < 0.05:
        parser.error("--standoff-m must be at least 0.05 m")
    if args.execute_follow and args.confirm != "ENABLE_CARTESIAN_FOLLOW":
        parser.error("real following requires --confirm ENABLE_CARTESIAN_FOLLOW")
    if args.execute_follow and args.follow_dry_run:
        parser.error("choose either --follow-dry-run or --execute-follow")
    if not 0.10 <= args.follow_standoff_m <= 0.30:
        parser.error("--follow-standoff-m must lie in [0.10, 0.30] m")
    if not 0.0 < args.follow_max_speed_m_s <= 0.05:
        parser.error("--follow-max-speed-m-s must lie in (0, 0.05] m/s")
    config = RealSenseConfig(
        serial=args.serial,
        color_width=args.width,
        color_height=args.height,
        depth_width=args.width,
        depth_height=args.height,
        fps=args.fps,
        warmup_frames=15,
    )
    root = tk.Tk()
    follow_executor = None
    if args.follow_dry_run or args.execute_follow:
        action_log = (args.record_root or Path("outputs")) / "follow_actions.jsonl"
        follow_executor = RemoteFollowExecutor(
            action_log,
            standoff_m=args.follow_standoff_m,
            max_speed_m_s=args.follow_max_speed_m_s,
            execute=args.execute_follow,
        )
        follow_executor.start()
    PoseDepthViewer(
        root,
        PoseWorker(
            config,
            args.model,
            args.min_depth_m,
            args.max_depth_m,
            args.status_file,
            args.calibration,
            args.standoff_m,
            args.points_file,
            args.dwell_seconds,
            args.stable_radius_m,
            args.rearm_distance_m,
            args.maximum_points,
            args.record_root,
            follow_executor,
        ),
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
