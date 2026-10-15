"""GPU YOLO26 Pose preview for aligned RealSense RGB-D frames."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from msc_cali.pose_depth import OneEuroVectorFilter, deproject_pixel, robust_depth_at
from msc_cali.realsense import RealSenseConfig, RealSenseD435f
from .kalman_arm import KalmanArmTracker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "Ultralytics"))
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n-pose.pt"
RIGHT_ARM = {"shoulder": 0, "elbow": 1, "wrist": 2}


def main() -> None:  # pragma: no cover - hardware UI
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用；YOLO Pose要求RTX GPU运行")
    model = YOLO(str(MODEL_PATH))
    tracker = KalmanArmTracker(minimum_confidence=0.20, maximum_prediction_frames=6)
    depth_filters = {name: OneEuroVectorFilter(min_cutoff_hz=1.0, beta=0.025) for name in RIGHT_ARM}
    condition = threading.Condition()
    stop = threading.Event()
    latest_input: list[object | None] = [None]
    latest_output: list[dict[str, object]] = [{
        "points": np.full((3, 2), np.nan), "measured": np.zeros(3, bool),
        "valid": np.zeros(3, bool), "xyz": {}, "fps": 0.0,
    }]

    def inference_loop() -> None:
        previous = time.monotonic()
        pose_fps = 0.0
        # Warm up CUDA once so the first visible skeleton does not stall the UI.
        model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=320, device=0, half=True, verbose=False)
        while not stop.is_set():
            with condition:
                condition.wait_for(lambda: latest_input[0] is not None or stop.is_set(), 0.1)
                if stop.is_set():
                    return
                frame = latest_input[0]
                latest_input[0] = None
            bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
            prediction = model.predict(
                bgr, imgsz=320, device=0, half=True, conf=0.25, iou=0.65,
                max_det=4, verbose=False,
            )[0]
            if prediction.keypoints is None:
                keypoints = np.empty((0, 17, 3))
                boxes = np.empty((0, 4))
            else:
                keypoints = prediction.keypoints.data.detach().cpu().numpy()
                boxes = prediction.boxes.xywh.detach().cpu().numpy()
            now = time.monotonic()
            stable = tracker.update(keypoints, now)
            xyz: dict[str, np.ndarray] = {}
            for name, index in RIGHT_ARM.items():
                if not stable.valid[index]:
                    continue
                u, v = np.rint(stable.points[index]).astype(int)
                depth = robust_depth_at(frame.depth_m, int(u), int(v), radius_px=8)
                if depth is not None:
                    raw = deproject_pixel(u, v, depth.depth_m, frame.intrinsics)
                    # Held 2-D joints retain the last filtered 3-D point too.
                    xyz[name] = depth_filters[name].update(raw, now)
            instant = 1.0 / max(now - previous, 1e-6)
            pose_fps = instant if pose_fps == 0.0 else 0.85 * pose_fps + 0.15 * instant
            previous = now
            with condition:
                latest_output[0] = {
                    "points": stable.points, "measured": stable.measured,
                    "valid": stable.valid, "xyz": xyz, "fps": pose_fps,
                }

    worker = threading.Thread(target=inference_loop, name="yolo26-pose-gpu", daemon=True)
    worker.start()
    title = "RealSense + YOLO26 Right Arm + Kalman | ESC"
    display_fps = 0.0
    previous_display = time.monotonic()
    try:
        with RealSenseD435f(RealSenseConfig(fps=60, warmup_frames=30)) as camera:
            while True:
                frame = camera.capture()
                bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                with condition:
                    latest_input[0] = frame
                    output = latest_output[0]
                    condition.notify()
                points = output["points"]
                measured = output["measured"]
                valid = output["valid"]
                for first, second in ((0, 1), (1, 2)):
                    if valid[first] and valid[second]:
                        cv2.line(bgr, tuple(np.rint(points[first]).astype(int)),
                                 tuple(np.rint(points[second]).astype(int)), (0, 220, 0), 4)
                for index in range(3):
                    if valid[index]:
                        color = (0, 220, 0) if measured[index] else (0, 200, 255)
                        cv2.circle(bgr, tuple(np.rint(points[index]).astype(int)), 5, color, -1)
                xyz = output["xyz"]
                for name, index in RIGHT_ARM.items():
                    if name in xyz and valid[index]:
                        pixel = tuple(np.rint(points[index]).astype(int))
                        cv2.putText(bgr, f"{name} z={xyz[name][2]:.2f}m",
                                    (pixel[0] + 6, pixel[1] - 7),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                now = time.monotonic()
                instant = 1.0 / max(now - previous_display, 1e-6)
                display_fps = instant if display_fps == 0.0 else 0.9 * display_fps + 0.1 * instant
                previous_display = now
                predicted_count = int(np.sum((~measured) & valid))
                cv2.putText(
                    bgr, f"Camera {display_fps:.1f} | YOLO26 GPU {output['fps']:.1f} FPS | predicted {predicted_count}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 0), 2,
                )
                cv2.imshow(title, bgr)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        stop.set()
        with condition:
            condition.notify_all()
        worker.join(3.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
