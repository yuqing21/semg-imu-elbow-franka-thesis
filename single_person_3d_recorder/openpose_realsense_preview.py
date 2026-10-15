"""RealSense RGB-D preview using the OpenPose BODY_25 network."""

from __future__ import annotations

import time
import threading
from pathlib import Path

import cv2
import numpy as np

from msc_cali.pose_depth import OneEuroVectorFilter, deproject_pixel, robust_depth_at
from msc_cali.realsense import RealSenseConfig, RealSenseD435f
from multimodal_dataset_recorder.openpose_tracking import StableOpenPoseSelector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENPOSE_ROOT = PROJECT_ROOT / "third_party" / "openpose" / "v1.7.0" / "openpose"
PROTOTXT = OPENPOSE_ROOT / "models" / "pose" / "body_25" / "pose_deploy.prototxt"
WEIGHTS = OPENPOSE_ROOT / "models" / "pose" / "body_25" / "pose_iter_584000.caffemodel"
BODY_PARTS = ("LShoulder", "RShoulder", "RElbow", "RWrist", "LHip", "RHip")
BODY25_INDICES = (5, 2, 3, 4, 12, 9)


def _infer(net: cv2.dnn.Net, bgr: np.ndarray, input_height: int = 192) -> np.ndarray:
    height, width = bgr.shape[:2]
    input_width = max(16, int(round((input_height * width / height) / 16.0)) * 16)
    blob = cv2.dnn.blobFromImage(
        bgr, 1.0 / 255.0, (input_width, input_height), (0, 0, 0), swapRB=False,
        crop=False,
    )
    net.setInput(blob)
    output = net.forward()
    people = np.zeros((1, 25, 3), dtype=np.float64)
    for index in BODY25_INDICES:
        heatmap = output[0, index]
        _, confidence, _, location = cv2.minMaxLoc(heatmap)
        people[0, index] = (
            location[0] * width / heatmap.shape[1],
            location[1] * height / heatmap.shape[0],
            confidence,
        )
    return people


def main() -> None:  # pragma: no cover - hardware UI
    if not PROTOTXT.is_file() or not WEIGHTS.is_file():
        raise FileNotFoundError("OpenPose BODY_25 model is not installed")
    net = cv2.dnn.readNetFromCaffe(str(PROTOTXT), str(WEIGHTS))
    stabilizer = StableOpenPoseSelector(
        minimum_confidence=0.18, maximum_jump_px=110.0, median_window=5,
        relock_after_frames=8,
    )
    filters = {name: OneEuroVectorFilter(min_cutoff_hz=1.0, beta=0.025) for name in BODY_PARTS}
    title = "RealSense + OpenPose BODY_25 | ESC to close"
    condition = threading.Condition()
    stop = threading.Event()
    latest_input: list[object | None] = [None]
    latest_output: list[object] = [{"pixels": {}, "xyz": {}, "reason": "WARMING_UP", "fps": 0.0}]

    def inference_loop() -> None:
        previous = time.monotonic()
        inference_fps = 0.0
        while not stop.is_set():
            with condition:
                condition.wait_for(lambda: latest_input[0] is not None or stop.is_set(), 0.1)
                if stop.is_set():
                    return
                frame_for_pose = latest_input[0]
                latest_input[0] = None
            bgr_for_pose = cv2.cvtColor(frame_for_pose.rgb, cv2.COLOR_RGB2BGR)
            result = stabilizer.update(_infer(net, bgr_for_pose, input_height=192))
            now = time.monotonic()
            pixels: dict[str, tuple[int, int]] = {}
            xyz: dict[str, np.ndarray] = {}
            if result.valid:
                for row, name in enumerate(BODY_PARTS):
                    u, v = np.rint(result.points[row]).astype(int)
                    pixels[name] = (int(u), int(v))
                    depth = robust_depth_at(frame_for_pose.depth_m, int(u), int(v), radius_px=8)
                    if depth is not None:
                        point = deproject_pixel(u, v, depth.depth_m, frame_for_pose.intrinsics)
                        xyz[name] = filters[name].update(point, now)
            instant = 1.0 / max(now - previous, 1e-6)
            inference_fps = instant if inference_fps == 0.0 else 0.8 * inference_fps + 0.2 * instant
            previous = now
            with condition:
                latest_output[0] = {
                    "pixels": pixels, "xyz": xyz, "reason": result.reason,
                    "fps": inference_fps,
                }

    worker = threading.Thread(target=inference_loop, name="openpose-inference", daemon=True)
    worker.start()
    last_display = time.monotonic()
    display_fps = 0.0
    try:
        with RealSenseD435f(RealSenseConfig(fps=60, warmup_frames=30)) as camera:
            while True:
                frame = camera.capture()
                now = time.monotonic()
                bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                with condition:
                    # Latest-frame policy: replace an unprocessed frame instead of
                    # building latency while inference is slower than the camera.
                    latest_input[0] = frame
                    output = latest_output[0]
                    condition.notify()
                pixels = output["pixels"]
                xyz = output["xyz"]
                valid_arm = all(name in xyz for name in ("RShoulder", "RElbow", "RWrist"))
                color = (0, 220, 0) if valid_arm else (0, 0, 255)
                if all(name in pixels for name in ("RShoulder", "RElbow", "RWrist")):
                    cv2.line(bgr, pixels["RShoulder"], pixels["RElbow"], color, 3)
                    cv2.line(bgr, pixels["RElbow"], pixels["RWrist"], color, 3)
                    for name in ("RShoulder", "RElbow", "RWrist"):
                        cv2.circle(bgr, pixels[name], 7, color, -1)
                        if name in xyz:
                            cv2.putText(
                                bgr, f"{name} z={xyz[name][2]:.2f}m",
                                (pixels[name][0] + 8, pixels[name][1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                            )
                instant = 1.0 / max(now - last_display, 1e-6)
                display_fps = instant if display_fps == 0.0 else 0.9 * display_fps + 0.1 * instant
                last_display = now
                status = "STABLE RGB-D" if valid_arm else str(output["reason"]).upper()
                cv2.putText(
                    bgr,
                    f"Camera {display_fps:.1f} FPS | Pose {output['fps']:.1f} FPS | {status}",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2,
                )
                cv2.imshow(title, bgr)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        stop.set()
        with condition:
            condition.notify_all()
        worker.join(2.0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
