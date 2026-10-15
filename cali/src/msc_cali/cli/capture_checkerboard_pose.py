from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from msc_cali.checkerboard import (
    CheckerboardConfig,
    detect_checkerboard_pose,
    draw_checkerboard_detection,
)
from msc_cali.cli.capture_calibration_pose import read_franka_state, validate_stationary
from msc_cali.realsense import RealSenseConfig, RealSenseD435f
from msc_cali.robot_state import average_transforms, rotation_difference_rad


def robust_average_transforms(transforms: np.ndarray) -> np.ndarray:
    transforms = np.asarray(transforms, dtype=np.float64)
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4) or len(transforms) == 0:
        raise ValueError("transforms must have shape (n, 4, 4)")
    u, _, vt = np.linalg.svd(np.sum(transforms[:, :3, :3], axis=0))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = np.median(transforms[:, :3, 3], axis=0)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture one stationary Franka/checkerboard pose.")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ssh-host", default="liuy@100.68.210.77")
    parser.add_argument("--state-command", default="/home/liuy/msc_thesis/bin/robot_state_once 172.16.0.2")
    parser.add_argument("--serial", default="242322072812")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=15)
    parser.add_argument("--columns", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square-size-m", type=float, default=0.024)
    parser.add_argument("--maximum-joint-speed-rad-s", type=float, default=0.01)
    parser.add_argument("--maximum-drift-m", type=float, default=0.002)
    parser.add_argument("--maximum-drift-deg", type=float, default=0.5)
    parser.add_argument("--maximum-reprojection-p95-px", type=float, default=1.0)
    parser.add_argument("--maximum-board-translation-p95-m", type=float, default=0.004)
    parser.add_argument("--maximum-board-rotation-p95-deg", type=float, default=1.0)
    parser.add_argument("--minimum-margin-px", type=float, default=20.0)
    args = parser.parse_args()
    if args.frames < 10:
        parser.error("--frames must be at least 10")
    board_config = CheckerboardConfig(args.columns, args.rows, args.square_size_m)
    output_dir = args.output_dir / args.sample_id
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"sample directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    state_before = read_franka_state(args.ssh_host, args.state_command, timeout_s=10.0)
    validate_stationary(state_before, args.maximum_joint_speed_rad_s)
    camera_config = RealSenseConfig(
        serial=args.serial,
        color_width=args.width,
        color_height=args.height,
        depth_width=args.width,
        depth_height=args.height,
        fps=args.fps,
        warmup_frames=args.warmup_frames,
    )
    rgb_frames: list[np.ndarray] = []
    depth_frames: list[np.ndarray] = []
    detections = []
    host_timestamps: list[float] = []
    camera_timestamps: list[float] = []
    frame_numbers: list[int] = []
    with RealSenseD435f(camera_config) as camera:
        device = camera.device_info
        for _ in range(args.frames):
            frame = camera.capture()
            detection = detect_checkerboard_pose(frame.rgb, frame.intrinsics, board_config)
            rgb_frames.append(frame.rgb)
            depth_frames.append(frame.depth_m)
            detections.append(detection)
            host_timestamps.append(frame.host_timestamp_s)
            camera_timestamps.append(frame.camera_timestamp_ms)
            frame_numbers.append(frame.frame_number)
        intrinsics = frame.intrinsics

    state_after = read_franka_state(args.ssh_host, args.state_command, timeout_s=10.0)
    validate_stationary(state_after, args.maximum_joint_speed_rad_s)
    transform_base_ee = average_transforms(
        state_before.transform_base_ee, state_after.transform_base_ee
    )
    translation_drift_m = float(
        np.linalg.norm(state_after.transform_base_ee[:3, 3] - state_before.transform_base_ee[:3, 3])
    )
    rotation_drift_deg = float(
        np.degrees(rotation_difference_rad(state_before.transform_base_ee, state_after.transform_base_ee))
    )
    if translation_drift_m > args.maximum_drift_m:
        raise RuntimeError(f"Franka translated {translation_drift_m:.6f} m during capture")
    if rotation_drift_deg > args.maximum_drift_deg:
        raise RuntimeError(f"Franka rotated {rotation_drift_deg:.4f} deg during capture")

    board_transforms = np.stack([item.transform_camera_board for item in detections])
    aggregate_board = robust_average_transforms(board_transforms)
    board_translation_deviation_m = np.linalg.norm(
        board_transforms[:, :3, 3] - aggregate_board[:3, 3], axis=1
    )
    board_rotation_deviation_deg = np.asarray(
        [np.degrees(rotation_difference_rad(aggregate_board, item)) for item in board_transforms]
    )
    reprojection_rmse_px = np.asarray([item.reprojection_rmse_px for item in detections])
    minimum_margin_px = float(min(item.minimum_margin_px for item in detections))
    translation_p95_m = float(np.percentile(board_translation_deviation_m, 95))
    rotation_p95_deg = float(np.percentile(board_rotation_deviation_deg, 95))
    reprojection_p95_px = float(np.percentile(reprojection_rmse_px, 95))
    if minimum_margin_px < args.minimum_margin_px:
        raise RuntimeError(
            f"checkerboard margin {minimum_margin_px:.1f}px is below {args.minimum_margin_px:.1f}px"
        )
    if reprojection_p95_px > args.maximum_reprojection_p95_px:
        raise RuntimeError(
            f"checkerboard reprojection p95 {reprojection_p95_px:.3f}px exceeds "
            f"{args.maximum_reprojection_p95_px:.3f}px"
        )
    if translation_p95_m > args.maximum_board_translation_p95_m:
        raise RuntimeError(
            f"checkerboard translation p95 {translation_p95_m:.6f}m exceeds "
            f"{args.maximum_board_translation_p95_m:.6f}m"
        )
    if rotation_p95_deg > args.maximum_board_rotation_p95_deg:
        raise RuntimeError(
            f"checkerboard rotation p95 {rotation_p95_deg:.4f}deg exceeds "
            f"{args.maximum_board_rotation_p95_deg:.4f}deg"
        )

    median_rgb = np.median(np.stack(rgb_frames), axis=0).astype(np.uint8)
    median_depth = np.median(np.stack(depth_frames), axis=0).astype(np.float32)
    median_detection = detect_checkerboard_pose(median_rgb, intrinsics, board_config)
    preview = draw_checkerboard_detection(median_rgb, median_detection, board_config)
    arrays_path = output_dir / "frames.npz"
    np.savez_compressed(
        arrays_path,
        rgb=np.stack(rgb_frames),
        depth_m=np.stack(depth_frames),
        host_timestamp_s=np.asarray(host_timestamps),
        camera_timestamp_ms=np.asarray(camera_timestamps),
        frame_number=np.asarray(frame_numbers),
        corners_uv=np.stack([item.corners_uv for item in detections]),
        C_T_board=board_transforms,
        aggregate_C_T_board=aggregate_board,
    )
    preview_path = output_dir / "preview_checkerboard.png"
    Image.fromarray(preview).save(preview_path)
    metadata = {
        "schema": "franka-checkerboard-calibration-pose/v1",
        "sample_id": args.sample_id,
        "created_at_s": time.time(),
        "camera": {
            "device": device.to_dict(),
            "resolution": [args.width, args.height],
            "fps": args.fps,
            "intrinsics": {
                "fx": intrinsics.fx,
                "fy": intrinsics.fy,
                "cx": intrinsics.cx,
                "cy": intrinsics.cy,
                "distortion_assumption": "factory pinhole; OpenCV distortion coefficients set to zero",
            },
        },
        "checkerboard": {
            "squares": [args.columns + 1, args.rows + 1],
            "internal_corners": [args.columns, args.rows],
            "square_size_m": args.square_size_m,
            "aggregate_C_T_board_row_major": aggregate_board.reshape(16).tolist(),
            "reprojection_rmse_p95_px": reprojection_p95_px,
            "translation_p95_m": translation_p95_m,
            "rotation_p95_deg": rotation_p95_deg,
            "minimum_margin_px": minimum_margin_px,
            "per_frame": [item.to_dict() for item in detections],
        },
        "robot": {
            "state_before": state_before.to_dict(),
            "state_after": state_after.to_dict(),
            "O_T_EE_column_major": transform_base_ee.reshape(16, order="F").tolist(),
            "translation_drift_m": translation_drift_m,
            "rotation_drift_deg": rotation_drift_deg,
        },
        "arrays_file": arrays_path.name,
        "preview_file": preview_path.name,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "sample_id": args.sample_id,
                "board_distance_m": float(aggregate_board[2, 3]),
                "reprojection_p95_px": reprojection_p95_px,
                "board_translation_p95_mm": translation_p95_m * 1000.0,
                "board_rotation_p95_deg": rotation_p95_deg,
                "minimum_margin_px": minimum_margin_px,
                "robot_translation_drift_mm": translation_drift_m * 1000.0,
                "robot_rotation_drift_deg": rotation_drift_deg,
                "metadata": str(metadata_path.resolve()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
