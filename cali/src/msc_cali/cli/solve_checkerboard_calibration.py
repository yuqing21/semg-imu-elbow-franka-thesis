from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from msc_cali.hand_eye import solve_eye_to_hand


def _load_pose(path: Path) -> dict:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    base_ee = np.asarray(metadata["robot"]["O_T_EE_column_major"], dtype=np.float64).reshape(
        (4, 4), order="F"
    )
    camera_board = np.asarray(
        metadata["checkerboard"]["aggregate_C_T_board_row_major"], dtype=np.float64
    ).reshape((4, 4))
    arrays = np.load(path.parent / metadata["arrays_file"])
    return {
        "sample_id": str(metadata["sample_id"]),
        "base_ee": base_ee,
        "camera_board": camera_board,
        "corners_uv": np.median(arrays["corners_uv"], axis=0).astype(np.float32),
        "metadata": metadata,
    }


def _refine_intrinsics(records: list[dict]) -> dict:
    first = records[0]["metadata"]
    columns, rows = first["checkerboard"]["internal_corners"]
    square_size = float(first["checkerboard"]["square_size_m"])
    width, height = first["camera"]["resolution"]
    object_points = np.zeros((columns * rows, 3), dtype=np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(columns), np.arange(rows))
    object_points[:, 0] = grid_x.reshape(-1) * square_size
    object_points[:, 1] = grid_y.reshape(-1) * square_size
    intrinsics = first["camera"]["intrinsics"]
    camera_matrix = np.asarray(
        [[intrinsics["fx"], 0.0, intrinsics["cx"]],
         [0.0, intrinsics["fy"], intrinsics["cy"]],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rms, camera_matrix, distortion, rotation_vectors, translation_vectors = cv2.calibrateCamera(
        [object_points for _ in records],
        [record["corners_uv"] for record in records],
        (int(width), int(height)),
        camera_matrix,
        np.zeros(5, dtype=np.float64),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
    )
    for record, rotation_vector, translation_vector in zip(
        records, rotation_vectors, translation_vectors
    ):
        rotation, _ = cv2.Rodrigues(rotation_vector)
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = np.asarray(translation_vector).reshape(3)
        record["camera_board"] = transform
    return {
        "rms_reprojection_px": float(rms),
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coefficients": np.asarray(distortion).reshape(-1).tolist(),
        "image_size": [int(width), int(height)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Solve fixed-camera Franka/checkerboard calibration.")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-translation-p95-mm", type=float, default=20.0)
    parser.add_argument("--max-rotation-p95-deg", type=float, default=2.0)
    parser.add_argument("--exclude-sample", action="append", default=[])
    parser.add_argument("--refine-intrinsics", action="store_true")
    args = parser.parse_args()

    excluded = set(args.exclude_sample)
    all_records = [_load_pose(path) for path in sorted(args.session_dir.glob("p*/metadata.json"))]
    records = [record for record in all_records if record["sample_id"] not in excluded]
    if len(records) < 4:
        raise RuntimeError(f"only {len(records)} poses found")
    refined_intrinsics = _refine_intrinsics(records) if args.refine_intrinsics else None
    sample_ids = [record["sample_id"] for record in records]
    result = solve_eye_to_hand(
        np.stack([record["base_ee"] for record in records]),
        np.stack([record["camera_board"] for record in records]),
    )
    output = result.to_dict()
    quality = output["quality"]
    accepted = (
        quality["translation_p95_mm"] <= args.max_translation_p95_mm
        and quality["rotation_p95_deg"] <= args.max_rotation_p95_deg
    )
    quality["accepted"] = accepted
    quality["thresholds"] = {
        "max_translation_p95_mm": args.max_translation_p95_mm,
        "max_rotation_p95_deg": args.max_rotation_p95_deg,
    }
    output["schema"] = "franka-fixed-camera-checkerboard-calibration/v1"
    output["sample_ids"] = sample_ids
    output["excluded_sample_ids"] = sorted(excluded)
    output["refined_rgb_intrinsics"] = refined_intrinsics
    output["per_sample"] = [
        {
            "sample_id": sample_id,
            "translation_error_mm": float(translation_error * 1000.0),
            "rotation_error_deg": float(rotation_error),
        }
        for sample_id, translation_error, rotation_error in zip(
            sample_ids, result.translation_errors_m, result.rotation_errors_deg
        )
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(quality, indent=2))
    print(args.output.resolve())
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
