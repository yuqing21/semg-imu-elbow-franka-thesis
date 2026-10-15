from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from msc_cali.hand_eye import invert_transform, rotation_angle_deg


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a fixed-camera calibration on held-out poses.")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-translation-p95-mm", type=float, default=25.0)
    parser.add_argument("--max-rotation-p95-deg", type=float, default=2.5)
    args = parser.parse_args()

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    base_camera = np.asarray(calibration["O_T_C_row_major"], dtype=float).reshape((4, 4))
    ee_board = np.asarray(calibration["EE_T_board_row_major"], dtype=float).reshape((4, 4))
    records: list[dict] = []
    for path in sorted(args.session_dir.glob("v*/metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        base_ee = np.asarray(metadata["robot"]["O_T_EE_column_major"], dtype=float).reshape(
            (4, 4), order="F"
        )
        observed = np.asarray(
            metadata["checkerboard"]["aggregate_C_T_board_row_major"], dtype=float
        ).reshape((4, 4))
        predicted = invert_transform(base_camera) @ base_ee @ ee_board
        delta = invert_transform(observed) @ predicted
        records.append(
            {
                "sample_id": metadata["sample_id"],
                "translation_error_mm": float(np.linalg.norm(delta[:3, 3]) * 1000.0),
                "rotation_error_deg": rotation_angle_deg(delta[:3, :3]),
            }
        )
    if not records:
        raise RuntimeError("no v*/metadata.json validation poses found")
    translation = np.asarray([item["translation_error_mm"] for item in records])
    rotation = np.asarray([item["rotation_error_deg"] for item in records])
    quality = {
        "sample_count": len(records),
        "translation_rmse_mm": float(np.sqrt(np.mean(translation**2))),
        "translation_p95_mm": float(np.percentile(translation, 95)),
        "translation_max_mm": float(np.max(translation)),
        "rotation_rmse_deg": float(np.sqrt(np.mean(rotation**2))),
        "rotation_p95_deg": float(np.percentile(rotation, 95)),
        "rotation_max_deg": float(np.max(rotation)),
    }
    quality["accepted"] = bool(
        len(records) >= 3
        and quality["translation_p95_mm"] <= args.max_translation_p95_mm
        and quality["rotation_p95_deg"] <= args.max_rotation_p95_deg
    )
    quality["thresholds"] = {
        "minimum_sample_count": 3,
        "max_translation_p95_mm": args.max_translation_p95_mm,
        "max_rotation_p95_deg": args.max_rotation_p95_deg,
    }
    output = {
        "schema": "franka-fixed-camera-checkerboard-validation/v1",
        "calibration_file": str(args.calibration.resolve()),
        "quality": quality,
        "per_sample": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0 if quality["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
