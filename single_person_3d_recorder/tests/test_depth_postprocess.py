from __future__ import annotations

import csv
from pathlib import Path

from single_person_3d_recorder.depth_postprocess import (
    ANGLE_COLUMNS,
    POINT_COLUMNS,
    interpolate_short_depth_gaps,
)


def _write(path: Path, times: list[float], valid: list[bool]) -> None:
    fields = [
        "timestamp_s", "valid", "quality_reason", "minimum_confidence",
        "shoulder_source", "elbow_source", "wrist_source",
        *POINT_COLUMNS, *ANGLE_COLUMNS,
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for timestamp, is_valid in zip(times, valid, strict=True):
            row = {
                "timestamp_s": str(timestamp), "valid": "1" if is_valid else "0",
                "quality_reason": "ok" if is_valid else "marker_predicted",
                "minimum_confidence": "1" if is_valid else "0",
            }
            if is_valid:
                for column in (*POINT_COLUMNS, *ANGLE_COLUMNS):
                    row[column] = str(timestamp * 10.0)
            writer.writerow(row)


def test_short_bounded_gap_uses_original_timestamp(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    processed = tmp_path / "processed.csv"
    _write(raw, [0.0, 0.033, 0.066], [True, False, True])
    summary = interpolate_short_depth_gaps(raw, processed, 0.10)
    with processed.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[1]["timestamp_s"] == "0.033"
    assert rows[1]["valid"] == "1"
    assert rows[1]["quality_reason"] == "interpolated_short_gap"
    assert float(rows[1]["right_wrist_x_m"]) == 0.33
    assert summary["interpolated_samples"] == 1


def test_long_or_unbounded_gap_stays_invalid(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    processed = tmp_path / "processed.csv"
    _write(raw, [0.0, 0.05, 0.15, 0.20], [False, True, False, True])
    summary = interpolate_short_depth_gaps(raw, processed, 0.10)
    with processed.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["valid"] == "0"
    assert rows[2]["valid"] == "0"
    assert summary["interpolated_samples"] == 0
