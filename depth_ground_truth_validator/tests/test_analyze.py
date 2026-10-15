from __future__ import annotations

import csv
from pathlib import Path

from depth_ground_truth_validator.analyze import analyze_session
from depth_ground_truth_validator.protocol import ACTIONS


def _write_rows(path: Path, invalid: set[int] | None = None) -> None:
    invalid = invalid or set()
    fieldnames = [
        "timestamp_s", "valid", "quality_reason",
        "right_wrist_x_m", "right_wrist_y_m", "right_wrist_z_m",
        "depth_shoulder_flexion_deg", "depth_elbow_flexion_deg",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(250):
            writer.writerow({
                "timestamp_s": index / 10,
                "valid": index not in invalid,
                "quality_reason": "ok" if index not in invalid else "right_wrist_predicted",
                "right_wrist_x_m": index / 1000,
                "right_wrist_y_m": index / 800,
                "right_wrist_z_m": index / 900,
                "depth_shoulder_flexion_deg": index / 2,
                "depth_elbow_flexion_deg": index / 2,
            })


def test_analyzer_writes_reports(tmp_path: Path) -> None:
    source = tmp_path / "depth_angles.csv"
    _write_rows(source)
    results = analyze_session(source, [(ACTIONS[0], 0.0, 24.9)], tmp_path,
                              minimum_rate_hz=9.0)
    assert results[0].passed
    assert results[0].valid_ratio == 1.0
    assert (tmp_path / "depth_gt_validation_report.json").is_file()
    assert (tmp_path / "depth_gt_action_summary.csv").is_file()


def test_analyzer_detects_long_occlusion(tmp_path: Path) -> None:
    source = tmp_path / "depth_angles.csv"
    _write_rows(source, set(range(100, 112)))
    result = analyze_session(source, [(ACTIONS[0], 0.0, 24.9)], tmp_path,
                             minimum_rate_hz=9.0)[0]
    assert not result.passed
    assert result.maximum_invalid_gap_s >= 1.1
    assert "right_wrist_predicted" in result.failure_reasons

