"""Create training labels without altering the raw RGB-D observation log."""

from __future__ import annotations

import csv
from pathlib import Path


ANGLE_COLUMNS = (
    "depth_shoulder_flexion_anatomical_deg",
    "depth_elbow_flexion_anatomical_deg",
    "depth_shoulder_flexion_raw_deg",
    "depth_elbow_flexion_raw_deg",
    "depth_shoulder_flexion_deg",
    "depth_elbow_flexion_deg",
)
POINT_COLUMNS = tuple(
    f"right_{joint}_{axis}_m"
    for joint in ("shoulder", "elbow", "wrist")
    for axis in "xyz"
)
REQUIRED_COLUMNS = POINT_COLUMNS + (
    "depth_shoulder_flexion_deg",
    "depth_elbow_flexion_deg",
)
INTERPOLATED_COLUMNS = POINT_COLUMNS + ANGLE_COLUMNS
SOURCE_COLUMNS = ("shoulder_source", "elbow_source", "wrist_source")


def interpolate_short_depth_gaps(
    source: Path, destination: Path, maximum_gap_s: float = 0.10
) -> dict[str, float | int]:
    """Interpolate bounded short gaps with memory limited to one gap."""
    original_valid = 0
    interpolated = 0
    total = 0
    usable_valid = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", newline="", encoding="utf-8-sig") as source_handle, destination.open(
        "w", newline="", encoding="utf-8-sig"
    ) as destination_handle:
        reader = csv.DictReader(source_handle)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames or "timestamp_s" not in fieldnames or "valid" not in fieldnames:
            raise ValueError(f"深度CSV字段不完整：{source}")
        writer = csv.DictWriter(destination_handle, fieldnames=fieldnames)
        writer.writeheader()
        left_valid: dict[str, str] | None = None
        pending_invalid: list[dict[str, str]] = []

        def write_pending(right_valid: dict[str, str] | None) -> int:
            if not pending_invalid:
                return 0
            repaired = 0
            can_interpolate = left_valid is not None and right_valid is not None
            if can_interpolate:
                left_t = float(left_valid["timestamp_s"])
                right_t = float(right_valid["timestamp_s"])
                span = right_t - left_t
                can_interpolate = 0.0 < span <= maximum_gap_s + 1e-9
            if can_interpolate:
                for row in pending_invalid:
                    alpha = (float(row["timestamp_s"]) - left_t) / span
                    complete = True
                    for column in INTERPOLATED_COLUMNS:
                        if column not in row:
                            continue
                        left_value = left_valid.get(column, "")
                        right_value = right_valid.get(column, "")
                        if not left_value or not right_value:
                            if column in REQUIRED_COLUMNS:
                                complete = False
                            continue
                        value = float(left_value) + alpha * (
                            float(right_value) - float(left_value)
                        )
                        row[column] = f"{value:.8f}"
                    if complete and all(row.get(column, "") for column in REQUIRED_COLUMNS):
                        row["valid"] = "1"
                        row["quality_reason"] = "interpolated_short_gap"
                        row["minimum_confidence"] = "0.5"
                        for column in SOURCE_COLUMNS:
                            if column in row:
                                row[column] = "interpolated"
                        repaired += 1
            writer.writerows(pending_invalid)
            pending_invalid.clear()
            return repaired

        for row in reader:
            total += 1
            if row.get("valid") != "1":
                pending_invalid.append(row)
                continue
            original_valid += 1
            interpolated_now = write_pending(row)
            interpolated += interpolated_now
            usable_valid += interpolated_now
            writer.writerow(row)
            usable_valid += 1
            left_valid = row
        interpolated_now = write_pending(None)
        interpolated += interpolated_now
        usable_valid += interpolated_now
    return {
        "original_valid_samples": original_valid,
        "interpolated_samples": interpolated,
        "usable_valid_samples": usable_valid,
        "usable_valid_ratio": usable_valid / max(total, 1),
        "maximum_interpolation_gap_s": maximum_gap_s,
    }
