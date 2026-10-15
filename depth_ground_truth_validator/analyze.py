from __future__ import annotations

import csv
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .protocol import Action


@dataclass(slots=True)
class ActionResult:
    key: str
    title: str
    passed: bool
    samples: int
    valid_samples: int
    valid_ratio: float
    observed_rate_hz: float
    maximum_invalid_gap_s: float
    shoulder_range_deg: float
    elbow_range_deg: float
    wrist_span_x_m: float
    wrist_span_y_m: float
    wrist_span_z_m: float
    failure_reasons: str
    verdict: str


def _number(row: dict[str, str], name: str) -> float:
    try:
        return float(row.get(name, "nan"))
    except (TypeError, ValueError):
        return float("nan")


def _range(rows: list[dict[str, str]], column: str) -> float:
    values = np.asarray([_number(row, column) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.ptp(values)) if values.size else 0.0


def _maximum_invalid_gap(rows: list[dict[str, str]], start: float, end: float) -> float:
    maximum = 0.0
    gap_start: float | None = None
    previous = start
    for row in rows:
        timestamp = _number(row, "timestamp_s")
        valid = row.get("valid", "0").strip().lower() in {"1", "true"}
        if not valid and gap_start is None:
            gap_start = max(start, previous)
        elif valid and gap_start is not None:
            maximum = max(maximum, timestamp - gap_start)
            gap_start = None
        previous = timestamp
    if gap_start is not None:
        maximum = max(maximum, end - gap_start)
    return maximum


def analyze_session(
    depth_csv: Path,
    segments: Iterable[tuple[Action, float, float]],
    output_dir: Path,
    *,
    minimum_rate_hz: float = 15.0,
    minimum_valid_ratio: float = 0.90,
    maximum_gap_s: float = 0.50,
) -> list[ActionResult]:
    with depth_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        all_rows = list(csv.DictReader(handle))
    results: list[ActionResult] = []
    for action, start, end in segments:
        rows = [row for row in all_rows if start <= _number(row, "timestamp_s") <= end]
        valid = [row for row in rows if row.get("valid", "0").lower() in {"1", "true"}]
        duration = max(1e-9, end - start)
        rate = len(rows) / duration
        ratio = len(valid) / len(rows) if rows else 0.0
        gap = _maximum_invalid_gap(rows, start, end) if rows else duration
        shoulder_range = _range(valid, "depth_shoulder_flexion_deg")
        elbow_range = _range(valid, "depth_elbow_flexion_deg")
        spans = tuple(_range(valid, f"right_wrist_{axis}_m") for axis in "xyz")
        failures = Counter(
            row.get("quality_reason", "unknown") or "unknown"
            for row in rows
            if row.get("valid", "0").lower() not in {"1", "true"}
        )
        tracking_ok = rate >= minimum_rate_hz and ratio >= minimum_valid_ratio and gap <= maximum_gap_s
        motion_ok = True
        motion_notes: list[str] = []
        if "shoulder" in action.required_motion and shoulder_range < 30.0:
            motion_ok = False
            motion_notes.append("肩角幅度不足30°")
        if "elbow" in action.required_motion and elbow_range < 30.0:
            motion_ok = False
            motion_notes.append("肘角幅度不足30°")
        if "wrist" in action.required_motion and max(spans, default=0.0) < 0.12:
            motion_ok = False
            motion_notes.append("腕点三维位移不足12cm")
        if "wrist_2d" in action.required_motion and sum(span >= 0.05 for span in spans) < 2:
            motion_ok = False
            motion_notes.append("腕点至少两轴位移不足5cm")
        verdict_parts: list[str] = []
        if rate < minimum_rate_hz:
            verdict_parts.append(f"帧率{rate:.1f}Hz")
        if ratio < minimum_valid_ratio:
            verdict_parts.append(f"有效率{ratio:.1%}")
        if gap > maximum_gap_s:
            verdict_parts.append(f"最长丢失{gap:.2f}s")
        verdict_parts.extend(motion_notes)
        passed = tracking_ok and motion_ok
        results.append(ActionResult(
            action.key, action.title, passed, len(rows), len(valid), ratio, rate, gap,
            shoulder_range, elbow_range, spans[0], spans[1], spans[2],
            "; ".join(f"{key}:{value}" for key, value in failures.most_common(6)) or "none",
            "PASS" if passed else " / ".join(verdict_parts),
        ))

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "depth_gt_validation_report.json"
    json_path.write_text(
        json.dumps({"passed": sum(item.passed for item in results), "total": len(results),
                    "actions": [asdict(item) for item in results]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    csv_path = output_dir / "depth_gt_action_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(item) for item in results)
    return results

