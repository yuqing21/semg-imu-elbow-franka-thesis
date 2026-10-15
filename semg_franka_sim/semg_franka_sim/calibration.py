"""Validate explicitly disclosed elbow display calibration, without ROS."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def validate_calibration(calibration: dict | None) -> dict | None:
    """Accept an as_record export or its calibration/elbow_calibration wrapper.

    Calibration references are user-confirmed poses, never measurements from
    the upper-arm IMU. Invalid files raise rather than silently using identity.
    """
    if calibration is None:
        return None
    if not isinstance(calibration, dict):
        raise ValueError("calibration must be a JSON object")
    original = calibration
    for key in ("calibration", "elbow_calibration"):
        if key in calibration:
            calibration = calibration[key]
            if calibration is None:
                return None
            if not isinstance(calibration, dict):
                raise ValueError(f"{key} must be a JSON object")
            break
    reference = calibration.get("reference")
    if not isinstance(reference, dict):
        raise ValueError("calibration must disclose the user-confirmed 0/90 degree references")
    if (reference.get("source") != "user_confirmed_pose"
            or reference.get("measured_by_imu") is not False
            or finite_number(reference.get("zero_deg"), "reference.zero_deg") != 0.0
            or finite_number(reference.get("ninety_deg"), "reference.ninety_deg") != 90.0):
        raise ValueError("calibration references must be user-confirmed 0/90 degrees, not IMU measurements")
    anchors = calibration.get("anchors")
    if not isinstance(anchors, dict):
        raise ValueError("calibration must include both recorded anchors")
    clean_anchors = {}
    for name in ("zero", "ninety"):
        anchor = anchors.get(name)
        if not isinstance(anchor, dict):
            raise ValueError(f"missing calibration anchor: {name}")
        clean = {field: finite_number(anchor.get(field), f"{name}.{field}")
                 for field in ("model_deg", "span_s", "spread_deg", "timestamp_s")}
        count = anchor.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 40:
            raise ValueError(f"{name} anchor needs at least 40 recorded samples")
        if clean["span_s"] < 1.0 - 1e-9 or not 0 <= clean["spread_deg"] <= 8.0 + 1e-9:
            raise ValueError(f"{name} anchor fails the duration/stability quality gates")
        clean["count"] = count
        clean_anchors[name] = clean
    gain = finite_number(calibration.get("gain"), "calibration.gain")
    offset = finite_number(calibration.get("offset"), "calibration.offset")
    span = clean_anchors["ninety"]["model_deg"] - clean_anchors["zero"]["model_deg"]
    if span < 15.0 or not 0 < gain <= 4.0:
        raise ValueError("calibration has a reversed/small anchor span or excessive gain")
    expected_gain = 90.0 / span
    expected_offset = -expected_gain * clean_anchors["zero"]["model_deg"]
    if not (math.isclose(gain, expected_gain, rel_tol=1e-6, abs_tol=1e-6)
            and math.isclose(offset, expected_offset, rel_tol=1e-6, abs_tol=1e-6)):
        raise ValueError("calibration gain/offset do not agree with the recorded 0/90 anchors")
    result = {
        "gain": gain, "offset": offset, "anchors": clean_anchors,
        "reference": dict(reference),
        "formula": "corrected_elbow_deg = gain * model_elbow_deg + offset",
    }
    vector = original.get("imu_zero_vector", calibration.get("imu_zero_vector"))
    if vector is not None:
        if not isinstance(vector, (list, tuple)) or len(vector) != 3:
            raise ValueError("imu_zero_vector must contain three values")
        vector = [finite_number(value, "imu_zero_vector") for value in vector]
        if math.hypot(*vector) < 1e-6:
            raise ValueError("imu_zero_vector cannot have zero length")
        result["imu_zero_vector"] = vector
    return result


def load_calibration(path: str | Path) -> dict | None:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return validate_calibration(json.load(handle))
