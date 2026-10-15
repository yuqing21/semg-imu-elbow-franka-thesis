from __future__ import annotations

import json
import math
import time
import uuid
from typing import Any


SCHEMA = "imu-angle-preview/v1"


def make_ping(*, sent_at_s: float | None = None) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "type": "ping",
        "request_id": uuid.uuid4().hex,
        "sent_at_s": time.time() if sent_at_s is None else float(sent_at_s),
    }


def make_angle_preview(
    source: str,
    shoulder_deg: float,
    elbow_deg: float,
    confidence: float = 1.0,
    *,
    sent_at_s: float | None = None,
) -> dict[str, Any]:
    if source not in {"raw", "model"}:
        raise ValueError("source must be raw or model")
    values = [float(shoulder_deg), float(elbow_deg), float(confidence)]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("angle preview values must be finite")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must lie in [0, 1]")
    return {
        "schema": SCHEMA,
        "type": "angle_preview",
        "request_id": uuid.uuid4().hex,
        "sent_at_s": time.time() if sent_at_s is None else float(sent_at_s),
        "source": source,
        "shoulder_deg": float(shoulder_deg),
        "elbow_deg": float(elbow_deg),
        "confidence": float(confidence),
    }


def encode_angle_preview(message: dict[str, Any]) -> bytes:
    return (json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
