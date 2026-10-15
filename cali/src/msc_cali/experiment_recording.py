from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class RgbExperimentRecorder:
    """Write raw RGB video and one JSON record per captured frame."""

    def __init__(self, root: Path, width: int, height: int, fps: float) -> None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.session_dir = root / f"follow_{timestamp}"
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.video_path = self.session_dir / "rgb.mp4"
        self.frames_path = self.session_dir / "frames.jsonl"
        self.manifest_path = self.session_dir / "manifest.json"
        self._writer = cv2.VideoWriter(
            str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"cannot create RGB video: {self.video_path}")
        self._frames = self.frames_path.open("w", encoding="utf-8")
        self.frame_count = 0
        self.started_at_s = time.time()
        self.width = width
        self.height = height
        self.fps = fps

    def write(self, rgb: np.ndarray, host_timestamp_s: float, metadata: dict[str, Any]) -> None:
        if rgb.shape[:2] != (self.height, self.width):
            raise ValueError("RGB frame size changed during recording")
        self._writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        payload = {
            "frame_index": self.frame_count,
            "host_timestamp_s": float(host_timestamp_s),
            "wall_timestamp_s": time.time(),
            **metadata,
        }
        self._frames.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
        self.frame_count += 1

    def close(self) -> None:
        if self._writer is None:
            return
        self._writer.release()
        self._writer = None
        self._frames.close()
        manifest = {
            "schema": "msc-follow-recording/v1",
            "started_at_s": self.started_at_s,
            "ended_at_s": time.time(),
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "nominal_fps": self.fps,
            "rgb_video": self.video_path.name,
            "frame_log": self.frames_path.name,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    def __enter__(self) -> "RgbExperimentRecorder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
