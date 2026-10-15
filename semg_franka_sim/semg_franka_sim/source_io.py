"""Portable JSONL input; physical source timestamps are never robot stamps."""

import json
import math
from pathlib import Path


def bridge_frame(value):
    if not isinstance(value, dict) or "result" not in value:
        return None  # metadata/session/calibration events are not sensor frames
    timestamp = value.get("timestamp_s")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
        raise ValueError("bridge frame requires a finite timestamp_s")
    if not isinstance(value["result"], dict):
        raise ValueError("bridge frame result must be an object")
    return value


def load_replay(path):
    frames = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                frame = bridge_frame(json.loads(line))
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if frame is not None:
                frames.append(frame)
    frames.sort(key=lambda row: row["timestamp_s"])
    if not frames:
        raise ValueError("no raw bridge frames found; use .jsonl, not .display.jsonl/.worker.log")
    for previous, current in zip(frames, frames[1:]):
        if current["timestamp_s"] <= previous["timestamp_s"]:
            raise ValueError("duplicate physical source timestamps; choose one recording session")
    return frames


class ReplaySchedule:
    def __init__(self, frames, rate=1.0):
        self.frames = frames
        self.rate = float(rate)
        if not math.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("replay_rate must be finite and positive")
        self.origin = float(frames[0]["timestamp_s"])
        self.index = 0

    @property
    def finished(self):
        return self.index >= len(self.frames)

    def pop_due(self, elapsed_sim_s):
        """Publish at most one newest due frame; never burst a stale backlog."""
        latest = None
        consumed = 0
        source_elapsed = max(0.0, float(elapsed_sim_s)) * self.rate
        while self.index < len(self.frames):
            candidate = self.frames[self.index]
            if candidate["timestamp_s"] - self.origin > source_elapsed + 1e-9:
                break
            latest = candidate
            consumed += 1
            self.index += 1
        return latest, max(0, consumed - 1)


class JsonlTail:
    def __init__(self, path, start_at_end=True):
        self.path = Path(path)
        self.stream = self.path.open("r", encoding="utf-8-sig")
        if start_at_end:
            self.stream.seek(0, 2)

    def read_newest(self):
        if self.path.stat().st_size < self.stream.tell():
            raise ValueError("input file truncated/replaced; restart source for a new session")
        newest = None
        consumed = 0
        while True:
            position = self.stream.tell()
            line = self.stream.readline()
            if not line or not line.endswith("\n"):
                self.stream.seek(position)
                break
            if not line.strip():
                continue
            frame = bridge_frame(json.loads(line))
            if frame is not None:
                newest = frame
                consumed += 1
        return newest, max(0, consumed - 1)

    def close(self):
        self.stream.close()
