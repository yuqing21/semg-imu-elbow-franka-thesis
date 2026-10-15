"""Salvage the longest synchronized camera-valid section of a failed trial."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml


CSV_FILES = ("semg.csv", "imu_raw.csv", "imu_fused.csv", "depth_angles.csv")


def _rate(frame: pd.DataFrame) -> float:
    times = pd.to_numeric(frame["timestamp_s"], errors="raise").to_numpy(float)
    return float((len(times) - 1) / max(times[-1] - times[0], 1e-9))


def salvage_long_camera_gap(directory: Path, maximum_repairable_gap_s: float = 0.50) -> dict:
    directory = directory.resolve()
    metadata_path = directory / "metadata.yaml"
    metadata_backup = directory / "metadata_before_long_gap_salvage.yaml"
    if metadata_backup.exists():
        raise FileExistsError(f"已存在长缺失抢救备份，拒绝重复处理：{metadata_backup}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    depth = pd.read_csv(directory / "depth_angles.csv")
    times = pd.to_numeric(depth["timestamp_s"], errors="raise").to_numpy(float)
    valid = pd.to_numeric(depth["valid"], errors="coerce").fillna(0).eq(1).to_numpy()

    # 把不可插值的长无效段当作硬边界；短无效段留给后续有界插值处理。
    barriers: list[tuple[int, int, float]] = []
    index = 0
    while index < len(valid):
        if valid[index]:
            index += 1
            continue
        end = index
        while end + 1 < len(valid) and not valid[end + 1]:
            end += 1
        gap = float("inf")
        if index > 0 and end + 1 < len(valid):
            gap = float(times[end + 1] - times[index - 1])
        if gap > maximum_repairable_gap_s:
            barriers.append((index, end, gap))
        index = end + 1
    if not barriers:
        raise ValueError("未发现需要裁除的长相机缺失段")

    candidates: list[tuple[int, int]] = []
    start = 0
    for barrier_start, barrier_end, _gap in barriers:
        if barrier_start - 1 >= start:
            candidates.append((start, barrier_start - 1))
        start = barrier_end + 1
    if start < len(depth):
        candidates.append((start, len(depth) - 1))
    candidates = [(a, b) for a, b in candidates if valid[a:b + 1].any()]
    first, last = max(candidates, key=lambda item: times[item[1]] - times[item[0]])
    clip_start = float(times[first])
    clip_end = float(times[last])

    shutil.copy2(metadata_path, metadata_backup)
    for filename in CSV_FILES:
        path = directory / filename
        backup = directory / filename.replace(".csv", "_before_long_gap_salvage.csv")
        if backup.exists():
            raise FileExistsError(f"备份已存在：{backup}")
        frame = pd.read_csv(path)
        frame_times = pd.to_numeric(frame["timestamp_s"], errors="raise")
        work = frame.loc[frame_times.between(clip_start, clip_end)].copy()
        if len(work) < 2:
            raise ValueError(f"{filename}在保留区间内样本不足")
        work["timestamp_s"] = pd.to_numeric(work["timestamp_s"]) - clip_start
        shutil.copy2(path, backup)
        work.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.9g")

    # 只保留与所选区间相交的协议阶段，并明确标记被截断的阶段。
    phases = []
    for phase in metadata.get("protocol_phases_s", []):
        phase_start = float(phase["start_s"])
        phase_end = float(phase["end_s"])
        overlap_start = max(phase_start, clip_start)
        overlap_end = min(phase_end, clip_end)
        if overlap_end <= overlap_start:
            continue
        revised = dict(phase)
        revised["start_s"] = overlap_start - clip_start
        revised["end_s"] = overlap_end - clip_start
        revised["salvaged_partial_phase"] = (
            overlap_start > phase_start or overlap_end < phase_end
        )
        phases.append(revised)
    metadata["protocol_phases_s"] = phases
    metadata["status"] = "quality_failed"
    metadata["salvage"] = {
        "method": "retain longest synchronized section bounded away from long camera loss",
        "source_interval_s": [clip_start, clip_end],
        "retained_duration_s": clip_end - clip_start,
        "removed_long_invalid_runs": [
            {"start_row": a, "end_row": b, "bounded_gap_s": gap}
            for a, b, gap in barriers
        ],
        "original_csv_suffix": "_before_long_gap_salvage.csv",
        "original_metadata": metadata_backup.name,
        "depth_video_note": "depth_video.mp4 remains the untrimmed audit video",
    }
    frames = {name: pd.read_csv(directory / name) for name in CSV_FILES}
    metadata["summary"]["semg_samples"] = int(len(frames["semg.csv"]))
    metadata["summary"]["semg_observed_rate_hz"] = _rate(frames["semg.csv"])
    metadata["summary"]["fused_samples"] = int(len(frames["imu_fused.csv"]))
    metadata["summary"]["fused_observed_rate_hz"] = _rate(frames["imu_fused.csv"])
    raw = frames["imu_raw.csv"]
    metadata["summary"]["imu_samples"] = {
        name: int(len(group)) for name, group in raw.groupby("imu_id")
    }
    metadata["summary"]["imu_observed_rate_hz"] = {
        name: _rate(group) for name, group in raw.groupby("imu_id")
    }
    depth_work = frames["depth_angles.csv"]
    depth_valid = pd.to_numeric(depth_work["valid"], errors="coerce").fillna(0).eq(1)
    valid_times = pd.to_numeric(depth_work.loc[depth_valid, "timestamp_s"]).to_numpy(float)
    metadata["summary"]["depth"] = {
        "samples": int(len(depth_work)),
        "valid_samples": int(depth_valid.sum()),
        "quality_span_samples": int(len(depth_work)),
        "valid_ratio": float(depth_valid.mean()),
        "observed_rate_hz": _rate(depth_work),
        "maximum_valid_gap_s": float(np.max(np.diff(valid_times))),
    }
    metadata_path.write_text(
        yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return metadata["salvage"] | {"retained_phases": phases}


def main() -> None:
    parser = argparse.ArgumentParser(description="裁除不可恢复的长相机缺失并保留最长同步片段")
    parser.add_argument("trial_directory", type=Path)
    parser.add_argument("--maximum-repairable-gap", type=float, default=0.50)
    args = parser.parse_args()
    result = salvage_long_camera_gap(args.trial_directory, args.maximum_repairable_gap)
    print(yaml.safe_dump(result, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
