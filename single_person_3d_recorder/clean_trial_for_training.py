"""Create a time-aligned training package by removing bad full repetitions.

The source trial is read-only.  A repetition is excluded when any row in the
post-processed depth ground truth has ``valid != 1``.  The same original time
interval is then removed from every modality and the retained intervals are
compacted onto one shared timeline.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


STREAM_FILES = (
    "semg.csv",
    "imu_raw.csv",
    "imu_fused.csv",
    "depth_angles.csv",
    "depth_skeleton.csv",
)

YZ_ACTIONS = {
    "shoulder_flexion",
    "elbow_flexion_down",
    "elbow_flexion_front",
    "shoulder_elbow_combined",
}


@dataclass(slots=True)
class Segment:
    action: str
    set_index: int
    original_repetition: int
    old_start_s: float
    old_end_s: float
    excluded: bool = False
    new_repetition: int = 0
    new_start_s: float = 0.0
    new_end_s: float = 0.0


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _build_segments(events: list[dict[str, str]]) -> list[Segment]:
    moves = [row for row in events if row["phase"] == "move"]
    group_ends = {
        (row["action"], int(row["set_index"])): float(row["timestamp_s"])
        for row in events if row["phase"] == "group_end"
    }
    segments: list[Segment] = []
    for index, row in enumerate(moves):
        action = row["action"]
        set_index = int(row["set_index"])
        repetition = int(row["repetition"])
        start = float(row["timestamp_s"])
        if index + 1 < len(moves) and (
            moves[index + 1]["action"], int(moves[index + 1]["set_index"])
        ) == (action, set_index):
            end = float(moves[index + 1]["timestamp_s"])
        else:
            end = group_ends[(action, set_index)]
        if end <= start:
            raise ValueError(f"Invalid repetition interval: {action} set {set_index} rep {repetition}")
        segments.append(Segment(action, set_index, repetition, start, end))
    return segments


def _mark_invalid_repetitions(
    segments: list[Segment], depth_rows: list[dict[str, str]]
) -> None:
    starts = [item.old_start_s for item in segments]
    for row in depth_rows:
        if row.get("valid") == "1":
            continue
        timestamp = float(row["timestamp_s"])
        index = bisect.bisect_right(starts, timestamp) - 1
        if index >= 0 and timestamp < segments[index].old_end_s:
            segments[index].excluded = True


def _assign_compacted_times(segments: list[Segment]) -> list[Segment]:
    kept: list[Segment] = []
    offset = 0.0
    group_counts: defaultdict[tuple[str, int], int] = defaultdict(int)
    for segment in segments:
        if segment.excluded:
            continue
        key = (segment.action, segment.set_index)
        group_counts[key] += 1
        segment.new_repetition = group_counts[key]
        segment.new_start_s = offset
        offset += segment.old_end_s - segment.old_start_s
        segment.new_end_s = offset
        kept.append(segment)
    return kept


def _rewrite_stream(source: Path, destination: Path, segments: list[Segment]) -> tuple[int, list[float]]:
    count = 0
    timestamps: list[float] = []
    segment_index = 0
    with source.open("r", newline="", encoding="utf-8-sig") as src, destination.open(
        "w", newline="", encoding="utf-8-sig"
    ) as dst:
        reader = csv.DictReader(src)
        if reader.fieldnames is None or "timestamp_s" not in reader.fieldnames:
            raise ValueError(f"{source} has no timestamp_s")
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            timestamp = float(row["timestamp_s"])
            while segment_index < len(segments) and timestamp >= segments[segment_index].old_end_s:
                segment_index += 1
            if segment_index >= len(segments):
                break
            segment = segments[segment_index]
            if timestamp < segment.old_start_s:
                continue
            new_timestamp = segment.new_start_s + timestamp - segment.old_start_s
            row["timestamp_s"] = f"{new_timestamp:.6f}"
            writer.writerow(row)
            timestamps.append(new_timestamp)
            count += 1
    return count, timestamps


def _rate(timestamps: list[float]) -> float:
    if len(timestamps) < 2:
        return 0.0
    return (len(timestamps) - 1) / max(timestamps[-1] - timestamps[0], 1e-9)


def _write_events(
    path: Path, original_events: list[dict[str, str]], segments: list[Segment]
) -> None:
    by_group: defaultdict[tuple[str, int], list[Segment]] = defaultdict(list)
    for segment in segments:
        by_group[(segment.action, segment.set_index)].append(segment)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = (
            "timestamp_s", "action", "phase", "set_index", "repetition",
            "original_repetition",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for group_segments in by_group.values():
            first = group_segments[0]
            writer.writerow(
                {
                    "timestamp_s": f"{first.new_start_s:.6f}",
                    "action": first.action,
                    "phase": "group_start",
                    "set_index": first.set_index,
                    "repetition": 1,
                    "original_repetition": first.original_repetition,
                }
            )
            for segment in group_segments:
                for event in original_events:
                    timestamp = float(event["timestamp_s"])
                    if not (segment.old_start_s <= timestamp < segment.old_end_s):
                        continue
                    if event["phase"] in {"group_start", "group_end"}:
                        continue
                    if event["action"] != segment.action or int(event["set_index"]) != segment.set_index:
                        continue
                    if int(event["repetition"]) != segment.original_repetition:
                        continue
                    writer.writerow(
                        {
                            "timestamp_s": f"{segment.new_start_s + timestamp - segment.old_start_s:.6f}",
                            "action": segment.action,
                            "phase": event["phase"],
                            "set_index": segment.set_index,
                            "repetition": segment.new_repetition,
                            "original_repetition": segment.original_repetition,
                        }
                    )
            last = group_segments[-1]
            writer.writerow(
                {
                    "timestamp_s": f"{last.new_end_s:.6f}",
                    "action": last.action,
                    "phase": "group_end",
                    "set_index": last.set_index,
                    "repetition": last.new_repetition,
                    "original_repetition": last.original_repetition,
                }
            )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_rows(path: Path, fieldnames: Iterable[str], rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)

    metadata = yaml.safe_load((source / "metadata.yaml").read_text(encoding="utf-8"))
    original_quality = json.loads(
        (source / "quality_report.json").read_text(encoding="utf-8")
    )
    source_quality_passed = bool(original_quality.get("passed"))
    events = _read_csv(source / "events.csv")
    depth_rows = _read_csv(source / "depth_skeleton.csv")
    segments = _build_segments(events)
    _mark_invalid_repetitions(segments, depth_rows)
    kept = _assign_compacted_times(segments)
    excluded = [item for item in segments if item.excluded]
    if not excluded:
        raise RuntimeError("No invalid repetition was found; cleaning is unnecessary")
    output.mkdir(parents=True)

    stream_stats: dict[str, dict[str, float | int]] = {}
    for filename in STREAM_FILES:
        count, timestamps = _rewrite_stream(source / filename, output / filename, kept)
        stream_stats[filename] = {"samples": count, "observed_rate_hz": _rate(timestamps)}
    shutil.copy2(output / "imu_fused.csv", output / "imu.csv")
    shutil.copy2(source / "metadata.yaml", output / "metadata.original.yaml")
    shutil.copy2(source / "quality_report.json", output / "quality_report.original.json")
    if (source / "events_live.csv").exists():
        shutil.copy2(source / "events_live.csv", output / "events_live.original.csv")
    if (source / "recording_state.json").exists():
        shutil.copy2(
            source / "recording_state.json", output / "recording_state.original.json"
        )

    _write_events(output / "events.csv", events, kept)
    mapping_rows = [
        {
            "action": item.action,
            "set_index": item.set_index,
            "original_repetition": item.original_repetition,
            "new_repetition": item.new_repetition,
            "old_start_s": f"{item.old_start_s:.6f}",
            "old_end_s": f"{item.old_end_s:.6f}",
            "new_start_s": f"{item.new_start_s:.6f}",
            "new_end_s": f"{item.new_end_s:.6f}",
        }
        for item in kept
    ]
    _write_rows(
        output / "timestamp_mapping.csv",
        (
            "action", "set_index", "original_repetition", "new_repetition",
            "old_start_s", "old_end_s", "new_start_s", "new_end_s",
        ),
        mapping_rows,
    )
    excluded_rows = [
        {
            "action": item.action,
            "set_index": item.set_index,
            "original_repetition": item.original_repetition,
            "old_start_s": f"{item.old_start_s:.6f}",
            "old_end_s": f"{item.old_end_s:.6f}",
            "reason": "contains_invalid_depth_ground_truth",
        }
        for item in excluded
    ]
    _write_rows(
        output / "excluded_repetitions.csv",
        ("action", "set_index", "original_repetition", "old_start_s", "old_end_s", "reason"),
        excluded_rows,
    )

    grouped: defaultdict[tuple[str, int], list[Segment]] = defaultdict(list)
    for item in kept:
        grouped[(item.action, item.set_index)].append(item)
    group_rows: list[dict[str, object]] = []
    cleaned_phases: list[dict[str, object]] = []
    for group_index, ((action, set_index), values) in enumerate(grouped.items(), 1):
        start_s = values[0].new_start_s
        end_s = values[-1].new_end_s
        subset = "yz_primary" if action in YZ_ACTIONS else "extra_3d"
        row = {
            "group_index": group_index,
            "action": action,
            "set_index": set_index,
            "start_s": f"{start_s:.6f}",
            "end_s": f"{end_s:.6f}",
            "duration_s": f"{end_s - start_s:.6f}",
            "retained_repetitions": len(values),
            "subset": subset,
        }
        group_rows.append(row)
        cleaned_phases.append(dict(row))
    _write_rows(
        output / "completed_groups.csv",
        (
            "group_index", "action", "set_index", "start_s", "end_s",
            "duration_s", "retained_repetitions", "subset",
        ),
        group_rows,
    )

    cleaned_depth = _read_csv(output / "depth_skeleton.csv")
    if any(row.get("valid") != "1" for row in cleaned_depth):
        raise RuntimeError("Cleaned depth output still contains invalid labels")
    retained_counts = Counter(item.action for item in kept)
    excluded_counts = Counter(item.action for item in excluded)
    clean_duration = kept[-1].new_end_s
    cleaned_status = (
        "cleaned_training_ready"
        if source_quality_passed
        else "cleaned_training_ready_with_source_quality_warning"
    )
    clean_summary = {
        "status": cleaned_status,
        "source_trial": str(source),
        "source_status": metadata.get("status"),
        "source_quality_passed": source_quality_passed,
        "warnings": [] if source_quality_passed else [
            "The source trial failed a hardware quality gate; inspect quality_report.original.json before training."
        ],
        "cleaning_policy": "remove_full_repetition_if_any_depth_label_is_invalid",
        "original_repetitions": len(segments),
        "retained_repetitions": len(kept),
        "excluded_repetitions": len(excluded),
        "retained_ratio": len(kept) / len(segments),
        "retained_by_action": dict(retained_counts),
        "excluded_by_action": dict(excluded_counts),
        "cleaned_duration_s": clean_duration,
        "all_depth_labels_valid": True,
        "stream_stats": stream_stats,
        "timestamp_mapping": "timestamp_mapping.csv",
        "video_included": False,
        "source_video": str(source / "depth_video.mp4"),
    }
    (output / "quality_report.cleaned.json").write_text(
        json.dumps(clean_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cleaned_metadata = dict(metadata)
    cleaned_metadata["status"] = cleaned_status
    cleaned_metadata["source_trial"] = str(source)
    cleaned_metadata["cleaning"] = clean_summary
    cleaned_metadata["protocol_phases_s"] = cleaned_phases
    (output / "metadata.cleaned.yaml").write_text(
        yaml.safe_dump(cleaned_metadata, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    readme = f"""# {metadata.get('trial_id')} 清洗后训练数据包

本包以完整重复动作为最小单位进行同步清洗。任何包含无效深度Ground Truth的
重复动作，都从sEMG、IMU、深度和事件时间轴中同时删除，然后将所有保留区间
按原始顺序重新从0秒连续拼接。

- 原始动作：{len(segments)}次。
- 剔除动作：{len(excluded)}次。
- 保留动作：{len(kept)}次（{len(kept) / len(segments):.2%}）。
- 清洗后时长：{clean_duration:.3f}秒。
- `depth_skeleton.csv` 中所有标签均为 `valid=1`。
- 原始硬件质量门槛：{'通过' if source_quality_passed else '未通过；本包只能作为带警告的补充训练数据'}。

训练输入使用 `semg.csv` 和 `imu_fused.csv`，监督标签使用
`depth_skeleton.csv`，动作标签使用 `events.csv`。这些文件已经共享同一条
清洗后时间轴，可以直接按 `timestamp_s` 对齐。

`timestamp_mapping.csv` 保存每次保留动作的原始时间范围和清洗后时间范围；
`excluded_repetitions.csv` 列出被剔除的{len(excluded)}次动作。事件中的 `repetition` 是
清洗后组内重新编号，`original_repetition` 保留原次数，便于追溯。

训练窗口仍应限制在 `completed_groups.csv` 的单个组内，不能跨组。建议40 Hz
对齐、0.5秒窗口、0.1秒步长，并按完整动作组划分训练和测试。

原始深度视频未裁切也未放入ZIP；它使用原始墙钟时间，查看视频时请结合
`timestamp_mapping.csv` 和 `metadata.original.yaml`，不要用清洗后时间直接定位。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    checksum_lines = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "checksums.sha256":
            checksum_lines.append(f"{_sha256(path)}  {path.name}")
    (output / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="ascii")

    zip_path = output.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file():
                archive.write(path, arcname=f"{output.name}/{path.name}")
    print(json.dumps(clean_summary, ensure_ascii=False, indent=2))
    print(zip_path)


if __name__ == "__main__":
    main()
