"""Package completed groups from an interrupted single-person recording.

The source trial is never modified.  Large depth video is intentionally kept
outside the ZIP because compacted CSV timestamps exclude inter-group waits,
whereas the audit video follows wall-clock time.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import yaml


FILES = (
    "semg.csv",
    "imu_raw.csv",
    "imu_fused.csv",
    "depth_angles.csv",
    "depth_skeleton.csv",
    "events.csv",
    "quality_report.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    metadata = yaml.safe_load((source / "metadata.yaml").read_text(encoding="utf-8"))
    phases = metadata.get("protocol_phases_s", [])
    if not phases:
        raise RuntimeError("No completed protocol groups were recorded")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True)

    for name in FILES:
        shutil.copy2(source / name, output / name)
    for name in ("events_live.csv", "recording_state.json"):
        if (source / name).exists():
            shutil.copy2(source / name, output / name)
    shutil.copy2(source / "metadata.yaml", output / "metadata.original.yaml")

    action_counts = Counter(str(item["name"]) for item in phases)
    yz_actions = {
        "shoulder_flexion",
        "elbow_flexion_down",
        "elbow_flexion_front",
        "shoulder_elbow_combined",
    }
    with (source / "events.csv").open("r", newline="", encoding="utf-8-sig") as handle:
        event_rows = list(csv.DictReader(handle))
    event_times = [float(row["timestamp_s"]) for row in event_rows]
    repetitions_per_group = max((int(row["repetition"]) for row in event_rows), default=0)
    with (output / "completed_groups.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("group_index", "action", "set_index", "start_s", "end_s", "duration_s", "repetitions", "subset"),
        )
        writer.writeheader()
        for index, item in enumerate(phases, 1):
            start = float(item["start_s"])
            end = float(item["end_s"])
            action = str(item["name"])
            writer.writerow(
                {
                    "group_index": index,
                    "action": action,
                    "set_index": item["set_index"],
                    "start_s": f"{start:.6f}",
                    "end_s": f"{end:.6f}",
                    "duration_s": f"{end - start:.6f}",
                    "repetitions": repetitions_per_group,
                    "subset": "yz_primary" if action in yz_actions else "extra_3d",
                }
            )

    with (source / "depth_skeleton.csv").open("r", newline="", encoding="utf-8-sig") as handle:
        depth_rows = list(csv.DictReader(handle))
    invalid_intervals: list[dict[str, object]] = []
    index = 0
    while index < len(depth_rows):
        if depth_rows[index].get("valid") == "1":
            index += 1
            continue
        end_index = index
        while end_index + 1 < len(depth_rows) and depth_rows[end_index + 1].get("valid") != "1":
            end_index += 1
        start_s = float(depth_rows[index]["timestamp_s"])
        end_s = float(depth_rows[end_index]["timestamp_s"])
        event_index = max(0, bisect.bisect_right(event_times, start_s) - 1)
        event = event_rows[event_index]
        invalid_intervals.append(
            {
                "start_s": f"{start_s:.6f}",
                "end_s": f"{end_s:.6f}",
                "duration_s": f"{end_s - start_s:.6f}",
                "samples": end_index - index + 1,
                "action": event["action"],
                "phase": event["phase"],
                "set_index": event["set_index"],
                "repetition": event["repetition"],
            }
        )
        index = end_index + 1
    with (output / "invalid_depth_intervals.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        fieldnames = (
            "start_s", "end_s", "duration_s", "samples", "action",
            "phase", "set_index", "repetition",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(invalid_intervals)

    summary = metadata.get("summary", {})
    source_status = metadata.get("status")
    package_status = (
        "accepted_completed_groups_with_invalid_depth_mask"
        if source_status == "complete"
        else "archived_completed_groups_with_source_quality_warning"
    )
    package_manifest = {
        "schema": "single_person_3d_partial_package_v1",
        "package_status": package_status,
        "source_trial": str(source),
        "source_status": source_status,
        "subject_id": metadata.get("subject_id"),
        "session_id": metadata.get("session_id"),
        "trial_id": metadata.get("trial_id"),
        "intended_use": "same_subject_engineering_training_and_realtime_demo",
        "completed_groups": len(phases),
        "completed_repetitions": len(phases) * repetitions_per_group,
        "yz_primary_groups": sum(action_counts[a] for a in yz_actions),
        "yz_primary_repetitions": sum(action_counts[a] for a in yz_actions) * repetitions_per_group,
        "extra_3d_groups": sum(action_counts[a] for a in action_counts if a not in yz_actions),
        "extra_3d_repetitions": sum(
            action_counts[a] for a in action_counts if a not in yz_actions
        ) * repetitions_per_group,
        "compacted_active_duration_s": float(phases[-1]["end_s"]),
        "action_group_counts": dict(action_counts),
        "stream_quality": summary,
        "training_streams": {
            "input_semg": "semg.csv",
            "input_imu": "imu_fused.csv",
            "target": "depth_skeleton.csv",
            "annotations": "events.csv",
        },
        "audit_streams": ["imu_raw.csv", "depth_angles.csv"],
        "invalid_depth_intervals": "invalid_depth_intervals.csv",
        "video": {
            "included": False,
            "reason": "large audit file; it uses wall time while packaged CSVs use compacted active time",
            "source_path": str(source / "depth_video.mp4"),
        },
    }
    (output / "PACKAGE_MANIFEST.yaml").write_text(
        yaml.safe_dump(package_manifest, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    depth_summary = summary.get("depth", {})
    maximum_interpolation_gap = float(depth_summary.get("maximum_interpolation_gap_s", 0.35))
    long_invalid_count = sum(
        float(row["duration_s"]) > maximum_interpolation_gap
        for row in invalid_intervals
    )
    if source_status == "complete":
        quality_note = (
            "原始录制已通过硬性质量门槛。本包保留完整时间轴，并用 `valid=0` "
            "明确屏蔽不可用的深度标签。"
        )
    else:
        imu_rates = summary.get("imu_observed_rate_hz", {})
        imu_motion_rates = summary.get("imu_motion_observed_rate_hz", {})
        quality_note = (
            "原始录制未通过硬性质量门槛，因此本包只作为完整原始备份或带警告的补充数据。"
            f"直接四元数频率：IMU1={float(imu_rates.get('IMU1', 0.0)):.2f} Hz、"
            f"IMU2={float(imu_rates.get('IMU2', 0.0)):.2f} Hz；运动包频率："
            f"IMU1={float(imu_motion_rates.get('IMU1', 0.0)):.2f} Hz、"
            f"IMU2={float(imu_motion_rates.get('IMU2', 0.0)):.2f} Hz。"
            "不能仅因动作组完整就视为无警告训练数据。"
        )
    readme = f"""# {metadata.get('trial_id')} 完整动作组数据包

本数据包不会修改原始trial。原始录制的{len(phases)}个动作组均完整完成。
{quality_note}
本包没有伪造或跨越长缺失插值。

## 数据规模

- 完整动作组：{len(phases)}组。
- 每组重复：{repetitions_per_group}次。
- 完整往返动作：{len(phases) * repetitions_per_group}次。
- YZ基础动作：{sum(action_counts[a] for a in yz_actions)}组，
  {sum(action_counts[a] for a in yz_actions) * repetitions_per_group}次。
- XYZ扩展动作：{sum(action_counts[a] for a in action_counts if a not in yz_actions)}组，
  {sum(action_counts[a] for a in action_counts if a not in yz_actions) * repetitions_per_group}次。
- 去除组间等待后的有效动作时长：{float(phases[-1]['end_s']):.3f}秒。
- 深度标签有效率：{float(depth_summary.get('usable_valid_ratio', 0.0)):.4%}。

## 训练文件

- `semg.csv`：5通道sEMG输入。
- `imu_fused.csv`：双IMU及肩肘角输入。
- `depth_skeleton.csv`：平滑后的肩、肘、腕三维坐标和肩肘角Ground Truth。
- `events.csv`：动作、阶段、组号和重复次数标签。
- `completed_groups.csv`：完整动作组边界及YZ/XYZ子集标记。
- `invalid_depth_intervals.csv`：所有连续无效深度区间及其动作位置。
- `imu_raw.csv`、`depth_angles.csv`：检查和追溯用原始观测。

## 时间戳与对齐

所有CSV的 `timestamp_s` 都来自同一台电脑的单调时钟。程序完成录制时已经
删除动作组之间的人工等待，并把27个完整动作组连续拼接，因此各传感器可以
直接按 `timestamp_s` 对齐。

建议逐个动作组处理：根据 `completed_groups.csv` 的 `start_s/end_s` 截取数据，
再对齐到40 Hz。不要让一个训练窗口跨越 `group_end` 和下一个 `group_start`。
推荐窗口长度0.5秒、步长0.1秒，并按完整动作组划分训练集和测试集。

对时间 `t`，其事件标签是 `events.csv` 中满足 `timestamp_s <= t` 的最后一行，
持续到下一条事件。`action`是动作类型，`set_index`是组号，`repetition`是组内
次数，`phase`是move、hold、return、rest或组边界。

## 无效深度标签处理

共有{len(invalid_intervals)}段连续无效区间，其中{long_invalid_count}段长于
{maximum_interpolation_gap:.2f}秒。训练时：

- 使用 `depth_skeleton.csv` 中 `valid=1` 的标签；
- `quality_reason=interpolated_short_gap` 是程序已完成的短缺失修复，可以使用；
- 所有 `valid=0` 标签必须从监督损失中排除；
- 不得跨长缺失区域强制插值；
- 如果一个0.5秒窗口内有效标签不足80%，直接丢弃整个窗口。

所有缺失的准确位置以 `invalid_depth_intervals.csv` 为准。其余有效片段是否用于
训练，还应同时结合 `PACKAGE_MANIFEST.yaml` 中的源质量状态和各传感器频率判断。

## 子集选择

只训练YZ模型时，选择 `completed_groups.csv` 中 `subset=yz_primary` 的动作。
训练完整XYZ模型时可加入 `subset=extra_3d`，包括侧平举、水平扫动、对角线、
倾斜椭圆和侧平举位屈肘。

## 深度视频

`depth_video.mp4` 体积较大，未放进ZIP；原始位置记录在
`PACKAGE_MANIFEST.yaml`。视频采用实际墙钟时间，CSV采用删除等待后的压缩时间。
在视频中定位动作时应使用 `metadata.original.yaml` 的
`wall_start_s/wall_end_s`，不能直接使用压缩后的 `start_s`。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    checksum_lines = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "checksums.sha256":
            checksum_lines.append(f"{sha256(path)}  {path.name}")
    (output / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="ascii")

    zip_path = output.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file():
                archive.write(path, arcname=f"{output.name}/{path.name}")
    print(output)
    print(zip_path)


if __name__ == "__main__":
    main()
