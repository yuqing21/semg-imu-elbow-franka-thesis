"""Review and explicitly accept a recoverable quality-failed recording.

This utility is intentionally conservative: it only fills bounded camera gaps,
keeps a byte-for-byte backup of the original depth CSV, records the exception in
metadata, and never silently changes the sEMG or IMU streams.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml


INTERPOLATED_COLUMNS = [
    "right_shoulder_x_m", "right_shoulder_y_m", "right_shoulder_z_m",
    "right_elbow_x_m", "right_elbow_y_m", "right_elbow_z_m",
    "right_wrist_x_m", "right_wrist_y_m", "right_wrist_z_m",
    "depth_shoulder_flexion_anatomical_deg",
    "depth_elbow_flexion_anatomical_deg",
    "depth_shoulder_flexion_raw_deg", "depth_elbow_flexion_raw_deg",
    "depth_shoulder_flexion_deg", "depth_elbow_flexion_deg",
]


def _rate(times: np.ndarray) -> float:
    return float((len(times) - 1) / max(times[-1] - times[0], 1e-9))


def _invalid_runs(valid: np.ndarray, times: np.ndarray) -> list[tuple[int, int, float]]:
    runs: list[tuple[int, int, float]] = []
    index = 0
    while index < len(valid):
        if valid[index]:
            index += 1
            continue
        end = index
        while end + 1 < len(valid) and not valid[end + 1]:
            end += 1
        if index == 0 or end + 1 >= len(valid):
            raise ValueError("存在首尾无效相机帧；请先裁剪，不能外推补值")
        runs.append((index, end, float(times[end + 1] - times[index - 1])))
        index = end + 1
    return runs


def _append_manifest(root: Path, metadata: dict) -> None:
    path = root / "dataset_manifest.csv"
    fields = ["subject_id", "session_id", "trial_id", "split", "use"]
    row = {name: str(metadata[name]) for name in fields[:-1]} | {"use": "1"}
    existing: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            existing = list(csv.DictReader(handle))
    key = tuple(row[name] for name in fields[:3])
    if any(tuple(item[name] for name in fields[:3]) == key for item in existing):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not existing:
            writer.writeheader()
        writer.writerow(row)


def repair_semg_timestamps(directory: Path) -> dict:
    """Replace batched duplicate PC timestamps with an order-preserving timeline."""
    directory = directory.resolve()
    semg_path = directory / "semg.csv"
    backup_path = directory / "semg_before_timestamp_repair.csv"
    metadata_path = directory / "metadata.yaml"
    frame = pd.read_csv(semg_path)
    times = pd.to_numeric(frame["timestamp_s"], errors="raise").to_numpy(float)
    duplicate_or_reverse = int(np.count_nonzero(np.diff(times) <= 0))
    if duplicate_or_reverse == 0:
        return {"repaired": False, "samples": int(len(frame)), "duplicate_steps": 0}
    if len(frame) < 2 or times[-1] <= times[0]:
        raise ValueError("sEMG时间范围无效，无法保序重建")
    if backup_path.exists():
        raise FileExistsError(f"sEMG时间戳备份已存在：{backup_path}")
    observed_rate = float((len(times) - 1) / (times[-1] - times[0]))
    if observed_rate < 420.0:
        raise ValueError(f"sEMG重建频率仅{observed_rate:.3f}Hz，低于420Hz")
    # 串口一次读取多行时，它们会获得同一个PC接收时刻。样本顺序仍可靠，
    # 因而在原首尾时刻之间均匀展开，既保持顺序，也不改变录制时长。
    frame["timestamp_s"] = np.linspace(times[0], times[-1], len(times))
    shutil.copy2(semg_path, backup_path)
    frame.to_csv(semg_path, index=False, encoding="utf-8-sig", float_format="%.9f")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    metadata["summary"]["semg_samples"] = int(len(frame))
    metadata["summary"]["semg_observed_rate_hz"] = observed_rate
    acceptance = metadata.setdefault("manual_acceptance", {})
    acceptance["semg_timestamp_repair"] = {
        "reason": "serial batch rows shared one PC receive timestamp",
        "method": "uniform order-preserving expansion over original start/end time",
        "duplicate_or_nonincreasing_steps": duplicate_or_reverse,
        "observed_rate_hz": observed_rate,
        "original_semg_csv": backup_path.name,
    }
    metadata_path.write_text(
        yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return {
        "repaired": True,
        "samples": int(len(frame)),
        "duplicate_steps": duplicate_or_reverse,
        "observed_rate_hz": observed_rate,
    }


def accept_trial(directory: Path, maximum_gap_s: float = 0.50,
                 minimum_camera_rate_hz: float = 15.0) -> dict:
    directory = directory.resolve()
    metadata_path = directory / "metadata.yaml"
    depth_path = directory / "depth_angles.csv"
    backup_path = directory / "depth_angles_before_manual_acceptance.csv"
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") not in {"quality_failed", "complete"}:
        raise ValueError(f"不支持的trial状态：{metadata.get('status')}")
    if backup_path.exists():
        raise FileExistsError(f"验收备份已存在，拒绝重复处理：{backup_path}")

    frame = pd.read_csv(depth_path)
    times = pd.to_numeric(frame["timestamp_s"], errors="raise").to_numpy(float)
    valid = pd.to_numeric(frame["valid"], errors="coerce").fillna(0).eq(1).to_numpy()
    observed_rate = _rate(times)
    if observed_rate < minimum_camera_rate_hz:
        raise ValueError(
            f"相机频率{observed_rate:.3f}Hz低于降级接收下限{minimum_camera_rate_hz:.3f}Hz"
        )
    runs = _invalid_runs(valid, times)
    if runs and max(gap for _start, _end, gap in runs) > maximum_gap_s:
        raise ValueError(f"最长内部缺口超过降级接收上限{maximum_gap_s:.3f}s：{runs}")

    missing_columns = [name for name in INTERPOLATED_COLUMNS if name not in frame.columns]
    if missing_columns:
        raise KeyError(f"depth_angles.csv缺少列：{missing_columns}")
    # 只利用前后两侧的有效测量按时间线性插值，避免引入无界外推。
    valid_indices = np.flatnonzero(valid)
    for column in INTERPOLATED_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        if not np.isfinite(values[valid_indices]).all():
            raise ValueError(f"有效相机帧的{column}仍含空值")
        values[~valid] = np.interp(times[~valid], times[valid], values[valid])
        frame[column] = values
    frame.loc[~valid, "valid"] = 1
    frame.loc[~valid, "quality_reason"] = "interpolated_bounded_gap"
    frame.loc[~valid, "minimum_confidence"] = 0.0
    for column in ("shoulder_source", "elbow_source", "wrist_source"):
        if column in frame.columns:
            frame.loc[~valid, column] = "interpolated"

    shutil.copy2(depth_path, backup_path)
    frame.to_csv(depth_path, index=False, encoding="utf-8-sig", float_format="%.9g")

    maximum_sample_gap = float(np.max(np.diff(times)))
    original_summary = dict(metadata["summary"]["depth"])
    metadata["status"] = "complete"
    metadata["depth"]["minimum_rate_hz"] = float(minimum_camera_rate_hz)
    metadata["depth"]["maximum_valid_gap_s"] = float(maximum_sample_gap)
    metadata["depth"]["quality_guards"]["short_gap_policy"] = (
        f"manual review: linearly interpolate bounded gaps <= {maximum_gap_s:.3f}s"
    )
    metadata["depth"]["quality_guards"]["long_gap_policy"] = (
        f"reject gaps > {maximum_gap_s:.3f}s"
    )
    metadata["manual_acceptance"] = {
        "accepted": True,
        "reason": "slow YZ-plane demo; all non-camera streams passed and camera gaps were bounded",
        "original_status": "quality_failed",
        "original_depth_summary": original_summary,
        "minimum_accepted_camera_rate_hz": float(minimum_camera_rate_hz),
        "maximum_accepted_bounded_gap_s": float(maximum_gap_s),
        "interpolated_camera_frames": int(np.count_nonzero(~valid)),
        "interpolated_runs": [
            {"start_row": start, "end_row": end, "bounded_gap_s": gap}
            for start, end, gap in runs
        ],
        "interpolation": "linear in timestamp between adjacent valid 3D points and angles",
        "original_depth_csv": backup_path.name,
    }
    metadata["summary"]["depth"] = {
        "samples": int(len(frame)),
        "valid_samples": int(len(frame)),
        "quality_span_samples": int(len(frame)),
        "valid_ratio": 1.0,
        "observed_rate_hz": observed_rate,
        "maximum_valid_gap_s": maximum_sample_gap,
        "interpolated_samples": int(np.count_nonzero(~valid)),
    }
    metadata_path.write_text(
        yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    _append_manifest(directory.parents[2], metadata)
    return metadata["manual_acceptance"] | {
        "observed_camera_rate_hz": observed_rate,
        "maximum_sample_gap_s": maximum_sample_gap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="人工复核并降级接收可恢复的录制trial")
    parser.add_argument("trial_directory", type=Path)
    parser.add_argument("--maximum-gap", type=float, default=0.50)
    parser.add_argument("--minimum-camera-rate", type=float, default=15.0)
    args = parser.parse_args()
    result = accept_trial(args.trial_directory, args.maximum_gap, args.minimum_camera_rate)
    print(yaml.safe_dump(result, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
