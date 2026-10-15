"""Package accepted raw trials into NNtrain's exact prepared-NPZ schema."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NNTRAIN_SRC = PROJECT_ROOT / "NNtrain" / "src"
if str(NNTRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(NNTRAIN_SRC))

from bishe_ai.data.windows import Standardizer, TrialData, make_windows  # noqa: E402

from .record import FUSED_IMU_COLUMNS  # noqa: E402


DEFAULT_RAW_ROOT = PROJECT_ROOT / "NNtrain" / "data" / "raw" / "self_recorded_shoulder_elbow"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "NNtrain" / "data" / "processed" / "self_recorded_shoulder_elbow"
    / "shoulder_elbow_fusion_v1.npz"
)
SEMG_COLUMNS = ["emg_1", "emg_2", "emg_3", "emg_4", "emg_6"]
TARGET_COLUMNS = ["depth_shoulder_flexion_deg", "depth_elbow_flexion_deg"]


def _numeric(frame: pd.DataFrame, columns: list[str], path: Path) -> np.ndarray:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{path}缺少列：{missing}")
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}的{columns}含空值、NaN或无穷值")
    return values


def _time(frame: pd.DataFrame, path: Path) -> np.ndarray:
    values = _numeric(frame, ["timestamp_s"], path)[:, 0]
    if len(values) < 2 or np.any(np.diff(values) <= 0):
        raise ValueError(f"{path} timestamp_s必须严格递增且至少有2行")
    return values


def _rate(values: np.ndarray) -> float:
    return float((len(values) - 1) / max(values[-1] - values[0], 1e-9))


def _interpolate(time_from: np.ndarray, values: np.ndarray, time_to: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.interp(time_to, time_from, values[:, index]) for index in range(values.shape[1])]
    ).astype(np.float32)


def _trial_directory(root: Path, row: pd.Series) -> Path:
    return root / str(row.subject_id) / str(row.session_id) / str(row.trial_id)


def load_manifest(root: Path, allow_subject_overlap: bool = False) -> pd.DataFrame:
    path = root / "dataset_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"缺少数据集清单：{path}")
    frame = pd.read_csv(path, dtype=str).fillna("")
    required = {"subject_id", "session_id", "trial_id", "split", "use"}
    if not required.issubset(frame.columns):
        raise KeyError(f"manifest缺少列：{sorted(required.difference(frame.columns))}")
    frame = frame.loc[frame.use.str.lower().isin(("1", "true", "yes"))].copy()
    invalid = sorted(set(frame.split).difference(("train", "val", "test")))
    if invalid:
        raise ValueError(f"manifest包含无效split：{invalid}")
    split_count = frame.groupby("subject_id")["split"].nunique()
    leaking = split_count[split_count > 1].index.tolist()
    if leaking and not allow_subject_overlap:
        raise ValueError(f"受试者跨train/val/test导致数据泄漏：{leaking}")
    if frame.duplicated(["subject_id", "session_id", "trial_id"]).any():
        raise ValueError("manifest包含重复trial")
    return frame


def load_trial(directory: Path, feature_rate_hz: float, maximum_depth_gap_s: float) -> tuple[TrialData, dict[str, Any]]:
    metadata_path = directory / "metadata.yaml"
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise ValueError(f"{directory}未通过录制质量门槛：status={metadata.get('status')}")
    semg_path = directory / "semg.csv"
    imu_path = directory / "imu_fused.csv"
    depth_path = directory / "depth_angles.csv"
    semg_frame = pd.read_csv(semg_path)
    imu_frame = pd.read_csv(imu_path)
    depth_frame = pd.read_csv(depth_path)
    semg_time = _time(semg_frame, semg_path)
    imu_time = _time(imu_frame, imu_path)
    depth_all_time = _time(depth_frame, depth_path)
    semg_rate = _rate(semg_time)
    imu_rate = _rate(imu_time)
    depth_rate = _rate(depth_all_time)
    minimums = {
        "sEMG": float(metadata["semg"]["minimum_rate_hz"]),
        "IMU融合": 0.95 * float(metadata["imu"]["fused_rate_hz"]),
        "深度相机": float(metadata["depth"]["minimum_rate_hz"]),
    }
    observed = {"sEMG": semg_rate, "IMU融合": imu_rate, "深度相机": depth_rate}
    failed = {name: value for name, value in observed.items() if value < minimums[name]}
    if failed:
        raise ValueError(f"{directory}频率不达标：observed={failed}, minimum={minimums}")

    semg = _numeric(semg_frame, SEMG_COLUMNS, semg_path)
    imu = _numeric(imu_frame, FUSED_IMU_COLUMNS, imu_path)
    if "valid" not in depth_frame.columns:
        raise KeyError(f"{depth_path}缺少valid列")
    valid_all = pd.to_numeric(depth_frame["valid"], errors="coerce").fillna(0).to_numpy() == 1
    valid_indices = np.flatnonzero(valid_all)
    if len(valid_indices) < 2:
        raise ValueError(f"{depth_path}有效骨架帧不足")
    first_valid_index = int(valid_indices[0])
    last_valid_index = int(valid_indices[-1])
    trimmed_leading_frames = first_valid_index
    trimmed_trailing_frames = len(depth_frame) - last_valid_index - 1
    # 起身去按键等离场帧只位于首尾，不属于动作数据，先裁掉再判断内部断档。
    depth_work = depth_frame.iloc[first_valid_index:last_valid_index + 1].copy()
    valid = pd.to_numeric(depth_work["valid"], errors="coerce").fillna(0).to_numpy() == 1
    valid_depth = depth_work.loc[valid].copy()
    depth_time = _time(valid_depth, depth_path)
    maximum_internal_gap_s = float(np.max(np.diff(depth_time)))
    if maximum_internal_gap_s > maximum_depth_gap_s:
        raise ValueError(
            f"{depth_path}内部有效骨架断档{maximum_internal_gap_s:.3f}s，"
            f"超过上限{maximum_depth_gap_s:.3f}s；长缺失不会强行插值"
        )
    interpolated_short_gap_frames = int(np.count_nonzero(~valid))
    target = _numeric(valid_depth, TARGET_COLUMNS, depth_path)
    if np.any((target < -5.0) | (target > 185.0)):
        raise ValueError(f"{depth_path}肩肘角超出合理范围[-5,185]°")

    common_start = max(semg_time[0], imu_time[0], depth_time[0])
    common_end = min(semg_time[-1], imu_time[-1], depth_time[-1])
    first_tick = np.ceil(common_start * feature_rate_hz) / feature_rate_hz
    timeline = np.arange(first_tick, common_end + 1e-9, 1.0 / feature_rate_hz)
    if len(timeline) < max(10, int(feature_rate_hz)):
        raise ValueError(f"{directory}同步交集不足1秒")
    trial = TrialData(
        subject=str(metadata["subject_id"]),
        trial=f"{metadata['session_id']}/{metadata['trial_id']}",
        semg=_interpolate(semg_time, semg, timeline),
        imu=_interpolate(imu_time, imu, timeline),
        target=_interpolate(depth_time, target, timeline),
    )
    trial.validate()
    return trial, {
        "directory": str(directory),
        "subject_id": trial.subject,
        "trial": trial.trial,
        "raw_rates_hz": observed,
        "depth_quality": {
            "trimmed_leading_invalid_frames": trimmed_leading_frames,
            "trimmed_trailing_invalid_frames": trimmed_trailing_frames,
            "interpolated_short_gap_frames": interpolated_short_gap_frames,
            "maximum_internal_valid_gap_s": maximum_internal_gap_s,
            "maximum_allowed_gap_s": maximum_depth_gap_s,
        },
        "aligned_samples": len(timeline),
        "aligned_duration_s": float(timeline[-1] - timeline[0]),
    }


def _steps(milliseconds: float, rate_hz: float, name: str, allow_zero: bool = False) -> int:
    exact = milliseconds * rate_hz / 1000.0
    rounded = round(exact)
    if (rounded < 0 if allow_zero else rounded <= 0) or not np.isclose(exact, rounded):
        raise ValueError(f"{name}={milliseconds}ms在{rate_hz}Hz下不是整数步")
    return int(rounded)


def package_dataset(
    raw_root: Path,
    output: Path,
    feature_rate_hz: float = 50.0,
    window_ms: float = 500.0,
    stride_ms: float = 100.0,
    horizon_ms: float = 100.0,
    maximum_depth_gap_s: float = 0.15,
    allow_subject_overlap: bool = False,
    no_validation: bool = False,
) -> Path:
    manifest = load_manifest(raw_root, allow_subject_overlap=allow_subject_overlap)
    trials_by_split: dict[str, list[TrialData]] = {name: [] for name in ("train", "val", "test")}
    diagnostics: list[dict[str, Any]] = []
    for _, row in manifest.iterrows():
        trial, report = load_trial(_trial_directory(raw_root, row), feature_rate_hz, maximum_depth_gap_s)
        trials_by_split[str(row.split)].append(trial)
        diagnostics.append({"split": str(row.split), **report})
    required_splits = ("train", "test") if no_validation else ("train", "val", "test")
    empty = [name for name in required_splits if not trials_by_split[name]]
    if empty:
        raise ValueError(f"正式数据集缺少必要的完整trial划分：{empty}")

    semg_scaler = Standardizer().fit(trial.semg for trial in trials_by_split["train"])
    imu_scaler = Standardizer().fit(trial.imu for trial in trials_by_split["train"])
    target_scaler = Standardizer().fit(trial.target for trial in trials_by_split["train"])
    window_steps = _steps(window_ms, feature_rate_hz, "window_ms")
    stride_steps = _steps(stride_ms, feature_rate_hz, "stride_ms")
    horizon_steps = _steps(horizon_ms, feature_rate_hz, "horizon_ms", allow_zero=True)
    arrays: dict[str, np.ndarray] = {}
    window_counts: dict[str, int] = {}
    for split, trials in trials_by_split.items():
        if not trials:
            arrays[f"semg_{split}"] = np.empty(
                (0, window_steps, len(SEMG_COLUMNS)), dtype=np.float32
            )
            arrays[f"imu_{split}"] = np.empty(
                (0, window_steps, len(FUSED_IMU_COLUMNS)), dtype=np.float32
            )
            arrays[f"target_{split}"] = np.empty(
                (0, len(TARGET_COLUMNS)), dtype=np.float32
            )
            window_counts[split] = 0
            continue
        normalized = [
            TrialData(
                subject=trial.subject,
                trial=trial.trial,
                semg=semg_scaler.transform(trial.semg),
                imu=imu_scaler.transform(trial.imu),
                target=target_scaler.transform(trial.target),
            )
            for trial in trials
        ]
        semg, imu, target, _metadata = make_windows(
            normalized, window_steps, stride_steps, horizon_steps
        )
        arrays[f"semg_{split}"] = semg
        arrays[f"imu_{split}"] = imu
        arrays[f"target_{split}"] = target
        window_counts[split] = len(target)

    metadata = {
        "schema": "NNtrain_prepared_npz_v1",
        "task": "past_semg_dual_imu_to_future_depth_shoulder_elbow_angles",
        "feature_rate_hz": feature_rate_hz,
        "window_ms": window_ms,
        "window_steps": window_steps,
        "stride_ms": stride_ms,
        "stride_steps": stride_steps,
        "horizon_ms": horizon_ms,
        "horizon_steps": horizon_steps,
        "semg_channels": SEMG_COLUMNS,
        "imu_channels": FUSED_IMU_COLUMNS,
        "targets": TARGET_COLUMNS,
        "target_unit": "degree",
        "window_counts": window_counts,
        "subject_independent_split": not allow_subject_overlap,
        "split_unit": "complete_trial",
        "same_person_engineering_demo": allow_subject_overlap,
        "has_validation_split": not no_validation,
        "checkpoint_monitor": "train_loss" if no_validation else "val_loss",
        "trials": diagnostics,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **arrays,
        semg_mean=semg_scaler.mean.astype(np.float32),
        semg_scale=semg_scaler.scale.astype(np.float32),
        imu_mean=imu_scaler.mean.astype(np.float32),
        imu_scale=imu_scaler.scale.astype(np.float32),
        target_mean=target_scaler.mean.astype(np.float32),
        target_scale=target_scaler.scale.astype(np.float32),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="打包成NNtrain可直接读取的肩肘训练NPZ")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature-rate", type=float, default=50.0)
    parser.add_argument("--window-ms", type=float, default=500.0)
    parser.add_argument("--stride-ms", type=float, default=100.0)
    parser.add_argument("--horizon-ms", type=float, default=100.0)
    parser.add_argument(
        "--maximum-depth-gap-s", type=float, default=0.11,
        help="内部有效深度帧最大间隔；30Hz下允许缺1–2帧，拒绝更长断档",
    )
    parser.add_argument(
        "--allow-subject-overlap", action="store_true",
        help="仅用于同一佩戴者工程演示；仍按完整trial划分，不能声称跨人泛化",
    )
    parser.add_argument(
        "--no-validation", action="store_true",
        help="不建立验证集；模型选择只能依据训练损失，test仅在训练后评估一次",
    )
    return parser


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    output = package_dataset(
        args.raw_root.resolve(), args.output.resolve(), args.feature_rate,
        args.window_ms, args.stride_ms, args.horizon_ms, args.maximum_depth_gap_s,
        args.allow_subject_overlap, args.no_validation,
    )
    print(f"NNtrain数据集已生成：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
