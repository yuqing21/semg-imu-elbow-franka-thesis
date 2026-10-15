from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bishe_ai.data.body_frame import estimate_static_body_frame
from bishe_ai.data.preprocessing import preprocess_imu, preprocess_semg_envelope
from bishe_ai.data.windows import TrialData

MANIFEST_COLUMNS = ("subject_id", "session_id", "trial_id", "split", "use")
POINT_COLUMNS = {
    "left_shoulder": [f"left_shoulder_{axis}_m" for axis in "xyz"],
    "right_shoulder": [f"right_shoulder_{axis}_m" for axis in "xyz"],
    "spine_chest": [f"spine_chest_{axis}_m" for axis in "xyz"],
    "left_wrist": [f"left_wrist_{axis}_m" for axis in "xyz"],
    "right_wrist": [f"right_wrist_{axis}_m" for axis in "xyz"],
}


def _active(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_manifest(root: Path, allow_subject_overlap: bool = False) -> pd.DataFrame:
    path = root / "dataset_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Recording manifest not found: {path}. Run scripts/create_recording_trial.py first."
        )
    frame = pd.read_csv(path, dtype=str).fillna("")
    missing = set(MANIFEST_COLUMNS).difference(frame.columns)
    if missing:
        raise KeyError(f"{path} is missing columns {sorted(missing)}")
    frame = frame.loc[frame["use"].map(_active), list(MANIFEST_COLUMNS)].copy()
    if frame.empty:
        raise ValueError(f"{path} contains no rows with use=1")
    frame["split"] = frame["split"].str.strip().str.lower()
    invalid = sorted(set(frame["split"]).difference({"train", "val", "test"}))
    if invalid:
        raise ValueError(f"Invalid split values in {path}: {invalid}")
    duplicates = frame.duplicated(["subject_id", "session_id", "trial_id"], keep=False)
    if duplicates.any():
        rows = frame.loc[duplicates, ["subject_id", "session_id", "trial_id"]]
        raise ValueError(f"Duplicate trials in {path}: {rows.to_dict(orient='records')}")
    if not allow_subject_overlap:
        split_counts = frame.groupby("subject_id")["split"].nunique()
        overlapping = split_counts[split_counts > 1].index.tolist()
        if overlapping:
            raise ValueError(
                "Subjects occur in more than one split: "
                f"{overlapping}. This leaks subject identity. For an engineering-only same-person "
                "run, pass --allow-subject-overlap and split by complete sessions/trials."
            )
    return frame


def trial_directory(root: Path, row: pd.Series) -> Path:
    return root / row["subject_id"] / row["session_id"] / row["trial_id"]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required recording file not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Recording file has a header but no samples: {path}")
    return frame


def _numeric_columns(frame: pd.DataFrame, path: Path, names: list[str]) -> np.ndarray:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise KeyError(f"{path} is missing columns {missing}; available={list(frame.columns)}")
    values = frame[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains empty, nonnumeric, NaN, or infinite values in {names}")
    return values


def _time(frame: pd.DataFrame, path: Path, offset: float) -> np.ndarray:
    values = _numeric_columns(frame, path, ["timestamp_s"])[:, 0] + offset
    if len(values) < 2 or np.any(np.diff(values) <= 0):
        raise ValueError(f"timestamp_s must be strictly increasing in {path}")
    return values


def _observed_rate(time_values: np.ndarray) -> float:
    return float(1.0 / np.median(np.diff(time_values)))


def _check_rate(name: str, observed: float, expected: float, path: Path) -> None:
    relative_error = abs(observed - expected) / expected
    if relative_error > 0.05:
        raise ValueError(
            f"{name} timestamp rate is {observed:.3f} Hz but metadata says {expected:.3f} Hz "
            f"in {path}; fix timestamps or metadata before training"
        )


def _resampled_time(start: float, samples: int, rate: float) -> np.ndarray:
    return start + np.arange(samples, dtype=np.float64) / rate


def _interpolate(time_from: np.ndarray, values: np.ndarray, time_to: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.interp(time_to, time_from, values[:, index]) for index in range(values.shape[1])]
    ).astype(np.float32)


def load_recorded_trial(
    directory: Path,
    feature_rate_hz: float = 100.0,
) -> tuple[TrialData, dict[str, Any]]:
    metadata_path = directory / "metadata.yaml"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Required metadata file not found: {metadata_path}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata.yaml must contain a mapping: {metadata_path}")

    semg_path = directory / "semg.csv"
    imu_path = directory / "imu.csv"
    depth_path = directory / "depth_skeleton.csv"
    semg_frame = _read_csv(semg_path)
    imu_frame = _read_csv(imu_path)
    depth_frame = _read_csv(depth_path)

    semg_cfg = metadata["semg"]
    imu_cfg = metadata["imu"]
    depth_cfg = metadata["depth"]
    semg_names = [str(value) for value in semg_cfg["channels"]]
    imu_names = [str(value) for value in imu_cfg["channels"]]
    semg_rate = float(semg_cfg["sample_rate_hz"])
    imu_rate = float(imu_cfg["sample_rate_hz"])
    semg_time = _time(semg_frame, semg_path, float(semg_cfg.get("time_offset_s", 0.0)))
    imu_time = _time(imu_frame, imu_path, float(imu_cfg.get("time_offset_s", 0.0)))
    depth_time = _time(depth_frame, depth_path, float(depth_cfg.get("time_offset_s", 0.0)))
    _check_rate("sEMG", _observed_rate(semg_time), semg_rate, semg_path)
    _check_rate("IMU", _observed_rate(imu_time), imu_rate, imu_path)

    semg_raw = _numeric_columns(semg_frame, semg_path, semg_names)
    imu_raw = _numeric_columns(imu_frame, imu_path, imu_names)
    semg = preprocess_semg_envelope(
        semg_raw,
        sample_rate=semg_rate,
        target_rate=feature_rate_hz,
        bandpass_hz=tuple(float(value) for value in semg_cfg.get("bandpass_hz", [20, 450])),
        line_frequency_hz=float(metadata.get("power_line_hz", 50.0)),
        rms_window_ms=float(semg_cfg.get("rms_window_ms", 50.0)),
    )
    imu = preprocess_imu(
        imu_raw,
        sample_rate=imu_rate,
        target_rate=feature_rate_hz,
        lowpass_hz=float(imu_cfg.get("lowpass_hz", 20.0)),
    )
    semg_feature_time = _resampled_time(semg_time[0], len(semg), feature_rate_hz)
    imu_feature_time = _resampled_time(imu_time[0], len(imu), feature_rate_hz)

    arm = str(metadata.get("arm", "right")).lower()
    calibration_seconds = float(metadata.get("calibration_seconds", 3.0))
    confidence_name = f"{arm}_wrist_confidence"
    confidence = _numeric_columns(depth_frame, depth_path, [confidence_name])[:, 0]
    point_names = [
        *POINT_COLUMNS["left_shoulder"],
        *POINT_COLUMNS["right_shoulder"],
        *POINT_COLUMNS["spine_chest"],
        *POINT_COLUMNS[f"{arm}_wrist"],
    ]
    point_values = _numeric_columns(depth_frame, depth_path, point_names)
    point_lookup = {name: index for index, name in enumerate(point_names)}

    def point(name: str) -> np.ndarray:
        return point_values[:, [point_lookup[column] for column in POINT_COLUMNS[name]]]

    threshold = float(depth_cfg.get("wrist_confidence_threshold", 0.5))
    calibration = (depth_time <= depth_time[0] + calibration_seconds) & (confidence >= threshold)
    if int(calibration.sum()) < 5:
        raise ValueError(
            f"Need at least 5 confident depth frames during the first {calibration_seconds}s "
            f"stationary calibration in {depth_path}"
        )
    body_frame = estimate_static_body_frame(
        point("left_shoulder")[calibration],
        point("right_shoulder")[calibration],
        point("spine_chest")[calibration],
        arm=arm,
    )
    valid_depth = confidence >= threshold
    valid_time = depth_time[valid_depth]
    if len(valid_time) < 2:
        raise ValueError(f"Not enough confident wrist frames in {depth_path}")
    maximum_gap = float(depth_cfg.get("maximum_gap_s", 0.2))
    if np.max(np.diff(valid_time)) > maximum_gap:
        raise ValueError(
            f"Depth Ground Truth gap exceeds {maximum_gap}s in {depth_path}; "
            "do not silently interpolate long tracking failures"
        )
    wrist_xyz = body_frame.transform_points(point(f"{arm}_wrist")[valid_depth])

    common_start = max(
        semg_feature_time[0],
        imu_feature_time[0],
        valid_time[0],
        depth_time[0] + calibration_seconds,
    )
    common_end = min(semg_feature_time[-1], imu_feature_time[-1], valid_time[-1])
    if common_end - common_start < 0.5:
        raise ValueError(
            f"Less than 0.5s of synchronized movement remains in {directory}; "
            "check timestamps and time_offset_s"
        )
    first_tick = np.ceil(common_start * feature_rate_hz) / feature_rate_hz
    timeline = np.arange(first_tick, common_end + 1e-9, 1.0 / feature_rate_hz)
    semg_aligned = _interpolate(semg_feature_time, semg, timeline)
    imu_aligned = _interpolate(imu_feature_time, imu, timeline)
    target_aligned = _interpolate(valid_time, wrist_xyz, timeline)

    subject = str(metadata["subject_id"])
    session = str(metadata["session_id"])
    trial_id = str(metadata["trial_id"])
    trial = TrialData(
        subject=subject,
        trial=f"{session}/{trial_id}",
        semg=semg_aligned,
        imu=imu_aligned,
        target=target_aligned,
    )
    trial.validate()
    diagnostics = {
        "directory": str(directory),
        "subject_id": subject,
        "session_id": session,
        "trial_id": trial_id,
        "semg_observed_rate_hz": _observed_rate(semg_time),
        "imu_observed_rate_hz": _observed_rate(imu_time),
        "depth_observed_rate_hz": _observed_rate(depth_time),
        "feature_rate_hz": feature_rate_hz,
        "aligned_samples": len(timeline),
        "aligned_duration_s": float(timeline[-1] - timeline[0]),
        "semg_channels": semg_names,
        "imu_channels": imu_names,
        "target": ["wrist_x_body_m", "wrist_y_body_m", "wrist_z_body_m"],
    }
    return trial, diagnostics
