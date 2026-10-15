from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .body_frame import BodyFrame, dynamic_body_coordinates, estimate_static_body_frame
from .preprocessing import (
    normalize_semg_envelope_per_trial,
    preprocess_imu,
    preprocess_semg_envelope,
    remove_gyro_bias_per_trial,
)
from .windows import TrialData


SEMG_CHANNELS = ("IM EMG4", "IM EMG5", "IM EMG6")
IMU_CHANNELS = tuple(
    f"{quantity}{axis}{sensor}"
    for sensor in range(1, 7)
    for quantity in ("ACC", "GYRO")
    for axis in "XYZ"
)
STATIC_MARKERS = ("LSHO", "RSHO", "STUR")
TARGET_MARKERS = ("RRAD", "RULN", "LSHO", "RSHO", "STUR")
JOINT4_CHANNELS = ("arm_flex_r", "arm_add_r", "arm_rot_r", "elbow_flex_r")
JOINT8_CHANNELS = (
    "SC_y",
    "SC_x",
    "SC_z",
    "arm_flex_r",
    "arm_add_r",
    "arm_rot_r",
    "elbow_flex_r",
    "pro_sup_r",
)

SUBJECT_SPLITS = {
    "train": [f"P{index:02d}" for index in range(1, 10)],
    "val": ["P10", "P11"],
    "test": ["P12", "P13"],
}


@dataclass(frozen=True)
class TrialFiles:
    subject: str
    exercise: str
    trial_id: str
    emg_path: Path
    imu_path: Path
    marker_path: Path
    ik_path: Path | None = None


@dataclass(frozen=True)
class TrcData:
    path: Path
    rate_hz: float
    units: str
    declared_num_frames: int
    frame_numbers: np.ndarray
    time_s: np.ndarray
    markers_m: dict[str, np.ndarray]


@dataclass(frozen=True)
class MotData:
    path: Path
    in_degrees: bool
    declared_num_rows: int
    declared_num_columns: int
    actual_num_rows: int
    time_s: np.ndarray
    coordinates: dict[str, np.ndarray]


def _casefold_index(paths: Iterable[Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in paths:
        key = path.stem.casefold()
        if key in result:
            raise ValueError(f"Duplicate case-insensitive trial stem: {result[key]} and {path}")
        result[key] = path
    return result


def discover_trials(raw_root: Path) -> tuple[list[TrialFiles], dict[str, list[str]]]:
    """Match EMG, IMU, and marker files by subject/exercise/trial stem."""
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"ULTRA-MoCap root does not exist: {root}")

    trials: list[TrialFiles] = []
    sensor_only: list[str] = []
    missing_sensor: list[str] = []
    for subject_dir in sorted(root.glob("P[0-9][0-9]")):
        if not subject_dir.is_dir():
            continue
        for exercise_dir in sorted(path for path in subject_dir.iterdir() if path.is_dir()):
            emg_dir = exercise_dir / "EMG"
            imu_dir = exercise_dir / "IMU"
            marker_dir = exercise_dir / "Raw Marker"
            if not (emg_dir.is_dir() and imu_dir.is_dir() and marker_dir.is_dir()):
                continue
            emg = _casefold_index(emg_dir.glob("*.csv"))
            imu = _casefold_index(imu_dir.glob("*.csv"))
            marker = _casefold_index(marker_dir.glob("*.trc"))
            ik_dir = exercise_dir / "Raw IK"
            ik = _casefold_index(ik_dir.glob("*.mot")) if ik_dir.is_dir() else {}
            common = sorted(set(emg) & set(imu) & set(marker))
            for key in common:
                trials.append(
                    TrialFiles(
                        subject=subject_dir.name.upper(),
                        exercise=exercise_dir.name,
                        trial_id=marker[key].stem,
                        emg_path=emg[key],
                        imu_path=imu[key],
                        marker_path=marker[key],
                        ik_path=ik.get(key),
                    )
                )
            relative = f"{subject_dir.name}/{exercise_dir.name}"
            sensor_only.extend(
                f"{relative}/{emg[key].name}"
                for key in sorted((set(emg) & set(imu)) - set(marker))
            )
            missing_sensor.extend(
                f"{relative}/{marker[key].name}"
                for key in sorted(set(marker) - (set(emg) & set(imu)))
            )

    if not trials:
        raise ValueError(f"No matched EMG/IMU/Raw Marker trials found under {root}")
    if missing_sensor:
        raise ValueError(
            "Marker trials are missing matching EMG or IMU files: " + ", ".join(missing_sensor)
        )
    return trials, {
        "sensor_only_trials": sensor_only,
        "missing_sensor_trials": missing_sensor,
        "missing_ik_trials": [
            f"{trial.subject}/{trial.exercise}/{trial.trial_id}"
            for trial in trials
            if trial.ik_path is None
        ],
    }


def read_mot(path: Path, required_coordinates: Iterable[str]) -> MotData:
    """Read selected OpenSim inverse-kinematics coordinates from a MOT file."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        lines = handle.readlines()
    try:
        endheader = next(index for index, line in enumerate(lines) if line.strip() == "endheader")
    except StopIteration as exc:
        raise ValueError(f"MOT file has no endheader marker: {path}") from exc

    metadata: dict[str, str] = {}
    for line in lines[:endheader]:
        if "=" in line:
            key, value = line.strip().split("=", 1)
            metadata[key.casefold()] = value.strip()
    try:
        declared_rows = int(metadata["nrows"])
        declared_columns = int(metadata["ncolumns"])
        in_degrees = metadata["indegrees"].casefold() == "yes"
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid MOT metadata in {path}: {metadata}") from exc
    if not in_degrees:
        raise ValueError(f"Expected OpenSim joint angles in degrees in {path}")

    frame = pd.read_csv(path, sep=r"\s+", skiprows=endheader + 1, engine="python")
    if len(frame.columns) != declared_columns:
        raise ValueError(
            f"MOT column count disagrees with header in {path}: "
            f"declared={declared_columns}, actual={len(frame.columns)}"
        )
    if len(frame) < 2:
        raise ValueError(f"MOT contains fewer than two actual data rows: {path}")
    required = tuple(required_coordinates)
    missing = sorted({"time", *required} - set(frame.columns))
    if missing:
        raise KeyError(f"MOT {path} is missing coordinates {missing}")
    selected = frame.loc[:, ["time", *required]].apply(pd.to_numeric, errors="coerce")
    if selected.isna().any().any():
        raise ValueError(f"MOT contains missing or non-numeric selected values: {path}")
    time_s = selected["time"].to_numpy(dtype=np.float64)
    if len(time_s) < 2 or not np.all(np.diff(time_s) > 0):
        raise ValueError(f"MOT time must be strictly increasing: {path}")
    coordinates = {
        name: selected[name].to_numpy(dtype=np.float64) for name in required
    }
    return MotData(
        path=path,
        in_degrees=in_degrees,
        declared_num_rows=declared_rows,
        declared_num_columns=declared_columns,
        actual_num_rows=len(frame),
        time_s=time_s,
        coordinates=coordinates,
    )


def align_mot_coordinates(
    mot: MotData, target_time_s: np.ndarray, required_coordinates: Iterable[str]
) -> np.ndarray:
    """Select MOT rows at the exact Vicon times used by a processed trial."""
    times = np.asarray(target_time_s, dtype=np.float64)
    indices = np.searchsorted(mot.time_s, times)
    if np.any(indices >= len(mot.time_s)) or not np.allclose(
        mot.time_s[indices], times, atol=1e-7, rtol=0.0
    ):
        raise ValueError(f"MOT and Vicon times are not exactly aligned: {mot.path}")
    values = np.column_stack([mot.coordinates[name][indices] for name in required_coordinates])
    if not np.isfinite(values).all():
        raise ValueError(f"Aligned MOT coordinates contain NaN/Inf: {mot.path}")
    return values


def read_trc(path: Path, required_markers: Iterable[str]) -> TrcData:
    """Read selected markers from a Vicon TRC file and convert positions to metres."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        header = [handle.readline().rstrip("\r\n") for _ in range(5)]
    if any(line == "" for line in header[:4]):
        raise ValueError(f"Incomplete TRC header: {path}")

    metadata_names = header[1].split("\t")
    metadata_values = header[2].split("\t")
    metadata = dict(zip(metadata_names, metadata_values, strict=False))
    try:
        rate_hz = float(metadata["DataRate"])
        num_frames = int(metadata["NumFrames"])
        num_markers = int(metadata["NumMarkers"])
        units = metadata["Units"].strip()
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid TRC metadata in {path}: {metadata}") from exc

    marker_cells = header[3].split("\t")
    marker_names = [marker_cells[2 + 3 * index].strip() for index in range(num_markers)]
    if len(set(marker_names)) != len(marker_names):
        raise ValueError(f"Duplicate marker names in {path}")
    required = tuple(required_markers)
    missing = sorted(set(required) - set(marker_names))
    if missing:
        raise KeyError(f"TRC {path} is missing markers {missing}")

    lookup = {name: index for index, name in enumerate(marker_names)}
    selected_columns = [0, 1]
    for name in required:
        start = 2 + 3 * lookup[name]
        selected_columns.extend((start, start + 1, start + 2))
    frame = pd.read_csv(
        path,
        sep="\t",
        header=None,
        skiprows=5,
        usecols=selected_columns,
        na_values=["", " ", "NaN", "nan"],
        engine="python",
    )
    if len(frame) < 2:
        raise ValueError(f"TRC contains fewer than two actual data rows: {path}")
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    frame_numbers = numeric.loc[:, 0].to_numpy(dtype=np.float64)
    time_s = numeric.loc[:, 1].to_numpy(dtype=np.float64)
    if not np.isfinite(frame_numbers).all() or not np.isfinite(time_s).all():
        raise ValueError(f"TRC has invalid frame/time columns: {path}")
    if len(time_s) > 1 and not np.allclose(np.diff(time_s), 1.0 / rate_hz, atol=1e-6):
        raise ValueError(f"TRC time step does not match DataRate={rate_hz}: {path}")

    unit_key = units.casefold()
    if unit_key == "mm":
        scale = 0.001
    elif unit_key in {"m", "meter", "metre"}:
        scale = 1.0
    else:
        raise ValueError(f"Unsupported TRC position unit {units!r} in {path}")
    markers: dict[str, np.ndarray] = {}
    for name in required:
        start = 2 + 3 * lookup[name]
        markers[name] = (
            numeric.loc[:, [start, start + 1, start + 2]].to_numpy(dtype=np.float64) * scale
        )
    return TrcData(
        path=path,
        rate_hz=rate_hz,
        units=units,
        declared_num_frames=num_frames,
        frame_numbers=frame_numbers.astype(np.int64),
        time_s=time_s,
        markers_m=markers,
    )


def interpolate_marker_gaps(
    values: np.ndarray,
    time_s: np.ndarray,
    *,
    marker_name: str,
    path: Path,
    maximum_gap_s: float,
) -> tuple[np.ndarray, int, float]:
    """Interpolate bounded marker gaps and reject long or unbounded missing runs."""
    points = np.asarray(values, dtype=np.float64).copy()
    times = np.asarray(time_s, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(times):
        raise ValueError(f"Invalid marker array for {marker_name} in {path}: {points.shape}")
    row_valid = np.isfinite(points).all(axis=1)
    missing_count = int((~row_valid).sum())
    if missing_count == 0:
        return points, 0, 0.0
    if row_valid.sum() < 2:
        raise ValueError(f"Marker {marker_name} has fewer than two valid rows in {path}")

    missing_indices = np.flatnonzero(~row_valid)
    runs = np.split(missing_indices, np.flatnonzero(np.diff(missing_indices) > 1) + 1)
    sample_period = float(np.median(np.diff(times)))
    maximum_run_s = max(len(run) * sample_period for run in runs)
    if not row_valid[0] or not row_valid[-1]:
        raise ValueError(f"Marker {marker_name} has an edge gap in {path}; refusing extrapolation")
    if maximum_run_s > maximum_gap_s + 1e-12:
        raise ValueError(
            f"Marker {marker_name} gap {maximum_run_s:.3f}s exceeds "
            f"{maximum_gap_s:.3f}s in {path}"
        )
    for axis in range(3):
        valid = np.isfinite(points[:, axis])
        if not np.array_equal(valid, row_valid):
            raise ValueError(f"Marker {marker_name} has partial-axis gaps in {path}")
        points[:, axis] = np.interp(times, times[valid], points[valid, axis])
    return points, missing_count, maximum_run_s


def load_static_body_frame(
    subject_dir: Path, *, maximum_gap_s: float = 0.2
) -> tuple[BodyFrame, dict[str, object]]:
    subject = subject_dir.name.upper()
    static_path = subject_dir / f"Static_{subject}.trc"
    trc = read_trc(static_path, STATIC_MARKERS)
    filled: dict[str, np.ndarray] = {}
    gaps: dict[str, dict[str, float | int]] = {}
    for marker in STATIC_MARKERS:
        values, count, maximum = interpolate_marker_gaps(
            trc.markers_m[marker],
            trc.time_s,
            marker_name=marker,
            path=static_path,
            maximum_gap_s=maximum_gap_s,
        )
        filled[marker] = values
        gaps[marker] = {"missing_rows": count, "maximum_gap_s": maximum}
    body_frame = estimate_static_body_frame(
        filled["LSHO"], filled["RSHO"], filled["STUR"], arm="right"
    )
    report = {
        "path": str(static_path),
        "rate_hz": trc.rate_hz,
        "declared_frames": trc.declared_num_frames,
        "actual_frames": len(trc.time_s),
        "source_units": trc.units,
        "markers": list(STATIC_MARKERS),
        "gaps": gaps,
        "origin_m": body_frame.origin.tolist(),
        "camera_from_body": body_frame.camera_from_body.tolist(),
    }
    return body_frame, report


def _load_analog_csv(
    path: Path,
    channels: tuple[str, ...],
    expected_frames: np.ndarray,
    mocap_rate_hz: float,
) -> tuple[np.ndarray, float, int, int]:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    expected_header = ["Frame", "Sub Frame", *channels]
    if header != expected_header:
        raise ValueError(f"Unexpected columns in {path}: expected={expected_header}, actual={header}")
    frame = pd.read_csv(path, usecols=expected_header)
    if frame.isna().any().any():
        raise ValueError(f"Sensor CSV contains missing values: {path}")
    frame_numbers = frame["Frame"].to_numpy(dtype=np.int64)
    subframes = frame["Sub Frame"].to_numpy(dtype=np.int64)
    unique_subframes = np.unique(subframes)
    expected_subframes = np.arange(len(unique_subframes), dtype=np.int64)
    if not np.array_equal(unique_subframes, expected_subframes):
        raise ValueError(f"Non-contiguous Sub Frame values in {path}: {unique_subframes.tolist()}")
    subframes_per_frame = len(unique_subframes)
    if subframes_per_frame <= 0:
        raise ValueError(f"No subframes in {path}")
    selected_mask = np.isin(frame_numbers, expected_frames)
    selected = frame.loc[selected_mask].reset_index(drop=True)
    selected_frame_numbers = selected["Frame"].to_numpy(dtype=np.int64)
    selected_subframes = selected["Sub Frame"].to_numpy(dtype=np.int64)
    expected_repeated = np.repeat(expected_frames, subframes_per_frame)
    expected_tiled = np.tile(expected_subframes, len(expected_frames))
    if not np.array_equal(selected_frame_numbers, expected_repeated) or not np.array_equal(
        selected_subframes, expected_tiled
    ):
        raise ValueError(f"Frame/Sub Frame sequence is not aligned with Vicon in {path}")
    values = selected.loc[:, list(channels)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Sensor CSV contains non-finite values: {path}")
    trimmed_rows = len(frame) - len(selected)
    return values, mocap_rate_hz * subframes_per_frame, subframes_per_frame, trimmed_rows


def _complete_sensor_frames(path: Path, channels: tuple[str, ...]) -> tuple[np.ndarray, int]:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    expected_header = ["Frame", "Sub Frame", *channels]
    if header != expected_header:
        raise ValueError(f"Unexpected columns in {path}: expected={expected_header}, actual={header}")
    frame = pd.read_csv(path, usecols=["Frame", "Sub Frame"])
    if frame.isna().any().any():
        raise ValueError(f"Sensor frame columns contain missing values: {path}")
    unique_subframes = np.sort(frame["Sub Frame"].unique().astype(np.int64))
    expected_subframes = np.arange(len(unique_subframes), dtype=np.int64)
    if not np.array_equal(unique_subframes, expected_subframes):
        raise ValueError(f"Non-contiguous Sub Frame values in {path}: {unique_subframes.tolist()}")
    subframes_per_frame = len(unique_subframes)
    grouped = frame.groupby("Frame", sort=True)["Sub Frame"]
    complete = [
        int(frame_number)
        for frame_number, values in grouped
        if np.array_equal(np.sort(values.to_numpy(dtype=np.int64)), expected_subframes)
    ]
    return np.asarray(complete, dtype=np.int64), subframes_per_frame


def _longest_contiguous_run(values: np.ndarray) -> np.ndarray:
    ordered = np.unique(np.asarray(values, dtype=np.int64))
    if len(ordered) == 0:
        return ordered
    runs = np.split(ordered, np.flatnonzero(np.diff(ordered) != 1) + 1)
    return max(runs, key=len)


def load_trial(
    files: TrialFiles,
    *,
    feature_rate_hz: float = 100.0,
    maximum_marker_gap_s: float = 0.2,
    target_kind: str = "wrist_xyz",
    gyro_bias_correction: bool = False,
    gyro_quiet_window_ms: float = 200.0,
    semg_trial_normalization: bool = False,
    semg_mad_epsilon: float = 1e-6,
) -> tuple[TrialData, dict[str, object]]:
    if target_kind not in {"wrist_xyz", "joint4_endpoint", "joint8_xyz"}:
        raise ValueError(f"Unsupported ULTRA-MoCap target_kind={target_kind!r}")
    trc = read_trc(files.marker_path, TARGET_MARKERS)
    if not np.isclose(trc.rate_hz, feature_rate_hz):
        raise ValueError(
            f"Vicon rate {trc.rate_hz} in {files.marker_path} must match "
            f"feature rate {feature_rate_hz}"
        )

    mot: MotData | None = None
    mot_time_valid = np.ones(len(trc.time_s), dtype=bool)
    if target_kind in {"joint4_endpoint", "joint8_xyz"}:
        if files.ik_path is None:
            raise FileNotFoundError(f"No matching Raw IK MOT file for {files.trial_id}")
        mot_channels = JOINT4_CHANNELS if target_kind == "joint4_endpoint" else JOINT8_CHANNELS
        mot = read_mot(files.ik_path, mot_channels)
        mot_indices = np.searchsorted(mot.time_s, trc.time_s)
        within = mot_indices < len(mot.time_s)
        mot_time_valid[:] = False
        mot_time_valid[within] = np.isclose(
            mot.time_s[mot_indices[within]], trc.time_s[within], atol=1e-7, rtol=0.0
        )

    jointly_valid = np.logical_and.reduce(
        [np.isfinite(trc.markers_m[marker]).all(axis=1) for marker in TARGET_MARKERS]
    )
    jointly_valid &= mot_time_valid
    valid_indices = np.flatnonzero(jointly_valid)
    if len(valid_indices) < 2:
        raise ValueError(
            "Dynamic target markers have fewer than two shared valid rows: "
            f"{files.marker_path}"
        )
    first_valid = int(valid_indices[0])
    last_valid = int(valid_indices[-1])
    leading_trim_s = first_valid / trc.rate_hz
    trailing_trim_s = (len(trc.time_s) - 1 - last_valid) / trc.rate_hz
    marker_valid_frame_range = trc.frame_numbers[first_valid : last_valid + 1]
    semg_complete_frames, inspected_semg_subframes = _complete_sensor_frames(
        files.emg_path, SEMG_CHANNELS
    )
    imu_complete_frames, inspected_imu_subframes = _complete_sensor_frames(
        files.imu_path, IMU_CHANNELS
    )
    common_frames = np.intersect1d(
        marker_valid_frame_range,
        np.intersect1d(semg_complete_frames, imu_complete_frames),
    )
    aligned_frame_numbers = _longest_contiguous_run(common_frames)
    if len(aligned_frame_numbers) < 2:
        raise ValueError(f"No usable continuous sensor/Vicon frame range in {files.trial_id}")
    selected_indices = np.flatnonzero(np.isin(trc.frame_numbers, aligned_frame_numbers))
    if len(selected_indices) != len(aligned_frame_numbers):
        raise ValueError(f"Could not map common frame range back to Vicon rows in {files.trial_id}")
    selected = slice(int(selected_indices[0]), int(selected_indices[-1]) + 1)
    aligned_time_s = trc.time_s[selected]

    markers: dict[str, np.ndarray] = {}
    gaps: dict[str, dict[str, float | int]] = {}
    for marker in TARGET_MARKERS:
        values, count, maximum = interpolate_marker_gaps(
            trc.markers_m[marker][selected],
            aligned_time_s,
            marker_name=marker,
            path=files.marker_path,
            maximum_gap_s=maximum_marker_gap_s,
        )
        markers[marker] = values
        gaps[marker] = {"missing_rows": count, "maximum_gap_s": maximum}
    wrist_distance_m: np.ndarray | None = None
    wrist_center_m = 0.5 * (markers["RRAD"] + markers["RULN"])
    wrist_xyz = dynamic_body_coordinates(
        wrist_center_m,
        markers["LSHO"],
        markers["RSHO"],
        markers["STUR"],
    )
    if target_kind == "wrist_xyz":
        target = wrist_xyz
        wrist_distance_m = np.linalg.norm(wrist_xyz, axis=1)
        if float(wrist_distance_m.min()) < 0.1 or float(wrist_distance_m.max()) > 1.0:
            raise ValueError(
                f"Implausible right shoulder-to-wrist distance in {files.marker_path}: "
                f"min={wrist_distance_m.min():.3f}m, max={wrist_distance_m.max():.3f}m"
            )
    elif target_kind == "joint4_endpoint":
        assert mot is not None
        target = align_mot_coordinates(mot, aligned_time_s, JOINT4_CHANNELS)
    else:
        assert mot is not None
        joint_angles = align_mot_coordinates(mot, aligned_time_s, JOINT8_CHANNELS)
        target = np.column_stack((joint_angles, wrist_xyz))

    raw_semg, semg_rate_hz, semg_subframes, semg_trimmed_rows = _load_analog_csv(
        files.emg_path, SEMG_CHANNELS, aligned_frame_numbers, trc.rate_hz
    )
    raw_imu, imu_rate_hz, imu_subframes, imu_trimmed_rows = _load_analog_csv(
        files.imu_path, IMU_CHANNELS, aligned_frame_numbers, trc.rate_hz
    )
    if not np.isclose(semg_rate_hz, 2000.0) or not np.isclose(imu_rate_hz, 2000.0):
        raise ValueError(
            f"Expected 2000 Hz exported sensors in {files.trial_id}, got "
            f"sEMG={semg_rate_hz}, IMU={imu_rate_hz}"
        )
    if semg_subframes != inspected_semg_subframes or imu_subframes != inspected_imu_subframes:
        raise ValueError(f"Subframe inspection changed while reading {files.trial_id}")
    semg = preprocess_semg_envelope(
        raw_semg,
        sample_rate=semg_rate_hz,
        target_rate=feature_rate_hz,
        bandpass_hz=(20.0, 450.0),
        line_frequency_hz=60.0,
        rms_window_ms=50.0,
    )
    imu = preprocess_imu(
        raw_imu,
        sample_rate=imu_rate_hz,
        target_rate=feature_rate_hz,
        lowpass_hz=20.0,
    )
    gyro_bias_report: dict[str, object] | None = None
    if gyro_bias_correction:
        imu, gyro_bias_report = remove_gyro_bias_per_trial(
            imu,
            sample_rate=feature_rate_hz,
            quiet_window_ms=gyro_quiet_window_ms,
        )
    semg_normalization_report: dict[str, object] | None = None
    if semg_trial_normalization:
        semg, semg_normalization_report = normalize_semg_envelope_per_trial(
            semg,
            mad_epsilon=semg_mad_epsilon,
        )
    lengths = {len(semg), len(imu), len(target)}
    if len(lengths) != 1:
        raise ValueError(
            f"Post-processing length mismatch in {files.trial_id}: "
            f"sEMG={len(semg)}, IMU={len(imu)}, target={len(target)}"
        )
    trial = TrialData(
        subject=files.subject,
        trial=f"{files.exercise}/{files.trial_id}",
        semg=semg,
        imu=imu,
        target=target,
    )
    trial.validate()
    report = {
        "subject": files.subject,
        "exercise": files.exercise,
        "trial_id": files.trial_id,
        "emg_path": str(files.emg_path),
        "imu_path": str(files.imu_path),
        "marker_path": str(files.marker_path),
        "ik_path": str(files.ik_path) if files.ik_path is not None else None,
        "target_kind": target_kind,
        "frames": len(target),
        "duration_s": float(aligned_time_s[-1] - aligned_time_s[0]),
        "vicon_rate_hz": trc.rate_hz,
        "vicon_declared_frames": trc.declared_num_frames,
        "vicon_actual_frames": len(trc.time_s),
        "aligned_frames": len(aligned_time_s),
        "vicon_trimmed_leading_frames": first_valid,
        "vicon_trimmed_trailing_frames": len(trc.time_s) - 1 - last_valid,
        "vicon_trimmed_leading_s": leading_trim_s,
        "vicon_trimmed_trailing_s": trailing_trim_s,
        "common_frame_start": int(aligned_frame_numbers[0]),
        "common_frame_end": int(aligned_frame_numbers[-1]),
        "vicon_frames_excluded_by_sensor_coverage": int(
            len(marker_valid_frame_range) - len(aligned_frame_numbers)
        ),
        "semg_source_rate_hz": semg_rate_hz,
        "imu_export_rate_hz": imu_rate_hz,
        "semg_subframes_per_vicon_frame": semg_subframes,
        "imu_subframes_per_vicon_frame": imu_subframes,
        "semg_trimmed_rows_outside_vicon_frames": semg_trimmed_rows,
        "imu_trimmed_rows_outside_vicon_frames": imu_trimmed_rows,
        "marker_gaps": gaps,
        "target_min": target.min(axis=0).tolist(),
        "target_max": target.max(axis=0).tolist(),
        "gyro_bias_correction_applied": gyro_bias_correction,
        "semg_trial_normalization_applied": semg_trial_normalization,
    }
    if gyro_bias_report is not None:
        report.update(gyro_bias_report)
    if semg_normalization_report is not None:
        report.update(semg_normalization_report)
    if target_kind == "wrist_xyz":
        assert wrist_distance_m is not None
        report.update(
            {
                "target_min_m": target.min(axis=0).tolist(),
                "target_max_m": target.max(axis=0).tolist(),
                "wrist_distance_min_m": float(wrist_distance_m.min()),
                "wrist_distance_max_m": float(wrist_distance_m.max()),
            }
        )
    elif target_kind == "joint4_endpoint":
        assert mot is not None
        report.update(
            {
                "joint_angle_channels": list(JOINT4_CHANNELS),
                "joint_angle_unit": "degree",
                "mot_declared_rows": mot.declared_num_rows,
                "mot_actual_rows": mot.actual_num_rows,
                "mot_declared_columns": mot.declared_num_columns,
                "mot_time_start_s": float(mot.time_s[0]),
                "mot_time_end_s": float(mot.time_s[-1]),
                "vicon_frames_with_exact_mot_time": int(mot_time_valid.sum()),
                "vicon_frames_excluded_by_mot_coverage": int((~mot_time_valid).sum()),
                "large_angle_jump_counts": {
                    name: int((np.abs(np.diff(target[:, index])) > 180.0).sum())
                    for index, name in enumerate(JOINT4_CHANNELS)
                },
            }
        )
    else:
        assert mot is not None
        report.update(
            {
                "joint_angle_channels": list(JOINT8_CHANNELS),
                "joint_angle_unit": "degree",
                "paired_xyz_channels": ["wrist_x_body_m", "wrist_y_body_m", "wrist_z_body_m"],
                "paired_xyz_unit": "metre",
                "mot_declared_rows": mot.declared_num_rows,
                "mot_actual_rows": mot.actual_num_rows,
                "mot_declared_columns": mot.declared_num_columns,
                "mot_time_start_s": float(mot.time_s[0]),
                "mot_time_end_s": float(mot.time_s[-1]),
                "vicon_frames_with_exact_mot_time": int(mot_time_valid.sum()),
                "vicon_frames_excluded_by_mot_coverage": int((~mot_time_valid).sum()),
                "large_angle_jump_counts": {
                    name: int((np.abs(np.diff(target[:, index])) > 180.0).sum())
                    for index, name in enumerate(JOINT8_CHANNELS)
                },
            }
        )
    return trial, report
