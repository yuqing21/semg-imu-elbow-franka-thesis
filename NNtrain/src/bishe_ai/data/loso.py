from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


JOINT3_NAMES = ("arm_flex_r", "arm_add_r", "elbow_flex_r")
JOINT3_INDICES = (3, 4, 6)


def rotating_loso_split(test_subject: str, subjects: list[str]) -> dict[str, list[str] | str]:
    ordered = sorted(set(subjects))
    if test_subject not in ordered:
        raise ValueError(f"Unknown test subject {test_subject!r}")
    index = ordered.index(test_subject)
    validation = [ordered[(index + 1) % len(ordered)], ordered[(index + 2) % len(ordered)]]
    training = [s for s in ordered if s != test_subject and s not in validation]
    if len(training) != len(ordered) - 3:
        raise ValueError("LOSO split does not contain the expected disjoint subject sets")
    return {"train": training, "val": validation, "test": test_subject}


def add_imu_magnitude_features(imu: np.ndarray, sensors: int = 6) -> np.ndarray:
    """Append per-sensor accelerometer and gyroscope magnitudes to raw IMU features.

    Assumes the ULTRA-MoCap channel layout produced by
    ``bishe_ai.data.ultra_mocap.IMU_CHANNELS``: for each of ``sensors`` IMUs, six
    consecutive channels ordered (ACCX, ACCY, ACCZ, GYROX, GYROY, GYROZ). Vector
    magnitudes are invariant to how each sensor is rotated/mounted on the limb, so
    appending them gives the network features that should be less sensitive to
    per-subject sensor placement differences than the raw axis-aligned channels alone.

    Must be called on unscaled (physical-unit) IMU values, before any per-channel
    standardization, because z-scoring each axis independently distorts vector norms.

    Returns an array with ``sensors * 6`` original channels followed by
    ``sensors`` accelerometer magnitudes and ``sensors`` gyroscope magnitudes
    (interleaved per sensor), i.e. last dimension grows from ``sensors * 6`` to
    ``sensors * 8``.
    """
    array = np.asarray(imu, dtype=np.float64)
    if array.ndim < 2 or array.shape[-1] != sensors * 6:
        raise ValueError(
            f"Expected last dimension to be sensors*6={sensors * 6}, got shape {array.shape}"
        )
    magnitudes = []
    for sensor in range(sensors):
        base = sensor * 6
        accel = array[..., base : base + 3]
        gyro = array[..., base + 3 : base + 6]
        magnitudes.append(np.linalg.norm(accel, axis=-1, keepdims=True))
        magnitudes.append(np.linalg.norm(gyro, axis=-1, keepdims=True))
    expanded = np.concatenate([array, *magnitudes], axis=-1)
    return expanded.astype(np.float32)


def _fit_standardizer(values: np.ndarray, axes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=axes, dtype=np.float64).astype(np.float32)
    scale = np.std(values, axis=axes, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return mean, scale


def load_joint3_loso_fold(
    path: str | Path,
    test_subject: str = "P13",
    *,
    add_imu_magnitude: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[str] | str]]:
    """Recover unscaled windows, split by subject, then fit train-only scalers.

    ``add_imu_magnitude`` is opt-in and defaults to False so existing callers and
    previously reported results are unaffected. When True, per-sensor accelerometer
    and gyroscope magnitudes (see :func:`add_imu_magnitude_features`) are appended to
    the raw 36-channel IMU features before the fold-specific standardizer is fit, so
    the returned ``imu_*`` arrays have 48 channels instead of 36.
    """
    with np.load(path, allow_pickle=False) as archive:
        splits = ("train", "val", "test")
        required = {
            *(f"{name}_{split}" for name in ("semg", "imu", "target", "subject") for split in splits),
            "semg_mean", "semg_scale", "imu_mean", "imu_scale", "target_mean", "target_scale",
        }
        missing = required.difference(archive.files)
        if missing:
            raise KeyError(f"LOSO source is missing keys: {sorted(missing)}")
        semg_scaled = np.concatenate([archive[f"semg_{split}"] for split in splits])
        imu_scaled = np.concatenate([archive[f"imu_{split}"] for split in splits])
        target8_scaled = np.concatenate([archive[f"target_{split}"] for split in splits])
        subject = np.concatenate([archive[f"subject_{split}"] for split in splits]).astype(str)
        semg = semg_scaled * archive["semg_scale"] + archive["semg_mean"]
        imu = imu_scaled * archive["imu_scale"] + archive["imu_mean"]
        target8 = target8_scaled * archive["target_scale"] + archive["target_mean"]
    if add_imu_magnitude:
        imu = add_imu_magnitude_features(imu)
    target = target8[:, JOINT3_INDICES]
    split = rotating_loso_split(test_subject, subject.tolist())
    masks = {
        "train": np.isin(subject, split["train"]),
        "val": np.isin(subject, split["val"]),
        "test": subject == split["test"],
    }
    if any(not np.any(mask) for mask in masks.values()):
        raise ValueError("At least one LOSO partition contains no windows")
    if np.any(masks["train"] & masks["val"]) or np.any(masks["train"] & masks["test"]) or np.any(masks["val"] & masks["test"]):
        raise ValueError("Subject leakage detected between LOSO partitions")

    semg_mean, semg_scale = _fit_standardizer(semg[masks["train"]], (0, 1))
    imu_mean, imu_scale = _fit_standardizer(imu[masks["train"]], (0, 1))
    target_mean, target_scale = _fit_standardizer(target[masks["train"]], (0,))
    arrays: dict[str, np.ndarray] = {}
    for name, mask in masks.items():
        arrays[f"semg_{name}"] = ((semg[mask] - semg_mean) / semg_scale).astype(np.float32)
        arrays[f"imu_{name}"] = ((imu[mask] - imu_mean) / imu_scale).astype(np.float32)
        arrays[f"target_{name}"] = ((target[mask] - target_mean) / target_scale).astype(np.float32)
        arrays[f"subject_{name}"] = subject[mask]
    preprocessing = {
        "semg_mean": semg_mean,
        "semg_scale": semg_scale,
        "imu_mean": imu_mean,
        "imu_scale": imu_scale,
        "target_mean": target_mean,
        "target_scale": target_scale,
    }
    return arrays, preprocessing, split
