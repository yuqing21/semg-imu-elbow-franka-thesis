from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class TrialData:
    subject: str
    trial: str
    semg: np.ndarray
    imu: np.ndarray
    target: np.ndarray

    def validate(self) -> None:
        lengths = {self.semg.shape[0], self.imu.shape[0], self.target.shape[0]}
        if len(lengths) != 1:
            raise ValueError(
                f"Trial {self.subject}/{self.trial} has unaligned lengths: "
                f"semg={self.semg.shape}, imu={self.imu.shape}, target={self.target.shape}"
            )
        if any(value.ndim != 2 for value in (self.semg, self.imu, self.target)):
            raise ValueError("Each trial array must have shape [time, channels]")


@dataclass
class Standardizer:
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None

    def fit(self, arrays: Iterable[np.ndarray]) -> "Standardizer":
        rows = [np.asarray(array).reshape(-1, array.shape[-1]) for array in arrays]
        if not rows:
            raise ValueError("Cannot fit a standardizer on an empty training set")
        merged = np.concatenate(rows, axis=0).astype(np.float64)
        self.mean = merged.mean(axis=0)
        self.scale = merged.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        return self

    def transform(self, array: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("Standardizer must be fitted on training data first")
        return ((np.asarray(array) - self.mean) / self.scale).astype(np.float32)


def split_trials(
    trials: Sequence[TrialData],
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = 42,
    group_by_subject: bool = True,
) -> dict[str, list[TrialData]]:
    """Split complete groups before any overlapping windows are created."""
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("val_fraction and test_fraction must lie in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be less than 1")
    groups: dict[str, list[TrialData]] = {}
    for trial in trials:
        trial.validate()
        key = trial.subject if group_by_subject else f"{trial.subject}/{trial.trial}"
        groups.setdefault(key, []).append(trial)
    keys = sorted(groups)
    if len(keys) < 3 and val_fraction > 0 and test_fraction > 0:
        raise ValueError("At least three subject/trial groups are needed for train/val/test")
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, round(n * test_fraction)) if test_fraction else 0
    n_val = max(1, round(n * val_fraction)) if val_fraction else 0
    if n_test + n_val >= n:
        n_val = max(0, n - n_test - 1)
    split_keys = {
        "test": set(keys[:n_test]),
        "val": set(keys[n_test : n_test + n_val]),
        "train": set(keys[n_test + n_val :]),
    }
    return {
        name: [trial for key in selected for trial in groups[key]]
        for name, selected in split_keys.items()
    }


def make_windows(
    trials: Sequence[TrialData],
    window_steps: int,
    stride_steps: int,
    horizon_steps: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str, int]]]:
    if window_steps <= 0 or stride_steps <= 0 or horizon_steps < 0:
        raise ValueError("window_steps and stride_steps must be positive; horizon must be nonnegative")
    semg_windows: list[np.ndarray] = []
    imu_windows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    metadata: list[tuple[str, str, int]] = []
    for trial in trials:
        trial.validate()
        last_start = len(trial.target) - window_steps - horizon_steps
        for start in range(0, last_start + 1, stride_steps):
            end = start + window_steps
            label_index = end - 1 + horizon_steps
            semg_windows.append(trial.semg[start:end])
            imu_windows.append(trial.imu[start:end])
            labels.append(trial.target[label_index])
            metadata.append((trial.subject, trial.trial, label_index))
    if not labels:
        raise ValueError(
            f"No windows were generated; check trial lengths and window_steps={window_steps}"
        )
    return (
        np.stack(semg_windows).astype(np.float32),
        np.stack(imu_windows).astype(np.float32),
        np.stack(labels).astype(np.float32),
        metadata,
    )
