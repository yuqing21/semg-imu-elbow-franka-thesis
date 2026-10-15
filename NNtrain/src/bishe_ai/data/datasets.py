from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class MultimodalWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """In-memory multimodal windows in [sample, time, channel] layout."""

    def __init__(
        self,
        semg: np.ndarray,
        imu: np.ndarray,
        targets: np.ndarray,
        xyz: np.ndarray | None = None,
        subject_index: np.ndarray | None = None,
    ) -> None:
        arrays = {
            "semg": np.asarray(semg, dtype=np.float32),
            "imu": np.asarray(imu, dtype=np.float32),
            "target": np.asarray(targets, dtype=np.float32),
        }
        sizes = {name: value.shape[0] for name, value in arrays.items()}
        if len(set(sizes.values())) != 1:
            raise ValueError(f"Sample counts differ: {sizes}")
        if arrays["semg"].ndim != 3 or arrays["imu"].ndim != 3:
            raise ValueError(
                "semg and imu must have shape [samples, time, channels], got "
                f"{arrays['semg'].shape} and {arrays['imu'].shape}"
            )
        if arrays["target"].ndim != 2:
            raise ValueError(
                f"targets must have shape [samples, output_dim], got {arrays['target'].shape}"
            )
        if not all(np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("Dataset contains NaN or infinite values")
        self.semg = torch.from_numpy(arrays["semg"])
        self.imu = torch.from_numpy(arrays["imu"])
        self.targets = torch.from_numpy(arrays["target"])
        self.xyz = None if xyz is None else torch.from_numpy(np.asarray(xyz, dtype=np.float32))
        self.subject_index = (
            None if subject_index is None else torch.from_numpy(np.asarray(subject_index, dtype=np.int64))
        )
        for name, value in (("xyz", self.xyz), ("subject_index", self.subject_index)):
            if value is not None and len(value) != len(self.targets):
                raise ValueError(f"{name} sample count differs from target")
        if self.xyz is not None:
            if self.xyz.ndim != 2 or self.xyz.shape[1] != 3 or not torch.isfinite(self.xyz).all():
                raise ValueError("xyz must be finite [samples, 3]")
        if (self.xyz is None) != (self.subject_index is None):
            raise ValueError("xyz and subject_index must be supplied together")

    def __len__(self) -> int:
        return self.targets.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "semg": self.semg[index],
            "imu": self.imu[index],
            "target": self.targets[index],
        }
        if self.xyz is not None and self.subject_index is not None:
            item["xyz"] = self.xyz[index]
            item["subject_index"] = self.subject_index[index]
        return item


def make_synthetic_arrays(
    samples: int,
    time_steps: int,
    semg_channels: int,
    imu_channels: int,
    output_dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a learnable, deterministic multimodal regression problem."""
    if min(samples, time_steps, semg_channels, imu_channels, output_dim) <= 0:
        raise ValueError("All synthetic data dimensions must be positive")
    rng = np.random.default_rng(seed)
    latent_dim = max(4, output_dim)
    latent = rng.normal(size=(samples, time_steps, latent_dim)).astype(np.float32)
    latent = np.cumsum(latent, axis=1)
    latent /= np.maximum(np.std(latent, axis=(0, 1), keepdims=True), 1e-6)

    semg_projection = rng.normal(size=(latent_dim, semg_channels)).astype(np.float32)
    imu_projection = rng.normal(size=(latent_dim, imu_channels)).astype(np.float32)
    target_projection = rng.normal(size=(latent_dim, output_dim)).astype(np.float32)

    semg = np.tanh(latent @ semg_projection)
    semg += 0.08 * rng.normal(size=semg.shape)
    imu = latent @ imu_projection
    imu += 0.04 * rng.normal(size=imu.shape)
    recent = 0.7 * latent[:, -1] + 0.3 * latent[:, -min(5, time_steps) :].mean(axis=1)
    targets = recent @ target_projection
    targets += 0.02 * rng.normal(size=targets.shape)
    return semg.astype(np.float32), imu.astype(np.float32), targets.astype(np.float32)


def arrays_from_npz(path: str) -> dict[str, Any]:
    required = {
        f"{name}_{split}"
        for name in ("semg", "imu", "target")
        for split in ("train", "val", "test")
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise KeyError(
                f"Prepared NPZ is missing keys {sorted(missing)}. Available: {sorted(archive.files)}"
            )
        result = {key: archive[key] for key in required}
        for optional in (
            "semg_mean",
            "semg_scale",
            "imu_mean",
            "imu_scale",
            "target_mean",
            "target_scale",
            "metadata_json",
            "xyz_mean",
            "xyz_scale",
        ):
            if optional in archive.files:
                result[optional] = archive[optional]
        for split in ("train", "val", "test"):
            for prefix in ("xyz", "subject_index"):
                key = f"{prefix}_{split}"
                if key in archive.files:
                    result[key] = archive[key]
        for key in archive.files:
            if key.startswith("fk_") and key != "fk_subjects":
                result[key] = archive[key]
        return result
