from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bishe_ai.data.datasets import MultimodalWindowDataset
from bishe_ai.training import fit


class TinyIMUModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(1, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(batch["imu"][:, -1, :])


def test_train_loss_checkpoint_does_not_read_empty_validation_loader(tmp_path) -> None:
    imu = np.arange(16, dtype=np.float32).reshape(8, 2, 1) / 16.0
    semg = np.zeros((8, 2, 1), dtype=np.float32)
    target = imu[:, -1, :].copy()
    train = MultimodalWindowDataset(semg, imu, target)
    empty = MultimodalWindowDataset(
        np.empty((0, 2, 1), dtype=np.float32),
        np.empty((0, 2, 1), dtype=np.float32),
        np.empty((0, 1), dtype=np.float32),
    )
    checkpoint = tmp_path / "best.pt"
    history, _seconds = fit(
        TinyIMUModel(),
        DataLoader(train, batch_size=4, shuffle=False),
        DataLoader(empty, batch_size=4, shuffle=False),
        {
            "epochs": 2,
            "learning_rate": 0.01,
            "loss": "mse",
            "checkpoint_monitor": "train_loss",
            "early_stopping_patience": 2,
        },
        torch.device("cpu"),
        checkpoint,
        {"training": {"checkpoint_monitor": "train_loss"}},
    )
    assert checkpoint.is_file()
    assert len(history) == 2
    assert all(np.isnan(row["val_loss"]) for row in history)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["checkpoint_monitor"] == "train_loss"
