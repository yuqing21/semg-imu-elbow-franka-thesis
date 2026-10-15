"""Plot the held-out self-recorded trial: camera GT, raw IMU and IMU-only model."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from bishe_ai.models import build_model
from bishe_ai.pipeline import _datasets, _loaders
from bishe_ai.training import evaluate
from bishe_ai.utils import choose_batch_size


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT
    / "demo_outputs/checkpoints/self_recorded_shoulder_elbow_demo_imu_only_best.pt"
)
DEFAULT_OUTPUT = PROJECT / "demo_outputs/figures/raw_vs_imu_only_trial003_overview.png"
DEFAULT_NATIVE_OUTPUT = (
    PROJECT / "demo_outputs/figures/raw_vs_imu_only_trial003_native.png"
)


def _phase_spans(dataset_path: Path) -> list[tuple[str, float, float, str]]:
    with np.load(dataset_path, allow_pickle=True) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
    test_trial = next(item for item in metadata["trials"] if item["split"] == "test")
    metadata_path = Path(test_trial["directory"]) / "metadata.yaml"

    # Avoid adding a YAML dependency here: the three phase boundaries are simple
    # numeric records, and the dataset already preserves their order.
    import yaml

    trial_metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    colors = ("#e8f3f8", "#fff1e3", "#f2eafb")
    labels = ("肩前平举", "屈肘", "肩肘联合")
    return [
        (label, float(phase["start_s"]), float(phase["end_s"]), color)
        for label, phase, color in zip(labels, trial_metadata["protocol_phases_s"], colors)
    ]


def _load_curves(checkpoint_path: Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = deepcopy(payload["config"])
    config["training"]["device"] = "cpu"
    datasets, dimensions, preprocessing = _datasets(config)
    batch_size = choose_batch_size(config["training"].get("batch_size", "auto"), torch.device("cpu"))
    loaders = _loaders(datasets, batch_size, int(config["data"].get("num_workers", 0)), torch.device("cpu"))

    model = build_model(config["model"], **dimensions)
    model.load_state_dict(payload["model_state"])
    _, target, prediction = evaluate(
        model,
        loaders["test"],
        torch.device("cpu"),
        target_mean=preprocessing["target_mean"],
        target_scale=preprocessing["target_scale"],
    )

    archive = np.load(Path(config["data"]["path"]), allow_pickle=True)
    raw_standardized = archive["imu_test"][:, -1, -2:]
    raw = raw_standardized * archive["imu_scale"][-2:] + archive["imu_mean"][-2:]
    metadata = json.loads(str(archive["metadata_json"].item()))
    first_target_s = (
        (int(metadata["window_steps"]) - 1 + int(metadata["horizon_steps"]))
        / float(metadata["feature_rate_hz"])
    )
    time_s = first_target_s + np.arange(len(target)) * float(metadata["stride_ms"]) / 1000.0
    return time_s, target, raw, prediction, Path(config["data"]["path"])


def _mae(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(prediction - target), axis=0)


def plot(checkpoint_path: Path, output_path: Path) -> None:
    time_s, target, raw, prediction, dataset_path = _load_curves(checkpoint_path)
    phases = _phase_spans(dataset_path)
    raw_mae = _mae(target, raw)
    model_mae = _mae(target, prediction)

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 11,
        }
    )
    figure, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True, constrained_layout=True)
    names = ("肩关节", "肘关节")
    colors = {"gt": "#111111", "raw": "#d95f02", "model": "#1f77b4"}

    for axis_index, axis in enumerate(axes[:2]):
        for phase_name, start, end, color in phases:
            axis.axvspan(start, end, color=color, alpha=0.72, linewidth=0)
        axis.plot(time_s, target[:, axis_index], color=colors["gt"], linewidth=2.0, label="深度相机 Ground Truth")
        axis.plot(time_s, raw[:, axis_index], color=colors["raw"], linewidth=1.25, alpha=0.82, label="Raw IMU")
        axis.plot(time_s, prediction[:, axis_index], color=colors["model"], linewidth=1.55, label="IMU-only 模型")
        axis.set_ylabel(f"{names[axis_index]}角度 (°)")
        axis.grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        axis.text(
            0.99,
            0.04,
            f"MAE  Raw={raw_mae[axis_index]:.2f}°   Model={model_mae[axis_index]:.2f}°",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.9, "pad": 4},
        )

    axes[0].legend(loc="upper right", ncol=3, frameon=True)
    for phase_name, start, end, color in phases:
        axes[0].text((start + end) / 2, 1.015, phase_name, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=11)

    raw_error = np.mean(np.abs(raw - target), axis=1)
    model_error = np.mean(np.abs(prediction - target), axis=1)
    for _, start, end, color in phases:
        axes[2].axvspan(start, end, color=color, alpha=0.72, linewidth=0)
    axes[2].plot(time_s, raw_error, color=colors["raw"], linewidth=1.1, alpha=0.85, label="Raw IMU 绝对误差")
    axes[2].plot(time_s, model_error, color=colors["model"], linewidth=1.35, label="IMU-only 模型绝对误差")
    axes[2].axhline(raw_error.mean(), color=colors["raw"], linestyle="--", linewidth=1.0, alpha=0.8)
    axes[2].axhline(model_error.mean(), color=colors["model"], linestyle="--", linewidth=1.0, alpha=0.8)
    axes[2].set_ylabel("肩肘平均绝对误差 (°)")
    axes[2].set_xlabel("测试轨迹时间 (s)")
    axes[2].grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.65)
    axes[2].spines[["top", "right"]].set_visible(False)
    axes[2].legend(loc="upper right", ncol=2)

    overall_raw = float(np.mean(np.abs(raw - target)))
    overall_model = float(np.mean(np.abs(prediction - target)))
    reduction = (1.0 - overall_model / overall_raw) * 100.0
    figure.suptitle(
        "完整留出测试 trial_003：Raw IMU 与 IMU-only 模型轨迹对比\n"
        f"总体 MAE：Raw {overall_raw:.2f}° → Model {overall_model:.2f}°（降低 {reduction:.1f}%）",
        fontsize=17,
        fontweight="semibold",
    )
    axes[2].set_xlim(float(time_s[0]), float(time_s[-1]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)
    print(output_path)


def plot_native(checkpoint_path: Path, output_path: Path) -> None:
    """Use the same plain visual language as NNtrain's original prediction plot."""
    time_s, target, raw, prediction, _ = _load_curves(checkpoint_path)
    figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True, constrained_layout=True)
    labels = ("Shoulder flexion", "Elbow flexion")
    for index, axis in enumerate(axes):
        axis.plot(time_s, target[:, index], label="camera ground truth", linewidth=1.8)
        axis.plot(time_s, raw[:, index], label="raw IMU", linewidth=1.25)
        axis.plot(time_s, prediction[:, index], label="IMU-only model", linewidth=1.45)
        axis.set_ylabel(f"{labels[index]} (deg)")
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time in held-out trial 003 (s)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)
    print(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    output = DEFAULT_NATIVE_OUTPUT if args.native and args.output == DEFAULT_OUTPUT else args.output
    if args.native:
        plot_native(args.checkpoint.resolve(), output.resolve())
    else:
        plot(args.checkpoint.resolve(), output.resolve())


if __name__ == "__main__":
    main()
