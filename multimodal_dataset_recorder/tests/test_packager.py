from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

from multimodal_dataset_recorder.package_dataset import load_trial, package_dataset
from multimodal_dataset_recorder.record import (
    FUSED_IMU_COLUMNS,
    TrialSink,
    _compact_csv_to_phases,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "NNtrain" / "src"))
from bishe_ai.data.datasets import arrays_from_npz  # noqa: E402


def test_trial_sink_excludes_inactive_ch5(tmp_path: Path) -> None:
    sink = TrialSink(tmp_path / "trial")
    try:
        sink.write_semg(0.1, "1,2,3,4,5,6")
    finally:
        sink.close()
    frame = pd.read_csv(tmp_path / "trial" / "semg.csv")
    assert list(frame.columns) == [
        "timestamp_s", "device_time_us", "emg_1", "emg_2", "emg_3", "emg_4", "emg_6"
    ]
    assert frame.loc[0, ["emg_1", "emg_2", "emg_3", "emg_4", "emg_6"]].tolist() == [1, 2, 3, 4, 6]


def test_compaction_removes_operator_waits_and_joins_action_groups(tmp_path: Path) -> None:
    path = tmp_path / "stream.csv"
    pd.DataFrame(
        {"timestamp_s": np.arange(0.0, 10.5, 0.5), "value": np.arange(21)}
    ).to_csv(path, index=False)
    phases: list[dict[str, float | str]] = [
        {"wall_start_s": 1.0, "wall_end_s": 2.0},
        {"wall_start_s": 5.0, "wall_end_s": 6.0},
        {"wall_start_s": 9.0, "wall_end_s": 10.0},
    ]

    _compact_csv_to_phases(path, phases)

    compacted = pd.read_csv(path)
    assert compacted["timestamp_s"].tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert compacted["value"].tolist() == [2, 3, 10, 11, 18, 19]
    assert [(phase["start_s"], phase["end_s"]) for phase in phases] == [
        (0.0, 1.0), (1.0, 2.0), (2.0, 3.0)
    ]


def _write_trial(
    root: Path, subject: str, split: str, trial: str = "trial_001"
) -> None:
    session = "session_001"
    directory = root / subject / session / trial
    directory.mkdir(parents=True)
    semg_time = np.arange(0.0, 4.0, 1.0 / 75.0)
    semg = pd.DataFrame({"timestamp_s": semg_time})
    for index in range(1, 7):
        semg[f"emg_{index}"] = 500 + 20 * np.sin(2 * np.pi * semg_time + index)
    semg.to_csv(directory / "semg.csv", index=False)

    imu_time = np.arange(0.0, 4.0, 1.0 / 50.0)
    imu = pd.DataFrame({"timestamp_s": imu_time})
    for index, name in enumerate(FUSED_IMU_COLUMNS):
        imu[name] = np.sin(imu_time + 0.1 * index)
    imu.to_csv(directory / "imu_fused.csv", index=False)

    depth_time = np.arange(0.0, 4.0, 1.0 / 30.0)
    depth = pd.DataFrame(
        {
            "timestamp_s": depth_time,
            "valid": np.ones_like(depth_time, dtype=int),
            "depth_shoulder_flexion_deg": 45 + 20 * np.sin(depth_time),
            "depth_elbow_flexion_deg": 70 + 30 * np.cos(depth_time),
        }
    )
    depth.to_csv(directory / "depth_angles.csv", index=False)
    metadata = {
        "status": "complete",
        "subject_id": subject,
        "session_id": session,
        "trial_id": trial,
        "semg": {"minimum_rate_hz": 70.0},
        "imu": {"fused_rate_hz": 50.0},
        "depth": {"minimum_rate_hz": 27.0},
    }
    (directory / "metadata.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8"
    )
    path = root / "dataset_manifest.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("subject_id", "session_id", "trial_id", "split", "use")
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {"subject_id": subject, "session_id": session, "trial_id": trial, "split": split, "use": 1}
        )


def test_packaged_npz_is_directly_loadable_by_nntrain(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for subject, split in (("subject_001", "train"), ("subject_002", "val"), ("subject_003", "test")):
        _write_trial(raw, subject, split)
    output = package_dataset(raw, tmp_path / "dataset.npz")
    arrays = arrays_from_npz(str(output))
    assert arrays["semg_train"].shape[1:] == (25, 5)
    assert arrays["imu_train"].shape[1:] == (25, 22)
    assert arrays["target_train"].shape[1:] == (2,)
    metadata = json.loads(str(arrays["metadata_json"]))
    assert metadata["horizon_ms"] == 100.0
    assert metadata["targets"] == [
        "depth_shoulder_flexion_deg",
        "depth_elbow_flexion_deg",
    ]
    assert metadata["semg_channels"] == ["emg_1", "emg_2", "emg_3", "emg_4", "emg_6"]


def test_same_person_demo_requires_explicit_override_and_keeps_trial_splits(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    _write_trial(raw, "subject_001", "train", "trial_001")
    _write_trial(raw, "subject_001", "val", "trial_002")
    _write_trial(raw, "subject_001", "test", "trial_003")
    with np.testing.assert_raises_regex(ValueError, "数据泄漏"):
        package_dataset(raw, tmp_path / "rejected.npz")

    output = package_dataset(
        raw, tmp_path / "demo.npz", allow_subject_overlap=True
    )
    arrays = arrays_from_npz(str(output))
    metadata = json.loads(str(arrays["metadata_json"]))
    assert metadata["subject_independent_split"] is False
    assert metadata["same_person_engineering_demo"] is True
    assert metadata["split_unit"] == "complete_trial"
    assert all(len(arrays[f"target_{split}"]) > 0 for split in ("train", "val", "test"))


def test_same_person_demo_can_use_two_train_trials_and_one_untouched_test(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    _write_trial(raw, "subject_001", "train", "trial_001")
    _write_trial(raw, "subject_001", "train", "trial_002")
    _write_trial(raw, "subject_001", "test", "trial_003")
    output = package_dataset(
        raw,
        tmp_path / "demo_without_validation.npz",
        allow_subject_overlap=True,
        no_validation=True,
    )
    arrays = arrays_from_npz(str(output))
    metadata = json.loads(str(arrays["metadata_json"]))
    assert len(arrays["target_train"]) > 0
    assert arrays["target_val"].shape == (0, 2)
    assert len(arrays["target_test"]) > 0
    assert metadata["has_validation_split"] is False
    assert metadata["checkpoint_monitor"] == "train_loss"


def test_packager_interpolates_two_frame_gap_and_crops_invalid_tail(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_trial(raw, "subject_001", "train")
    directory = raw / "subject_001" / "session_001" / "trial_001"
    path = directory / "depth_angles.csv"
    depth = pd.read_csv(path)
    depth.loc[:1, "valid"] = 0
    depth.loc[50:51, "valid"] = 0
    depth.loc[len(depth) - 5:, "valid"] = 0
    depth.to_csv(path, index=False)

    trial, report = load_trial(directory, feature_rate_hz=50.0, maximum_depth_gap_s=0.11)

    assert len(trial.target) > 0
    assert np.isfinite(trial.target).all()
    quality = report["depth_quality"]
    assert quality["trimmed_leading_invalid_frames"] == 2
    assert quality["trimmed_trailing_invalid_frames"] == 5
    assert quality["interpolated_short_gap_frames"] == 2


def test_packager_rejects_long_internal_depth_gap(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_trial(raw, "subject_001", "train")
    directory = raw / "subject_001" / "session_001" / "trial_001"
    path = directory / "depth_angles.csv"
    depth = pd.read_csv(path)
    depth.loc[50:62, "valid"] = 0
    depth.to_csv(path, index=False)

    with np.testing.assert_raises_regex(ValueError, "长缺失不会强行插值"):
        load_trial(directory, feature_rate_hz=50.0, maximum_depth_gap_s=0.11)
