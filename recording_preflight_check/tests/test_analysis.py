from __future__ import annotations

import math

import numpy as np

from recording_preflight_check.analysis import (
    Phase,
    analyze_preflight,
    compute_joint_angles,
    write_reports,
)


def _qx(degrees: np.ndarray) -> np.ndarray:
    radians = np.radians(degrees) / 2.0
    return np.column_stack((np.cos(radians), np.sin(radians), np.zeros_like(radians), np.zeros_like(radians)))


def _synthetic(rate_semg: float = 450.0, rate_imu: float = 50.0):
    phases = {
        "neutral": Phase("neutral", 0.0, 6.0),
        "shoulder": Phase("shoulder", 7.0, 22.0),
        "elbow": Phase("elbow", 23.0, 38.0),
        "forearm_flex": Phase("forearm_flex", 39.0, 51.0),
        "chest": Phase("chest", 52.0, 64.0),
        "combined": Phase("combined", 65.0, 80.0),
    }
    imu_t = np.arange(0.0, 80.0, 1 / rate_imu)
    shoulder = np.zeros_like(imu_t)
    elbow = np.zeros_like(imu_t)
    shoulder_mask = (imu_t >= 7) & (imu_t <= 22)
    elbow_mask = (imu_t >= 23) & (imu_t <= 38)
    combined_mask = (imu_t >= 65) & (imu_t <= 80)
    shoulder[shoulder_mask] = 80 * (0.5 - 0.5 * np.cos(6 * math.pi * (imu_t[shoulder_mask] - 7) / 15))
    elbow[elbow_mask] = 100 * (0.5 - 0.5 * np.cos(6 * math.pi * (imu_t[elbow_mask] - 23) / 15))
    shoulder[combined_mask] = 70 * (0.5 - 0.5 * np.cos(6 * math.pi * (imu_t[combined_mask] - 65) / 15))
    elbow[combined_mask] = 85 * (0.5 - 0.5 * np.cos(6 * math.pi * (imu_t[combined_mask] - 65) / 15))
    imu2_q = _qx(shoulder)
    imu1_q = _qx(shoulder + elbow)

    semg_t = np.arange(0.0, 80.0, 1 / rate_semg)
    rng = np.random.default_rng(7)
    semg = 100.0 + rng.normal(0, 2.0, (len(semg_t), 5))
    phase_wave = np.maximum(0.0, np.sin(6 * math.pi * np.clip((semg_t - 7) / 15, 0, 1)))
    semg[:, 4] += 80 * phase_wave
    elbow_wave = np.maximum(0.0, np.sin(6 * math.pi * np.clip((semg_t - 23) / 15, 0, 1)))
    semg[:, 2] += 90 * elbow_wave
    semg[:, 3] += 65 * np.maximum(0.0, -np.sin(6 * math.pi * np.clip((semg_t - 23) / 15, 0, 1)))
    flex_wave = np.maximum(0.0, np.sin(6 * math.pi * np.clip((semg_t - 39) / 12, 0, 1)))
    chest_wave = np.maximum(0.0, np.sin(6 * math.pi * np.clip((semg_t - 52) / 12, 0, 1)))
    semg[:, 1] += 75 * flex_wave
    semg[:, 0] += 75 * chest_wave
    combined_wave = np.maximum(0.0, np.sin(6 * math.pi * np.clip((semg_t - 65) / 15, 0, 1)))
    semg[:, 4] += 75 * combined_wave
    semg[:, 2] += 85 * combined_wave
    return phases, semg_t, semg, imu_t, imu1_q, imu2_q


def test_good_capture_passes():
    phases, semg_t, semg, imu_t, imu1_q, imu2_q = _synthetic()
    report = analyze_preflight(
        semg_times=semg_t, semg_values=semg,
        imu1_times=imu_t, imu1_quaternions=imu1_q,
        imu2_times=imu_t, imu2_quaternions=imu2_q,
        phases=phases, motion_rates_hz={"IMU1": 100.0, "IMU2": 100.0},
    )
    assert report["overall_status"] == "PASS"
    assert report["joint_metrics"]["shoulder"]["shoulder_rom_deg"] > 70
    assert report["joint_metrics"]["elbow"]["elbow_rom_deg"] > 90
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["目标角度/右臂前平举90°"]["status"] == "PASS"
    assert checks["目标角度/屈肘90°"]["status"] == "PASS"


def test_low_rate_and_flat_channel_fail():
    phases, _semg_t, semg, imu_t, imu1_q, imu2_q = _synthetic()
    semg_t = np.arange(0.0, 80.0, 0.1)
    semg = semg[: len(semg_t)].copy()
    semg[:, 1] = 100.0
    report = analyze_preflight(
        semg_times=semg_t, semg_values=semg,
        imu1_times=imu_t, imu1_quaternions=imu1_q,
        imu2_times=imu_t, imu2_quaternions=imu2_q,
        phases=phases, motion_rates_hz={"IMU1": 10.0, "IMU2": 10.0},
    )
    assert report["overall_status"] == "FAIL"
    failed = {item["name"] for item in report["checks"] if item["status"] == "FAIL"}
    assert "采样频率/semg" in failed
    assert "肌电通道可用性/CH2-前臂屈肌群" in failed


def test_per_channel_rate_mistaken_for_total_rate_fails():
    phases, semg_t, semg, imu_t, imu1_q, imu2_q = _synthetic(rate_semg=75.0)
    report = analyze_preflight(
        semg_times=semg_t, semg_values=semg,
        imu1_times=imu_t, imu1_quaternions=imu1_q,
        imu2_times=imu_t, imu2_quaternions=imu2_q,
        phases=phases, motion_rates_hz={"IMU1": 100.0, "IMU2": 100.0},
    )
    assert report["overall_status"] == "FAIL"
    frequency_check = next(item for item in report["checks"] if item["name"] == "采样频率/semg")
    assert frequency_check["status"] == "FAIL"


def test_report_and_share_bundle_are_created(tmp_path):
    phases, semg_t, semg, imu_t, imu1_q, imu2_q = _synthetic()
    report = analyze_preflight(
        semg_times=semg_t, semg_values=semg,
        imu1_times=imu_t, imu1_quaternions=imu1_q,
        imu2_times=imu_t, imu2_quaternions=imu2_q,
        phases=phases, motion_rates_hz={"IMU1": 100.0, "IMU2": 100.0},
    )
    bundle = write_reports(tmp_path, report, semg_t, semg)
    assert bundle.is_file()
    assert (tmp_path / "REPORT_ZH.md").is_file()
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "overview.png").stat().st_size > 1000


def test_joint_angle_output_starts_only_after_neutral_zero_is_available():
    times = np.arange(0.0, 12.0, 0.02)
    quaternions = _qx(np.zeros_like(times))
    neutral = Phase("neutral", 5.0, 10.0)
    timeline, shoulder, elbow, _baseline1, _baseline2 = compute_joint_angles(
        times, quaternions, times, quaternions, neutral
    )
    assert timeline[0] >= neutral.end_s - 3.0
    assert np.allclose(shoulder, 0.0)
    assert np.allclose(elbow, 0.0)
