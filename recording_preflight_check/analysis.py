"""Pure analysis routines for the guided recording preflight check."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Iterable
import zipfile

import numpy as np

from multimodal_dataset_recorder.geometry import (
    joint_angles_from_quaternions,
    mean_quaternion,
    normalize_quaternion,
)


SEMG_CHANNELS = ("CH1", "CH2", "CH3", "CH4", "CH6")
SEMG_MUSCLES_ZH = (
    "胸大肌", "前臂屈肌群", "肱二头肌", "肱三头肌", "三角肌前束"
)


@dataclass(frozen=True, slots=True)
class Phase:
    name: str
    start_s: float
    end_s: float
    instruction_zh: str = ""


@dataclass(frozen=True, slots=True)
class QualityThresholds:
    minimum_semg_rate_hz: float = 420.0
    maximum_semg_rate_hz: float = 480.0
    minimum_quaternion_rate_hz: float = 35.0
    minimum_motion_rate_hz: float = 45.0
    maximum_quaternion_jump_deg: float = 30.0
    maximum_jump_fraction: float = 0.01
    maximum_neutral_joint_range_deg: float = 8.0
    minimum_shoulder_rom_deg: float = 45.0
    minimum_elbow_rom_deg: float = 60.0
    minimum_combined_rom_deg: float = 35.0
    maximum_crosstalk_rom_deg: float = 25.0
    target_single_joint_angle_deg: float = 90.0
    maximum_target_angle_error_deg: float = 20.0
    minimum_semg_delta_adc: float = 20.0
    minimum_semg_activation_score: float = 3.0
    maximum_semg_saturation_fraction: float = 0.01
    maximum_semg_baseline_noise_adc: float = 25.0
    minimum_semg_std_adc: float = 1.0


def observed_rate_hz(times: Iterable[float]) -> float:
    values = np.asarray(tuple(times), dtype=np.float64)
    if values.size < 2:
        return 0.0
    values = np.sort(values)
    return float((values.size - 1) / max(values[-1] - values[0], 1e-9))


def _mask(times: np.ndarray, phase: Phase) -> np.ndarray:
    return (times >= phase.start_s) & (times <= phase.end_s)


def _robust_range(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return 0.0
    return float(np.percentile(finite, 95) - np.percentile(finite, 5))


def _fix_quaternion_signs(quaternions: np.ndarray) -> np.ndarray:
    fixed = np.asarray(quaternions, dtype=np.float64).copy()
    for index in range(1, len(fixed)):
        if float(np.dot(fixed[index - 1], fixed[index])) < 0:
            fixed[index] *= -1
    norms = np.linalg.norm(fixed, axis=1, keepdims=True)
    if np.any(norms < 1e-9):
        raise ValueError("IMU contains a zero quaternion")
    return fixed / norms


def interpolate_quaternions(times: np.ndarray, quaternions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Interpolate wxyz quaternions with sign-safe normalized linear interpolation."""
    times = np.asarray(times, dtype=np.float64)
    quaternions = _fix_quaternion_signs(np.asarray(quaternions, dtype=np.float64))
    targets = np.asarray(targets, dtype=np.float64)
    if times.ndim != 1 or quaternions.shape != (len(times), 4) or len(times) < 2:
        raise ValueError("each IMU needs at least two timestamped wxyz quaternions")
    order = np.argsort(times)
    times, quaternions = times[order], quaternions[order]
    right = np.searchsorted(times, targets, side="right")
    right = np.clip(right, 1, len(times) - 1)
    left = right - 1
    span = np.maximum(times[right] - times[left], 1e-9)
    weight = ((targets - times[left]) / span)[:, None]
    result = quaternions[left] * (1.0 - weight) + quaternions[right] * weight
    return _fix_quaternion_signs(result)


def quaternion_jump_angles_deg(quaternions: np.ndarray) -> np.ndarray:
    fixed = _fix_quaternion_signs(quaternions)
    dots = np.sum(fixed[:-1] * fixed[1:], axis=1)
    return np.degrees(2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0)))


def compute_joint_angles(
    imu1_times: np.ndarray,
    imu1_quaternions: np.ndarray,
    imu2_times: np.ndarray,
    imu2_quaternions: np.ndarray,
    neutral: Phase,
    rate_hz: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, ...], tuple[float, ...]]:
    # The first part of the guided neutral phase is a settling buffer: the user
    # may still be lowering the arm immediately after the countdown.  Build the
    # zero only from the final three seconds and expose calibrated angles only
    # from that point onward.
    calibration_start = max(float(neutral.start_s), float(neutral.end_s) - 3.0)
    neutral_q1 = imu1_quaternions[
        (imu1_times >= calibration_start) & (imu1_times <= neutral.end_s)
    ]
    neutral_q2 = imu2_quaternions[
        (imu2_times >= calibration_start) & (imu2_times <= neutral.end_s)
    ]
    if len(neutral_q1) < 10 or len(neutral_q2) < 10:
        raise ValueError("neutral phase has too few IMU samples for baseline calibration")
    baseline1 = mean_quaternion(tuple(map(tuple, neutral_q1)))
    baseline2 = mean_quaternion(tuple(map(tuple, neutral_q2)))
    # Samples collected while the user is reading prompts or moving into the
    # neutral pose have no valid zero reference.  Keep them in imu_raw.csv for
    # diagnostics, but never expose them as calibrated joint angles.
    start = max(
        float(imu1_times.min()),
        float(imu2_times.min()),
        calibration_start,
    )
    end = min(float(imu1_times.max()), float(imu2_times.max()))
    if end <= start:
        raise ValueError("IMU1 and IMU2 timestamps do not overlap")
    timeline = np.arange(math.ceil(start * rate_hz) / rate_hz, end, 1.0 / rate_hz)
    q1 = interpolate_quaternions(imu1_times, imu1_quaternions, timeline)
    q2 = interpolate_quaternions(imu2_times, imu2_quaternions, timeline)
    shoulder = np.empty(len(timeline), dtype=np.float64)
    elbow = np.empty(len(timeline), dtype=np.float64)
    for index, (forearm, upper) in enumerate(zip(q1, q2, strict=True)):
        shoulder[index], elbow[index] = joint_angles_from_quaternions(
            baseline1, baseline2, tuple(forearm), tuple(upper)
        )
    return timeline, shoulder, elbow, baseline1, baseline2


def _check(name: str, status: str, value: Any, threshold: str, message: str, required: bool = True) -> dict[str, Any]:
    return {
        "name": name, "status": status, "value": value, "threshold": threshold,
        "message": message, "required": required,
    }


def analyze_preflight(
    *,
    semg_times: np.ndarray,
    semg_values: np.ndarray,
    imu1_times: np.ndarray,
    imu1_quaternions: np.ndarray,
    imu2_times: np.ndarray,
    imu2_quaternions: np.ndarray,
    phases: dict[str, Phase],
    motion_rates_hz: dict[str, float],
    thresholds: QualityThresholds | None = None,
) -> dict[str, Any]:
    """Analyze one guided check. Thresholds are engineering gates, not clinical standards."""
    limits = thresholds or QualityThresholds()
    required_phases = {
        "neutral", "shoulder", "elbow", "forearm_flex", "chest", "combined"
    }
    missing = required_phases - phases.keys()
    if missing:
        raise ValueError(f"missing phases: {sorted(missing)}")
    semg_times = np.asarray(semg_times, dtype=np.float64)
    semg_values = np.asarray(semg_values, dtype=np.float64)
    imu1_times = np.asarray(imu1_times, dtype=np.float64)
    imu2_times = np.asarray(imu2_times, dtype=np.float64)
    imu1_quaternions = np.asarray(imu1_quaternions, dtype=np.float64)
    imu2_quaternions = np.asarray(imu2_quaternions, dtype=np.float64)
    if semg_values.shape != (len(semg_times), 5):
        raise ValueError("sEMG must be an N x 5 matrix ordered as CH1,CH2,CH3,CH4,CH6")

    checks: list[dict[str, Any]] = []
    rates = {
        "semg": observed_rate_hz(semg_times),
        "imu1_quaternion": observed_rate_hz(imu1_times),
        "imu2_quaternion": observed_rate_hz(imu2_times),
        "imu1_motion": float(motion_rates_hz.get("IMU1", 0.0)),
        "imu2_motion": float(motion_rates_hz.get("IMU2", 0.0)),
    }
    rates["semg_effective_per_channel"] = rates["semg"] / 6.0
    semg_rate_ok = limits.minimum_semg_rate_hz <= rates["semg"] <= limits.maximum_semg_rate_hz
    checks.append(_check(
        "采样频率/semg", "PASS" if semg_rate_ok else "FAIL",
        {"total_hz": round(rates["semg"], 2), "effective_per_channel_hz": round(rates["semg_effective_per_channel"], 2)},
        f"总采样{limits.minimum_semg_rate_hz:g}–{limits.maximum_semg_rate_hz:g} Hz（约75 Hz/通道）",
        "总采样与单通道等效频率满足要求" if semg_rate_ok else "sEMG总采样应稳定在450 Hz附近，请检查固件和串口输出",
    ))
    for name, minimum in (
        ("imu1_quaternion", limits.minimum_quaternion_rate_hz),
        ("imu2_quaternion", limits.minimum_quaternion_rate_hz),
        ("imu1_motion", limits.minimum_motion_rate_hz),
        ("imu2_motion", limits.minimum_motion_rate_hz),
    ):
        value = rates[name]
        checks.append(_check(
            f"采样频率/{name}", "PASS" if value >= minimum else "FAIL",
            round(value, 2), f">={minimum:g} Hz",
            "频率满足正式录制要求" if value >= minimum else "频率过低，不能进入正式录制",
        ))

    jump_metrics: dict[str, Any] = {}
    for label, quaternions in (("IMU1", imu1_quaternions), ("IMU2", imu2_quaternions)):
        jumps = quaternion_jump_angles_deg(quaternions)
        fraction = float(np.mean(jumps > limits.maximum_quaternion_jump_deg)) if len(jumps) else 1.0
        maximum = float(jumps.max()) if len(jumps) else float("inf")
        jump_metrics[label] = {"maximum_deg": maximum, "large_jump_fraction": fraction}
        ok = fraction <= limits.maximum_jump_fraction
        checks.append(_check(
            f"四元数连续性/{label}", "PASS" if ok else "FAIL",
            round(fraction, 4), f"超过{limits.maximum_quaternion_jump_deg:g}°的相邻跳变占比<={limits.maximum_jump_fraction:g}",
            "姿态输出连续" if ok else "存在明显瞬时跳变，请检查佩戴、磁干扰或蓝牙丢包",
        ))

    timeline, shoulder, elbow, baseline1, baseline2 = compute_joint_angles(
        imu1_times, imu1_quaternions, imu2_times, imu2_quaternions, phases["neutral"]
    )
    joint_metrics: dict[str, dict[str, float]] = {}
    for phase_name, phase in phases.items():
        phase_mask = _mask(timeline, phase)
        joint_metrics[phase_name] = {
            "shoulder_p05_deg": float(np.percentile(shoulder[phase_mask], 5)),
            "shoulder_p95_deg": float(np.percentile(shoulder[phase_mask], 95)),
            "shoulder_rom_deg": _robust_range(shoulder[phase_mask]),
            "elbow_p05_deg": float(np.percentile(elbow[phase_mask], 5)),
            "elbow_p95_deg": float(np.percentile(elbow[phase_mask], 95)),
            "elbow_rom_deg": _robust_range(elbow[phase_mask]),
        }
    neutral_metrics = joint_metrics["neutral"]
    for joint in ("shoulder", "elbow"):
        value = neutral_metrics[f"{joint}_rom_deg"]
        ok = value <= limits.maximum_neutral_joint_range_deg
        checks.append(_check(
            f"静止稳定性/{joint}", "PASS" if ok else "FAIL", round(value, 2),
            f"P95-P5<={limits.maximum_neutral_joint_range_deg:g}°",
            "静止零位稳定" if ok else "静止时角度波动过大，请重新固定IMU并远离磁干扰",
        ))
    movement_rules = (
        ("肩关节动作幅度", joint_metrics["shoulder"]["shoulder_rom_deg"], limits.minimum_shoulder_rom_deg, ">=", True),
        ("肩动作时肘关节串扰", joint_metrics["shoulder"]["elbow_rom_deg"], limits.maximum_crosstalk_rom_deg, "<=", True),
        ("肘关节动作幅度", joint_metrics["elbow"]["elbow_rom_deg"], limits.minimum_elbow_rom_deg, ">=", True),
        ("肘动作时肩关节串扰", joint_metrics["elbow"]["shoulder_rom_deg"], limits.maximum_crosstalk_rom_deg, "<=", True),
        ("联合动作肩关节幅度", joint_metrics["combined"]["shoulder_rom_deg"], limits.minimum_combined_rom_deg, ">=", True),
        ("联合动作肘关节幅度", joint_metrics["combined"]["elbow_rom_deg"], limits.minimum_combined_rom_deg, ">=", True),
    )
    for name, value, boundary, operator, required in movement_rules:
        ok = value >= boundary if operator == ">=" else value <= boundary
        checks.append(_check(
            f"动作验证/{name}", "PASS" if ok else "FAIL", round(value, 2),
            f"{operator}{boundary:g}°", "动作与角度输出相符" if ok else "动作输出不符合预期，请检查安装方向和动作执行",
            required,
        ))

    target_angle_rules = (
        ("右臂前平举90°", joint_metrics["shoulder"]["shoulder_p95_deg"]),
        ("屈肘90°", joint_metrics["elbow"]["elbow_p95_deg"]),
    )
    tolerance = limits.maximum_target_angle_error_deg
    target = limits.target_single_joint_angle_deg
    for name, value in target_angle_rules:
        error = abs(value - target)
        ok = error <= tolerance
        checks.append(_check(
            f"目标角度/{name}", "PASS" if ok else "FAIL",
            {"measured_deg": round(value, 2), "absolute_error_deg": round(error, 2)},
            f"{target:g}°±{tolerance:g}°",
            "IMU目标角度响应正确" if ok else "IMU测得峰值未接近90°；请检查动作幅度、绑带、零位和IMU对应关系",
        ))

    neutral_semg = semg_values[_mask(semg_times, phases["neutral"])]
    if len(neutral_semg) < 20:
        raise ValueError("neutral phase has too few sEMG samples")
    baseline = np.median(neutral_semg, axis=0)
    noise = 1.4826 * np.median(np.abs(neutral_semg - baseline), axis=0)
    denominator = np.maximum(noise, 1.0)
    semg_metrics: dict[str, Any] = {"channels": {}}
    for index, (channel, muscle) in enumerate(zip(SEMG_CHANNELS, SEMG_MUSCLES_ZH, strict=True)):
        saturation = float(np.mean((semg_values[:, index] <= 5) | (semg_values[:, index] >= 1018)))
        standard_deviation = float(np.std(semg_values[:, index]))
        channel_data: dict[str, Any] = {
            "muscle_zh": muscle, "baseline_median_adc": float(baseline[index]),
            "baseline_noise_adc": float(noise[index]), "std_adc": standard_deviation,
            "saturation_fraction": saturation, "phases": {},
        }
        for phase_name, phase in phases.items():
            values = semg_values[_mask(semg_times, phase), index]
            peak = float(np.percentile(values, 95))
            channel_data["phases"][phase_name] = {
                "p95_adc": peak,
                "delta_from_baseline_adc": peak - float(baseline[index]),
                "activation_score": (peak - float(baseline[index])) / float(denominator[index]),
            }
        semg_metrics["channels"][channel] = channel_data
        usable = standard_deviation >= limits.minimum_semg_std_adc and saturation <= limits.maximum_semg_saturation_fraction
        checks.append(_check(
            f"肌电通道可用性/{channel}-{muscle}", "PASS" if usable else "FAIL",
            {"std_adc": round(standard_deviation, 2), "saturation_fraction": round(saturation, 4)},
            f"std>={limits.minimum_semg_std_adc:g}且饱和占比<={limits.maximum_semg_saturation_fraction:g}",
            "通道有变化且未饱和" if usable else "通道平线或饱和，请检查电极、导线、皮肤接触和增益",
        ))
        quiet = noise[index] <= limits.maximum_semg_baseline_noise_adc
        checks.append(_check(
            f"肌电静息噪声/{channel}-{muscle}", "PASS" if quiet else "REVIEW",
            round(float(noise[index]), 2), f"robust noise<={limits.maximum_semg_baseline_noise_adc:g} ADC",
            "静息基线可接受" if quiet else "静息波动较大，建议重新贴片后复测",
            required=False,
        ))

    expected = (
        ("shoulder", "CH6", "抬肩应激活三角肌前束"),
        ("elbow", "CH3", "抗阻屈肘应激活肱二头肌"),
        ("elbow", "CH4", "抗阻伸肘应激活肱三头肌"),
        ("forearm_flex", "CH2", "握拳并屈腕应激活前臂屈肌群"),
        ("chest", "CH1", "胸前夹臂抗阻应激活胸大肌"),
        ("combined", "CH6", "联合动作应激活三角肌前束"),
        ("combined", "CH3", "联合动作应激活肱二头肌"),
    )
    for phase_name, channel, description in expected:
        values = semg_metrics["channels"][channel]["phases"][phase_name]
        delta, score = values["delta_from_baseline_adc"], values["activation_score"]
        ok = delta >= limits.minimum_semg_delta_adc and score >= limits.minimum_semg_activation_score
        checks.append(_check(
            f"动作肌电响应/{phase_name}-{channel}", "PASS" if ok else "FAIL",
            {"delta_adc": round(delta, 2), "activation_score": round(score, 2)},
            f"增量>={limits.minimum_semg_delta_adc:g} ADC且激活分数>={limits.minimum_semg_activation_score:g}",
            description if ok else f"{description}，但当前响应不足；请检查贴片位置、方向和皮肤接触",
        ))

    required_failures = [item for item in checks if item["required"] and item["status"] == "FAIL"]
    reviews = [item for item in checks if item["status"] == "REVIEW"]
    overall = "FAIL" if required_failures else ("REVIEW" if reviews else "PASS")
    return {
        "schema": "shoulder_elbow_recording_preflight_v4",
        "joint_angle_method": "planar_segment_inclination_difference_excluding_axial_twist_and_heading",
        "created_at": datetime.now().astimezone().isoformat(),
        "overall_status": overall,
        "decision_zh": {
            "PASS": "可以进入正式录制。每次更换贴片或IMU位置后仍应重新预检。",
            "REVIEW": "硬性项通过，但存在建议复查项；修正后再测更稳妥。",
            "FAIL": "不要进入正式录制。先处理失败项并重新完整预检。",
        }[overall],
        "threshold_note_zh": "这些是面向本项目的数据工程门槛，不是医学诊断标准；首批结果应再人工复核并按设备噪声调整。",
        "thresholds": asdict(limits),
        "rates_hz": rates,
        "quaternion_jumps": jump_metrics,
        "baselines_wxyz": {"IMU1": list(baseline1), "IMU2": list(baseline2)},
        "joint_metrics": joint_metrics,
        "semg_metrics": semg_metrics,
        "checks": checks,
        "series": {
            "joint_time_s": timeline.tolist(), "shoulder_deg": shoulder.tolist(), "elbow_deg": elbow.tolist(),
        },
        "phases": {name: asdict(phase) for name, phase in phases.items()},
    }


def write_reports(
    output_directory: Path,
    report: dict[str, Any],
    semg_times: np.ndarray,
    semg_values: np.ndarray,
) -> Path:
    """Write machine-readable data, a Chinese report, plot, and shareable ZIP."""
    output_directory.mkdir(parents=True, exist_ok=True)
    json_report = dict(report)
    series = json_report.pop("series")
    (output_directory / "report.json").write_text(
        json.dumps(json_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 正式录制前数据质量报告", "", f"- 总结：**{report['overall_status']}**",
        f"- 结论：{report['decision_zh']}", f"- 生成时间：{report['created_at']}",
        "", "> " + report["threshold_note_zh"], "", "## 检查结果", "",
        "| 状态 | 检查项 | 实测 | 门槛 | 说明 |", "|---|---|---:|---|---|",
    ]
    for item in report["checks"]:
        value = json.dumps(item["value"], ensure_ascii=False) if isinstance(item["value"], dict) else str(item["value"])
        lines.append(f"| {item['status']} | {item['name']} | {value} | {item['threshold']} | {item['message']} |")
    lines.extend(["", "## 交给 Codex 复核", "", "请把本文件夹中的 `share_bundle.zip` 发给 Codex。它包含原始数据、角度曲线、图和完整 JSON 指标。", ""])
    (output_directory / "REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")

    joint = np.column_stack((series["joint_time_s"], series["shoulder_deg"], series["elbow_deg"]))
    np.savetxt(output_directory / "joint_angles.csv", joint, delimiter=",", header="timestamp_s,shoulder_deg,elbow_deg", comments="", fmt="%.6f")
    semg = np.column_stack((semg_times, semg_values))
    np.savetxt(output_directory / "semg.csv", semg, delimiter=",", header="timestamp_s," + ",".join(SEMG_CHANNELS), comments="", fmt="%.6f")
    _write_plot(output_directory / "overview.png", report, semg_times, semg_values)
    bundle = output_directory / "share_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in ("REPORT_ZH.md", "report.json", "joint_angles.csv", "semg.csv", "imu_raw.csv", "overview.png"):
            path = output_directory / filename
            if path.exists():
                archive.write(path, arcname=filename)
    return bundle


def _write_plot(path: Path, report: dict[str, Any], semg_times: np.ndarray, semg_values: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    series = report["series"]
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    axes[0].plot(series["joint_time_s"], series["shoulder_deg"], label="肩关节")
    axes[0].plot(series["joint_time_s"], series["elbow_deg"], label="肘关节")
    axes[0].set_ylabel("角度 (°)")
    axes[0].legend(loc="upper right")
    offsets = np.arange(5) * 180.0
    centered = semg_values - np.median(semg_values, axis=0)
    for index, (channel, muscle) in enumerate(zip(SEMG_CHANNELS, SEMG_MUSCLES_ZH, strict=True)):
        axes[1].plot(semg_times, centered[:, index] + offsets[index], linewidth=0.8, label=f"{channel} {muscle}")
    axes[1].set_ylabel("肌电（分层显示）")
    axes[1].set_xlabel("时间 (s)")
    axes[1].legend(loc="upper right", ncol=2, fontsize=8)
    colors = {
        "neutral": "#dddddd", "shoulder": "#add8e6", "elbow": "#ffd6a5",
        "forearm_flex": "#e4c1f9", "chest": "#f1c0e8", "combined": "#caffbf",
    }
    for phase_name, phase in report["phases"].items():
        for axis in axes:
            axis.axvspan(phase["start_s"], phase["end_s"], color=colors.get(phase_name, "#eeeeee"), alpha=0.25)
    figure.suptitle(f"正式录制前检查：{report['overall_status']}")
    figure.savefig(path, dpi=150)
    plt.close(figure)
