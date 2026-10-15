"""Explicit display calibration against user-confirmed 0 and 90 degree poses.

The quality gates check repeatability of model samples, not the accuracy of the
user's reference pose. An upper-arm IMU cannot measure the elbow reference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import statistics


def _finite_number(value: float, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}必须是有限数值") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label}必须是有限数值")
    return number


@dataclass(frozen=True)
class CalibrationAnchor:
    model_deg: float
    count: int
    span_s: float
    spread_deg: float
    timestamp_s: float


def _percentile(ordered: list[float], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_anchor(
    samples: list[tuple[float, float]],
    min_samples: int = 40,
    min_duration_s: float = 1.0,
    max_spread_deg: float = 8.0,
    max_gap_s: float = .05,
) -> CalibrationAnchor:
    """Summarize a contiguous valid 40 Hz model-output interval.

    Caller must supply valid model outputs from one pose only. A gap beyond
    50 ms requires collecting a new interval. Spread is the interpolated
    90th percentile minus the 10th percentile, robust to isolated extremes.
    """
    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 2:
        raise ValueError("标定最少样本数必须是至少 2 的整数")
    duration = _finite_number(min_duration_s, "标定最短保持时间")
    max_spread = _finite_number(max_spread_deg, "标定允许波动")
    max_gap_s = _finite_number(max_gap_s, "标定最大输出间隔")
    if max_gap_s <= 0:
        raise ValueError("标定最大输出间隔必须大于0")
    if duration <= 0 or max_spread < 0:
        raise ValueError("标定保持时间必须大于 0，允许波动不能小于 0")
    if len(samples) < min_samples:
        raise ValueError(f"有效肘角样本不足，请保持参考姿态，至少需要 {min_samples} 帧")

    times: list[float] = []
    angles: list[float] = []
    for sample in samples:
        try:
            timestamp, value = sample
        except (TypeError, ValueError) as exc:
            raise ValueError("标定样本必须包含时间戳和模型肘角") from exc
        timestamp = _finite_number(timestamp, "标定时间戳")
        value = _finite_number(value, "模型肘角")
        if times:
            interval = timestamp - times[-1]
            if interval <= 0:
                raise ValueError("标定时间戳必须严格递增，请重新采集")
            if interval > max_gap_s + 1e-9:
                raise ValueError(f"标定输出中断，间隔超过 {max_gap_s*1000:g} 毫秒，请重新保持参考姿态采集")
        times.append(timestamp)
        angles.append(value)

    span = times[-1] - times[0]
    if span + 1e-9 < duration:
        raise ValueError(f"参考姿态保持时间不足，请连续保持至少 {duration:g} 秒")
    ordered = sorted(angles)
    spread = _percentile(ordered, 0.9) - _percentile(ordered, 0.1)
    if spread > max_spread + 1e-9:
        raise ValueError(
            f"模型肘角不稳定（波动 {spread:.1f}°，允许 {max_spread:g}°），"
            "请保持参考姿态并重新采集"
        )
    return CalibrationAnchor(
        model_deg=float(statistics.median(angles)),
        count=len(samples),
        span_s=span,
        spread_deg=spread,
        timestamp_s=times[-1],
    )


@dataclass(frozen=True)
class TwoPointElbowCalibration:
    zero: CalibrationAnchor
    ninety: CalibrationAnchor
    gain: float
    offset: float

    @classmethod
    def fit(
        cls,
        zero: CalibrationAnchor,
        ninety: CalibrationAnchor,
        min_span_deg: float = 15.0,
        max_gain: float = 4.0,
        allow_single_ninety: bool = False,
    ) -> TwoPointElbowCalibration:
        """Fit a disclosed affine display correction, never an IMU measurement."""
        min_span = _finite_number(min_span_deg, "两点标定最小角度间隔")
        gain_limit = _finite_number(max_gain, "两点标定最大增益")
        if min_span <= 0 or gain_limit <= 0:
            raise ValueError("标定最小角度间隔和最大增益必须大于 0")
        for label, anchor in (("伸直参考", zero), ("90°参考", ninety)):
            if not isinstance(anchor, CalibrationAnchor):
                raise ValueError(f"{label}必须是经过采集的标定参考")
            _finite_number(anchor.model_deg, f"{label}模型肘角")
            span_s = _finite_number(anchor.span_s, f"{label}保持时间")
            spread = _finite_number(anchor.spread_deg, f"{label}波动")
            _finite_number(anchor.timestamp_s, f"{label}时间戳")
            single = label == "90°参考" and allow_single_ninety and anchor.count == 1 and span_s == 0 and spread == 0
            if not isinstance(anchor.count, int) or (not single and (anchor.count < 2 or span_s <= 0)) or spread < 0:
                raise ValueError(f"{label}样本信息无效，请重新采集")

        span = ninety.model_deg - zero.model_deg
        if not math.isfinite(span) or span < min_span:
            raise ValueError(
                f"伸直与 90°参考的模型肘角间隔不足 {min_span:g}°或方向相反，"
                "不能可靠标定，请重新采集"
            )
        if span <= (zero.spread_deg + ninety.spread_deg) / 2.0:
            raise ValueError("两种参考姿态的模型肘角分布重叠，不能可靠标定")
        gain = 90.0 / span
        if not math.isfinite(gain) or gain <= 0 or gain > gain_limit:
            raise ValueError(f"标定增益 {gain:.2f} 过大（允许 {gain_limit:g}），请检查模型和参考姿态")
        offset = -gain * zero.model_deg
        if not math.isfinite(offset):
            raise ValueError("标定偏移不是有限数值，请重新采集")
        return cls(zero=zero, ninety=ninety, gain=gain, offset=offset)

    def apply(self, value: float) -> float:
        value = _finite_number(value, "待校正模型肘角")
        corrected = self.gain * value + self.offset
        if not math.isfinite(corrected):
            raise ValueError("标定后的肘角不是有限数值")
        return corrected

    def as_record(self) -> dict:
        return {
            "event": "elbow_two_point_calibration",
            "anchors": {"zero": asdict(self.zero), "ninety": asdict(self.ninety)},
            "gain": self.gain,
            "offset": self.offset,
            "formula": "corrected_elbow_deg = gain * model_elbow_deg + offset",
            "reference": {
                "zero_deg": 0.0,
                "ninety_deg": 90.0,
                "source": "user_confirmed_pose",
                "measured_by_imu": False,
            },
            "limitation": "模型输出的两点显示标定；不保证其他角度或静态保持时准确",
        }


def fit(
    zero: CalibrationAnchor,
    ninety: CalibrationAnchor,
    min_span_deg: float = 15.0,
    max_gain: float = 4.0,
) -> TwoPointElbowCalibration:
    """Functional alias for ``TwoPointElbowCalibration.fit``."""
    return TwoPointElbowCalibration.fit(zero, ninety, min_span_deg, max_gain)
