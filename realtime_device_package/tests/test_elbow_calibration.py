import json
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elbow_calibration import CalibrationAnchor, TwoPointElbowCalibration, fit, summarize_anchor


def samples(value, start=10.0, count=81):
    return [(start + index * 0.025, value) for index in range(count)]


def test_log_regression_endpoints_midpoint_and_unclipped_extrapolation():
    zero = summarize_anchor(samples(44.53))
    ninety = summarize_anchor(samples(96.71, start=20.0))
    correction = TwoPointElbowCalibration.fit(zero, ninety)
    assert correction.gain == pytest.approx(90 / (96.71 - 44.53))
    assert correction.apply(44.53) == pytest.approx(0)
    assert correction.apply(96.71) == pytest.approx(90)
    assert correction.apply((44.53 + 96.71) / 2) == pytest.approx(45)
    assert correction.apply(44.53 - (96.71 - 44.53) / 2) == pytest.approx(-45)
    assert correction.apply(96.71 + (96.71 - 44.53) / 2) == pytest.approx(135)
    assert fit(zero, ninety) == correction


def test_robust_anchor_and_serializable_disclosed_metadata():
    interval = samples(44.53)
    interval[0] = (interval[0][0], -1000)
    interval[-1] = (interval[-1][0], 1000)
    zero = summarize_anchor(interval)
    assert zero.model_deg == pytest.approx(44.53)
    assert zero.spread_deg == pytest.approx(0)
    assert zero.count == 81
    assert zero.span_s == pytest.approx(2)
    assert zero.timestamp_s == pytest.approx(12)
    record = fit(zero, summarize_anchor(samples(96.71, start=20))).as_record()
    assert record["reference"]["source"] == "user_confirmed_pose"
    assert record["reference"]["measured_by_imu"] is False
    assert record["anchors"]["zero"]["model_deg"] == pytest.approx(44.53)
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("value", [44.53, 50.0, 43.0])
def test_rejects_ambiguous_small_or_reversed_angle_span(value):
    with pytest.raises(ValueError, match="间隔"):
        fit(summarize_anchor(samples(44.53)), summarize_anchor(samples(value)))


def test_rejects_overlapping_distributions_and_excessive_gain():
    zero = CalibrationAnchor(40, 81, 2, 40, 12)
    ninety = CalibrationAnchor(60, 81, 2, 40, 22)
    with pytest.raises(ValueError, match="重叠"):
        fit(zero, ninety)
    with pytest.raises(ValueError, match="增益"):
        fit(summarize_anchor(samples(40)), summarize_anchor(samples(60)))


def test_rejects_unstable_pose():
    interval = [(10 + index * .025, 20 if index % 2 else 40) for index in range(81)]
    with pytest.raises(ValueError, match="不稳定"):
        summarize_anchor(interval)


def test_rejects_packet_gap_and_repeated_or_reverse_timestamps():
    interval = samples(40)
    interval[40:] = [(timestamp + .1, angle) for timestamp, angle in interval[40:]]
    with pytest.raises(ValueError, match="中断"):
        summarize_anchor(interval)
    for invalid_time in (10.975, 10.95):
        interval = samples(40)
        interval[40] = (invalid_time, 40)
        with pytest.raises(ValueError, match="递增"):
            summarize_anchor(interval)


@pytest.mark.parametrize("sample", [(math.nan, 40), (10.5, math.nan), (10.5, math.inf)])
def test_rejects_nonfinite_samples(sample):
    interval = samples(40)
    interval[20] = sample
    with pytest.raises(ValueError, match="有限"):
        summarize_anchor(interval)


def test_rejects_insufficient_samples_or_duration():
    with pytest.raises(ValueError, match="样本不足"):
        summarize_anchor(samples(40, count=39))
    with pytest.raises(ValueError, match="时间不足"):
        summarize_anchor(samples(40, count=40))
    assert summarize_anchor(samples(40, count=41)).span_s == pytest.approx(1)


def test_rejects_nonfinite_anchor_or_application():
    zero = summarize_anchor(samples(44.53))
    ninety = summarize_anchor(samples(96.71))
    bad = CalibrationAnchor(math.nan, 81, 2, 0, 22)
    with pytest.raises(ValueError, match="有限"):
        fit(zero, bad)
    correction = fit(zero, ninety)
    with pytest.raises(ValueError, match="有限"):
        correction.apply(math.nan)


def test_invalid_quality_parameters_are_rejected():
    with pytest.raises(ValueError, match="样本数"):
        summarize_anchor(samples(40), min_samples=1)
    with pytest.raises(ValueError, match="保持时间"):
        summarize_anchor(samples(40), min_duration_s=0)
    with pytest.raises(ValueError, match="允许波动"):
        summarize_anchor(samples(40), max_spread_deg=-1)
    with pytest.raises(ValueError, match="有限"):
        summarize_anchor(samples(40), max_spread_deg=math.nan)
    with pytest.raises(ValueError, match="必须大于"):
        fit(summarize_anchor(samples(40)), summarize_anchor(samples(90)), max_gain=0)
