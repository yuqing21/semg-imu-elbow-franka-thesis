import copy
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semg_franka_sim.calibration import validate_calibration
from semg_franka_sim.processing import SafetyProcessor


def frame(timestamp, elbow=0.0, shoulder=0.0, buffer=200, valid=True, age_ms=10):
    return {
        "timestamp_s": timestamp, "input_valid": valid, "result_latency_ms": age_ms,
        "features": {"emg_1": 337, "emg_2": 337, "emg_4": 337, "emg_6": 337},
        "result": {"timestamp_s": timestamp, "valid": valid, "buffer_frames": buffer,
                   "shoulder_deg": shoulder, "elbow_deg": elbow},
    }


def calibration_record():
    zero, ninety = 44.53, 96.71
    gain = 90 / (ninety - zero)
    return {
        "gain": gain, "offset": -gain * zero,
        "anchors": {
            name: {"model_deg": angle, "count": 81, "span_s": 2.0, "spread_deg": 0.0, "timestamp_s": t}
            for name, angle, t in (("zero", zero, 10), ("ninety", ninety, 20))
        },
        "reference": {"zero_deg": 0, "ninety_deg": 90, "source": "user_confirmed_pose", "measured_by_imu": False},
    }


def test_real_log_reset_cannot_become_zero_angle_target():
    processor = SafetyProcessor()
    first = processor.process(frame(8179.35, 84.92794))
    assert first["valid"] and first["angle_deg"][1] == pytest.approx(84.92794)
    invalid = frame(8179.375, valid=False, buffer=0)
    invalid["result"]["reason"] = "missing_or_stale_input"
    assert processor.process(invalid)["angle_deg"] is None
    for index in range(1, 13):
        result = processor.process(frame(8179.375 + index * .025, 33.46958, buffer=index))
        assert not result["valid"]
        assert result["angle_deg"] is None
        assert result["last_angle_deg"][1] == pytest.approx(84.92794)
    assert result["reason"] == "waiting_full_model_buffer"


def test_isolated_spike_rejected_but_normal_signal_resumes():
    processor = SafetyProcessor()
    assert processor.process(frame(10, 30))["valid"]
    spike = processor.process(frame(10.025, 100))
    assert not spike["valid"] and spike["status"] == "jump_pending"
    assert spike["angle_deg"] is None
    normal = processor.process(frame(10.05, 30))
    assert normal["valid"] and normal["angle_deg"][1] == pytest.approx(30)


def test_sustained_change_confirms_then_rate_limits_without_freezing_low_emg():
    processor = SafetyProcessor({"smoothing_tau_s": 0})
    processor.process(frame(0, 10))
    for index in range(1, 8):
        assert not processor.process(frame(index * .025, 90))["valid"]
    output = processor.process(frame(.2, 90))
    assert output["valid"] and output["reason"] == "jump_confirmed"
    assert output["angle_deg"][1] == pytest.approx(14.5)
    old = output["angle_deg"][1]
    for index in range(9, 31):
        output = processor.process(frame(index * .025, 90))
        assert output["valid"]
        assert abs(output["angle_deg"][1] - old) <= 4.5 + 1e-9
        old = output["angle_deg"][1]
    assert output["angle_deg"][1] == pytest.approx(90)


def test_unstable_jump_candidate_never_confirms():
    processor = SafetyProcessor()
    processor.process(frame(0, 0))
    for index in range(1, 31):
        output = processor.process(frame(index * .025, 90 if index % 2 else 110))
        assert not output["valid"] and output["angle_deg"] is None


def test_confirmation_arithmetic_cannot_publish_infinity():
    processor = SafetyProcessor()
    processor.process(frame(0, 0))
    for index in range(1, 9):
        output = processor.process(frame(index * .025, 1e308))
        assert not output["valid"] and output["angle_deg"] is None
    assert output["reason"] == "nonfinite_confirmed_angle"


def test_continuous_motion_is_smoothed_causally_and_bounded():
    processor = SafetyProcessor()
    processor.process(frame(0, 0))
    previous = 0
    for index in range(1, 41):
        result = processor.process(frame(index * .025, min(index * 2, 60)))
        assert result["valid"]
        current = result["angle_deg"][1]
        assert previous <= current <= min(index * 2, 60)
        assert current - previous <= 4.5 + 1e-9
        previous = current
    assert previous > 55


def test_monotonic_gap_and_nan_reject_without_fabricated_zero():
    processor = SafetyProcessor()
    processor.process(frame(0, 40))
    assert processor.process(frame(0, 40))["reason"] == "source_timestamp_not_increasing"
    assert processor.process(frame(.5, 40))["reason"] == "source_timing_gap"
    assert processor.process(frame(.525, math.nan))["reason"] == "nonfinite_angle"
    assert processor.process(frame(math.nan, 40))["reason"] == "nonfinite_timestamp"
    assert processor.process(frame(.55, 40, buffer=12))["angle_deg"] is None
    processor.reset()
    assert processor.process(frame(0, 40))["valid"]


def test_latency_uses_reported_duration_not_cross_machine_monotonic_clocks():
    processor = SafetyProcessor()
    assert processor.process(frame(8000, 30), arrival_time_s=1)["valid"]
    output = processor.process(frame(8000.025, 30, age_ms=251), arrival_time_s=1.025)
    assert not output["valid"] and output["reason"] == "stale_prediction"
    assert output["source_age_s"] == pytest.approx(.251)
    assert processor.process(frame(8000.05, 30), arrival_time_s=1.025)["reason"] == "arrival_time_not_increasing"
    assert processor.process(frame(8000.075, 30, age_ms=math.nan), arrival_time_s=1.05)["reason"] == "nonfinite_source_age"


def test_missing_age_explicitly_unverified_and_display_schema_rejected():
    processor = SafetyProcessor()
    record = frame(0, 30)
    del record["result_latency_ms"]
    result = processor.process(record)
    assert result["valid"] and result["source_age_s"] is None
    assert result["freshness_verified"] is False
    result = processor.process({"timestamp_s": .025, "valid": True, "filtered_elbow_deg": 30})
    assert not result["valid"] and result["reason"] == "expected_raw_bridge_record"


def test_two_point_calibration_is_disclosed_and_raw_values_remain_unchanged():
    calibration = calibration_record()
    processor = SafetyProcessor({"smoothing_tau_s": 0}, calibration)
    result = processor.process(frame(0, 44.53, shoulder=20))
    assert result["calibrated"] and result["angle_deg"] == pytest.approx([20, 0])
    assert result["raw_angle_deg"] == pytest.approx([20, 44.53])
    identity = SafetyProcessor().process(frame(0, 44.53))
    assert identity["calibrated"] is False and identity["angle_deg"][1] == pytest.approx(44.53)
    wrapped = validate_calibration({"calibration": calibration, "imu_zero_vector": [0, 0, -9.8]})
    assert wrapped["imu_zero_vector"] == [0, 0, -9.8]
    assert validate_calibration(wrapped)["gain"] == calibration["gain"]


@pytest.mark.parametrize("change", ["nan", "negative_gain", "wrong_offset", "fake_reference", "missing_anchor", "unstable"])
def test_bad_calibration_fails_closed(change):
    calibration = copy.deepcopy(calibration_record())
    if change == "nan":
        calibration["gain"] = math.nan
    elif change == "negative_gain":
        calibration["gain"] = -1
    elif change == "wrong_offset":
        calibration["offset"] = 0
    elif change == "fake_reference":
        calibration["reference"]["measured_by_imu"] = True
    elif change == "missing_anchor":
        del calibration["anchors"]["ninety"]
    else:
        calibration["anchors"]["zero"]["spread_deg"] = 30
    with pytest.raises(ValueError):
        SafetyProcessor(calibration=calibration)


def test_optional_imu_shoulder_requires_explicit_zero_and_keeps_model_raw():
    with pytest.raises(ValueError, match="imu_zero_vector"):
        SafetyProcessor({"shoulder_source": "imu_gravity_tilt"})
    processor = SafetyProcessor({"shoulder_source": "imu_gravity_tilt", "imu_zero_vector": [0, 0, -9.8]})
    record = frame(0, 10, shoulder=30)
    record["features"].update(acc_x_m_s2_2=0, acc_y_m_s2_2=9.8, acc_z_m_s2_2=0)
    result = processor.process(record)
    assert result["raw_angle_deg"] == [30, 10]
    assert result["angle_deg"] == pytest.approx([90, 10])


def test_canonical_model_output_matches_gui_calibration_and_input_invalid_wins():
    processor = SafetyProcessor()
    record = frame(0, 50, shoulder=30)
    record["result"]["raw_output"] = [20, 40, 0, 0, 0]
    output = processor.process(record)
    assert output["raw_angle_deg"] == [30, 50]
    assert output["decoder_raw_angle_deg"] == [20, 40]
    record = frame(.025, 50)
    record["input_valid"] = False
    result = processor.process(record)
    assert not result["valid"] and result["angle_deg"] is None


@pytest.mark.parametrize("settings", [
    {"max_rate_deg_s": 0}, {"jump_confirm_frames": 0}, {"smoothing_tau_s": math.nan},
    {"require_full_buffer_frames": True}, {"shoulder_source": "unknown"},
])
def test_invalid_settings_rejected(settings):
    with pytest.raises(ValueError):
        SafetyProcessor(settings)
