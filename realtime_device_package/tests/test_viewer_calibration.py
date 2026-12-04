"""Exercise the calibration workflow without opening a desktop or devices."""
from collections import deque
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import realtime_viewer as viewer_module
from angle_filter import AngleKalman
from control_target import ElbowControlTarget
from realtime_viewer import RealtimeViewer, chart_bounds


class Value:
    def __init__(self, value=""):
        self.value = value
        self.state = "disabled"

    def set(self, value):
        self.value = value

    def get(self):
        return self.value

    def configure(self, **kwargs):
        self.__dict__.update(kwargs)


@pytest.fixture
def viewer(monkeypatch, tmp_path):
    obj = RealtimeViewer.__new__(RealtimeViewer)
    for name in ("status_var", "calibration_var", "valid_value", "shoulder_value", "elbow_value", "model_elbow_value", "control_value", "fps_value", "capture_zero_button", "capture_ninety_button", "begin_action_button", "skip_calibration_button"):
        setattr(obj, name, Value())
    obj.zero_var = Value("1")
    obj.filter_var = Value("关闭")
    obj.phase = "calibration_zero_ready"
    obj.session_demo = False
    obj.imu_zero_vector = (0.0, 0.0, -9.80665)
    obj.orientation_zero = (1.0, 0.0, 0.0, 0.0)
    obj.orientation_smoothed = None
    obj.orientation_samples = []
    obj.zero_samples = []
    obj.zero_started_timestamp = None
    obj.elbow_zero_anchor = None
    obj.elbow_calibration = None
    obj.capture_samples = []
    obj.capture_after_timestamp = 0.0
    obj.calibration_revision = 0
    obj.shoulder_filter = AngleKalman()
    obj.elbow_filter = AngleKalman()
    obj.elbow_control = ElbowControlTarget()
    obj.action_started_timestamp = None
    obj.action_started_wall = None
    obj.action_countdown_until = 0.0
    obj.requested_duration = 10.0
    obj.display_log_path = tmp_path / "session.display.jsonl"
    obj.latest = None
    obj.gt_process = SimpleNamespace(poll=lambda:None)
    obj.gt_matcher = SimpleNamespace(samples=[dict(timestamp_s=100,valid=True)])
    obj._render = lambda: None
    for name in ("timestamps", "shoulders", "elbows", "model_elbows", "wrists"):
        setattr(obj, name, deque(maxlen=400))
    monkeypatch.setattr(viewer_module, "time", SimpleNamespace(monotonic=lambda: 100.0))
    monkeypatch.setattr(viewer_module.messagebox, "askyesno", lambda *args: True)
    monkeypatch.setattr(viewer_module.messagebox, "showinfo", lambda *args: None)
    return obj


def frame(timestamp, elbow=44.53, *, valid=True, buffer=200):
    return {
        "timestamp_s": timestamp,
        "features": {"acc_x_m_s2_2": 0.0, "acc_y_m_s2_2": 0.0,
                     "acc_z_m_s2_2": -9.80665, "gyro_x_deg_s_2": 0.0,
                     "gyro_y_deg_s_2": 0.0, "gyro_z_deg_s_2": 0.0},
        "result": {"valid": valid, "reason": "warmup" if not valid else None,
                   "buffer_frames": buffer, "elbow_deg": elbow},
        "imu_orientation_wxyz": (1.0, 0.0, 0.0, 0.0),
    }


def capture(viewer, start, elbow):
    if getattr(viewer,'dynamic_ninety',False):
        viewer.dynamic_pairs = [dict(timestamp_s=viewer.dynamic_start+i*.05,
            model_elbow_deg=elbow,gt_elbow_deg=90.,gt_shoulder_deg=0.,
            valid=True,alignment_delta_s=0.) for i in range(5)]
        viewer._finish_dynamic_ninety()
        return
    start = max(start, viewer.capture_after_timestamp + viewer_module.POSE_SETTLING_SECONDS)
    for i in range(61):
        viewer._collect_capture(frame(start + i * .025, elbow + (i % 3 - 1) * .1))


def test_imu_zero_does_not_use_model_elbow_or_force_elbow_zero(viewer):
    viewer.phase = "zeroing"
    for i in range(41):
        viewer._handle_message(frame(100 + i * .025, valid=False, buffer=1))
    assert viewer.phase == "calibration_zero_ready"
    assert viewer.elbow_zero_anchor is None
    assert viewer.elbow_calibration is None
    assert viewer.elbow_value.get() != "0.0°"
    records = [json.loads(line) for line in viewer.display_log_path.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["event"] == "imu_zero"
    assert records[-1]["elbow_offset_applied"] is False


def test_uncalibrated_preview_preserves_model_amplitude(viewer):
    viewer._handle_message(frame(101, 96.71))
    assert viewer.latest["elbow_deg"] == pytest.approx(96.71)
    assert "96.7" in viewer.elbow_value.get()
    assert not viewer.elbows  # Preparation is not part of the actual action.


def test_two_confirmed_anchors_correct_range_and_export_metadata(viewer):
    viewer._begin_capture(0)
    capture(viewer, 100, 44.53)
    assert viewer.phase == "calibration_ninety_ready"
    viewer._begin_capture(90)
    capture(viewer, 200, 96.71)
    assert viewer.phase == "return_ready"
    assert viewer.elbow_calibration.apply(44.53) == pytest.approx(0)
    assert viewer.elbow_calibration.apply(96.71) == pytest.approx(90)
    export = json.loads(viewer.display_log_path.with_suffix(".calibration.json").read_text(encoding="utf-8"))
    assert export["reference"]["measured_by_imu"] is False
    assert export["gain"] == pytest.approx(90 / (96.71 - 44.53))
    assert export["imu_zero_vector"] == [0.0, 0.0, -9.80665]


def test_capture_waits_full_buffer_and_ignores_preconfirmation_frames(viewer):
    viewer._begin_capture(0)
    viewer._collect_capture(frame(99.99, 44.53))
    viewer._collect_capture(frame(100, 44.53, buffer=12))
    assert viewer.capture_samples == []
    viewer._collect_capture(frame(105, 44.53))
    viewer._collect_capture(frame(105.025, valid=False, buffer=1))
    assert viewer.phase == "calibration_zero_ready"
    assert viewer.elbow_zero_anchor is None


def test_unstable_or_indistinguishable_anchors_fail_without_gain(viewer):
    viewer._begin_capture(0)
    for i in range(61):
        viewer._collect_capture(frame(105 + i * .025, 30 if i % 2 else 50))
    assert viewer.elbow_zero_anchor is None
    viewer._begin_capture(0)
    capture(viewer, 200, 44.53)
    viewer._begin_capture(90)
    capture(viewer, 300, 45)
    assert viewer.phase == "calibration_ninety_ready"
    assert viewer.elbow_calibration is None


def test_skip_is_raw_and_does_not_start_actual_duration_during_setup(viewer):
    viewer._skip_calibration()
    assert viewer.phase == "action_countdown"
    assert viewer.elbow_calibration is None
    assert viewer.action_started_timestamp is None
    assert viewer.action_started_wall is None
    viewer.action_countdown_until = 99.0
    viewer._handle_message(frame(500, 70))
    assert viewer.phase == "running"
    assert viewer.action_started_timestamp == 500
    assert viewer.action_started_wall == 100


def test_recovery_never_turns_warmup_into_zero(viewer):
    viewer._handle_message(frame(101, 80))
    viewer._handle_message(frame(101.025, valid=False, buffer=1))
    viewer._handle_message(frame(101.325, 33, buffer=12))
    assert viewer.latest["elbow_deg"] == 80
    assert viewer.valid_value.get() == "恢复 12/200"


def test_chart_keeps_negative_and_above_range_values():
    assert chart_bounds([-11.06, 210.1]) == (-30, 240)
    assert chart_bounds([math.nan]) == (0, 150)
