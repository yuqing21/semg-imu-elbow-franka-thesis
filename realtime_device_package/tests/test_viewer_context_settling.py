"""A full decoder buffer must also contain the newly confirmed reference pose."""

from types import SimpleNamespace

import pytest

from test_viewer_calibration import frame, viewer
import realtime_viewer as viewer_module


def test_full_old_buffer_cannot_immediately_become_a_zero_anchor(viewer):
    viewer._begin_capture(0)  # The fixture's confirmation clock is 100 s.

    for index in range(200):
        viewer._collect_capture(frame(100 + index * .025, 70, buffer=200))
    assert viewer.phase == "capture_zero"
    assert viewer.capture_samples == []
    assert viewer.elbow_zero_anchor is None

    # Only after replacing the full 5 s context may the stable 1.5 s interval begin.
    for index in range(61):
        viewer._collect_capture(frame(105 + index * .025, 44.53, buffer=200))
    assert viewer.phase == "calibration_ninety_ready"
    assert viewer.elbow_zero_anchor.model_deg == pytest.approx(44.53)
    assert viewer.elbow_zero_anchor.count == 61


def test_ninety_anchor_waits_for_its_own_confirmed_pose_context(viewer, monkeypatch):
    viewer._begin_capture(0)
    for index in range(61):
        viewer._collect_capture(frame(105 + index * .025, 44.53))

    monkeypatch.setattr(viewer_module, "time", SimpleNamespace(monotonic=lambda: 200.0))
    viewer.gt_matcher.samples[-1]['timestamp_s']=200.
    viewer._begin_capture(90)
    # The decoder is full, but these frames still contain the earlier 0 degree pose.
    for index in range(200):
        viewer._collect_capture(frame(200 + index * .025, 44.53, buffer=200))
    assert viewer.phase == "capture_ninety"
    assert viewer.capture_samples == []
    assert viewer.elbow_calibration is None

    viewer.dynamic_pairs=[dict(timestamp_s=205+i*.05,model_elbow_deg=96.71,
        gt_elbow_deg=90,gt_shoulder_deg=0,valid=True,alignment_delta_s=0) for i in range(3)]
    viewer._finish_dynamic_ninety()
    assert viewer.phase == "return_ready"
    assert viewer.elbow_calibration.apply(44.53) == pytest.approx(0)
    assert viewer.elbow_calibration.apply(96.71) == pytest.approx(90)
