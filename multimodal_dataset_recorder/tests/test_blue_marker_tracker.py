import cv2
import numpy as np

from multimodal_dataset_recorder.blue_marker_tracker import (
    Candidate,
    ManualFlowKalmanTracker,
    ThreeMarkerTracker,
    blue_mask,
    marker_candidates,
    red_mask,
)


def test_manual_tracker_uses_click_order_and_local_blue_reacquisition() -> None:
    gray = np.zeros((300, 600), dtype=np.uint8)
    clicks = [(100, 80), (110, 150), (120, 220)]
    initial = [Candidate(point, 80, 0.8) for point in clicks]
    tracker = ManualFlowKalmanTracker(
        search_radius_px=50, maximum_step_px=60, flow_hold_frames=2
    )
    assert tracker.initialize(clicks, initial, gray, snap_radius_px=20) == {
        "shoulder": clicks[0], "elbow": clicks[1], "wrist": clicks[2]
    }
    moved = [(103, 82), (114, 151), (124, 219)]
    candidates = [Candidate((520, 200), 2000, 0.9)] + [
        Candidate(point, 80, 0.8) for point in moved
    ]
    result = tracker.update(gray, candidates)
    assert result.positions == {
        "shoulder": moved[0], "elbow": moved[1], "wrist": moved[2]
    }
    assert set(result.sources.values()) == {"red"}


def test_manual_tracker_never_collapses_elbow_and_wrist_onto_same_red_patch() -> None:
    gray = np.zeros((300, 600), dtype=np.uint8)
    clicks = [(100, 80), (110, 150), (120, 220)]
    tracker = ManualFlowKalmanTracker(
        search_radius_px=50, maximum_step_px=80, flow_hold_frames=2
    )
    tracker.initialize(
        clicks, [Candidate(point, 80, 0.8) for point in clicks], gray, snap_radius_px=20
    )
    # Two different red contours exist, but both are on the wrist patch. The
    # anatomical identity constraint must choose prediction instead of making a
    # zero-length elbow-to-wrist segment.
    result = tracker.update(
        gray,
        [
            Candidate((101, 81), 80, 0.8),
            Candidate((120, 218), 80, 0.8),
            Candidate((124, 220), 78, 0.8),
        ],
    )
    assert result.positions is not None
    elbow = np.asarray(result.positions["elbow"])
    wrist = np.asarray(result.positions["wrist"])
    assert np.linalg.norm(elbow - wrist) >= 14.0
    assert "predicted" in result.sources.values()


def test_manual_tracker_keeps_identity_when_wrong_red_blob_is_nearby() -> None:
    gray = np.zeros((300, 600), dtype=np.uint8)
    clicks = [(100, 80), (110, 150), (120, 220)]
    initial = [Candidate(point, 80, 0.80) for point in clicks]
    tracker = ManualFlowKalmanTracker(
        search_radius_px=34, maximum_step_px=32, flow_hold_frames=2
    )
    tracker.initialize(clicks, initial, gray, snap_radius_px=20)
    true_points = [(103, 82), (113, 151), (123, 219)]
    # 这些干扰物处于旧版65 px搜索圈内，但面积/形状不是已点击的物理标记。
    distractors = [
        Candidate((125, 80), 900, 0.80),
        Candidate((135, 150), 900, 0.80),
        Candidate((145, 220), 900, 0.80),
    ]
    result = tracker.update(
        gray, distractors + [Candidate(point, 82, 0.79) for point in true_points]
    )
    assert result.positions == dict(zip(("shoulder", "elbow", "wrist"), true_points))


def test_manual_tracker_recovers_only_when_same_local_markers_return() -> None:
    gray = np.zeros((300, 600), dtype=np.uint8)
    clicks = [(100, 80), (110, 150), (120, 220)]
    initial = [Candidate(point, 80, 0.8) for point in clicks]
    tracker = ManualFlowKalmanTracker(
        search_radius_px=34, maximum_step_px=32, flow_hold_frames=1
    )
    tracker.initialize(clicks, initial, gray, snap_radius_px=20)
    assert not tracker.update(gray, []).requires_reinitialize
    assert not tracker.update(gray, []).requires_reinitialize
    # 远处红色物体不得接管身份。
    wrong = [Candidate((180, 80), 80, 0.8), Candidate((190, 150), 80, 0.8),
             Candidate((200, 220), 80, 0.8)]
    result = tracker.update(gray, wrong)
    assert result.positions == dict(zip(("shoulder", "elbow", "wrist"), clicks))
    assert set(result.sources.values()) == {"predicted"}
    returned = tracker.update(gray, initial)
    assert returned.positions == dict(zip(("shoulder", "elbow", "wrist"), clicks))


def test_blue_mask_selects_blue_not_red() -> None:
    image = np.zeros((160, 240, 3), dtype=np.uint8)
    cv2.circle(image, (60, 80), 15, (255, 0, 0), -1)
    cv2.circle(image, (180, 80), 15, (0, 0, 255), -1)
    mask = blue_mask(image)
    assert mask[80, 60] == 255
    assert mask[80, 180] == 0
    candidates = marker_candidates(mask)
    assert len(candidates) == 1
    assert np.linalg.norm(np.asarray(candidates[0].center_uv) - np.asarray((60, 80))) <= 1


def test_red_mask_selects_both_red_hue_ends_not_blue() -> None:
    hsv = np.zeros((120, 240, 3), dtype=np.uint8)
    cv2.circle(hsv, (40, 60), 12, (2, 255, 255), -1)
    cv2.circle(hsv, (120, 60), 12, (176, 255, 255), -1)
    cv2.circle(hsv, (200, 60), 12, (110, 255, 255), -1)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    mask = red_mask(image)
    assert mask[60, 40] == 255
    assert mask[60, 120] == 255
    assert mask[60, 200] == 0


def test_tracker_initializes_top_to_bottom_and_preserves_identity() -> None:
    tracker = ThreeMarkerTracker(maximum_step_px=40)
    initial = [
        Candidate((100, 220), 100, 0.8),
        Candidate((100, 100), 100, 0.8),
        Candidate((100, 160), 100, 0.8),
    ]
    assert tracker.initialize(initial) == {
        "shoulder": (100, 100), "elbow": (100, 160), "wrist": (100, 220)
    }
    moved_and_reordered = [
        Candidate((105, 215), 100, 0.8),
        Candidate((103, 103), 100, 0.8),
        Candidate((110, 155), 100, 0.8),
    ]
    assert tracker.update(moved_and_reordered) == {
        "shoulder": (103, 103), "elbow": (110, 155), "wrist": (105, 215)
    }


def test_mediapipe_guides_assign_markers_by_anatomical_roi() -> None:
    tracker = ThreeMarkerTracker(maximum_step_px=100)
    candidates = [
        Candidate((200, 200), 90, 0.8),
        Candidate((100, 100), 90, 0.8),
        Candidate((150, 150), 90, 0.8),
        Candidate((500, 300), 200, 0.9),
    ]
    guides = {"shoulder": (105, 100), "elbow": (148, 152), "wrist": (198, 202)}
    assert tracker.update_guided(candidates, guides, roi_radius_px=50) == {
        "shoulder": (100, 100), "elbow": (150, 150), "wrist": (200, 200)
    }


def test_guided_tracker_filters_large_background_candidates_before_limit() -> None:
    tracker = ThreeMarkerTracker(maximum_step_px=100)
    background = [Candidate((500 + index, 300), 1000 - index, 0.8) for index in range(10)]
    arm_markers = [
        Candidate((100, 100), 50, 0.8),
        Candidate((150, 150), 50, 0.8),
        Candidate((200, 200), 50, 0.8),
    ]
    guides = {"shoulder": (100, 100), "elbow": (150, 150), "wrist": (200, 200)}
    assert tracker.update_guided(background + arm_markers, guides, roi_radius_px=40) == {
        "shoulder": (100, 100), "elbow": (150, 150), "wrist": (200, 200)
    }


def test_mediapipe_acquisition_requires_all_three_blue_markers() -> None:
    tracker = ThreeMarkerTracker(maximum_step_px=100)
    guides = {"shoulder": (100, 100), "elbow": (150, 150), "wrist": (200, 200)}
    result = tracker.update_guided(
        [Candidate((153, 148), 50, 0.8), Candidate((198, 203), 50, 0.8)],
        guides,
        roi_radius_px=40,
    )
    assert result is None


def test_locked_tracker_ignores_larger_distant_background_blobs() -> None:
    tracker = ThreeMarkerTracker(maximum_step_px=40)
    tracker.positions = {"shoulder": (100, 100), "elbow": (150, 150), "wrist": (200, 200)}
    background = [Candidate((500 + index, 300), 1000 - index, 0.8) for index in range(10)]
    moved = [
        Candidate((102, 101), 50, 0.8),
        Candidate((152, 149), 50, 0.8),
        Candidate((202, 201), 50, 0.8),
    ]
    assert tracker.update(background + moved) == {
        "shoulder": (102, 101), "elbow": (152, 149), "wrist": (202, 201)
    }


def test_locked_tracker_rejects_blue_points_outside_mediapipe_joint_regions() -> None:
    tracker = ThreeMarkerTracker(maximum_step_px=100)
    tracker.positions = {"shoulder": (100, 100), "elbow": (150, 150), "wrist": (200, 200)}
    tracker.reference_lengths_px = tracker._segment_lengths(tracker.positions)
    guides = {"shoulder": (100, 100), "elbow": (150, 150), "wrist": (200, 200)}
    wrong = [
        Candidate((102, 101), 50, 0.8),
        Candidate((230, 150), 50, 0.8),
        Candidate((202, 201), 50, 0.8),
    ]
    assert tracker.update(wrong, guides, guide_radius_px=45) is None
