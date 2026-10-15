import numpy as np

from multimodal_dataset_recorder.openpose_tracking import (
    BODY25_TO_MEDIAPIPE,
    StableOpenPoseSelector,
)


def person(offset_x: float = 0.0, confidence: float = 0.9) -> np.ndarray:
    value = np.zeros((25, 3), dtype=np.float64)
    for row, index in enumerate(BODY25_TO_MEDIAPIPE):
        value[index] = (100.0 + offset_x + 8.0 * row, 120.0 + 12.0 * row, confidence)
    return value


def test_median_filter_rejects_small_single_frame_jitter() -> None:
    tracker = StableOpenPoseSelector(maximum_jump_px=50.0, median_window=3)
    tracker.update(np.asarray([person(0.0)]))
    tracker.update(np.asarray([person(2.0)]))
    result = tracker.update(np.asarray([person(-18.0)]))
    assert result.valid
    assert np.allclose(result.points[:, 0], person(0.0)[list(BODY25_TO_MEDIAPIPE), 0])


def test_large_jump_is_invalid_instead_of_moving_the_skeleton() -> None:
    tracker = StableOpenPoseSelector(maximum_jump_px=40.0)
    first = tracker.update(np.asarray([person()]))
    jumped = tracker.update(np.asarray([person(180.0)]))
    assert first.valid
    assert not jumped.valid
    assert jumped.reason == "keypoint_jump"


def test_locked_subject_wins_over_more_confident_distant_person() -> None:
    tracker = StableOpenPoseSelector(maximum_jump_px=80.0)
    tracker.update(np.asarray([person(0.0, 0.8)]))
    result = tracker.update(np.asarray([person(4.0, 0.7), person(250.0, 0.99)]))
    assert result.valid
    assert float(np.mean(result.points[:, 0])) < 200.0


def test_low_confidence_arm_is_rejected() -> None:
    tracker = StableOpenPoseSelector(minimum_confidence=0.5)
    result = tracker.update(np.asarray([person(confidence=0.2)]))
    assert not result.valid
