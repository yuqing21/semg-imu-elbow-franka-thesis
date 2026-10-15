import numpy as np

from single_person_3d_recorder.kalman_arm import KalmanArmTracker, PointKalman


def pose(x: float, confidence: float = 0.9) -> np.ndarray:
    result = np.zeros((1, 17, 3), dtype=np.float64)
    for offset, index in enumerate((6, 8, 10)):
        result[0, index] = (x + 20 * offset, 100 + 10 * offset, confidence)
    return result


def test_kalman_smooths_a_large_measurement_without_freezing() -> None:
    filter_ = PointKalman()
    first = filter_.update(np.asarray((100.0, 100.0)), 1 / 30, 0.9)
    second = filter_.update(np.asarray((160.0, 100.0)), 1 / 30, 0.9)
    assert first[0] < second[0] < 160.0


def test_kalman_remains_responsive_after_long_steady_period() -> None:
    filter_ = PointKalman()
    for _ in range(120):
        filter_.update(np.asarray((100.0, 100.0)), 1 / 60, 0.9)
    moved = filter_.update(np.asarray((130.0, 100.0)), 1 / 60, 0.9)
    assert moved[0] > 108.0


def test_missing_detection_uses_motion_prediction_temporarily() -> None:
    tracker = KalmanArmTracker(maximum_prediction_frames=2)
    tracker.update(pose(100), 0.0)
    tracker.update(pose(110), 1 / 30)
    predicted = tracker.update(np.empty((0, 17, 3)), 2 / 30)
    assert np.all(predicted.valid)
    assert not np.any(predicted.measured)


def test_prediction_expires_after_short_gap() -> None:
    tracker = KalmanArmTracker(maximum_prediction_frames=1)
    tracker.update(pose(100), 0.0)
    tracker.update(np.empty((0, 17, 3)), 1 / 30)
    expired = tracker.update(np.empty((0, 17, 3)), 2 / 30)
    assert not np.any(expired.valid)
