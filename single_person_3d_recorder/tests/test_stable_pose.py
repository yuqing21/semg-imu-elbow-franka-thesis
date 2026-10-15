import numpy as np

from single_person_3d_recorder.stable_pose import StablePoseTracker


def pose(x: float = 100.0, confidence: float = 0.9) -> np.ndarray:
    result = np.zeros((1, 17, 3), dtype=np.float64)
    result[0, :, 0] = x + np.arange(17)
    result[0, :, 1] = 100.0 + np.arange(17)
    result[0, :, 2] = confidence
    return result


def test_low_confidence_holds_last_stable_joint() -> None:
    tracker = StablePoseTracker(hold_frames=3)
    first = tracker.update(pose(), [[100, 100, 200, 300]], 0.0)
    lost = tracker.update(pose(confidence=0.1), [[100, 100, 200, 300]], 1 / 30)
    assert np.allclose(lost.points, first.points)
    assert np.all(lost.held)


def test_single_large_jump_is_held() -> None:
    tracker = StablePoseTracker(minimum_jump_gate_px=20, maximum_speed_px_s=100)
    first = tracker.update(pose(), [[100, 100, 200, 300]], 0.0)
    jumped = tracker.update(pose(400), [[400, 100, 200, 300]], 1 / 30)
    assert np.allclose(jumped.points, first.points)
    assert np.all(jumped.held)


def test_consistent_relocation_is_accepted_after_confirmation() -> None:
    tracker = StablePoseTracker(
        minimum_jump_gate_px=20, maximum_speed_px_s=100, reacquire_frames=3
    )
    tracker.update(pose(), [[100, 100, 200, 300]], 0.0)
    tracker.update(pose(200), [[300, 100, 200, 300]], 1 / 30)
    tracker.update(pose(201), [[301, 100, 200, 300]], 2 / 30)
    result = tracker.update(pose(202), [[302, 100, 200, 300]], 3 / 30)
    assert np.all(result.valid)
    assert not np.any(result.held)
    assert np.mean(result.points[:, 0]) > 190
