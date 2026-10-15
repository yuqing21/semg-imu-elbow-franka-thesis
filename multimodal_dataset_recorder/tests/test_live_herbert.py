from __future__ import annotations

import numpy as np

from multimodal_dataset_recorder.live_herbert import _limited_angles


def test_limited_angles_clips_training_domain() -> None:
    assert np.allclose(_limited_angles(np.array([-4.0, 95.0]), None, 0.1), [0.0, 90.0])


def test_limited_angles_limits_rate_equally_for_both_modes() -> None:
    previous = np.array([10.0, 20.0])
    assert np.allclose(
        _limited_angles(np.array([40.0, 0.0]), previous, 0.1),
        [22.0, 8.0],
    )
