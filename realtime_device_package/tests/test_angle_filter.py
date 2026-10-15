import math
import random
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from angle_filter import AngleKalman


def test_static_noise_reduced_without_offset():
    rng = random.Random(17)
    estimate = AngleKalman()
    raw = [30 + rng.gauss(0, 2) for _ in range(800)]
    output = [estimate.update(i * .025, value) for i, value in enumerate(raw)]
    assert statistics.stdev(output[200:]) < statistics.stdev(raw[200:]) * .65
    assert abs(statistics.mean(output[200:]) - 30) < .5


def test_constant_velocity_tracking_and_gap_reinitialization():
    estimate = AngleKalman()
    for i in range(240):
        angle = i * .025 * 20
        output = estimate.update(i * .025, angle)
    assert abs(output - angle) < .2
    assert estimate.update(10, 0) == 0
    estimate.reset()
    assert estimate.update(11, 12) == 12


def test_rejects_nan():
    estimate = AngleKalman()
    try:
        estimate.update(0, math.nan)
    except ValueError:
        return
    assert False, 'nonfinite measurement was accepted'
