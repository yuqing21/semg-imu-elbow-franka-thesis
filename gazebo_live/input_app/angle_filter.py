"""Causal constant-velocity Kalman estimate for one angle, in degrees."""
import math


class AngleKalman:
    def __init__(self, measurement_std=2.0, acceleration_std=80.0):
        self.r = measurement_std ** 2
        self.q = acceleration_std ** 2
        self.reset()

    def reset(self):
        self.timestamp = None
        self.angle = self.velocity = 0.0
        self.p00 = self.r
        self.p01 = 0.0
        self.p11 = 400.0

    def update(self, timestamp, measurement):
        if not math.isfinite(timestamp) or not math.isfinite(measurement):
            raise ValueError('nonfinite angle or timestamp')
        dt = None if self.timestamp is None else timestamp - self.timestamp
        if dt is None or dt <= 0 or dt > .1:
            self.reset()
            self.timestamp, self.angle = timestamp, measurement
            return self.angle
        predicted = self.angle + dt * self.velocity
        a = self.p00 + 2 * dt * self.p01 + dt * dt * self.p11 + self.q * dt ** 4 / 4
        b = self.p01 + dt * self.p11 + self.q * dt ** 3 / 2
        c = self.p11 + self.q * dt ** 2
        k0, k1 = a / (a + self.r), b / (a + self.r)
        residual = measurement - predicted
        self.angle = predicted + k0 * residual
        self.velocity += k1 * residual
        self.p00 = (1 - k0) * a
        self.p01 = (1 - k0) * b
        self.p11 = max(0., c - k1 * b)
        self.timestamp = timestamp
        return self.angle
