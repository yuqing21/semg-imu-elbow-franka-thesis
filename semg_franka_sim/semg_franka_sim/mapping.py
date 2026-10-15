"""Explicit seven-axis mapping and finite-duration, braking trajectories.

No ROS dependency. The bounds concern this ideal command polynomial, not
collision avoidance or the actual motion of an imperfect tracking controller.
"""

from dataclasses import dataclass
import math


class MappingError(ValueError):
    pass


def finite(value, name):
    if isinstance(value, bool):
        raise MappingError(f"{name}: boolean is not a number")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise MappingError(f"{name}: finite numeric value required") from None
    if not math.isfinite(value):
        raise MappingError(f"{name}: finite numeric value required")
    return value


@dataclass(frozen=True)
class JointSpec:
    name: str
    source: str
    gain: float
    offset: float
    minimum: float
    maximum: float
    velocity: float
    acceleration: float


class JointMapping:
    def __init__(self, config):
        if not isinstance(config, dict):
            raise MappingError("mapping must be an object")
        if config.get("enabled") is not True:
            raise MappingError("mapping.enabled must explicitly be true")
        topic = config.get("controller_topic")
        if not isinstance(topic, str) or not topic.strip() or not topic.startswith("/"):
            raise MappingError("controller_topic must be an explicit absolute simulation topic")
        self.controller_topic = topic
        rows = config.get("joints")
        if not isinstance(rows, list) or len(rows) != 7:
            raise MappingError("exactly seven configured joints required")
        specs = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise MappingError(f"joint slot {index + 1}: object required")
            name, source = row.get("joint_name"), row.get("source")
            if not isinstance(name, str) or not name.strip():
                raise MappingError(f"joint slot {index + 1}: joint_name missing")
            if source not in {"shoulder_deg", "elbow_deg", "constant"}:
                raise MappingError(f"{name}: source must be shoulder_deg, elbow_deg or constant")
            vals = [finite(row.get(key), f"{name}.{key}") for key in (
                "gain", "offset_rad", "min_position_rad", "max_position_rad",
                "max_velocity_rad_s", "max_acceleration_rad_s2")]
            gain, offset, lo, hi, vmax, amax = vals
            if lo >= hi or vmax <= 0 or amax <= 0:
                raise MappingError(f"{name}: ordered position limits and positive motion limits required")
            if source == "constant" and gain != 0:
                raise MappingError(f"{name}: constant source requires explicit gain=0")
            if not lo <= offset <= hi:
                raise MappingError(f"{name}: offset outside configured position limits")
            specs.append(JointSpec(name, source, gain, offset, lo, hi, vmax, amax))
        if len({spec.name for spec in specs}) != 7:
            raise MappingError("joint names must be distinct")
        self.specs = tuple(specs)
        self.joint_names = tuple(spec.name for spec in self.specs)

    def targets(self, angles_deg):
        if not isinstance(angles_deg, (list, tuple)) or len(angles_deg) != 2:
            raise MappingError("two finite human angles required")
        shoulder, elbow = [finite(x, "human angle") for x in angles_deg]
        angles = {"shoulder_deg": shoulder, "elbow_deg": elbow}
        values = []
        for spec in self.specs:
            q = spec.offset if spec.source == "constant" else (
                spec.gain * math.radians(angles[spec.source]) + spec.offset)
            if not spec.minimum <= q <= spec.maximum:
                raise MappingError(f"{spec.name}: requested target outside configured position limits")
            values.append(q)
        return tuple(values)


@dataclass(frozen=True)
class TrajectorySample:
    time_s: float
    positions: tuple
    velocities: tuple


def _check_segment(q0, v0, q1, v1, duration, spec):
    acceleration = (v1 - v0) / duration
    if abs(acceleration) > spec.acceleration + 1e-9:
        raise MappingError(f"{spec.name}: acceleration limit would be exceeded")
    if max(abs(v0), abs(v1)) > spec.velocity + 1e-9:
        raise MappingError(f"{spec.name}: velocity limit would be exceeded")
    values = [q0, q1]
    if abs(acceleration) > 1e-12:
        turn = -v0 / acceleration
        if 0 < turn < duration:
            values.append(q0 + v0 * turn + 0.5 * acceleration * turn * turn)
    if min(values) < spec.minimum - 1e-9 or max(values) > spec.maximum + 1e-9:
        raise MappingError(f"{spec.name}: trajectory or braking tail crosses position limit")


def plan_trajectory(mapping, current_positions, current_velocities, targets,
                    horizon_s=0.2, max_duration_s=0.5):
    """Build consistent q/v segments, ending at zero velocity.

    Each segment is constant acceleration; cubic Hermite interpolation of its
    endpoint positions/velocities reproduces that same polynomial exactly.
    Every plan starts at measured state, not an invented robot zero pose.
    """
    horizon = finite(horizon_s, "horizon_s")
    max_duration = finite(max_duration_s, "max_duration_s")
    if horizon < 0.2 or max_duration <= horizon:
        raise MappingError("horizon must be >=0.2 s and shorter than max_duration_s")
    if any(len(values) != 7 for values in (current_positions, current_velocities, targets)):
        raise MappingError("complete seven-joint position, velocity and target arrays required")
    q0 = tuple(finite(x, "measured position") for x in current_positions)
    v0 = tuple(finite(x, "measured velocity") for x in current_velocities)
    target = tuple(finite(x, "target position") for x in targets)
    q1, v1 = [], []
    stop_budget = max_duration - horizon
    for q, v, t, spec in zip(q0, v0, target, mapping.specs):
        if not spec.minimum <= q <= spec.maximum or not spec.minimum <= t <= spec.maximum:
            raise MappingError(f"{spec.name}: measured or target position outside limits")
        if abs(v) > spec.velocity + 1e-9:
            raise MappingError(f"{spec.name}: measured velocity already exceeds limit")
        cap = min(spec.velocity, spec.acceleration * stop_budget)
        desired = max(-cap, min(cap, (t - q) / horizon))
        end_v = max(v - spec.acceleration * horizon,
                    min(v + spec.acceleration * horizon, desired))
        end_v = max(-spec.velocity, min(spec.velocity, end_v))
        end_q = q + 0.5 * (v + end_v) * horizon
        _check_segment(q, v, end_q, end_v, horizon, spec)
        q1.append(end_q)
        v1.append(end_v)
    samples = [TrajectorySample(0.0, q0, v0),
               TrajectorySample(horizon, tuple(q1), tuple(v1))]
    stop_time = max(abs(v) / spec.acceleration for v, spec in zip(v1, mapping.specs))
    if stop_time > stop_budget + 1e-9:
        raise MappingError("measured motion cannot brake within configured trajectory duration")
    if stop_time > 1e-10:
        stop_time = max(stop_time, 1e-6)
        stop_positions = tuple(q + 0.5 * v * stop_time for q, v in zip(q1, v1))
        for q, v, stop_q, spec in zip(q1, v1, stop_positions, mapping.specs):
            _check_segment(q, v, stop_q, 0.0, stop_time, spec)
        samples.append(TrajectorySample(horizon + stop_time, stop_positions, (0.0,) * 7))
    return tuple(samples)
