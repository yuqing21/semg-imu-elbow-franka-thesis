"""Causal raw-prediction safeguards for a simulator, independent of ROS/Torch.

Missing or rejected measurements never become zero-angle targets. Filtering
does not repair missing forearm information or infer a held pose from low EMG.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from .calibration import finite_number, validate_calibration


DEFAULT_SETTINGS = {
    "require_full_buffer_frames": 200,
    "max_gap_s": 0.1,
    "max_rate_deg_s": 180.0,
    "jump_threshold_deg": 20.0,
    "jump_confirm_frames": 8,
    "confirmation_spread_deg": 8.0,
    "smoothing_tau_s": 0.12,
    "max_source_age_s": 0.25,
    "shoulder_source": "model_raw",
}


class SafetyProcessor:
    def __init__(self, settings: dict | None = None, calibration: dict | None = None):
        self.settings = {**DEFAULT_SETTINGS, **(settings or {})}
        for name in ("require_full_buffer_frames", "jump_confirm_frames"):
            value = self.settings[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_gap_s", "max_rate_deg_s", "jump_threshold_deg",
                     "confirmation_spread_deg", "smoothing_tau_s", "max_source_age_s"):
            value = finite_number(self.settings[name], name)
            if value < 0 or (name != "smoothing_tau_s" and value == 0):
                raise ValueError(f"{name} must be positive (smoothing_tau_s may be zero)")
            self.settings[name] = value
        if self.settings["shoulder_source"] not in ("model", "model_raw", "imu_gravity_tilt"):
            raise ValueError("shoulder_source must be model_raw or imu_gravity_tilt")
        self.calibration = validate_calibration(calibration)
        self.imu_zero_vector = self.settings.get("imu_zero_vector")
        if self.imu_zero_vector is None and self.calibration:
            self.imu_zero_vector = self.calibration.get("imu_zero_vector")
        if self.settings["shoulder_source"] == "imu_gravity_tilt":
            if not isinstance(self.imu_zero_vector, (tuple, list)) or len(self.imu_zero_vector) != 3:
                raise ValueError("imu_gravity_tilt requires an explicitly calibrated imu_zero_vector")
            self.imu_zero_vector = [finite_number(v, "imu_zero_vector") for v in self.imu_zero_vector]
            if math.hypot(*self.imu_zero_vector) < 1e-6:
                raise ValueError("imu_zero_vector cannot have zero length")
        self.reset()

    def reset(self) -> None:
        """Call at a new recording/session, whose source clock may restart."""
        self._last_timestamp = None
        self._last_arrival = None
        self._last_output_timestamp = None
        self._last_angle = None
        self._trusted_measurement = None
        self._candidate = []
        self._recovering = True

    def _invalid(self, output: dict, reason: str, status: str = "invalid", reset: bool = True) -> dict:
        if reset:
            self._candidate.clear()
            self._recovering = True
        output.update(valid=False, status=status, angle_deg=None, reason=reason)
        return output

    def process(self, record: dict, arrival_time_s: float | None = None) -> dict:
        output: dict[str, Any] = {
            "timestamp_s": None, "valid": False, "status": "invalid",
            "raw_angle_deg": None, "angle_deg": None, "model_valid": False,
            "calibrated": self.calibration is not None, "reason": "invalid_record",
            "buffer_frames": 0, "source_age_s": None, "freshness_verified": False,
            "decoder_raw_angle_deg": None,
            "shoulder_source": self.settings["shoulder_source"],
            "last_angle_deg": list(self._last_angle) if self._last_angle is not None else None,
        }
        if not isinstance(record, dict) or not isinstance(record.get("result"), dict):
            return self._invalid(output, "expected_raw_bridge_record")
        result = record["result"]
        output["model_valid"] = result.get("valid") is True
        try:
            timestamp = finite_number(record.get("timestamp_s"), "timestamp_s")
        except ValueError:
            return self._invalid(output, "nonfinite_timestamp")
        output["timestamp_s"] = timestamp
        if arrival_time_s is not None:
            try:
                arrival = finite_number(arrival_time_s, "arrival_time_s")
            except ValueError:
                return self._invalid(output, "nonfinite_arrival_time")
            if self._last_arrival is not None and arrival <= self._last_arrival:
                return self._invalid(output, "arrival_time_not_increasing")
            self._last_arrival = arrival
        previous_timestamp = self._last_timestamp
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            return self._invalid(output, "source_timestamp_not_increasing")
        self._last_timestamp = timestamp
        if previous_timestamp is not None and timestamp - previous_timestamp > self.settings["max_gap_s"] + 1e-9:
            return self._invalid(output, "source_timing_gap", "recovering")
        if "timestamp_s" in result:
            try:
                result_timestamp = finite_number(result["timestamp_s"], "result.timestamp_s")
            except ValueError:
                return self._invalid(output, "nonfinite_result_timestamp")
            if abs(timestamp - result_timestamp) > 1e-6:
                return self._invalid(output, "result_timestamp_mismatch")
        try:
            age = None
            if "result_latency_ms" in record:
                age = finite_number(record["result_latency_ms"], "result_latency_ms") / 1000.0
            elif "source_age_s" in record:
                age = finite_number(record["source_age_s"], "source_age_s")
            elif "inference_age_s" in record:
                age = finite_number(record["inference_age_s"], "inference_age_s")
            if age is not None:
                if age < 0:
                    return self._invalid(output, "negative_source_age")
                output.update(source_age_s=age, freshness_verified=True)
                if age > self.settings["max_source_age_s"]:
                    return self._invalid(output, "stale_prediction")
        except ValueError:
            return self._invalid(output, "nonfinite_source_age")
        buffer = result.get("buffer_frames", 0)
        if isinstance(buffer, bool) or not isinstance(buffer, int) or buffer < 0:
            return self._invalid(output, "invalid_buffer_frames")
        output["buffer_frames"] = buffer
        if not output["model_valid"] or ("input_valid" in record and record["input_valid"] is not True):
            return self._invalid(output, str(result.get("reason") or "invalid_model_input"), "recovering")
        try:
            # GUI calibration uses these canonical decoder output fields. The
            # optional pre-decoder-smoothing output stays diagnostic only.
            angles = [finite_number(result.get(name), name) for name in ("shoulder_deg", "elbow_deg")]
        except ValueError:
            return self._invalid(output, "nonfinite_angle")
        output["raw_angle_deg"] = list(angles)
        raw = result.get("raw_output")
        if isinstance(raw, (tuple, list)) and len(raw) >= 2:
            try:
                output["decoder_raw_angle_deg"] = [finite_number(raw[index], "decoder_raw_angle") for index in (0, 1)]
            except ValueError:
                pass
        if buffer < self.settings["require_full_buffer_frames"]:
            return self._invalid(output, "waiting_full_model_buffer", "recovering")
        if self.calibration:
            angles[1] = self.calibration["gain"] * angles[1] + self.calibration["offset"]
        if self.settings["shoulder_source"] == "imu_gravity_tilt":
            try:
                features = record.get("features", {})
                acceleration = [finite_number(features.get(f"acc_{axis}_m_s2_2"), "IMU acceleration")
                                for axis in "xyz"]
                norm = math.hypot(*acceleration)
                zero_norm = math.hypot(*self.imu_zero_vector)
                if norm < 1e-6:
                    return self._invalid(output, "zero_imu_acceleration")
                cosine = sum(a * b for a, b in zip(acceleration, self.imu_zero_vector)) / norm / zero_norm
                angles[0] = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            except (ValueError, AttributeError):
                return self._invalid(output, "invalid_imu_acceleration")
        if not all(math.isfinite(value) for value in angles):
            return self._invalid(output, "nonfinite_calibrated_angle")

        confirmed_jump = False
        if self._trusted_measurement is not None:
            jump = max(abs(value - old) for value, old in zip(angles, self._trusted_measurement))
            if jump > self.settings["jump_threshold_deg"]:
                spread_limit = self.settings["confirmation_spread_deg"]
                if self._candidate and any(abs(value - old) > spread_limit
                                           for value, old in zip(angles, self._candidate[0])):
                    self._candidate.clear()
                self._candidate.append(list(angles))
                if len(self._candidate) < self.settings["jump_confirm_frames"]:
                    return self._invalid(output, "jump_pending_confirmation", "jump_pending", reset=False)
                if any(max(item[axis] for item in self._candidate) - min(item[axis] for item in self._candidate)
                       > spread_limit for axis in (0, 1)):
                    self._candidate = [list(angles)]
                    return self._invalid(output, "jump_candidate_unstable", "jump_pending", reset=False)
                angles = [statistics.median(item[axis] for item in self._candidate) for axis in (0, 1)]
                if not all(math.isfinite(value) for value in angles):
                    return self._invalid(output, "nonfinite_confirmed_angle")
                confirmed_jump = True
            self._candidate.clear()
        self._trusted_measurement = list(angles)
        was_recovering = self._recovering
        self._recovering = False
        rate_limited = False
        if self._last_angle is None:
            filtered = list(angles)
        else:
            # Rejected/missing frames do not accumulate a large motion budget.
            dt = min(timestamp - self._last_output_timestamp, 0.025, self.settings["max_gap_s"])
            tau = self.settings["smoothing_tau_s"]
            alpha = 1.0 if tau == 0 else -math.expm1(-dt / tau)
            maximum_change = self.settings["max_rate_deg_s"] * dt
            filtered = []
            for measurement, old in zip(angles, self._last_angle):
                requested_change = alpha * (measurement - old)
                bounded_change = max(-maximum_change, min(maximum_change, requested_change))
                rate_limited = rate_limited or abs(requested_change) > maximum_change
                filtered.append(old + bounded_change)
        self._last_angle = filtered
        self._last_output_timestamp = timestamp
        output.update(
            valid=True, status="filtered", angle_deg=list(filtered),
            reason="jump_confirmed" if confirmed_jump else ("recovered" if was_recovering else "ok"),
            rate_limited=rate_limited,
        )
        return output
