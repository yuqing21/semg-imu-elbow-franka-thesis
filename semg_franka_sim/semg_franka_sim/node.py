"""Humble ROS 2 node: always report processing, command simulation only opt-in."""

import json
import math
from pathlib import Path
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock as ClockMessage
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import yaml

from .calibration import load_calibration
from .mapping import JointMapping, MappingError, plan_trajectory
from .processing import DEFAULT_SETTINGS, SafetyProcessor


def duration_message(seconds):
    from builtin_interfaces.msg import Duration
    ns = int(round(seconds * 1_000_000_000))
    return Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


class PipelineNode(Node):
    def __init__(self):
        super().__init__("semg_pipeline")
        defaults = {
            "input_topic": "/semg/input", "processed_topic": "/semg/processed",
            "status_topic": "/semg/status", "joint_states_topic": "/joint_states",
            "enable_command": False, "require_calibration_for_command": True,
            "require_verified_source_age": True,
            "mapping_file": "", "calibration_file": "", "audit_output": "",
            "command_rate_hz": 50.0, "command_horizon_s": 0.2,
            "max_trajectory_duration_s": 0.5, "max_joint_state_age_s": 0.1,
            "max_clock_stall_wall_s": 0.3, "max_clock_jump_s": 0.5,
            **DEFAULT_SETTINGS,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.options = {name: self.get_parameter(name).value for name in defaults}
        for name in ("command_rate_hz", "command_horizon_s", "max_trajectory_duration_s",
                     "max_joint_state_age_s", "max_clock_stall_wall_s", "max_clock_jump_s"):
            value = float(self.options[name])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        tick = 1.0 / self.options["command_rate_hz"]
        if self.options["command_horizon_s"] < max(0.2, 2 * tick):
            raise ValueError("command horizon must be >=0.2 s and >=two command ticks")
        if self.options["max_trajectory_duration_s"] <= self.options["command_horizon_s"]:
            raise ValueError("max_trajectory_duration_s must leave room for a braking tail")
        calibration_path = self.options["calibration_file"]
        calibration = load_calibration(calibration_path) if calibration_path else None
        settings = {name: self.options[name] for name in DEFAULT_SETTINGS}
        self.processor = SafetyProcessor(settings=settings, calibration=calibration)
        self.mapping = None
        self.mapping_error = "mapping_file missing"
        if self.options["mapping_file"]:
            try:
                with Path(self.options["mapping_file"]).open(encoding="utf-8-sig") as stream:
                    self.mapping = JointMapping(yaml.safe_load(stream))
                self.mapping_error = ""
            except (OSError, ValueError, yaml.YAMLError) as exc:
                self.mapping_error = str(exc)
        self.processed_publisher = self.create_publisher(String, self.options["processed_topic"], 10)
        self.status_publisher = self.create_publisher(String, self.options["status_topic"], 10)
        self.command_publisher = None
        if self.mapping is not None and self.options["enable_command"]:
            self.command_publisher = self.create_publisher(JointTrajectory, self.mapping.controller_topic, 1)
        self.create_subscription(String, self.options["input_topic"], self.on_input, 1)
        self.create_subscription(JointState, self.options["joint_states_topic"],
                                 self.on_joint_state, qos_profile_sensor_data)
        self.create_subscription(ClockMessage, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_service(Trigger, "~/rearm", self.on_rearm)
        self.create_service(Trigger, "~/disarm", self.on_disarm)
        self.latest_processed = None
        self.latest_arrival = None
        self.joint_feedback = None
        self.last_clock_ns = None
        self.clock_advanced_wall = None
        self.clock_fault = None
        self.armed = bool(self.options["enable_command"])
        self.has_commanded = False
        self.last_status = None
        self.audit = None
        if self.options["audit_output"]:
            path = Path(self.options["audit_output"])
            if any(path.resolve() == Path(value).resolve() for value in (
                    self.options["calibration_file"], self.options["mapping_file"]) if value):
                raise ValueError("audit_output must not overwrite a configuration/calibration file")
            path.parent.mkdir(parents=True, exist_ok=True)
            self.audit = path.open("a", encoding="utf-8", buffering=1)
            self.write_audit({"event": "pipeline_session", "options": self.options,
                              "calibration": calibration, "mapping_ready": self.mapping is not None})
        self.wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(tick, self.on_tick, clock=self.wall_clock)
        self.emit_status("waiting_for_input", detail=self.mapping_error)

    def write_audit(self, value):
        if self.audit is not None:
            self.audit.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")

    def emit_status(self, status, detail="", force=False):
        key = (status, detail, self.armed)
        if not force and key == self.last_status:
            return
        self.last_status = key
        value = {"status": status, "detail": detail, "armed": self.armed,
                 "enable_command": bool(self.options["enable_command"]),
                 "mapping_ready": self.mapping is not None,
                 "simulation_only": True, "ros_time_s": self.get_clock().now().nanoseconds / 1e9}
        self.status_publisher.publish(String(data=json.dumps(value, allow_nan=False)))
        self.write_audit({"event": "status", **value})

    def on_input(self, message):
        arrival = time.monotonic()
        try:
            raw = json.loads(message.data)
        except (ValueError, json.JSONDecodeError):
            raw = {"malformed_json": True}
        processed = self.processor.process(raw, arrival_time_s=arrival)
        self.latest_arrival = arrival
        self.latest_processed = processed
        self.processed_publisher.publish(String(data=json.dumps(processed, ensure_ascii=False, allow_nan=False)))
        self.write_audit({"event": "input_processed", "arrival_monotonic_s": arrival,
                          "raw": raw, "processed": processed})
        # Invalid angles remain None. Diagnostic last_angle_deg is never a command target.
        if not processed["valid"]:
            self.emit_status("input_rejected", processed.get("reason", ""), force=True)
        else:
            self.emit_status("input_processed", processed.get("status", ""), force=True)

    def on_joint_state(self, message):
        names = list(message.name)
        if (len(set(names)) != len(names) or len(message.position) != len(names)
                or len(message.velocity) != len(names)):
            self.joint_feedback = None
            return
        values = list(message.position) + list(message.velocity)
        if not all(math.isfinite(value) for value in values):
            self.joint_feedback = None
            return
        self.joint_feedback = {
            "positions": dict(zip(names, message.position)),
            "velocities": dict(zip(names, message.velocity)),
            "arrival": time.monotonic(),
            "stamp_s": message.header.stamp.sec + message.header.stamp.nanosec / 1e9,
        }

    def latch_clock_fault(self, reason):
        self.clock_fault = reason
        self.armed = False
        self.latest_processed = None
        self.latest_arrival = None
        self.joint_feedback = None
        self.processor.reset()
        self.emit_status("clock_fault_rearm_required", reason)

    def on_clock(self, message):
        ns = message.clock.sec * 1_000_000_000 + message.clock.nanosec
        if self.last_clock_ns is not None:
            delta = (ns - self.last_clock_ns) / 1e9
            if delta < 0 or delta > self.options["max_clock_jump_s"]:
                self.latch_clock_fault("simulation clock moved backwards or jumped")
        if self.last_clock_ns is not None and ns > self.last_clock_ns:
            self.clock_advanced_wall = time.monotonic()
        self.last_clock_ns = ns

    def command_gate(self, wall_now):
        if not self.options["enable_command"]:
            return "command_disabled"
        if self.mapping is None or self.command_publisher is None:
            return "mapping_incomplete"
        if not self.get_parameter("use_sim_time").value:
            return "simulation_time_required"
        if self.clock_fault is not None or not self.armed:
            return "disarmed_rearm_required"
        if (self.last_clock_ns is None or self.last_clock_ns <= 0 or self.clock_advanced_wall is None):
            return "waiting_for_advancing_simulation_clock"
        if wall_now - self.clock_advanced_wall > self.options["max_clock_stall_wall_s"]:
            if self.has_commanded:
                self.latch_clock_fault("simulation clock paused/stalled")
            return "simulation_clock_stalled"
        if (self.latest_arrival is None or wall_now - self.latest_arrival > self.options["max_source_age_s"]):
            return "input_stale"
        processed = self.latest_processed
        if not processed or not processed.get("valid"):
            return "input_invalid"
        if self.options["require_calibration_for_command"] and not processed.get("calibrated"):
            return "calibration_required"
        if self.options["require_verified_source_age"] and not processed.get("freshness_verified"):
            return "verified_source_age_required"
        feedback = self.joint_feedback
        if feedback is None or wall_now - feedback["arrival"] > self.options["max_joint_state_age_s"]:
            return "joint_feedback_missing_or_stale"
        ros_now = self.get_clock().now().nanoseconds / 1e9
        stamp = feedback["stamp_s"]
        if stamp <= 0 or not 0 <= ros_now - stamp <= self.options["max_joint_state_age_s"]:
            return "joint_feedback_simulation_stamp_invalid"
        if any(name not in feedback["positions"] or name not in feedback["velocities"]
               for name in self.mapping.joint_names):
            return "joint_feedback_incomplete"
        return None

    def on_tick(self):
        gate = self.command_gate(time.monotonic())
        if gate is not None:
            self.emit_status(gate, self.mapping_error if gate == "mapping_incomplete" else "")
            return
        names = self.mapping.joint_names
        feedback = self.joint_feedback
        try:
            target = self.mapping.targets(self.latest_processed["angle_deg"])
            trajectory = plan_trajectory(
                self.mapping, [feedback["positions"][name] for name in names],
                [feedback["velocities"][name] for name in names], target,
                self.options["command_horizon_s"], self.options["max_trajectory_duration_s"])
        except MappingError as exc:
            self.emit_status("trajectory_rejected", str(exc))
            return
        message = JointTrajectory()
        message.header.stamp = self.get_clock().now().to_msg()  # never a Windows source stamp
        message.joint_names = list(names)
        for sample in trajectory:
            point = JointTrajectoryPoint()
            point.positions = list(sample.positions)
            point.velocities = list(sample.velocities)
            point.time_from_start = duration_message(sample.time_s)
            message.points.append(point)
        self.command_publisher.publish(message)
        self.has_commanded = True
        self.emit_status("simulation_command_published")
        self.write_audit({"event": "simulation_command", "joint_names": names,
                          "ros_stamp_s": self.get_clock().now().nanoseconds / 1e9,
                          "source_timestamp_s": self.latest_processed["timestamp_s"],
                          "samples": [{"time_s": p.time_s, "positions": p.positions,
                                       "velocities": p.velocities} for p in trajectory]})

    def on_rearm(self, _request, response):
        if not self.options["enable_command"] or self.mapping is None:
            response.success = False
            response.message = "explicit enable_command and a complete simulation mapping are required"
            return response
        previous_fault, previous_armed = self.clock_fault, self.armed
        self.clock_fault, self.armed = None, True
        gate = self.command_gate(time.monotonic())
        if gate is not None:
            self.clock_fault, self.armed = previous_fault, previous_armed
            response.success, response.message = False, gate
        else:
            response.success, response.message = True, "simulation command generation rearmed"
        return response

    def on_disarm(self, _request, response):
        self.armed = False
        response.success = True
        response.message = "no new trajectories; last bounded braking trajectory may still finish"
        self.emit_status("manually_disarmed")
        return response

    def destroy_node(self):
        if self.audit is not None:
            self.audit.close()
            self.audit = None
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PipelineNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
