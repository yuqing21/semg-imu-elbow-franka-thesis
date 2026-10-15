"""Raw JSONL replay/tail source; no hardware drivers and no synthetic anchors."""

import json
import math

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from std_msgs.msg import String

from .source_io import JsonlTail, ReplaySchedule, load_replay


class JsonlSourceNode(Node):
    def __init__(self):
        super().__init__("semg_jsonl_source")
        defaults = {"input_topic": "/semg/input", "source_status_topic": "/semg/source_status",
                    "input_file": "", "source_mode": "replay", "replay_rate": 1.0,
                    "tail_start_at_end": True}
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.options = {name: self.get_parameter(name).value for name in defaults}
        if not self.options["input_file"]:
            raise ValueError("input_file is required; no recording is bundled or guessed")
        mode = self.options["source_mode"]
        if mode not in {"replay", "tail"}:
            raise ValueError("source_mode must be replay or tail")
        rate = float(self.options["replay_rate"])
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("replay_rate must be positive")
        self.publisher = self.create_publisher(String, self.options["input_topic"], 1)
        self.status_publisher = self.create_publisher(String, self.options["source_status_topic"], 10)
        self.tail = None
        self.replay = None
        if mode == "replay":
            self.replay = ReplaySchedule(load_replay(self.options["input_file"]), rate)
        else:
            self.tail = JsonlTail(self.options["input_file"], self.options["tail_start_at_end"])
        self.origin_ros_s = None
        self.last_ros_s = None
        self.stopped = False
        self.sent = 0
        self.skipped = 0
        self.wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.005, self.on_tick, clock=self.wall_clock)
        self.report("ready")

    def report(self, status, detail=""):
        value = {"status": status, "detail": detail, "source_mode": self.options["source_mode"],
                 "published_frames": self.sent, "skipped_backlog_frames": self.skipped,
                 "historical_replay": self.options["source_mode"] == "replay"}
        self.status_publisher.publish(String(data=json.dumps(value)))
        self.get_logger().info(json.dumps(value))

    def on_tick(self):
        if self.stopped:
            return
        try:
            if self.replay is not None:
                if not self.get_parameter("use_sim_time").value:
                    raise ValueError("replay requires use_sim_time=true and a /clock publisher")
                ros_now = self.get_clock().now().nanoseconds / 1e9
                if ros_now <= 0:
                    return
                if self.last_ros_s is not None and ros_now < self.last_ros_s:
                    raise ValueError("simulation clock moved backwards; restart source for a new replay")
                if self.last_ros_s is None:
                    self.last_ros_s = ros_now
                    return  # first nonzero clock sample alone does not prove advancement
                if ros_now == self.last_ros_s:
                    return
                self.last_ros_s = ros_now
                if self.origin_ros_s is None:
                    self.origin_ros_s = ros_now
                frame, skipped = self.replay.pop_due(ros_now - self.origin_ros_s)
            else:
                frame, skipped = self.tail.read_newest()
            self.skipped += skipped
            if frame is not None:
                # Source age is not fabricated from Ubuntu/Windows clock-origin subtraction.
                self.publisher.publish(String(data=json.dumps(frame, ensure_ascii=False, allow_nan=False)))
                self.sent += 1
            if skipped:
                self.report("backlog_skipped", "newest due frame only; processor may reject source gap")
            if self.replay is not None and self.replay.finished:
                self.stopped = True
                self.report("finished")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.stopped = True
            self.report("source_error", str(exc))

    def destroy_node(self):
        if self.tail is not None:
            self.tail.close()
            self.tail = None
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = JsonlSourceNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
