#!/usr/bin/env python3
"""Validate, map, and play the offline human-angle demo in Gazebo."""

import json
import math
from pathlib import Path

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


REQUIRED_MAPPING_KEYS = (
    'robot_joint_names',
    'robot_home_positions_rad',
    'robot_joint_min_rad',
    'robot_joint_max_rad',
    'robot_velocity_limits_rad_s',
    'robot_acceleration_limits_rad_s2',
)


def _finite_number(value, label):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{label} must be finite')
    return value


def load_json(path):
    with Path(path).expanduser().open(encoding='utf-8') as stream:
        return json.load(stream)


def load_and_validate_mapping(path):
    mapping = load_json(path)
    if not mapping.get('enabled'):
        raise ValueError('joint mapping is disabled')
    if not mapping.get('simulation_only'):
        raise ValueError('this player requires a simulation_only mapping')

    for key in REQUIRED_MAPPING_KEYS:
        if key not in mapping:
            raise ValueError(f'mapping is missing {key}')

    joints = [str(name) for name in mapping['robot_joint_names']]
    if len(joints) != 7 or len(set(joints)) != 7:
        raise ValueError('robot_joint_names must contain seven unique joints')

    for key in REQUIRED_MAPPING_KEYS[1:]:
        values = mapping[key]
        if len(values) != len(joints):
            raise ValueError(f'{key} must contain {len(joints)} values')
        mapping[key] = [_finite_number(value, f'{key}[{index}]') for index, value in enumerate(values)]

    for key in ('shoulder_sign', 'elbow_sign', 'shoulder_scale', 'elbow_scale'):
        mapping[key] = _finite_number(mapping[key], key)

    for source in ('shoulder', 'elbow'):
        joint = mapping[f'human_{source}_to_robot_joint']
        if joint not in joints:
            raise ValueError(f'{source} mapping refers to unknown joint {joint!r}')

    for index, (lower, home, upper, velocity, acceleration) in enumerate(zip(
        mapping['robot_joint_min_rad'],
        mapping['robot_home_positions_rad'],
        mapping['robot_joint_max_rad'],
        mapping['robot_velocity_limits_rad_s'],
        mapping['robot_acceleration_limits_rad_s2'],
    )):
        if not lower < home < upper:
            raise ValueError(f'home position for {joints[index]} is outside its limits')
        if velocity <= 0.0 or acceleration <= 0.0:
            raise ValueError(f'velocity and acceleration limits for {joints[index]} must be positive')
    return mapping


def load_human_points(path):
    document = load_json(path)
    if document.get('kind') != 'unmapped_human_angles':
        raise ValueError('trajectory kind must be unmapped_human_angles')
    if not document.get('simulation_only'):
        raise ValueError('trajectory must be marked simulation_only')
    points = document.get('points')
    if not isinstance(points, list) or not points:
        raise ValueError('trajectory contains no points')

    cleaned = []
    previous_time = None
    for index, point in enumerate(points):
        time_s = _finite_number(point['time_s'], f'points[{index}].time_s')
        shoulder = _finite_number(
            point['human_shoulder_target_rad'],
            f'points[{index}].human_shoulder_target_rad',
        )
        elbow = _finite_number(
            point['human_elbow_target_rad'],
            f'points[{index}].human_elbow_target_rad',
        )
        if time_s < 0.0 or (previous_time is not None and time_s <= previous_time):
            raise ValueError(f'trajectory time is not strictly increasing at point {index}')
        if shoulder < 0.0 or elbow < 0.0:
            raise ValueError(f'human target angle is negative at point {index}')
        cleaned.append((time_s, shoulder, elbow))
        previous_time = time_s
    return cleaned


def map_and_validate(points, mapping, speed_scale=1.0, tolerance=1e-7):
    speed_scale = _finite_number(speed_scale, 'speed_scale')
    if speed_scale <= 0.0:
        raise ValueError('speed_scale must be positive')

    joints = mapping['robot_joint_names']
    shoulder_index = joints.index(mapping['human_shoulder_to_robot_joint'])
    elbow_index = joints.index(mapping['human_elbow_to_robot_joint'])
    if shoulder_index == elbow_index:
        raise ValueError('shoulder and elbow must map to different robot joints')

    home = mapping['robot_home_positions_rad']
    shoulder_gain = mapping['shoulder_scale']
    elbow_gain = mapping['elbow_scale']
    if 'normalize_peak_rad' in mapping:
        target_peak = _finite_number(mapping['normalize_peak_rad'], 'normalize_peak_rad')
        if target_peak <= 0.0:
            raise ValueError('normalize_peak_rad must be positive')
        shoulder_peak = max(point[1] for point in points)
        elbow_peak = max(point[2] for point in points)
        shoulder_gain *= target_peak / shoulder_peak if shoulder_peak > 0.0 else 1.0
        elbow_gain *= target_peak / elbow_peak if elbow_peak > 0.0 else 1.0
    mapped = []
    for time_s, shoulder, elbow in points:
        positions = list(home)
        positions[shoulder_index] += (
            mapping['shoulder_sign'] * shoulder_gain * shoulder
        )
        positions[elbow_index] += mapping['elbow_sign'] * elbow_gain * elbow
        mapped.append((time_s / speed_scale, positions))

    lower = mapping['robot_joint_min_rad']
    upper = mapping['robot_joint_max_rad']
    velocity_limits = mapping['robot_velocity_limits_rad_s']
    acceleration_limits = mapping['robot_acceleration_limits_rad_s2']
    previous_velocity = None
    for point_index, (time_s, positions) in enumerate(mapped):
        for joint_index, value in enumerate(positions):
            if value < lower[joint_index] - tolerance or value > upper[joint_index] + tolerance:
                raise ValueError(
                    f'{joints[joint_index]}={value:.6f} rad is outside '
                    f'[{lower[joint_index]:.6f}, {upper[joint_index]:.6f}] '
                    f'at point {point_index}'
                )
        if point_index == 0:
            continue
        previous_time, previous_positions = mapped[point_index - 1]
        dt = time_s - previous_time
        velocity = [
            (value - previous) / dt
            for value, previous in zip(positions, previous_positions)
        ]
        for joint_index, value in enumerate(velocity):
            if abs(value) > velocity_limits[joint_index] + tolerance:
                raise ValueError(
                    f'{joints[joint_index]} velocity {value:.6f} rad/s exceeds '
                    f'{velocity_limits[joint_index]:.6f} at point {point_index}'
                )
        if previous_velocity is not None:
            acceleration = [
                (value - previous) / dt
                for value, previous in zip(velocity, previous_velocity)
            ]
            for joint_index, value in enumerate(acceleration):
                if abs(value) > acceleration_limits[joint_index] + tolerance:
                    raise ValueError(
                        f'{joints[joint_index]} acceleration {value:.6f} rad/s^2 exceeds '
                        f'{acceleration_limits[joint_index]:.6f} at point {point_index}'
                    )
        previous_velocity = velocity
    return mapped


def seconds_to_duration(value):
    nanoseconds = int(round(value * 1_000_000_000))
    seconds, nanoseconds = divmod(nanoseconds, 1_000_000_000)
    from builtin_interfaces.msg import Duration

    return Duration(sec=seconds, nanosec=nanoseconds)


def split_at_neutral(mapped_points, home, max_points):
    """Split large trajectories, preferring the neutral pauses between actions."""
    max_points = max(50, int(max_points))
    chunks = []
    start = 0
    while start < len(mapped_points):
        remaining = len(mapped_points) - start
        if remaining <= max_points:
            chunks.append(mapped_points[start:])
            break

        target = start + max_points
        minimum = start + max(25, max_points // 3)
        split = None
        for index in range(target, minimum, -1):
            positions = mapped_points[index - 1][1]
            if all(abs(value - neutral) <= 1e-5 for value, neutral in zip(positions, home)):
                split = index
                break
        if split is None:
            split = target
        chunks.append(mapped_points[start:split])
        start = split
    return chunks


class OfflineArmDemoPlayer(Node):
    def __init__(self):
        super().__init__('offline_arm_demo_player')
        self.declare_parameter('trajectory_file', '')
        self.declare_parameter('mapping_file', '')
        self.declare_parameter(
            'controller_action',
            '/joint_trajectory_controller/follow_joint_trajectory',
        )
        self.declare_parameter('speed_scale', 1.0)
        self.declare_parameter('home_duration_sec', 3.0)
        self.declare_parameter('start_pause_sec', 0.5)
        self.declare_parameter('controller_wait_timeout_sec', 30.0)
        self.declare_parameter('max_points_per_goal', 800)

        trajectory_file = str(self.get_parameter('trajectory_file').value)
        mapping_file = str(self.get_parameter('mapping_file').value)
        if not trajectory_file or not mapping_file:
            raise ValueError('trajectory_file and mapping_file are required')

        self.mapping = load_and_validate_mapping(mapping_file)
        human_points = load_human_points(trajectory_file)
        self.speed_scale = float(self.get_parameter('speed_scale').value)
        self.mapped_points = map_and_validate(human_points, self.mapping, self.speed_scale)
        self.home_duration = max(0.1, float(self.get_parameter('home_duration_sec').value))
        self.start_pause = max(0.025, float(self.get_parameter('start_pause_sec').value))
        self.wait_timeout = max(
            1.0,
            float(self.get_parameter('controller_wait_timeout_sec').value),
        )
        self.max_points_per_goal = max(
            50,
            int(self.get_parameter('max_points_per_goal').value),
        )
        self.chunks = split_at_neutral(
            self.mapped_points,
            self.mapping['robot_home_positions_rad'],
            self.max_points_per_goal,
        )
        self.wait_started = self.get_clock().now()
        self.started = False
        self.chunk_index = -1
        self.previous_global_time = None

        action_name = str(self.get_parameter('controller_action').value)
        self.action_client = ActionClient(self, FollowJointTrajectory, action_name)
        self.timer = self.create_timer(0.25, self._try_start)
        self.get_logger().info(
            f'Validated {len(self.mapped_points)} points from {trajectory_file}; '
            f'duration={self.mapped_points[-1][0]:.3f}s at speed_scale={self.speed_scale:.3f}; '
            f'{len(self.chunks)} controller goals'
        )
        self.get_logger().info(
            'Mapping: shoulder -> '
            f'{self.mapping["human_shoulder_to_robot_joint"]}, elbow -> '
            f'{self.mapping["human_elbow_to_robot_joint"]}; waiting for {action_name}'
        )

    def _try_start(self):
        if self.started:
            return
        elapsed = (self.get_clock().now() - self.wait_started).nanoseconds * 1e-9
        if not self.action_client.server_is_ready():
            if elapsed > self.wait_timeout:
                self.get_logger().error('Controller action server was not ready before timeout.')
                self.timer.cancel()
            return

        self.started = True
        self.timer.cancel()
        trajectory = JointTrajectory()
        trajectory.joint_names = self.mapping['robot_joint_names']
        point = JointTrajectoryPoint()
        point.positions = self.mapping['robot_home_positions_rad']
        point.time_from_start = seconds_to_duration(self.home_duration)
        trajectory.points = [point]
        self.get_logger().info(
            f'Controller connected; moving to the configured home pose in {self.home_duration:.1f}s'
        )
        self._send_goal(trajectory, 'home')

    def _trajectory_for_chunk(self, chunk):
        trajectory = JointTrajectory()
        trajectory.joint_names = self.mapping['robot_joint_names']
        if self.previous_global_time is None:
            reference_time = chunk[0][0]
            first_offset = self.start_pause
        else:
            reference_time = self.previous_global_time
            first_offset = 0.0

        for time_s, positions in chunk:
            point = JointTrajectoryPoint()
            point.positions = positions
            local_time = first_offset + time_s - reference_time
            point.time_from_start = seconds_to_duration(max(0.001, local_time))
            trajectory.points.append(point)
        return trajectory

    def _send_goal(self, trajectory, label):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        point_count = len(trajectory.points)
        future = self.action_client.send_goal_async(goal)
        future.add_done_callback(
            lambda result, label=label, point_count=point_count:
            self._goal_response(result, label, point_count)
        )

    def _goal_response(self, future, label, point_count):
        try:
            goal_handle = future.result()
        except Exception as error:  # rclpy transports middleware errors here
            self.get_logger().error(f'Failed to send {label} trajectory: {error}')
            return
        if not goal_handle.accepted:
            self.get_logger().error(f'Controller rejected {label} trajectory goal.')
            return
        self.get_logger().info(
            f'Controller accepted {label} trajectory goal with '
            f'{point_count} points.'
        )
        result = goal_handle.get_result_async()
        result.add_done_callback(lambda completed, label=label: self._goal_result(completed, label))

    def _goal_result(self, future, label):
        try:
            wrapped_result = future.result()
        except Exception as error:  # rclpy transports middleware errors here
            self.get_logger().error(f'Failed while executing {label}: {error}')
            return
        result = wrapped_result.result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error(
                f'{label} trajectory failed: code={result.error_code}, '
                f'message={result.error_string!r}'
            )
            return

        if label == 'home':
            self.get_logger().info('Home pose reached; starting offline demonstration.')
        else:
            self.get_logger().info(f'Completed {label}.')

        self.chunk_index += 1
        if self.chunk_index >= len(self.chunks):
            self.get_logger().info(
                f'Offline demonstration complete: {len(self.mapped_points)} points executed.'
            )
            return

        chunk = self.chunks[self.chunk_index]
        trajectory = self._trajectory_for_chunk(chunk)
        self.previous_global_time = chunk[-1][0]
        label = f'chunk {self.chunk_index + 1}/{len(self.chunks)}'
        self._send_goal(trajectory, label)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = OfflineArmDemoPlayer()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        if node is not None:
            node.get_logger().error(str(error))
        else:
            print(f'offline_arm_demo_player: {error}')
        raise SystemExit(1) from error
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
