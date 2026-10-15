from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np

from semg_imu_recorder.channel_config import (
    RECORDING_SCHEMA_VERSION,
    SEMG_CHANNEL_MUSCLES,
)
from semg_imu_recorder.check_imu import (
    _joint_change_deg,
    _orientation_change_deg,
    _rotation_angle_deg,
)
from semg_imu_recorder.imu_roles import IMU_SEGMENTS
from semg_imu_recorder.imu_calibration import (
    delta_quaternion,
    evaluate_calibration,
    joint_delta_quaternion,
    rotation_angle_deg,
    slerp_quaternion,
)
from semg_imu_recorder.imu_pose_visualizer import (
    SignedJointAngleTracker,
    joint_angles_deg,
    pose_points,
)
from semg_imu_recorder.recorder import _orientation_is_outlier, build_parser
from semg_imu_recorder.formats import SemgSample, parse_semg_line
from semg_imu_recorder.witmotion import (
    MotionSample,
    QuaternionSample,
    parse_motion_frame,
)


def test_recording_schema_is_consistent() -> None:
    assert RECORDING_SCHEMA_VERSION == "semg_imu_recording_v1"
    assert len(SEMG_CHANNEL_MUSCLES) == 6
    assert len({key for key, _display in SEMG_CHANNEL_MUSCLES}) == 6
    assert IMU_SEGMENTS == (
        ("upper_arm", "上臂"),
        ("forearm", "前臂"),
        ("hand", "手背"),
    )


def test_parse_semg_line() -> None:
    sample = parse_semg_line("12345,0,1,2,3,1022,1023")
    assert sample == SemgSample(12345, (0, 1, 2, 3, 1022, 1023))
    vendor_sample = parse_semg_line("0,1,2,3,1022,1023,")
    assert vendor_sample == SemgSample(None, (0, 1, 2, 3, 1022, 1023))


def test_parse_register_motion() -> None:
    frame = bytearray(20)
    frame[:4] = bytes((0x55, 0x71, 0x34, 0x00))
    struct.pack_into("<hhhhhh", frame, 4, 0, 0, 2048, 0, 0, -2048)
    sample = parse_motion_frame(bytes(frame))
    assert sample is not None
    assert np.isclose(sample.acceleration_z_m_s2, 9.80665)
    assert np.isclose(sample.angular_velocity_z_deg_s, -125.0)


def test_recorder_uses_free_task_without_training_split() -> None:
    args = build_parser().parse_args(
        [
            "--serial-port",
            "COM5",
            "--subject",
            "1",
            "--session",
            "1",
            "--trial",
            "1",
            "--task",
            "free_reaching",
        ]
    )
    assert args.task == "free_reaching"
    assert not hasattr(args, "label")
    assert not hasattr(args, "split")


def test_relative_imu_rotation_math() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    quarter_turn_z = (2**-0.5, 0.0, 0.0, 2**-0.5)
    assert abs(_rotation_angle_deg(identity)) < 1e-9
    assert abs(_orientation_change_deg(identity, quarter_turn_z) - 90.0) < 1e-6
    assert abs(
        _joint_change_deg(identity, identity, quarter_turn_z, quarter_turn_z)
    ) < 1e-6
    assert abs(
        _joint_change_deg(identity, identity, identity, quarter_turn_z) - 90.0
    ) < 1e-6
    assert delta_quaternion(identity, (-1.0, 0.0, 0.0, 0.0)) == identity


def test_stationary_calibration_accepts_quaternion_sign_flips() -> None:
    motion = MotionSample(0.0, 0.0, 9.80665, 0.1, -0.1, 0.05)
    samples = [
        SimpleNamespace(
            received_monotonic=index * 0.1,
            motion=motion,
            orientation=QuaternionSample(
                1.0 if index % 2 == 0 else -1.0, 0.0, 0.0, 0.0
            ),
        )
        for index in range(50)
    ]
    quality = evaluate_calibration(samples, duration_s=5.0)
    assert quality.accepted
    assert quality.q0 is not None
    assert abs(abs(quality.q0[0]) - 1.0) < 1e-9


def test_pose_points_are_straight_in_calibration_pose() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    skeleton, sensors = pose_points(
        [identity, identity, identity],
        [identity, identity, identity],
        (0.30, 0.26, 0.12),
    )
    assert skeleton[-1] == (0.68, 0.0, 0.0)
    assert len(sensors) == 3


def test_pose_points_reconstruct_elbow_joint_rotation() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    # WIT quaternion is sensor-to-world, so +90° about Z produces a visible
    # +90° forearm bend in the calibrated world frame.
    sensor_quarter_turn_z = (2**-0.5, 0.0, 0.0, 2**-0.5)
    baselines = [identity, identity, identity]
    currents = [identity, sensor_quarter_turn_z, sensor_quarter_turn_z]

    skeleton, _sensors = pose_points(baselines, currents, (0.30, 0.26, 0.12))
    shoulder, elbow, wrist, hand_tip = skeleton
    assert shoulder == (0.0, 0.0, 0.0)
    assert abs(elbow[0] - 0.30) < 1e-9
    assert abs(wrist[0] - 0.30) < 1e-9
    assert abs(wrist[1] - 0.26) < 1e-9
    assert abs(hand_tip[1] - 0.38) < 1e-9

    joint = joint_delta_quaternion(
        identity, identity, identity, sensor_quarter_turn_z
    )
    assert abs(rotation_angle_deg(joint) - 90.0) < 1e-6
    assert joint_angles_deg(baselines, currents) == (0.0, 90.0, 0.0)


def test_quaternion_reset_filter_uses_gyroscope_consistency() -> None:
    actual_pose = QuaternionSample(0.94, 0.34, 0.04, 0.03).normalized()
    false_identity_reset = QuaternionSample(1.0, 0.0, 0.0, 0.0)
    stationary = MotionSample(0.0, 0.0, 9.80665, 1.0, 1.0, 1.0)
    assert _orientation_is_outlier(
        actual_pose, false_identity_reset, stationary, 0.1
    )

    real_quarter_turn = QuaternionSample(2**-0.5, 0.0, 0.0, 2**-0.5)
    fast_motion = MotionSample(0.0, 0.0, 9.80665, 0.0, 0.0, 350.0)
    assert not _orientation_is_outlier(
        QuaternionSample(1.0, 0.0, 0.0, 0.0),
        real_quarter_turn,
        fast_motion,
        0.1,
    )


def test_common_rotation_keeps_angle_driven_chain_straight() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    quarter_turn_z = (2**-0.5, 0.0, 0.0, 2**-0.5)
    skeleton, _sensors = pose_points(
        [identity, identity, identity],
        [quarter_turn_z, quarter_turn_z, quarter_turn_z],
        (0.30, 0.26, 0.12),
    )
    assert abs(skeleton[-1][0]) < 1e-9
    assert abs(skeleton[-1][1] - 0.68) < 1e-9


def test_forward_kinematics_preserves_all_three_rod_lengths() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    turn_x = (0.9659258263, 0.2588190451, 0.0, 0.0)
    turn_y = (0.9238795325, 0.0, 0.3826834324, 0.0)
    turn_z = (2**-0.5, 0.0, 0.0, 2**-0.5)
    skeleton, _sensors = pose_points(
        [identity, identity, identity],
        [turn_x, turn_y, turn_z],
        (0.30, 0.26, 0.12),
    )

    measured_lengths = []
    for start, end in zip(skeleton[:-1], skeleton[1:], strict=True):
        measured_lengths.append(
            sum((right - left) ** 2 for left, right in zip(start, end, strict=True))
            ** 0.5
        )
    for measured, expected in zip(
        measured_lengths, (0.30, 0.26, 0.12), strict=True
    ):
        assert abs(measured - expected) < 1e-9


def test_forward_kinematics_keeps_out_of_plane_rotation_in_3d() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    quarter_turn_y = (2**-0.5, 0.0, 2**-0.5, 0.0)
    skeleton, _sensors = pose_points(
        [identity, identity, identity],
        [identity, quarter_turn_y, quarter_turn_y],
        (0.30, 0.26, 0.12),
    )
    _shoulder, _elbow, wrist, hand_tip = skeleton
    assert abs(wrist[2]) > 0.25
    assert abs(hand_tip[2]) > 0.37


def test_quaternion_slerp_midpoint() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    half_turn_z = (0.0, 0.0, 0.0, 1.0)
    midpoint = slerp_quaternion(identity, half_turn_z, 0.5)
    assert abs(rotation_angle_deg(midpoint) - 90.0) < 1e-6


def test_signed_joint_angle_tracker_distinguishes_opposite_directions() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    positive = (2**-0.5, 0.0, 0.0, 2**-0.5)
    negative = (2**-0.5, 0.0, 0.0, -(2**-0.5))
    tracker = SignedJointAngleTracker()
    baselines = [identity, identity, identity]
    positive_angles = tracker.update(baselines, [identity, positive, positive])
    negative_angles = tracker.update(baselines, [identity, negative, negative])
    assert abs(positive_angles[1] - 90.0) < 1e-6
    assert abs(negative_angles[1] + 90.0) < 1e-6
