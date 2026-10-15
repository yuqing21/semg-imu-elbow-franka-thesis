from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np

from multimodal_dataset_recorder.camera import (
    ArmGeometryValidator,
    OneEuroScalarFilter,
    baseline_relative_flexion_angles_deg,
    point_on_camera_ray_with_segment_length,
    temporally_consistent_depth_m,
)
from multimodal_dataset_recorder.geometry import (
    camera_flexion_angles_deg,
    joint_angles_from_quaternions,
)
from multimodal_dataset_recorder.protocol import (
    parse_direct_quaternion_frame,
    parse_realtime_pose_frame,
)


def test_realtime_packet_and_direct_quaternion_are_separate() -> None:
    frame = bytearray(20)
    frame[:2] = bytes((0x55, 0x61))
    struct.pack_into("<hhhhhhhhh", frame, 2, 0, 0, 2048, 0, 0, 16384, 0, 0, 16384)
    sample = parse_realtime_pose_frame(bytes(frame))
    assert sample is not None
    assert np.isclose(sample.acc_z_m_s2, 9.80665)
    assert np.isclose(sample.gyro_z_deg_s, 1000.0)
    assert np.isclose(sample.yaw_z_deg, 90.0)

    quaternion_frame = bytearray(20)
    quaternion_frame[:4] = bytes((0x55, 0x71, 0x51, 0x00))
    struct.pack_into("<hhhh", quaternion_frame, 4, 23170, 0, 0, 23170)
    quaternion = parse_direct_quaternion_frame(bytes(quaternion_frame))
    assert quaternion is not None
    assert np.allclose(quaternion, (2**-0.5, 0.0, 0.0, 2**-0.5), atol=1e-4)


def test_joint_quaternion_removes_common_upper_arm_motion() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    turn_45 = (0.9238795325, 0.3826834324, 0.0, 0.0)
    turn_90 = (2**-0.5, 2**-0.5, 0.0, 0.0)
    shoulder, elbow = joint_angles_from_quaternions(identity, identity, turn_90, turn_45)
    assert np.isclose(shoulder, 45.0, atol=1e-5)
    assert np.isclose(elbow, 45.0, atol=1e-5)


def test_forearm_axial_rotation_is_not_elbow_flexion() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    forearm_twist_90 = (2**-0.5, 0.0, 0.0, 2**-0.5)
    shoulder, elbow = joint_angles_from_quaternions(
        identity, identity, forearm_twist_90, identity
    )
    assert np.isclose(shoulder, 0.0, atol=1e-5)
    assert np.isclose(elbow, 0.0, atol=1e-5)


def test_planar_elbow_ignores_differential_heading() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    upper_tilt_x_45 = (0.9238795325, 0.3826834324, 0.0, 0.0)
    forearm_tilt_y_45 = (0.9238795325, 0.0, 0.3826834324, 0.0)
    shoulder, elbow = joint_angles_from_quaternions(
        identity, identity, forearm_tilt_y_45, upper_tilt_x_45
    )
    assert np.isclose(shoulder, 45.0, atol=1e-5)
    assert np.isclose(elbow, 0.0, atol=1e-5)


def test_camera_angles_are_invariant_to_global_translation() -> None:
    points = [
        (-0.2, 0.0, 0.0), (0.2, 0.0, 0.0),
        (-0.15, 0.6, 0.0), (0.15, 0.6, 0.0),
        (0.2, 0.0, 0.3), (0.2, 0.0, 0.6),
    ]
    shoulder, elbow = camera_flexion_angles_deg(*points)
    shifted = [tuple(np.asarray(point) + (2.0, -1.0, 4.0)) for point in points]
    shifted_shoulder, shifted_elbow = camera_flexion_angles_deg(*shifted)
    assert np.isclose(shoulder, 90.0)
    assert np.isclose(elbow, 0.0)
    assert np.allclose((shoulder, elbow), (shifted_shoulder, shifted_elbow))


def test_camera_delta_uses_calibrated_3d_segment_directions() -> None:
    baseline_upper = np.asarray((0.0, 1.0, 0.0))
    baseline_forearm = np.asarray((0.0, 1.0, 0.0))
    straight_forward = {
        "right_shoulder": np.asarray((0.0, 0.0, 1.0)),
        "right_elbow": np.asarray((0.0, 0.0, 2.0)),
        "right_wrist": np.asarray((0.0, 0.0, 3.0)),
    }
    shoulder, elbow = baseline_relative_flexion_angles_deg(
        straight_forward, baseline_upper, baseline_forearm
    )
    assert np.allclose((shoulder, elbow), (90.0, 0.0))

    elbow_only = {
        "right_shoulder": np.asarray((0.0, 0.0, 0.0)),
        "right_elbow": np.asarray((0.0, 1.0, 0.0)),
        "right_wrist": np.asarray((0.0, 1.0, 1.0)),
    }
    shoulder, elbow = baseline_relative_flexion_angles_deg(
        elbow_only, baseline_upper, baseline_forearm
    )
    assert np.allclose((shoulder, elbow), (0.0, 90.0))


def test_camera_elbow_delta_removes_calibrated_3d_landmark_bias() -> None:
    baseline_upper = np.asarray((0.0, 1.0, 0.0))
    baseline_forearm = np.asarray((0.0, np.sqrt(3.0) / 2.0, 0.5))
    biased_straight_pose = {
        "right_shoulder": np.asarray((0.0, 0.0, 0.0)),
        "right_elbow": np.asarray((0.0, 1.0, 0.0)),
        "right_wrist": np.asarray((0.0, 1.0 + np.sqrt(3.0) / 2.0, 0.5)),
    }
    shoulder, elbow = baseline_relative_flexion_angles_deg(
        biased_straight_pose, baseline_upper, baseline_forearm
    )
    assert np.allclose((shoulder, elbow), (0.0, 0.0))


def test_camera_ray_depth_can_be_recovered_from_stable_segment_length() -> None:
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, cx=50.0, cy=50.0)
    point = point_on_camera_ray_with_segment_length(
        (50, 50), np.asarray((0.0, 0.0, 1.0)), 0.3, intrinsics, 1.3
    )
    assert point is not None
    assert np.allclose(point, (0.0, 0.0, 1.3))


def test_geometry_validator_repairs_forearm_depth_outlier() -> None:
    validator = ArmGeometryValidator(maximum_step_m=0.6)
    stable = {
        "right_shoulder": np.asarray((0.0, 0.0, 1.0)),
        "right_elbow": np.asarray((0.0, 0.0, 1.3)),
        "right_wrist": np.asarray((0.0, 0.0, 1.55)),
    }
    for _ in range(12):
        validator.accept(stable)
    outlier = {name: point.copy() for name, point in stable.items()}
    outlier["right_wrist"] = np.asarray((0.0, 0.0, 2.0))
    assert validator.check(outlier) == "forearm_length_outlier"
    repaired = validator.repair_segment_lengths(
        outlier,
        {name: (50, 50) for name in stable},
        SimpleNamespace(fx=100.0, fy=100.0, cx=50.0, cy=50.0),
    )
    assert validator.check(repaired) is None
    assert np.allclose(repaired["right_wrist"], stable["right_wrist"])


def test_angle_filter_reduces_stationary_jitter_and_resets_after_gap() -> None:
    rng = np.random.default_rng(42)
    raw = 60.0 + rng.normal(0.0, 2.0, size=120)
    angle_filter = OneEuroScalarFilter(min_cutoff_hz=1.2, beta=0.0)
    filtered = np.asarray(
        [angle_filter.update(value, index / 30.0) for index, value in enumerate(raw)]
    )
    assert np.std(filtered[20:]) < np.std(raw[20:]) * 0.6
    angle_filter.reset()
    assert angle_filter.update(90.0, 10.0) == 90.0


def test_temporal_depth_prefers_local_value_near_previous_frame() -> None:
    depth = np.full((21, 21), 2.0, dtype=np.float64)
    depth[7:14, 7:14] = 1.02
    selected = temporally_consistent_depth_m(
        depth, 10, 10, proposed_depth_m=2.0, previous_depth_m=1.0
    )
    assert np.isclose(selected, 1.02)


def test_temporal_depth_rejects_jump_without_nearby_consistent_samples() -> None:
    depth = np.full((21, 21), 2.0, dtype=np.float64)
    assert temporally_consistent_depth_m(
        depth, 10, 10, proposed_depth_m=2.0, previous_depth_m=1.0
    ) is None


def test_arm_geometry_rejects_single_frame_wrist_jump() -> None:
    validator = ArmGeometryValidator(maximum_step_m=0.15)
    stable = {
        "right_shoulder": np.asarray((0.0, 0.0, 1.0)),
        "right_elbow": np.asarray((0.0, 0.3, 1.0)),
        "right_wrist": np.asarray((0.0, 0.6, 1.0)),
    }
    validator.accept(stable)
    jumped = {name: point.copy() for name, point in stable.items()}
    jumped["right_wrist"] = np.asarray((0.0, 0.6, 1.4))
    assert validator.check(jumped) == "right_wrist_step_outlier"


def test_arm_geometry_rejects_segment_length_change() -> None:
    validator = ArmGeometryValidator(
        maximum_step_m=1.0, maximum_length_change_ratio=0.25
    )
    stable = {
        "right_shoulder": np.asarray((0.0, 0.0, 1.0)),
        "right_elbow": np.asarray((0.0, 0.3, 1.0)),
        "right_wrist": np.asarray((0.0, 0.6, 1.0)),
    }
    for _ in range(10):
        validator.accept(stable)
    changed = {name: point.copy() for name, point in stable.items()}
    changed["right_wrist"] = np.asarray((0.0, 0.9, 1.0))
    assert validator.check(changed) == "forearm_length_outlier"
