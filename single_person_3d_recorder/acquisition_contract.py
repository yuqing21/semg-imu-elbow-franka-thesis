"""Frozen acquisition contract shared by the GUI and hardware backend.

Do not replace these implementations with a visually similar tracker or Euler
angle subtraction.  The contract intentionally points at the already tested
classes/functions in ``multimodal_dataset_recorder``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RedMarkerContract:
    worker: str = "multimodal_dataset_recorder.red_marker_camera.RedMarkerDepthAngleWorker"
    tracker: str = "multimodal_dataset_recorder.blue_marker_tracker.ManualFlowKalmanTracker"
    click_order: tuple[str, ...] = ("shoulder", "elbow", "wrist")
    uses_mediapipe: bool = False
    hue_low_max: int = 12
    hue_high_min: int = 168
    saturation_min: int = 80
    value_min: int = 45
    minimum_area_px: float = 20.0
    maximum_area_px: float = 3500.0
    minimum_circularity: float = 0.08
    search_radius_px: float = 45.0
    maximum_step_px: float = 45.0
    flow_hold_frames: int = 12
    tracker_box_size_px: int = 52
    click_snap_radius_px: float = 35.0
    depth_radius_px: int = 8
    maximum_depth_change_m: float = 0.15
    maximum_3d_step_m: float = 0.15
    maximum_segment_length_change_ratio: float = 0.30
    predicted_marker_is_valid_ground_truth: bool = False


@dataclass(frozen=True, slots=True)
class ImuContract:
    imu1_role: str = "forearm"
    imu2_role: str = "upper_arm"
    orientation_source: str = "direct_device_quaternion_register_0x51_wxyz"
    quaternion_request_rate_hz: float = 40.0
    motion_packet_rate_hz: float = 50.0
    fusion_rate_hz: float = 40.0
    minimum_motion_rate_hz: float = 45.0
    minimum_quaternion_rate_hz: float = 20.0
    maximum_orientation_age_s: float = 0.08
    maximum_calibration_gyro_p95_deg_s: float = 5.0
    calibration_pose: str = "trunk_upright_right_arm_down_elbow_extended"
    planar_display_function: str = (
        "multimodal_dataset_recorder.geometry.joint_angles_from_quaternions"
    )
    full_3d_features: tuple[str, ...] = (
        "acc_xyz_m_s2",
        "gyro_xyz_deg_s",
        "q_wxyz",
    )
    uses_euler_subtraction: bool = False


RED_MARKERS = RedMarkerContract()
IMU = ImuContract()
