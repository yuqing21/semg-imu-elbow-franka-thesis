"""Synchronized shoulder/elbow sEMG, dual-IMU and RGB-D dataset recorder."""

from .geometry import camera_flexion_angles_deg, joint_angles_from_quaternions

__all__ = ["camera_flexion_angles_deg", "joint_angles_from_quaternions"]
