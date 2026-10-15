"""用四点三棍显示关节角驱动的三维上肢姿态。"""

from __future__ import annotations

import math
from typing import Sequence

from .imu_calibration import (
    QuaternionTuple,
    joint_delta_quaternion,
    quaternion_multiply,
    rotate_vector,
    rotation_angle_deg,
    world_delta_quaternion,
)


AxisTuple = tuple[float, float, float]
SIGN_AXIS_CAPTURE_THRESHOLD_DEG = 8.0


def joint_rotation_quaternions(
    baselines: Sequence[QuaternionTuple],
    currents: Sequence[QuaternionTuple],
) -> tuple[QuaternionTuple, QuaternionTuple, QuaternionTuple]:
    if len(baselines) != 3 or len(currents) != 3:
        raise ValueError("three baseline and current quaternions are required")
    return (
        world_delta_quaternion(baselines[0], currents[0]),
        joint_delta_quaternion(
            baselines[0], baselines[1], currents[0], currents[1]
        ),
        joint_delta_quaternion(
            baselines[1], baselines[2], currents[1], currents[2]
        ),
    )


def _rotation_axis(value: QuaternionTuple) -> AxisTuple | None:
    sign = -1.0 if value[0] < 0 else 1.0
    vector = tuple(sign * component for component in value[1:])
    length = math.sqrt(sum(component * component for component in vector))
    if length < 1e-9:
        return None
    return tuple(component / length for component in vector)  # type: ignore[return-value]


class SignedJointAngleTracker:
    """Give joint rotation magnitudes a stable session-relative sign."""

    def __init__(self) -> None:
        self.axes: list[AxisTuple | None] = [None, None, None]
        self.baseline_signature: tuple[QuaternionTuple, ...] | None = None

    def reset(self) -> None:
        self.axes = [None, None, None]

    def update(
        self,
        baselines: Sequence[QuaternionTuple],
        currents: Sequence[QuaternionTuple],
    ) -> tuple[float, float, float]:
        signature = tuple(baselines)
        if signature != self.baseline_signature:
            self.baseline_signature = signature
            self.reset()

        signed: list[float] = []
        for index, rotation in enumerate(
            joint_rotation_quaternions(baselines, currents)
        ):
            magnitude = rotation_angle_deg(rotation)
            current_axis = _rotation_axis(rotation)
            reference = self.axes[index]
            if (
                reference is None
                and current_axis is not None
                and magnitude >= SIGN_AXIS_CAPTURE_THRESHOLD_DEG
            ):
                reference = current_axis
                self.axes[index] = reference
            if reference is None or current_axis is None:
                signed.append(magnitude)
                continue
            direction = sum(
                left * right
                for left, right in zip(current_axis, reference, strict=True)
            )
            signed.append(magnitude if direction >= 0 else -magnitude)
        return tuple(signed)  # type: ignore[return-value]


def _add(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> tuple[float, float, float]:
    return tuple(a + b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]


def _scale(
    value: tuple[float, float, float], factor: float
) -> tuple[float, float, float]:
    return tuple(component * factor for component in value)  # type: ignore[return-value]


def pose_points(
    baselines: Sequence[QuaternionTuple],
    currents: Sequence[QuaternionTuple],
    lengths_m: tuple[float, float, float],
) -> tuple[
    tuple[tuple[float, float, float], ...],
    tuple[tuple[float, float, float], ...],
]:
    """Return a fixed-length 3-D chain driven by hierarchical joint rotations.

    The three relative joint rotations are composed with forward kinematics::

        R_upper   = R_shoulder
        R_forearm = R_upper * R_elbow
        R_hand    = R_forearm * R_wrist

    Every endpoint is then calculated from the preceding endpoint and its
    fixed rod length.  No IMU translation or free spatial coordinates are used.
    """
    if len(baselines) != 3 or len(currents) != 3:
        raise ValueError("three baseline and current quaternions are required")

    shoulder_rotation, elbow_rotation, wrist_rotation = (
        joint_rotation_quaternions(baselines, currents)
    )
    forearm_rotation = quaternion_multiply(shoulder_rotation, elbow_rotation)
    hand_rotation = quaternion_multiply(forearm_rotation, wrist_rotation)
    initial_rod_axis = (1.0, 0.0, 0.0)
    directions = (
        rotate_vector(shoulder_rotation, initial_rod_axis),
        rotate_vector(forearm_rotation, initial_rod_axis),
        rotate_vector(hand_rotation, initial_rod_axis),
    )

    shoulder = (0.0, 0.0, 0.0)
    elbow = _add(shoulder, _scale(directions[0], lengths_m[0]))
    wrist = _add(elbow, _scale(directions[1], lengths_m[1]))
    hand_tip = _add(wrist, _scale(directions[2], lengths_m[2]))
    imu_points = (
        _add(shoulder, _scale(directions[0], lengths_m[0] * 0.45)),
        _add(elbow, _scale(directions[1], lengths_m[1] * 0.50)),
        _add(wrist, _scale(directions[2], lengths_m[2] * 0.55)),
    )
    return (shoulder, elbow, wrist, hand_tip), imu_points


def joint_angles_deg(
    baselines: Sequence[QuaternionTuple],
    currents: Sequence[QuaternionTuple],
) -> tuple[float, float, float]:
    """Return shoulder, elbow and wrist rotation magnitudes since q0."""
    if len(baselines) != 3 or len(currents) != 3:
        raise ValueError("three baseline and current quaternions are required")
    return tuple(
        rotation_angle_deg(value)
        for value in joint_rotation_quaternions(baselines, currents)
    )  # type: ignore[return-value]


class ImuPoseVisualizer:
    """Four-point, three-rod 3-D chain driven by joint rotations."""

    def __init__(self, lengths_m: tuple[float, float, float]) -> None:
        try:
            import matplotlib.pyplot as plt
            from matplotlib import rcParams
        except ImportError as error:  # pragma: no cover - environment dependent
            raise RuntimeError("实时姿态窗口需要matplotlib。") from error

        rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        rcParams["axes.unicode_minus"] = False
        self.plt = plt
        self.lengths_m = lengths_m
        self.angle_tracker = SignedJointAngleTracker()
        self.figure = plt.figure("右上肢四点三棍实时姿态", figsize=(9, 7))
        self.axis = self.figure.add_subplot(111, projection="3d")
        self.axis.set_title("等待5秒初始姿态配准（3D关节角驱动）")
        total = sum(lengths_m)
        limit = max(0.5, total * 1.05)
        self.axis.set_xlim(-limit, limit)
        self.axis.set_ylim(-limit, limit)
        self.axis.set_zlim(-limit, limit)
        self.axis.set_box_aspect((1.0, 1.0, 1.0))
        self.axis.set_xlabel("X / m")
        self.axis.set_ylabel("Y / m")
        self.axis.set_zlabel("Z / m")
        self.axis.view_init(elev=22.0, azim=-58.0)

        (self.skeleton_line,) = self.axis.plot(
            [0.0, lengths_m[0], lengths_m[0] + lengths_m[1], total],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            color="#4b5563", linewidth=4, marker="o", markersize=5,
        )
        self.joint_scatter = self.axis.scatter(
            [0.0, lengths_m[0], lengths_m[0] + lengths_m[1], total],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            s=[110, 95, 95, 80],
            c=["#e63946", "#f4a261", "#2a9d8f", "#457b9d"],
            depthshade=False,
        )
        self.labels = [
            self.axis.text(0.0, 0.0, 0.0, name, fontsize=10, fontweight="bold")
            for name in ("肩", "肘", "腕", "手端")
        ]
        self.status_text = self.axis.text2D(
            0.02, 0.97, "等待q0", transform=self.axis.transAxes, va="top"
        )
        self.angle_text = self.axis.text2D(
            0.02,
            0.90,
            "肩 --°    肘 --°    腕 --°",
            transform=self.axis.transAxes,
            va="top",
            fontsize=14,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
        )
        self.figure.tight_layout()
        plt.show(block=False)

    @property
    def is_open(self) -> bool:
        return self.plt.fignum_exists(self.figure.number)

    def update(
        self,
        baselines: Sequence[QuaternionTuple] | None,
        currents: Sequence[QuaternionTuple] | None,
        rates_hz: Sequence[float],
    ) -> None:
        if not self.is_open:
            return
        if baselines is None or currents is None:
            self.status_text.set_text("保持标准姿态，正在记录q0……")
            self.angle_text.set_text("肩 --°    肘 --°    腕 --°")
            self._flush()
            return

        angles = self.angle_tracker.update(baselines, currents)
        skeleton, _sensors = pose_points(baselines, currents, self.lengths_m)
        shoulder_angle, elbow_angle, wrist_angle = angles
        xs, ys, zs = zip(*skeleton, strict=True)
        self.skeleton_line.set_data_3d(xs, ys, zs)
        self.joint_scatter._offsets3d = (xs, ys, zs)
        for label, point in zip(self.labels, skeleton, strict=True):
            label.set_position_3d(
                (point[0] + 0.015, point[1] + 0.015, point[2] + 0.015)
            )
        self.axis.set_title("四点三棍：3D关节角驱动（固定长度）")
        self.status_text.set_text(
            "  ".join(f"IMU{index + 1} {rate:.1f}Hz" for index, rate in enumerate(rates_hz))
        )
        self.angle_text.set_text(
            f"肩 {shoulder_angle:+5.1f}°    肘 {elbow_angle:+5.1f}°    腕 {wrist_angle:+5.1f}°"
        )
        self._flush()

    def _flush(self) -> None:
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def close(self) -> None:
        if self.is_open:
            self.plt.close(self.figure)
