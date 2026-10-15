from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = transform[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ transform[:3, 3]
    return result


def rotation_angle_deg(rotation: np.ndarray) -> float:
    value = (float(np.trace(rotation)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(value, -1.0, 1.0))))


def _project_rotation(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    return u @ correction @ vt


def _average_transforms(transforms: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = _project_rotation(np.sum(transforms[:, :3, :3], axis=0))
    result[:3, 3] = np.mean(transforms[:, :3, 3], axis=0)
    return result


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _rotation_from_vector(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3) + _skew(vector)
    axis_skew = _skew(vector / angle)
    return np.eye(3) + np.sin(angle) * axis_skew + (1.0 - np.cos(angle)) * (axis_skew @ axis_skew)


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    angle = np.arccos(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    if angle < 1e-9:
        return np.asarray(
            [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
             rotation[1, 0] - rotation[0, 1]]
        ) * 0.5
    return (
        angle
        / (2.0 * np.sin(angle))
        * np.asarray(
            [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
             rotation[1, 0] - rotation[0, 1]]
        )
    )


def _increment_transform(increment: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = _rotation_from_vector(increment[3:])
    result[:3, 3] = increment[:3]
    return result


def _refine_transforms(
    base_ee: np.ndarray,
    camera_board: np.ndarray,
    transform_base_camera: np.ndarray,
    transform_ee_board: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    translation_scale_m = 0.020
    rotation_scale_rad = np.radians(2.0)

    def residual(base_camera: np.ndarray, ee_board: np.ndarray) -> np.ndarray:
        values: list[np.ndarray] = []
        for index in range(len(base_ee)):
            predicted = invert_transform(base_camera) @ base_ee[index] @ ee_board
            delta = invert_transform(camera_board[index]) @ predicted
            values.append(delta[:3, 3] / translation_scale_m)
            values.append(_rotation_vector(delta[:3, :3]) / rotation_scale_rad)
        return np.concatenate(values)

    base_camera = transform_base_camera.copy()
    ee_board = transform_ee_board.copy()
    damping = 1e-3
    for _ in range(40):
        current = residual(base_camera, ee_board)
        cost = float(current @ current)
        jacobian = np.empty((len(current), 12), dtype=np.float64)
        epsilon = 1e-6
        for column in range(12):
            increment = np.zeros(6)
            increment[column % 6] = epsilon
            if column < 6:
                perturbed = residual(_increment_transform(increment) @ base_camera, ee_board)
            else:
                perturbed = residual(base_camera, _increment_transform(increment) @ ee_board)
            jacobian[:, column] = (perturbed - current) / epsilon
        normal = jacobian.T @ jacobian
        step = np.linalg.solve(normal + damping * np.eye(12), -jacobian.T @ current)
        candidate_base_camera = _increment_transform(step[:6]) @ base_camera
        candidate_ee_board = _increment_transform(step[6:]) @ ee_board
        candidate = residual(candidate_base_camera, candidate_ee_board)
        if float(candidate @ candidate) < cost:
            base_camera = candidate_base_camera
            ee_board = candidate_ee_board
            damping = max(damping / 3.0, 1e-9)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            damping = min(damping * 10.0, 1e9)
    return base_camera, ee_board


@dataclass(frozen=True)
class HandEyeResult:
    transform_base_camera: np.ndarray
    transform_ee_board: np.ndarray
    translation_errors_m: np.ndarray
    rotation_errors_deg: np.ndarray
    rotation_excitation_deg: np.ndarray

    def to_dict(self) -> dict:
        return {
            "O_T_C_row_major": self.transform_base_camera.reshape(16).tolist(),
            "EE_T_board_row_major": self.transform_ee_board.reshape(16).tolist(),
            "quality": {
                "sample_count": int(len(self.translation_errors_m)),
                "translation_rmse_mm": float(
                    np.sqrt(np.mean(self.translation_errors_m**2)) * 1000.0
                ),
                "translation_p95_mm": float(
                    np.percentile(self.translation_errors_m, 95) * 1000.0
                ),
                "translation_max_mm": float(np.max(self.translation_errors_m) * 1000.0),
                "rotation_rmse_deg": float(
                    np.sqrt(np.mean(self.rotation_errors_deg**2))
                ),
                "rotation_p95_deg": float(np.percentile(self.rotation_errors_deg, 95)),
                "rotation_max_deg": float(np.max(self.rotation_errors_deg)),
                "relative_rotation_min_deg": float(np.min(self.rotation_excitation_deg)),
                "relative_rotation_median_deg": float(
                    np.median(self.rotation_excitation_deg)
                ),
                "relative_rotation_max_deg": float(np.max(self.rotation_excitation_deg)),
            },
        }


def solve_eye_to_hand(
    transforms_base_ee: np.ndarray,
    transforms_camera_board: np.ndarray,
) -> HandEyeResult:
    """Solve O_T_C * C_T_board = O_T_EE * EE_T_board.

    The checkerboard must remain rigidly attached to the end effector and the camera
    must remain fixed for all samples.
    """
    base_ee = np.asarray(transforms_base_ee, dtype=np.float64)
    camera_board = np.asarray(transforms_camera_board, dtype=np.float64)
    if base_ee.shape != camera_board.shape or base_ee.ndim != 3 or base_ee.shape[1:] != (4, 4):
        raise ValueError("transform arrays must both have shape (n, 4, 4)")
    if len(base_ee) < 4:
        raise ValueError("at least four poses are required")

    relative_a: list[np.ndarray] = []
    relative_b: list[np.ndarray] = []
    excitation: list[float] = []
    rotation_system: list[np.ndarray] = []
    for i in range(len(base_ee) - 1):
        for j in range(i + 1, len(base_ee)):
            a = invert_transform(base_ee[i]) @ base_ee[j]
            b = invert_transform(camera_board[i]) @ camera_board[j]
            relative_a.append(a)
            relative_b.append(b)
            excitation.append(rotation_angle_deg(a[:3, :3]))
            rotation_system.append(
                np.kron(np.eye(3), a[:3, :3])
                - np.kron(b[:3, :3].T, np.eye(3))
            )

    _, _, vt = np.linalg.svd(np.vstack(rotation_system))
    raw = vt[-1].reshape((3, 3), order="F")
    candidates = [_project_rotation(raw), _project_rotation(-raw)]

    def rotation_cost(candidate: np.ndarray) -> float:
        return float(
            sum(
                np.linalg.norm(a[:3, :3] @ candidate - candidate @ b[:3, :3]) ** 2
                for a, b in zip(relative_a, relative_b)
            )
        )

    rotation_ee_board = min(candidates, key=rotation_cost)
    lhs: list[np.ndarray] = []
    rhs: list[np.ndarray] = []
    for a, b in zip(relative_a, relative_b):
        lhs.append(a[:3, :3] - np.eye(3))
        rhs.append(rotation_ee_board @ b[:3, 3] - a[:3, 3])
    translation_ee_board, *_ = np.linalg.lstsq(np.vstack(lhs), np.concatenate(rhs), rcond=None)
    transform_ee_board = np.eye(4, dtype=np.float64)
    transform_ee_board[:3, :3] = rotation_ee_board
    transform_ee_board[:3, 3] = translation_ee_board

    base_camera_per_pose = np.stack(
        [
            base_ee[index] @ transform_ee_board @ invert_transform(camera_board[index])
            for index in range(len(base_ee))
        ]
    )
    transform_base_camera = _average_transforms(base_camera_per_pose)

    transform_base_camera, transform_ee_board = _refine_transforms(
        base_ee, camera_board, transform_base_camera, transform_ee_board
    )

    translation_errors: list[float] = []
    rotation_errors: list[float] = []
    for index in range(len(base_ee)):
        predicted = (
            invert_transform(transform_base_camera)
            @ base_ee[index]
            @ transform_ee_board
        )
        delta = invert_transform(camera_board[index]) @ predicted
        translation_errors.append(float(np.linalg.norm(delta[:3, 3])))
        rotation_errors.append(rotation_angle_deg(delta[:3, :3]))

    return HandEyeResult(
        transform_base_camera=transform_base_camera,
        transform_ee_board=transform_ee_board,
        translation_errors_m=np.asarray(translation_errors),
        rotation_errors_deg=np.asarray(rotation_errors),
        rotation_excitation_deg=np.asarray(excitation),
    )
