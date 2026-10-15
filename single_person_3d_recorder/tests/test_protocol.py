from single_person_3d_recorder.protocol import ACTIONS, repetition_steps, total_repetitions
from single_person_3d_recorder.acquisition_contract import IMU, RED_MARKERS


def test_protocol_has_required_3d_actions() -> None:
    assert [action.key for action in ACTIONS] == [
        "shoulder_flexion",
        "elbow_flexion_down",
        "elbow_flexion_front",
        "shoulder_elbow_combined",
        "shoulder_abduction",
        "horizontal_sweep",
        "diagonal_reach",
        "tilted_ellipse",
        "elbow_flexion_abducted",
    ]


def test_repetition_timing_and_total() -> None:
    steps = repetition_steps(3, 2, 3, 2)
    assert [step.key for step in steps] == ["move", "hold", "return", "rest"]
    assert sum(step.duration_s for step in steps) == 10
    assert total_repetitions(len(ACTIONS), 3, 10) == 270


def test_requested_repetition_is_five_seconds() -> None:
    steps = repetition_steps(2.0, 0.5, 2.0, 0.5)
    assert sum(step.duration_s for step in steps) == 5.0


def test_acquisition_contract_uses_existing_red_marker_and_quaternion_implementations() -> None:
    assert RED_MARKERS.click_order == ("shoulder", "elbow", "wrist")
    assert RED_MARKERS.uses_mediapipe is False
    assert RED_MARKERS.predicted_marker_is_valid_ground_truth is False
    assert RED_MARKERS.worker.endswith("RedMarkerDepthAngleWorker")
    assert RED_MARKERS.tracker.endswith("ManualFlowKalmanTracker")
    assert IMU.imu1_role == "forearm"
    assert IMU.imu2_role == "upper_arm"
    assert IMU.orientation_source == "direct_device_quaternion_register_0x51_wxyz"
    assert IMU.uses_euler_subtraction is False
