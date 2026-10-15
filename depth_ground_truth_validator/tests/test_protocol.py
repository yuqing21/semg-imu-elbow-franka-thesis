from depth_ground_truth_validator.protocol import ACTIONS, phase_text


def test_protocol_contains_eight_unique_actions() -> None:
    assert len(ACTIONS) == 8
    assert len({action.key for action in ACTIONS}) == 8


def test_cycle_phases() -> None:
    assert phase_text(0.1, 5.0) == "去程"
    assert phase_text(2.2, 5.0) == "到位保持"
    assert phase_text(3.0, 5.0) == "返回"
    assert phase_text(4.8, 5.0) == "原位保持"

