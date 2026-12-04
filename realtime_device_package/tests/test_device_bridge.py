from argparse import Namespace
import json
import math
from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from device_bridge import FEATURES, load_device_config, make_record


def test_example_config_matches_the_trained_input_contract(tmp_path) -> None:
    config = json.loads((PACKAGE_ROOT / "device_config.example.json").read_text())
    # Published template deliberately omits the owner's device identifier.
    config['upper_arm_imu']['ble_address'] = '00:00:00:00:00:00'
    configured = tmp_path / 'device_config.json'
    configured.write_text(json.dumps(config))
    config = load_device_config(configured)
    assert config["emg"]["source_is_envelope"] is True
    assert config["upper_arm_imu"]["role"] == "IMU2 upper arm"
    assert config["upper_arm_imu"]["accelerometer_unit"] == "m/s^2"
    assert config["upper_arm_imu"]["gyroscope_unit"] == "deg/s"
    assert tuple(config["emg"]["channel_map"]) == (
        "emg_1_chest",
        "emg_2_middle_deltoid",
        "emg_4_triceps",
        "emg_6_anterior_deltoid",
    )


def test_invalid_sensor_values_are_logged_as_legal_json_nulls() -> None:
    args = Namespace(action_name="test")
    values = [math.nan] + [0.0] * (len(FEATURES) - 1)
    record = make_record(
        args, "LIVE", 0, 1.0, values, False,
        {"timestamp_s": 1.0, "valid": False, "reason": "missing_or_stale_input"},
    )
    encoded = json.dumps(record, allow_nan=False)
    assert '"emg_1": null' in encoded
