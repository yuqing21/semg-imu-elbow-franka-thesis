"""Run the explicitly scoped core suite, not the entire legacy regression suite."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = [
    'realtime_device_package/tests/test_angle_filter.py',
    'realtime_device_package/tests/test_arm_geometry.py',
    'realtime_device_package/tests/test_control_target.py',
    'realtime_device_package/tests/test_elbow_calibration.py',
    'realtime_device_package/tests/test_dynamic_reference.py',
    'realtime_device_package/tests/test_ground_truth.py',
    'realtime_device_package/tests/test_session_log.py',
    'semg_franka_sim/tests/test_processing.py',
]

if __name__ == '__main__':
    raise SystemExit(subprocess.call([sys.executable, '-m', 'pytest', '-q', *TESTS], cwd=ROOT))
