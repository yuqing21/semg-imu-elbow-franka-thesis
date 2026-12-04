"""Run independent application test suites without hardware or module-name collisions."""
import ast
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUITES = [
    ("realtime_device_package", ["tests"]),
    ("franka_control_20261119_v3", ["test_planner.py", "test_new_mapping.py", "test_endpoint_demo.py", "test_workflow.py"]),
    ("franka_live_20261120", sorted(p.name for p in (ROOT / "franka_live_20261120").glob("test_*.py") if p.name != "test_single_viewer.py")),
    ("gazebo_live/src/semg_gazebo_realtime", ["tests"]),
    ("arm_motion_analysis", ["test_analysis.py"]),
    ("imu_quaternion_reader", ["tests"]),
    ("recording_preflight_check", ["tests"]),
]
# Repeated Tcl interpreter teardown is unreliable on some Windows Python builds.
# Isolate these UI tests, keeping their sensor/network mocks unchanged.
for node in ast.walk(ast.parse((ROOT / 'franka_live_20261120/test_single_viewer.py').read_text(encoding='utf-8'))):
    if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'):
        SUITES.append(('franka_live_20261120', [f'test_single_viewer.py::SingleViewerTests::{node.name}']))

def main():
    failures = []
    for folder, paths in SUITES:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / folder), str(ROOT / "NNtrain/src")])
        env["PYTHONIOENCODING"] = "utf-8"
        print(f"\n--- {folder} ---", flush=True)
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", *paths], cwd=ROOT / folder, env=env)
        if result.returncode:
            failures.append(folder)
    if failures:
        print("Failed suites:", ", ".join(failures))
        return 1
    print("All selected offline suites passed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
