# Release validation — 4 December 2026

The curated export is separate from the experiment workspace. Experiment data and execution snapshots were not edited.

- `scripts/verify_release.py`: Python syntax, JSON, local documentation links and artifact-size checks.
- `scripts/check_core.py`: acquisition/inference processing, planner, sender/receiver gates, mocked UI, Gazebo mapping, camera pairing and IMU protocol tests. UI tests mock sensors and networking; they require Tk and a desktop display. The single-elbow UI cases use separate processes to avoid repeated Tcl teardown issues on Windows.
- `model_training/training/src/train_newdata.py --check`: selected-input isolation, six-feature IMU branch, padding invariance and finite backward pass.

Packaging changes include removal of local paths/addresses, a blank Bluetooth template, restoration of the ROS ament resource marker, and test fixtures independent of private session logs. Two stale tests were updated to match existing short-gap interpolation and duplicate-ACK semantics; long-gap reset and stale new-command rejection are still checked. No model or robot-control algorithm was changed for this export.

All 225 selected Python tests and the model check passed using the existing project Python 3.12 environment on Windows. The ROS 2/Gazebo environment and C++/libfranka binaries were not rebuilt or executed here. This source release does not independently reproduce recorded experiment metrics without the separately retained datasets, weights and logs.
