# semg_franka_sim

ROS2 Humble-targeted JSONL replay/tail and guarded trajectory-command interface. This package is **not a complete Franka/Gazebo simulator** and does not spawn a robot/world/controller. The actual Ubuntu configuration used in the comparison video is not bundled.

Copy this directory into your ROS2 workspace `src`, install dependencies via rosdep, and build with `colcon build --packages-select semg_franka_sim`. Launch against an existing simulation providing a progressing `/clock`:

```bash
ros2 launch semg_franka_sim pipeline.launch.py input_file:=/absolute/path/to/bridge.jsonl
```

Default behavior is read-only. `config/mapping.yaml` is intentionally blank and disabled; never guess robot axes, zero positions or joint limits. `enable_command=false` by default. Even after explicitly opting in, mapping, calibration, source timing, source age, live joint state and clock checks must pass.

The input file is the realtime bridge's raw JSONL schema. Processed offline `all_actions.json`, arbitrary CSV and MP4 files are not accepted substitutes. No actual recordings are bundled.

Without ROS, pure processing tests and the read-only auditor can run:

```text
python -m pytest -q tests
python -m semg_franka_sim.offline --input /path/to/bridge.jsonl
```

Run these from this package directory. See the repository's `docs/REPRODUCTION_ZH.md` for full boundaries. Historical `LOG_REVIEW.md` describes earlier diagnostics, not a fresh evaluation of the demo. Not certified for real hardware.
