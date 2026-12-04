# Physical FR3 and Herbert

Herbert is the robot-side control computer. The inference PC handles the wearable devices, model, selected-angle policy and outgoing UDP packets. Tailscale provides the network between the two machines. Herbert checks packets and drives a local buffered controller; network receive code does not execute in the nominal 1 kHz control callback.

| File | Responsibility |
|---|---|
| `franka_live_20261120/windows_viewer.py` | Acquisition/inference UI, preparation and session controls |
| `network_sender.py`, `protocol.py` | Session, sequence, challenge/response and frame metadata |
| `receiver.py` | Peer validation, freshness/lease checks, local forwarding and feedback |
| `run_realtime.py` | Explicit launch, homing checks, child-process lifecycle and logs |
| `live_follow.cpp` | Local FR3 callback, measured/desired state, limits and stop/completion state machine |
| `trajectory_queue.h`, `increment_filter.h`, `cycle_health.h` | Ordered source playback, hysteresis and control-cycle checks |
| `franka_control_20261119_v3/workflow.py`, `planner.py`, `replay.cpp` | Homing/planning dependency |

Shoulder increment maps to J4 and elbow increment to J6. Isolated-elbow mode fixes J4; the other five joints keep their reference. The recorded reference used J4 = −170° and J6 = 170°. The published pose is an experiment reference, not a universally safe home pose. Motion limits are 0.1 rad/s, 0.25 rad/s² and 1 rad/s³. The queue retains the input order and may finish after the operator stops moving. Normal completion drains the queue and executes a separately identified terminal reference waypoint. Emergency/invalid-input stops do not imply successful completion.

## Build and inspect without motion

Install the matching libfranka version separately. The experiment used an isolated 0.13.3 installation rather than replacing a system ROS installation. From each C++ component directory:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFranka_DIR=/path/to/libfranka/lib/cmake/Franka
cmake --build build -j2
```

For the follower:

```bash
./build/live_follow --self-test
python run_realtime.py
```

The Python launcher without `--execute` prints a summary and does not connect to the robot. `robot_state_once.cpp` is included with the homing component as the read-only helper dependency; compile it against the same libfranka and configure its path.

## Deployment configuration

The export deliberately defaults network endpoints to loopback. Configure your own peer/bind addresses consistently in the sender, receiver and launcher's port check before deployment. `/opt/semg-fr3` replaces the original workstation root; adjust helper paths, isolated library location, robot IP and available CPU affinity. Do not use the removed author's addresses. Keep execution gates, packet checks, limits and stop behavior intact.

## Recorded operating sequence

1. Check the robot environment, seven-joint reference path, connection and Execution/FCI readiness locally.
2. Prepare the inference application. In combined-motion mode, record the current hanging-arm IMU/model baseline, with gain one. Isolated-elbow calibration is a separate declared policy.
3. Start the explicitly confirmed Herbert session. It homes/verifies the robot and waits for valid near-neutral input before following.
4. Record the movement while both source and controller logs run.
5. Request normal finish to drain the queue and return to the reference, or request stop to cancel motion. Inspect terminal status and logs.

The command-line options are visible through `python run_realtime.py --help`; real execution requires both `--execute` and `--onsite-confirmed`. Those switches must be backed by local operator checks. This release work did not connect to a robot.

## Version interpretation

The source is a curated development snapshot. The reported S01–S03 experiments use the archived session configurations, including different freshness settings (250 ms in S01/S02, 500 ms in S03). Current defaults must not be retroactively substituted into those results. Early `cali/herbert_ws` TCP preview code is not part of this final UDP control chain and is omitted. Nominal 1 kHz denotes local control, not inference frequency or network latency.
