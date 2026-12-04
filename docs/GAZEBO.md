# Gazebo replay and live input

The live deployment targets Ubuntu 22.04, ROS 2 Humble and Gazebo Sim Fortress. `gazebo_live/` contains the Linux input application, camera-support source, ROS package, mapping configuration and launch scripts captured with the November 25 experiment package. `gazebo_replay/` contains the earlier stored-trajectory playback tools. These are separate evaluations.

The FR3 description, meshes and custom Gazebo control plugin from the experiment machine are external dependencies. They are not bundled or claimed to be a complete one-command simulation distribution. The launch files show package/asset expectations. Set `GAZEBO_UNDERLAY` to the required workspace's `install/setup.bash`.

## Live path

Wearable input → 40 Hz alignment → observed-history model inference → selected shoulder/elbow angles → local UDP port 50150 → ROS 2 bridge → trajectory controller → joint feedback.

The default simulation mapping is shoulder to J2 (`π/2 − shoulder`) and elbow to J4. J1 stays at home in the planar mode. This scene uses a simulation-specific joint range and must not be used as a physical-FR3 configuration. The optional J4/J6 profile is also a simulation profile, not a substitute for the physical controller.

## Setup sequence

1. Supply trusted fusion weights and the licensed camera/pose assets in the paths used by `input_app/` and `camera_support/`.
2. Create `input_app/device_config.json` from its example, entering actual serial/BLE settings.
3. Review `scripts/setup.sh` and `setup_camera.sh` for dependencies and platform requirements. Build the ROS package with `colcon build` in the `gazebo_live` workspace.
4. Source ROS Humble and the required robot underlay. The scripts use an isolated simulation ROS domain and localhost-only communication.
5. Use separate terminals for `scripts/start_scene.sh`, `scripts/start_bridge.sh` and `scripts/start_input.sh`. Read these scripts before launching: the bridge script enables simulated commands.

`EXPERIMENT_MODE=single_elbow` and `shoulder_elbow` select different reference/output policies. `spatial_shoulder_elbow` is an exploratory mode retained for inspection; it is not the formal planar A04 result. Do not replace the thesis's planar A04 statistics with a spatial-log reconstruction video.

## Analysis scripts

`analysis/gazebo/analyze_trials.py` and `make_figures.py` expect the original evidence-package layout and owner-supplied source rows. Their directory contract is retained in the scripts; raw recordings are excluded from GitHub. Aggregate results and definitions are documented in RESULTS. The included demos are excerpts and never define the scoring interval.
