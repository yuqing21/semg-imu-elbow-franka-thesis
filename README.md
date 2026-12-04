# Wearable elbow estimation and Franka FR3 control

Four proximal **sEMG envelopes + one upper-arm IMU** estimate continuous elbow flexion while leaving the forearm uninstrumented. A PyTorch temporal fusion model feeds a live visualization application, a ROS 2 / Gazebo bridge, and a separate C++ controller for buffered execution on a physical Franka Research 3.

MSc Robotics project, **Yuqing Liu, University of Twente, 2026**.

## Demonstrations

| Stored-trajectory replay | Live wearable input in Gazebo | Physical FR3 buffered execution |
|---|---|---|
| ![Stored replay](media/replay.gif) | ![Live Gazebo](media/live_gazebo.gif) | ![Physical buffered execution](media/physical_fr3.gif) |
| [Video](media/replay.mp4) | [Video](media/live_gazebo.mp4) | [Video](media/physical_fr3.mp4) |

These excerpts come from the thesis-defence media. Physical playback preserves the delay between the operator and the queued robot motion. [Clip provenance and interpretation](docs/MEDIA.md).

## System

```mermaid
flowchart LR
  S[4-channel sEMG + upper-arm IMU] --> P[Alignment and quality checks]
  P --> N[Temporal fusion model]
  D[Fixed RGB-D camera] -. training labels .-> N
  N --> O[Selected shoulder / elbow outputs]
  O --> G[Local UDP / ROS 2 / Gazebo J2 and J4]
  O --> T[UDP over Tailscale]
  T --> H[Herbert: packet checks and trajectory buffer]
  H --> C[Local C++ control / FR3 J4 and J6]
  D -. evaluation reference .-> E[Separate estimation and execution metrics]
  G --> E
  C --> E
```

The network combines learnable activation states, multiscale temporal convolutions, reciprocal lag-restricted cross-attention, feature-wise gating, and a three-layer Transformer. The final fusion model has **780,436 parameters**. Shoulder/elbow and auxiliary wrist-coordinate heads share the representation. Robot control uses the declared shoulder/elbow outputs; it does not use auxiliary XYZ for Cartesian control.

## Results

| Evaluation | Result | Comparison |
|---|---|---|
| Complete-trial validation | **3.60°** fusion / 4.03° IMU / 14.77° sEMG | Elbow MAE, 216 validation trials from participants also represented in training |
| Matched context, 41,542 frames | 3.60° complete-trial / 9.70° observed-history | Same checkpoint, references and scored frames |
| Stored Gazebo replay | 10 completed replays, two action categories | Camera–robot shoulder/elbow MAE: 5.10° / 12.63° |
| Live Gazebo, A01–A04 | 1.46–2.98° | Robot elbow feedback versus rate-limited bridge target |
| Live Gazebo, A01–A03 | 7.77° / 10.50° / 16.93° | Full-interval robot elbow versus camera reference |
| Physical FR3, S01–S03 | 2.65° / 2.96° / 3.00° | Robot elbow versus buffered goal |
| Physical output/reference agreement | 8.88° / 7.01° / 7.44° | Selected output versus each set's camera-reference convention |

The study collected **1,080 trials from four participants and nine motions**, using 864 training and 216 validation trials. Validation also selected the checkpoint. Complete-trial attention can access future samples. Observed-history deployment restricts the available input but does not retrain the network causally. Physical experiments demonstrate online acquisition and transfer followed by buffered execution, rather than simultaneous human–robot tracking. Active-flexion camera disagreement is larger than full-interval averages. [Evaluation definitions](docs/RESULTS.md).

## Repository map

| Directory | Role |
|---|---|
| `model_training/` | Final four-channel training pipeline, modality controls, runtime definitions and aggregate configuration/metrics |
| `realtime_device_package/` | Windows wearable inference, reference handling, filtering, display and logging |
| `multimodal_dataset_recorder/`, `single_person_3d_recorder/`, `semg_imu_recorder/` | Acquisition, recorded-trial packaging and reference capture |
| `imu_quaternion_reader/`, `depth_ground_truth_validator/`, `recording_preflight_check/` | Device protocol and acquisition QC |
| `gazebo_live/` | Linux inference interface, local UDP bridge, mapping, ROS 2 launch and tests |
| `gazebo_replay/` | Stored-trajectory simulation launch, replay and comparison tools |
| `franka_live_20261120/` | Windows sender, Herbert receiver, C++ trajectory queue/controller and offline tests |
| `franka_control_20261119_v3/` | Seven-joint homing/planning dependency used by the physical launcher |
| `arm_motion_analysis/`, `analysis/` | Reference pairing and experiment-analysis scripts |
| `NNtrain/src/`, `cali/src/` | Supporting first-party libraries required by acquisition code |

Historical path names remain where imports depend on them. Old standalone experiments, duplicate release bundles, executables, caches, datasets and checkpoints are excluded from this release. The necessary final-model import graph and the separate Linux/Windows deployment variants are retained.

## Start here

1. [Install, data contracts and offline checks](docs/SETUP.md)
2. [Herbert control architecture and operation](docs/HERBERT.md)
3. [Gazebo setup and mappings](docs/GAZEBO.md)
4. [Results and experiment definitions](docs/RESULTS.md)
5. [Release validation](docs/VALIDATION.md)
6. [中文项目导读](docs/README_ZH.md)

```bash
python scripts/verify_release.py
python scripts/check_core.py
python model_training/training/src/train_newdata.py --check
```

These checks do not start a robot or sensor. Supply dependencies first as described in SETUP. Data, trained weights, exact host configuration and external Gazebo robot assets are not included. Hardware entry points retain explicit execution gates. In this export, former Tailscale addresses are replaced with loopback defaults and Bluetooth identifiers are blank.

## Source and dependencies

This is a curated research-code release, updated 4 December 2026. Working experiment archives remain outside this repository. No new blanket open-source license is granted; existing component notices apply. External libraries, robot assets and model weights must be obtained from their maintainers. See [third-party notices](docs/THIRD_PARTY_NOTICES.md).
