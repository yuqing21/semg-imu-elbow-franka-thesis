# Setup and reproduction

## What is included

Source code, tests, configuration templates, aggregate final-model metrics and three short demonstration excerpts. This is not a dataset/checkpoint distribution or an offline installer. Python 3.12 was used in the working project. Use a project environment; do not install into system Python.

```bash
python -m venv .venv
# Activate .venv for your operating system, then:
python -m pip install -r model_training/requirements-training.txt
python -m pip install -r realtime_device_package/requirements.txt
python -m pip install pytest PyYAML
```

Hardware/reference modules additionally need serial/BLE, OpenCV, RealSense and a supported pose backend. Dependencies are declared in component requirements and `cali/pyproject.toml`. Camera and pose-model availability depends on the platform. Obtain pose weights separately under their license.

## Model and data

`model_training/training/src/train_newdata.py` defines `WholeTrial`; `train_newdata_modalities.py` supplies the modality experiment. Earlier modules in this directory remain because the final entry points import their model and preparation helpers. They are implementation dependencies, not alternative final results.

Input columns, in order: `emg_1`, `emg_2`, `emg_4`, `emg_6`, then upper-arm `acc_{x,y,z}_m_s2_2` and `gyro_{x,y,z}_deg_s_2`. The aligned grid is 40 Hz. Device input uses envelopes, not raw high-rate EMG waveforms. The `_2` suffix identifies the retained upper-arm stream in the original acquisition schema.

Targets contain shoulder and elbow angles, wrist-minus-shoulder camera XYZ and their velocities. Use complete trials and fit normalization on training frames only. The reported split is within the four recorded participants, not leave-one-person-out. Preparation scripts contain the original package schema and expect owner-supplied data at their declared paths. Do not treat the small example configs as actual training data.

`weights/{fusion,imu_only,semg_only}/config.json` and `metrics.json` are aggregate records. Trusted `model.pt` files are required separately in each deployment's corresponding `weights/<modality>/` directory. PyTorch deserialization in the research runtime uses `weights_only=False`; never load an untrusted checkpoint.

## Windows acquisition and inference

Copy `realtime_device_package/device_config.example.json` to `device_config.json`, enter the actual serial port and Bluetooth identifier, and install device dependencies. Use the actual model's feature order. After supplying weights:

```bash
python realtime_device_package/realtime_viewer.py
```

The viewer requires connected devices for a real recording. Some packaged-executable helper paths refer to the original `NNtrain/.venv` convention; direct source execution uses the activated Python environment. No executable bundle is published.

For standalone inference, inspect `model_training/predict.py` and `model_training/stream.py`. `realtime_device_package/runtime/decoder.py` separately implements observed-history inference, warmup and invalid-input handling.

## Tests

`python scripts/check_core.py` runs numerical/processing tests in isolated subprocesses so generic module names from separate applications do not collide. Tests use synthetic inputs and do not connect to physical hardware. The final-model `--check` exercises forward/backward passes, selected channels and padding invariance without a dataset.

See GAZEBO and HERBERT for deployment-specific requirements. Robot operation requires local setup and inspection; changing a config or passing a command-line flag does not validate the physical workspace.
