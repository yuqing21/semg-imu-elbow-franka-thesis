# Current four-channel model training snapshot

Main input: four sEMG channels CH1/CH2/CH4/CH6 and upper-arm IMU2 acc/gyro (10 features total). Main training entry point: `training/src/train_newdata.py`; modality controls: `train_newdata_modalities.py`.

All helper source modules are included because the final entry point imports earlier experiment definitions. Parent-class historical dimensions are overridden by the final `WholeTrial` class; inspect the final class and `--check` invariants, not only the base class.

`weights/*/config.json` and `metrics.json` are preserved aggregate experiment records. **No checkpoint or personal dataset is bundled.** Do not expect inference or retraining to work without your own trusted model/data.

See [Chinese reproduction guide](../docs/REPRODUCTION_ZH.md) for layout, commands, split limitations and offline/noncausal training context. This is not a subject-independent benchmark or a realtime accuracy claim.
