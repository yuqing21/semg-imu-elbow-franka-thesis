# Legacy reusable training framework

This component preserves the earlier `bishe_ai` framework, source scripts, configurations, tests and public-data baseline code. **The current four-channel thesis model is in `../model_training/`, not here.** Earlier configurations may describe broader sensor layouts or other architectures; they are archival capabilities, not the final deployment specification.

No public/private dataset, trained checkpoint, result cache or environment is included. Public-data experiments must keep subject-independent splits and train-only normalization; their results cannot substitute for self-recorded final-model results.

Use the component's `pyproject.toml` and requirements to prepare an environment. `src/bishe_ai/` contains reusable implementations; `scripts/` contains entry points; `BaselineTest_Mocap/` is public-data exploration. Download sources and permissions must be checked before obtaining any dataset. Historical scripts may require adapting local data paths.
