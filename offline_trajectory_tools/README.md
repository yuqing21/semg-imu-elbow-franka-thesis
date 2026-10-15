# Historical offline trajectory export tools

`build_package.py` and `inspect_package.py` are preserved from the Windows offline export workflow. No source logs, extracted personal segments or real trajectories are included. The existing `joint_mapping.json` remains disabled; check every field before simulation.

These scripts retain assumptions about original log layouts and selected motion segments. Inspect their source before adapting to another recording. They are not an automatic arbitrary-motion segmenter, a ROS2 node or a verified reconstruction of the video-side Ubuntu playback program.

Output JSON/CSV from this exporter is not the raw JSONL schema consumed by `semg_franka_sim`. An explicit, verified playback adapter and actual robot mapping are required. Interpolation/rate limiting modifies playback targets and must not be described as additional measured data or proof of angle accuracy.
