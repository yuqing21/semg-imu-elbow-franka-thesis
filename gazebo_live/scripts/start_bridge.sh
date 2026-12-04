#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
cd "$ROOT"
mkdir -p logs
profile=${PROFILE:-gazebo_video}
if [[ "$profile" != gazebo_video && "$profile" != fr3_j4_j6 ]]; then echo 'Unknown PROFILE' >&2; exit 1; fi
stamp=$(date -u +%Y%m%d_%H%M%S)_$$
# The scene script disables its bridge; this is the sole UDP listener.
exec ros2 run semg_gazebo_realtime bridge --ros-args -p use_sim_time:=true \
  -p "mapping_file:=$ROOT/src/semg_gazebo_realtime/config/${profile}_mapping.json" \
  -p enable_commands:=true -p "elbow_source:=${ELBOW_SOURCE:-mapped}" \
  -p "experiment_mode:=${EXPERIMENT_MODE:-shoulder_elbow}" \
  -p "max_age_s:=${MAX_AGE_S:-0.5}" \
  -p "command_topic:=${COMMAND_TOPIC:-/joint_trajectory_controller/joint_trajectory}" \
  -p "allow_demo:=${ALLOW_DEMO:-false}" -p "allow_replay:=${ALLOW_REPLAY:-false}" \
  -p "audit_file:=$ROOT/logs/ros_live_${stamp}.jsonl"
