#!/usr/bin/env bash
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -f /opt/ros/humble/setup.bash ]]; then echo 'ROS2 Humble is missing.' >&2; return 1; fi
source /opt/ros/humble/setup.bash
if [[ -z "${GAZEBO_UNDERLAY:-}" && -f "$ROOT/../../install/setup.bash" ]]; then
  GAZEBO_UNDERLAY=$(realpath "$ROOT/../../install/setup.bash")
fi
if [[ -n "${GAZEBO_UNDERLAY:-}" ]]; then
  source "$GAZEBO_UNDERLAY" || return 1
fi
if [[ -f "$ROOT/install/setup.bash" ]]; then source "$ROOT/install/setup.bash"; fi
# Isolated ROS graph for simulation. Start BOTH Gazebo and bridge with this script.
export ROS_DOMAIN_ID=${SEMG_ROS_DOMAIN_ID:-77}
export ROS_LOCALHOST_ONLY=1
export IGN_PARTITION=${IGN_PARTITION:-semg_gazebo_realtime_${USER:-local}}
