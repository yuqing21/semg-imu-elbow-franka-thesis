#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/humble/setup.bash
source install/setup.bash
export __GLX_VENDOR_LIBRARY_NAME=mesa
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export LIBGL_ALWAYS_SOFTWARE=1
export QT_XCB_GL_INTEGRATION=xcb_glx
trajectory_file="${1:-$PWD/src/gazebo_arm_demo_player/trajectories/elbow/quzhou_01.json}"
exec ros2 launch gazebo_arm_demo_player gazebo_arm_demo_player.launch.py \
  gui:=true "trajectory_file:=$trajectory_file"
