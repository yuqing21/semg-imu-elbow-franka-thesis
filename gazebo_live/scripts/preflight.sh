#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
printf 'ROS_DISTRO=%s ROS_DOMAIN_ID=%s\n' "$ROS_DISTRO" "$ROS_DOMAIN_ID"
for pkg in semg_gazebo_realtime franka_description my_robot_description ros_gz_sim ros_gz_bridge controller_manager; do
  ros2 pkg prefix "$pkg" || { echo "Missing $pkg: source original Gazebo workspace install/setup.bash via GAZEBO_UNDERLAY." >&2; exit 1; }
done
"$ROOT/.venv/bin/python" -c 'import torch,numpy,bleak,serial,tkinter; print("torch",torch.__version__,"cuda available",torch.cuda.is_available())'
"$ROOT/.venv/bin/python" -m serial.tools.list_ports
bluetoothctl show
echo 'No hardware or simulation controller was opened by this check.'
echo 'Camera: run bash scripts/check_camera.sh, then --capture if needed (do not run concurrently with the GUI).'
