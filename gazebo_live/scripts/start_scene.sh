#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
ros2 pkg prefix franka_description >/dev/null
ros2 pkg prefix my_robot_description >/dev/null
profile=${PROFILE:-gazebo_video}
if [[ "$profile" != gazebo_video && "$profile" != fr3_j4_j6 ]]; then echo 'Unknown PROFILE' >&2; exit 1; fi
gui=${GAZEBO_GUI:-true}
gui_config=${GAZEBO_GUI_CONFIG:-}
if [[ "$gui" == true && -z "$gui_config" ]]; then
  default_gui_config="$HOME/.ignition/gazebo/6/gui.config"
  if [[ ! -r "$default_gui_config" ]]; then
    default_gui_config=/usr/share/ignition/ignition-gazebo6/gui/gui.config
  fi
  if [[ -r "$default_gui_config" ]]; then
    mkdir -p "$ROOT/.cache"
    gui_config="$ROOT/.cache/gazebo_side_view.config"
    # Keep the usual Gazebo tools and side panels, with the recording view.
    sed -e 's|<camera_pose>[^<]*</camera_pose>|<camera_pose>-0.13 1.88 1.30 0 0.055 -1.5707963267948966</camera_pose>|' \
        -e '1,/<\/window>/s|<height>[0-9][0-9]*</height>|<height>700</height>|' \
        "$default_gui_config" > "$gui_config"
  fi
fi
exec ros2 launch semg_gazebo_realtime realtime.launch.py start_scene:=true start_bridge:=false enable_commands:=false \
  "gui:=$gui" "gui_config:=$gui_config" \
  "mapping_file:=$ROOT/src/semg_gazebo_realtime/config/${profile}_mapping.json"
