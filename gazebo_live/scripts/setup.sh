#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
cd "$ROOT"
/usr/bin/python3 -m venv .venv
if [[ "${INSTALL_CUDA_TORCH:-0}" == 1 ]]; then
  .venv/bin/python -m pip install -r input_app/requirements.txt
else
  .venv/bin/python -m pip install 'torch==2.8.0' 'torchvision==0.23.0' --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/python -m pip install -r input_app/requirements.txt
fi
bash "$ROOT/scripts/setup_camera.sh"
colcon --log-base "$ROOT/log" build --base-paths "$ROOT/src" --packages-select semg_gazebo_realtime \
  --build-base "$ROOT/build" --install-base "$ROOT/install" --symlink-install
echo 'Build complete. Use separate terminals for scene, bridge, input GUI.'
