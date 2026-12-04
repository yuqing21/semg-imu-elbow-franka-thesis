#!/usr/bin/env bash
set -e
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo 'Run bash scripts/setup.sh first (it also installs camera Python dependencies).' >&2
  exit 1
fi
# Keep torchvision on the same CPU/CUDA build family as the existing torch.
if "$ROOT/.venv/bin/python" -c 'import torch,sys; sys.exit(0 if torch.version.cuda is None else 1)'; then
  "$ROOT/.venv/bin/python" -m pip install 'torchvision==0.23.0' --index-url https://download.pytorch.org/whl/cpu
fi
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/input_app/requirements-camera.txt"
echo 'Camera Python dependencies installed. RealSense USB permissions/SDK drivers must also be configured on Ubuntu.'
echo 'See 03_深度相机与90度标定.md. Then run bash scripts/check_camera.sh.'
