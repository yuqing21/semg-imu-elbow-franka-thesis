#!/usr/bin/env bash
set -e
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONUTF8=1
export PYTHONPATH="$ROOT/camera_support${PYTHONPATH:+:$PYTHONPATH}"
camera_python="$ROOT/.venv/bin/python"
if [[ -f "$ROOT/.venv-camera/.cuda-ready" ]]; then
  camera_python="$ROOT/.venv-camera/bin/python"
fi
exec "$camera_python" "$ROOT/scripts/check_camera.py" "$@"
