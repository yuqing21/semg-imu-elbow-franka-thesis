#!/usr/bin/env bash
set -e
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONUTF8=1
cd "$ROOT/input_app"
exec "$ROOT/.venv/bin/python" linux_viewer.py
