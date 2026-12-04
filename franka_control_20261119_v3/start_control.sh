#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
# Enables confirmation prompts, NOT automatic movement; configuration checks remain.
exec python3 workflow.py --allow-motion
