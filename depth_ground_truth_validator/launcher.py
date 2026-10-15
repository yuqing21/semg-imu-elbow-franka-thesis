from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


if getattr(sys, "frozen", False):
    project_root = Path(sys.executable).resolve().parents[2]
    pythonw = project_root / "NNtrain" / ".venv" / "Scripts" / "pythonw.exe"
    config = Path(sys.executable).resolve().with_name("config.yaml")
    if not pythonw.is_file():
        raise RuntimeError(f"找不到项目Python环境：{pythonw}")
    environment = os.environ.copy()
    environment["YOLO_CONFIG_DIR"] = str(project_root / "Ultralytics")
    subprocess.Popen(
        [
            str(pythonw), "-m", "depth_ground_truth_validator.app",
            "--config", str(config),
        ],
        cwd=str(project_root),
        env=environment,
    )
    raise SystemExit(0)

from depth_ground_truth_validator.app import main


if __name__ == "__main__":
    raise SystemExit(main())

