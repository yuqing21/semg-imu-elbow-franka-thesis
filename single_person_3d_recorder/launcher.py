from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _launch_from_project_environment() -> int:
    """Start the real app in NNtrain's interpreter, outside PyInstaller DLLs."""
    project_root = Path(sys.executable).resolve().parents[2]
    pythonw = project_root / "NNtrain" / ".venv" / "Scripts" / "pythonw.exe"
    config = Path(sys.executable).resolve().parent / "config.yaml"
    if not pythonw.is_file():
        raise FileNotFoundError(f"找不到NNtrain环境：{pythonw}")
    environment = os.environ.copy()
    environment["YOLO_CONFIG_DIR"] = str(project_root / "Ultralytics")
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [
            str(pythonw), "-m", "single_person_3d_recorder.app",
            "--config", str(config), *sys.argv[1:],
        ],
        cwd=str(project_root),
        env=environment,
        creationflags=creation_flags,
    )
    return 0


if getattr(sys, "frozen", False):
    if __name__ == "__main__":
        raise SystemExit(_launch_from_project_environment())
else:
    # Dynamic import keeps the frozen launcher independent from the heavy
    # camera/ML DLL set.  Source-mode execution still behaves normally.
    from importlib import import_module

    if __name__ == "__main__":
        raise SystemExit(import_module("single_person_3d_recorder.app").main())
