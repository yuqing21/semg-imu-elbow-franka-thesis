from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def main() -> int:
    """Interactive-desktop launcher for the guarded formal follow experiment."""
    project_root = Path(__file__).resolve().parents[3]
    os.chdir(project_root)
    session_root = (
        project_root / "outputs" / "follow_sessions" / time.strftime("session_%Y%m%d_%H%M%S")
    )
    sys.argv = [
        "msc-follow-experiment",
        "--record-root", str(session_root),
        "--status-file", str(session_root / "status.json"),
        "--points-file", str(session_root / "wrist_points.json"),
        "--maximum-points", "1000",
        "--execute-follow",
        "--confirm", "ENABLE_CARTESIAN_FOLLOW",
        "--follow-standoff-m", "0.15",
        "--follow-max-speed-m-s", "0.03",
    ]
    from msc_cali.cli.pose_depth_live import main as pose_depth_main

    return pose_depth_main()


if __name__ == "__main__":
    raise SystemExit(main())
