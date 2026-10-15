"""独立预览纯MediaPipe＋RealSense深度的右肩、右肘、右腕关节点。"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

from .camera import DepthAngleWorker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "cali" / "models" / "pose_landmarker_full.task"
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "multimodal_dataset_recorder" / "results" / "mediapipe_preview"
)


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _default_output() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_ROOT / f"mediapipe_joints_{stamp}.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="纯MediaPipe肩肘腕RGB-D关节点预览")
    parser.add_argument("--camera-serial")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    _configure_console_encoding()
    args = build_parser().parse_args()
    if not args.pose_model.is_file():
        raise SystemExit(f"MediaPipe模型不存在：{args.pose_model}")
    output = (args.output or _default_output()).resolve()
    worker = DepthAngleWorker(
        output,
        0.0,
        args.pose_model,
        args.fps,
        args.camera_serial,
        show_preview=True,
    )
    try:
        worker.start()
        if not worker.ready_event.wait(20.0) or worker.failure is not None:
            raise RuntimeError(f"相机启动失败：{worker.failure or '20秒内未就绪'}")
        print("纯MediaPipe预览已打开；拉远后确保右肩、肘、腕完整可见。")
        input("保持右臂自然下垂、肘伸直，准备好后按 Enter 开始3秒置零：")
        worker.request_zero_calibration()
        for count in (3, 2, 1):
            print(f"{count}...")
            time.sleep(1.0)
        if not worker.zero_ready_event.wait(3.0) or worker.failure is not None:
            raise RuntimeError(
                f"相机置零失败：{worker.failure or '3秒内未完成有效零位采集'}"
            )
        # 置零完成后才开始写CSV；绿线和三点全部来自MediaPipe，蓝点不参与。
        worker.begin(time.monotonic())
        print(
            "置零完成，开始记录DELTA肩肘角："
            f"绝对零位肩={worker.baseline_shoulder_deg:.1f}°，"
            f"肘={worker.baseline_elbow_deg:.1f}°。"
        )
        input("观察完成后回到终端按 Enter 退出：")
        return 0
    except KeyboardInterrupt:
        print("预览已停止。")
        return 130
    except (RuntimeError, OSError) as error:
        print(f"错误：{error}")
        return 1
    finally:
        worker.stop()
        worker.join(timeout=10.0)
        if worker.summary.total_frames:
            print(
                f"保存：{output}；帧率{worker.summary.observed_rate_hz:.1f}Hz，"
                f"有效率{worker.summary.valid_ratio:.1%}"
            )


if __name__ == "__main__":
    raise SystemExit(main())
