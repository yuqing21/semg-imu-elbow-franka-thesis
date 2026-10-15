"""Full-screen, one-key acceptance test for RealSense ground-truth quality."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import tkinter as tk
from typing import Any

from PIL import Image, ImageTk
import yaml

from multimodal_dataset_recorder.camera import DepthAngleWorker
from single_person_3d_recorder.depth_postprocess import interpolate_short_depth_gaps

from .analyze import analyze_session
from .protocol import ACTIONS, phase_text


BACKGROUND = "#101217"
PANEL = "#1b2029"
WHITE = "#f5f7fa"
MUTED = "#aeb7c6"
GREEN = "#50c878"
RED = "#ff5d5d"
YELLOW = "#f4b942"


class ValidatorApp:
    def __init__(self, root: tk.Tk, config: dict[str, Any]) -> None:
        self.root = root
        self.config = config
        self.state = "welcome"
        self.action_index = 0
        self.deadline = 0.0
        self.session_started = 0.0
        self.camera: DepthAngleWorker | None = None
        self.output_dir: Path | None = None
        self.segments: list[tuple[Any, float, float]] = []
        self.camera_photo: ImageTk.PhotoImage | None = None
        self.last_quality = "camera_not_started"
        self._build()
        self._show_welcome()
        self.root.after(50, self._tick)

    def _build(self) -> None:
        self.root.title("Depth Ground Truth Validator")
        self.root.configure(bg=BACKGROUND)
        self.root.attributes("-fullscreen", True)
        self.root.bind("<space>", self._space)
        self.root.bind("<Escape>", self._escape)
        self.root.bind("<F11>", lambda _event: self.root.attributes(
            "-fullscreen", not bool(self.root.attributes("-fullscreen"))))

        top = tk.Frame(self.root, bg=PANEL)
        top.pack(fill="x")
        self.camera_status = tk.Label(
            top, text="● 深度相机：未连接", bg=PANEL, fg=MUTED,
            font=("Microsoft YaHei UI", 20, "bold"), padx=26, pady=18,
        )
        self.camera_status.pack(side="left")
        self.quality = tk.Label(
            top, text="", bg=PANEL, fg=MUTED,
            font=("Microsoft YaHei UI", 16), padx=20,
        )
        self.quality.pack(side="right")

        body = tk.Frame(self.root, bg=BACKGROUND)
        body.pack(fill="both", expand=True, padx=30, pady=20)
        left = tk.Frame(body, bg=BACKGROUND)
        left.pack(side="left", fill="both", expand=True, padx=(10, 28))
        right = tk.Frame(body, bg=PANEL, bd=2, relief="solid")
        right.pack(side="right")

        self.eyebrow = tk.Label(left, bg=BACKGROUND, fg=YELLOW,
                                font=("Microsoft YaHei UI", 20, "bold"))
        self.eyebrow.pack(pady=(8, 12))
        self.title = tk.Label(left, bg=BACKGROUND, fg=WHITE,
                              font=("Microsoft YaHei UI", 38, "bold"),
                              wraplength=770, justify="center")
        self.title.pack(pady=(0, 18))
        self.instruction = tk.Label(left, bg=BACKGROUND, fg=WHITE,
                                    font=("Microsoft YaHei UI", 24),
                                    wraplength=770, justify="center")
        self.instruction.pack(pady=(0, 14))
        self.caution = tk.Label(left, bg=BACKGROUND, fg=MUTED,
                                font=("Microsoft YaHei UI", 17),
                                wraplength=770, justify="center")
        self.caution.pack(pady=(0, 10))
        self.timer = tk.Label(left, bg=BACKGROUND, fg=GREEN,
                              font=("Segoe UI", 64, "bold"))
        self.timer.pack(expand=True)
        self.progress = tk.Label(left, bg=BACKGROUND, fg=MUTED,
                                 font=("Microsoft YaHei UI", 18))
        self.progress.pack(pady=(8, 6))
        self.hint = tk.Label(left, bg=BACKGROUND, fg=YELLOW,
                             font=("Microsoft YaHei UI", 19, "bold"))
        self.hint.pack(pady=(6, 14))

        self.canvas = tk.Canvas(right, width=640, height=480, bg="#050608",
                                highlightthickness=0)
        self.canvas.pack()
        self.image_item = self.canvas.create_image(320, 240, anchor="center")
        self.placeholder = self.canvas.create_text(
            320, 240, text="深度画面将在连接后显示", fill=MUTED,
            font=("Microsoft YaHei UI", 22, "bold"), justify="center")

    def _set_text(self, eyebrow: str, title: str, instruction: str,
                  caution: str = "", timer: str = "", hint: str = "按空格继续") -> None:
        self.eyebrow.config(text=eyebrow)
        self.title.config(text=title)
        self.instruction.config(text=instruction)
        self.caution.config(text=caution)
        self.timer.config(text=timer)
        self.hint.config(text=hint)

    def _show_welcome(self) -> None:
        self._set_text(
            "独立相机验收", "八动作 Ground Truth 测试",
            "只连接 RealSense 和 YOLO Pose，不连接 sEMG、IMU。\n每个动作做5次，每次5秒。",
            "程序会逐动作检查帧率、有效率、最长遮挡、丢失关节和三维运动范围。",
            hint="按空格连接深度相机",
        )

    def _space(self, _event: tk.Event[Any] | None = None) -> None:
        if self.state == "welcome":
            self._connect()
        elif self.state == "zero_ready":
            assert self.camera is not None
            self.camera.request_zero_calibration()
            self.state = "zeroing"
            self._set_text("相机置零", "保持自然下垂 3 秒",
                           "躯干直立、右臂自然下垂、肘伸直并保持静止。",
                           "肩、肘、腕都要在绿色骨架上。", "3", "正在采集零位")
        elif self.state == "action_ready":
            self.state = "countdown"
            self.deadline = time.monotonic() + float(self.config["countdown_seconds"])
        elif self.state in {"complete", "error"}:
            self._shutdown()

    def _connect(self) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(self.config["output_root"]) / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.camera = DepthAngleWorker(
            output_path=self.output_dir / "depth_angles.csv",
            started_monotonic=time.monotonic(),
            model_path=Path("unused.task"), fps=int(self.config["camera_fps"]),
            show_preview=True, pose_backend=str(self.config["pose_backend"]),
            yolo_model_path=Path(self.config["yolo_model_path"]),
            yolo_minimum_confidence=float(self.config["yolo_minimum_confidence"]),
            yolo_maximum_prediction_frames=int(self.config["yolo_maximum_prediction_frames"]),
            yolo_image_size=int(self.config["yolo_image_size"]), embedded_preview=True,
        )
        self.camera.start()
        self.state = "connecting"
        self._set_text("正在连接", "启动 RealSense + YOLO Pose",
                       "请站到相机前，让右肩、肘、腕完整进入画面。",
                       "第一次载入GPU模型可能需要几秒。", hint="请稍候")

    def _show_action_ready(self) -> None:
        action = ACTIONS[self.action_index]
        self.state = "action_ready"
        self._set_text(
            "动作准备", action.title, action.instruction, action.caution,
            "5 次", "摆好起始姿势后按空格，随后倒计时3秒",
        )
        self.progress.config(text=f"总进度：{self.action_index} / {len(ACTIONS)} 个动作完成")

    def _start_action(self) -> None:
        self.state = "recording"
        now = time.monotonic()
        duration = float(self.config["repetitions_per_action"]) * float(self.config["cycle_seconds"])
        self.deadline = now + duration
        relative = now - self.session_started
        self.segments.append((ACTIONS[self.action_index], relative, relative + duration))

    def _finish_all(self) -> None:
        assert self.camera is not None and self.output_dir is not None
        self.camera.stop()
        self.camera.join(timeout=8.0)
        with (self.output_dir / "action_segments.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["action_key", "action_title", "start_s", "end_s"])
            for action, start, end in self.segments:
                writer.writerow([action.key, action.title, f"{start:.6f}", f"{end:.6f}"])
        raw_depth_path = self.output_dir / "depth_angles.csv"
        usable_depth_path = self.output_dir / "depth_ground_truth_usable.csv"
        interpolation = interpolate_short_depth_gaps(
            raw_depth_path,
            usable_depth_path,
            maximum_gap_s=float(self.config["maximum_short_gap_interpolation_s"]),
        )
        (self.output_dir / "interpolation_summary.json").write_text(
            json.dumps(interpolation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        results = analyze_session(
            usable_depth_path, self.segments, self.output_dir,
            minimum_rate_hz=float(self.config["minimum_camera_rate"]),
            minimum_valid_ratio=float(self.config["minimum_valid_ratio"]),
            maximum_gap_s=float(self.config["maximum_invalid_gap_s"]),
        )
        passed = sum(result.passed for result in results)
        failed = [result.title for result in results if not result.passed]
        self.state = "complete"
        self.camera_status.config(text="● 深度相机：测试结束", fg=GREEN)
        self._set_text(
            "测试完成", f"{passed} / {len(results)} 个动作通过",
            "全部通过：可以作为 Ground Truth。" if not failed else "未通过：" + "、".join(failed),
            f"报告已保存：{self.output_dir}", hint="按空格退出",
        )

    def _tick(self) -> None:
        try:
            self._update_camera()
            now = time.monotonic()
            if self.camera is not None and self.camera.failure is not None and self.state not in {"complete", "error"}:
                raise RuntimeError(str(self.camera.failure))
            if self.state == "connecting" and self.camera is not None and self.camera.ready_event.is_set():
                self.state = "zero_ready"
                self._set_text("相机已连接", "先采集自然下垂零位",
                               "确认右肩、肘、腕的骨架稳定且全部在画面内。",
                               "身体保持在后续八个动作都不会出画的位置。",
                               hint="准备好后按空格，开始3秒置零")
            elif self.state == "zeroing" and self.camera is not None:
                if self.camera.zero_ready_event.is_set():
                    self.session_started = time.monotonic()
                    self.camera.begin(self.session_started)
                    self._show_action_ready()
            elif self.state == "countdown":
                remaining = max(0, int(self.deadline - now) + 1)
                action = ACTIONS[self.action_index]
                self._set_text("即将开始", action.title, action.instruction,
                               action.caution, str(remaining), "")
                if now >= self.deadline:
                    self._start_action()
            elif self.state == "recording":
                action = ACTIONS[self.action_index]
                cycle = float(self.config["cycle_seconds"])
                duration = float(self.config["repetitions_per_action"]) * cycle
                start = self.deadline - duration
                elapsed = max(0.0, now - start)
                repetition = min(int(self.config["repetitions_per_action"]), int(elapsed // cycle) + 1)
                remaining = max(0.0, self.deadline - now)
                self._set_text("正在验收", action.title, action.instruction,
                               action.caution, f"{remaining:04.1f}",
                               f"第 {repetition} / {self.config['repetitions_per_action']} 次 · {phase_text(elapsed, cycle)}")
                self.progress.config(text=f"总进度：动作 {self.action_index + 1} / {len(ACTIONS)}")
                if now >= self.deadline:
                    self.action_index += 1
                    if self.action_index >= len(ACTIONS):
                        self._finish_all()
                    else:
                        self._show_action_ready()
        except Exception as exc:
            self.state = "error"
            if self.camera is not None:
                self.camera.stop()
            self.camera_status.config(text="● 深度相机：错误", fg=RED)
            self._set_text("测试停止", "发生错误", str(exc),
                           "数据保留在输出目录，可修正后重新测试。", hint="按空格退出")
        finally:
            if self.state not in {"complete"}:
                self.root.after(50, self._tick)

    def _update_camera(self) -> None:
        if self.camera is None:
            return
        reason = self.camera.latest_quality_reason
        frame_age = time.monotonic() - self.camera.latest_frame_monotonic
        healthy = self.camera.latest_frame_monotonic > 0 and frame_age < 1.0
        skeleton_ok = reason in {"ok", "ok_kinematic_repair"}
        self.camera_status.config(
            text=f"● 深度相机：{'在线' if healthy else '无数据'}",
            fg=GREEN if healthy else RED,
        )
        self.quality.config(
            text=f"骨架：{'有效' if skeleton_ok else '暂时丢失'}  |  {reason}",
            fg=GREEN if skeleton_ok else RED,
        )
        frame = self.camera.get_preview_frame()
        if frame is None:
            return
        rgb = frame[:, :, ::-1]
        image = Image.fromarray(rgb)
        image.thumbnail((640, 480), Image.Resampling.BILINEAR)
        self.camera_photo = ImageTk.PhotoImage(image=image)
        self.canvas.itemconfig(self.image_item, image=self.camera_photo)
        self.canvas.itemconfig(self.placeholder, state="hidden")

    def _escape(self, _event: tk.Event[Any] | None = None) -> None:
        if self.camera is not None:
            self.camera.stop()
        self._shutdown()

    def _shutdown(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            self.camera.join(timeout=2.0)
        self.root.destroy()


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def default_config_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().with_name("config.yaml")
    return Path(__file__).resolve().with_name("config.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=default_config_path())
    args = parser.parse_args(argv)
    root = tk.Tk()
    ValidatorApp(root, load_config(args.config))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

