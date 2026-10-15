"""Full-screen, one-key recording guide for a single right-arm subject."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Any

from PIL import Image, ImageTk
import yaml

from .backend import DemoBackend, DeviceState, HardwareBackend
from .protocol import ACTIONS, Action, MotionStep, repetition_steps, total_repetitions


BACKGROUND = "#111318"
PANEL = "#1b1f27"
TEXT = "#f5f7fa"
MUTED = "#aeb7c6"
GREEN = "#50c878"
RED = "#ff5d5d"
YELLOW = "#f4b942"


@dataclass(slots=True)
class Runtime:
    screen: str = "welcome"
    action_index: int = 0
    set_index: int = 1
    repetition: int = 1
    step_index: int = 0
    deadline: float = 0.0
    countdown_after: str = ""
    busy: bool = False
    emergency: bool = False
    paused_remaining_s: float = 0.0
    camera_invalid_since: float | None = None


class RecorderApp:
    def __init__(self, root: tk.Tk, config: dict[str, Any], demo: bool) -> None:
        self.root = root
        self.config = config
        self.runtime = Runtime()
        self.messages: queue.Queue[tuple[str, object]] = queue.Queue()
        self.steps = repetition_steps(
            float(config["move_seconds"]),
            float(config["hold_seconds"]),
            float(config["return_seconds"]),
            float(config["rest_seconds"]),
        )
        output = Path(config["output_root"])
        if not output.is_absolute():
            output = Path(__file__).resolve().parent / output
        self.output = output
        self.backend_type = DemoBackend if demo else HardwareBackend
        self.backend = self._new_backend()
        self.last_device_refresh = 0.0
        self.last_preview_refresh = 0.0
        self.preview_enabled = True
        self.latest_device_state: DeviceState | None = None
        self.camera_photo: ImageTk.PhotoImage | None = None
        self.pose_runtime_preloaded = demo
        self._build_window()
        self._show_welcome()
        self.root.after(50, self._tick)

    def _new_backend(self) -> DemoBackend | HardwareBackend:
        return self.backend_type(
            self.output,
            str(self.config["subject"]),
            str(self.config["session"]),
            self.config,
        )

    def _build_window(self) -> None:
        self.root.title("单人三维上肢数据集录制")
        self.root.configure(bg=BACKGROUND)
        self.root.attributes("-fullscreen", True)
        self.root.bind("<space>", self._on_space)
        self.root.bind("<Escape>", self._on_emergency)
        self.root.bind("<F11>", self._toggle_fullscreen)

        self.device_bar = tk.Frame(self.root, bg=PANEL, height=72)
        self.device_bar.pack(fill="x")
        self.device_labels: dict[str, tk.Label] = {}
        self.device_titles: dict[str, str] = {}
        for key, title in (
            ("semg", "sEMG"), ("imu1", "IMU1 前臂"),
            ("imu2", "IMU2 大臂"), ("depth", "深度相机"),
        ):
            label = tk.Label(
                self.device_bar, text=f"● {title}", fg=MUTED, bg=PANEL,
                font=("Microsoft YaHei UI", 18, "bold"), padx=24, pady=18,
            )
            label.pack(side="left")
            self.device_labels[key] = label
            self.device_titles[key] = title

        body = tk.Frame(self.root, bg=BACKGROUND)
        body.pack(fill="both", expand=True, padx=30, pady=22)
        content = tk.Frame(body, bg=BACKGROUND)
        content.pack(fill="both", expand=True)
        text_panel = tk.Frame(content, bg=BACKGROUND)
        text_panel.pack(side="left", fill="both", expand=True, padx=(15, 24))
        camera_panel = tk.Frame(content, bg=PANEL, bd=2, relief="solid")
        camera_panel.pack(side="right", padx=(10, 15), pady=10)
        self.eyebrow = tk.Label(
            text_panel, fg=YELLOW, bg=BACKGROUND, font=("Microsoft YaHei UI", 20, "bold")
        )
        self.eyebrow.pack(pady=(5, 12))
        self.title = tk.Label(
            text_panel, fg=TEXT, bg=BACKGROUND, font=("Microsoft YaHei UI", 38, "bold"),
            wraplength=800, justify="center",
        )
        self.title.pack(pady=(0, 18))
        self.instruction = tk.Label(
            text_panel, fg=TEXT, bg=BACKGROUND, font=("Microsoft YaHei UI", 25),
            wraplength=800, justify="center",
        )
        self.instruction.pack(pady=(0, 12))
        self.caution = tk.Label(
            text_panel, fg=MUTED, bg=BACKGROUND, font=("Microsoft YaHei UI", 18),
            wraplength=800, justify="center",
        )
        self.caution.pack(pady=(0, 15))
        self.timer = tk.Label(
            text_panel, text="", fg=GREEN, bg=BACKGROUND,
            font=("Segoe UI", 72, "bold"),
        )
        self.timer.pack(expand=True)

        self.camera_canvas = tk.Canvas(
            camera_panel, width=640, height=480,
            bg="#050608", highlightthickness=0,
        )
        self.camera_canvas.pack()
        self.camera_image_item = self.camera_canvas.create_image(320, 240, anchor="center")
        self.camera_placeholder_item = self.camera_canvas.create_text(
            320, 240, text="深度相机画面\n设备连接后自动显示",
            fill=MUTED, font=("Microsoft YaHei UI", 22, "bold"), justify="center",
        )

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Recorder.Horizontal.TProgressbar", troughcolor=PANEL,
            background=GREEN, bordercolor=PANEL, lightcolor=GREEN, darkcolor=GREEN,
            thickness=22,
        )
        self.progress = ttk.Progressbar(
            body, mode="determinate", style="Recorder.Horizontal.TProgressbar"
        )
        self.progress.pack(fill="x", pady=(10, 12))
        self.footer = tk.Label(
            body, fg=MUTED, bg=BACKGROUND, font=("Microsoft YaHei UI", 18),
        )
        self.footer.pack()

    def _refresh_camera_preview(self) -> None:
        if not self.preview_enabled:
            return
        try:
            frame = self.backend.preview_frame()
        except Exception:
            return
        if frame is None or not hasattr(frame, "shape"):
            return
        try:
            rgb = frame[:, :, ::-1]
            image = Image.fromarray(rgb)
            image.thumbnail((640, 480), Image.Resampling.BILINEAR)
            self.camera_photo = ImageTk.PhotoImage(image=image)
            self.camera_canvas.itemconfig(self.camera_image_item, image=self.camera_photo)
            self.camera_canvas.itemconfig(self.camera_placeholder_item, state="hidden")
        except Exception:
            return

    def _set_text(
        self, eyebrow: str, title: str, instruction: str, caution: str = "",
        timer: str = "", color: str = GREEN,
    ) -> None:
        self.eyebrow.config(text=eyebrow)
        self.title.config(text=title)
        self.instruction.config(text=instruction)
        self.caution.config(text=caution)
        self.timer.config(text=timer, fg=color)

    def _show_welcome(self) -> None:
        total = total_repetitions(
            len(ACTIONS), int(self.config["sets_per_action"]),
            int(self.config["repetitions_per_set"]),
        )
        self._set_text(
            "单人 3D 上肢数据集",
            "全程只需要按空格键",
            f"本次包含 {len(ACTIONS)} 类动作，共 {total} 次完整往返。",
            "人站在原地，躯干始终正对相机且保持不动。Esc 仅用于紧急停止。",
            "SPACE",
        )
        self.footer.config(text="按空格开始设备检查｜F11 切换全屏")
        self.progress["value"] = 0

    def _on_space(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        if self.runtime.busy or self.runtime.emergency:
            return
        if self.runtime.screen == "welcome":
            self._start_device_check()
        elif self.runtime.screen == "calibration_ready":
            self._start_countdown("calibration")
        elif self.runtime.screen in {"action_ready", "set_ready"}:
            if (
                bool(self.config.get("require_pose_before_action", False))
                and self.latest_device_state is not None
                and not self.latest_device_state.depth
            ):
                self.caution.config(
                    text="右肩、右肘或右腕当前无效。请让右臂完整入镜，深度相机变绿后再按空格。",
                    fg=RED,
                )
                self._beep()
                return
            self._start_countdown("action")
        elif self.runtime.screen == "complete":
            self.root.destroy()
        elif self.runtime.screen == "device_error":
            self._start_device_check()

    def _start_device_check(self) -> None:
        self.preview_enabled = True
        self.runtime.screen = "device_check"
        self.runtime.busy = True
        self._set_text("设备检查", "正在补连缺失设备", "已连接的设备会保持在线，不会重新扫描。", timer="…")
        if not self.pose_runtime_preloaded:
            try:
                self.instruction.config(text="正在预加载PyTorch / YOLO，避免相机线程DLL初始化冲突……")
                self.root.update_idletasks()
                project_root = Path(__file__).resolve().parents[1]
                os.environ["YOLO_CONFIG_DIR"] = str(project_root / "Ultralytics")
                import torch
                from ultralytics import YOLO  # noqa: F401

                _ = torch.cuda.is_available()
                self.pose_runtime_preloaded = True
            except Exception as error:  # noqa: BLE001
                self.runtime.busy = False
                self._show_device_error(f"姿态模型预加载失败：{error}")
                return
        threading.Thread(target=self._device_check_worker, daemon=True).start()

    def _device_check_worker(self) -> None:
        try:
            state = self.backend.check_devices(
                lambda value: self.messages.put(("status", value))
            )
            self.messages.put(("devices", state))
        except Exception as error:  # noqa: BLE001 - surface hardware errors in GUI
            self.messages.put(("device_error", str(error)))

    def _show_calibration_ready(self) -> None:
        self.runtime.screen = "calibration_ready"
        self.runtime.busy = False
        self._set_text(
            "零位校准",
            "右臂自然下垂，肘伸直",
            "躯干直立并正对相机，双脚不要移动。",
            "摆好后按空格；随后保持 3 秒完全静止。",
            "SPACE",
        )
        self.footer.config(text="空格：开始校准｜Esc：紧急停止")

    def _start_countdown(self, after: str) -> None:
        self.runtime.screen = "countdown"
        self.runtime.countdown_after = after
        self.runtime.deadline = time.monotonic() + float(self.config["countdown_seconds"])
        self._beep()

    def _finish_countdown(self) -> None:
        after = self.runtime.countdown_after
        if after == "calibration":
            self.runtime.screen = "calibrating"
            self.runtime.deadline = time.monotonic() + 3.0
            self._set_text(
                "零位校准", "保持不动", "正在采集自然下垂零位。", "不要说话或调整设备。", "3"
            )
            try:
                self.backend.calibrate(lambda value: self.messages.put(("status", value)))
                self.backend.event("calibration", "start", 0, 0)
            except Exception as error:  # noqa: BLE001
                self._show_error(str(error))
        else:
            self._begin_action()

    def _finish_calibration_worker(self) -> None:
        """Finish sensor zeroing without blocking Tk's UI thread."""
        try:
            self.backend.event("calibration", "end", 0, 0)
            self.messages.put(("calibration_done", None))
        except Exception as error:  # noqa: BLE001 - show hardware detail in GUI
            self.messages.put(("calibration_error", str(error)))

    def _current_action(self) -> Action:
        return ACTIONS[self.runtime.action_index]

    def _show_action_ready(self) -> None:
        action = self._current_action()
        self.runtime.screen = "action_ready"
        self._set_text(
            f"动作 {self.runtime.action_index + 1}/{len(ACTIONS)} · 第 {self.runtime.set_index}/{self.config['sets_per_action']} 组",
            action.title,
            action.instruction,
            action.caution + "  准备好后按空格。",
            "SPACE",
        )
        self.footer.config(text="空格：开始本组｜每组开始后自动完成全部重复")

    def _begin_action(self) -> None:
        self.runtime.screen = "recording"
        self.runtime.repetition = 1
        self.runtime.step_index = 0
        self.backend.event(
            self._current_action().key, "group_start",
            self.runtime.set_index, self.runtime.repetition,
        )
        self._begin_step()

    def _begin_step(self) -> None:
        step = self.steps[self.runtime.step_index]
        action = self._current_action()
        self.runtime.deadline = time.monotonic() + step.duration_s
        self.backend.event(action.key, step.key, self.runtime.set_index, self.runtime.repetition)
        self._set_text(
            f"{action.title} · 第 {self.runtime.set_index}/{self.config['sets_per_action']} 组",
            step.title,
            step.instruction,
            f"第 {self.runtime.repetition}/{self.config['repetitions_per_set']} 次｜{action.caution}",
            str(max(1, int(round(step.duration_s)))), step.color,
        )
        self._beep(high=step.key in {"move", "return"})

    def _pause_for_camera(self, now: float) -> None:
        if self.runtime.screen != "recording":
            return
        self.runtime.paused_remaining_s = max(0.1, self.runtime.deadline - now)
        self.runtime.screen = "tracking_paused"
        self.backend.event(
            self._current_action().key, "tracking_pause",
            self.runtime.set_index, self.runtime.repetition,
        )
        self._set_text(
            "右臂关节追踪丢失",
            "录制计时已暂停",
            "停止动作，让右肩、右肘、右腕完整入镜；无需按键。",
            "YOLO关节和有效深度恢复后，程序会从当前动作的剩余时间自动继续。",
            "PAUSE", RED,
        )
        self.footer.config(text="不要继续动作｜恢复右臂关节后自动继续｜Esc：紧急停止")
        self._beep()

    def _resume_after_camera(self, now: float) -> None:
        if self.runtime.screen != "tracking_paused":
            return
        self.runtime.screen = "recording"
        self.runtime.deadline = now + max(0.1, self.runtime.paused_remaining_s)
        self.runtime.camera_invalid_since = None
        self.backend.event(
            self._current_action().key, "tracking_resume",
            self.runtime.set_index, self.runtime.repetition,
        )
        step = self.steps[self.runtime.step_index]
        action = self._current_action()
        self._set_text(
            f"{action.title} · 第 {self.runtime.set_index}/{self.config['sets_per_action']} 组",
            step.title,
            step.instruction,
            f"追踪已恢复｜第 {self.runtime.repetition}/{self.config['repetitions_per_set']} 次｜{action.caution}",
            str(max(1, int(self.runtime.paused_remaining_s + 0.999))), step.color,
        )
        self.footer.config(text="右臂关节再次丢失会自动暂停｜Esc：紧急停止")
        self._beep(high=True)

    def _handle_camera_gate(self, state: DeviceState, now: float) -> None:
        if not bool(self.config.get("pause_on_pose_loss", False)):
            # Preserve the original timeline and keep recording all modalities.
            # Invalid RGB-D rows remain explicitly marked and bounded short
            # gaps are interpolated only during post-processing.
            self.runtime.camera_invalid_since = None
            return
        if state.depth:
            self.runtime.camera_invalid_since = None
            self._resume_after_camera(now)
            return
        if self.runtime.screen == "recording":
            if self.runtime.camera_invalid_since is None:
                self.runtime.camera_invalid_since = now
            grace = float(
                self.config.get(
                    "pose_pause_after_s", self.config.get("marker_pause_after_s", 0.15)
                )
            )
            if now - self.runtime.camera_invalid_since >= grace:
                self._pause_for_camera(now)

    def _advance_step(self) -> None:
        self.runtime.step_index += 1
        if self.runtime.step_index < len(self.steps):
            self._begin_step()
            return
        self.runtime.step_index = 0
        self.runtime.repetition += 1
        if self.runtime.repetition <= int(self.config["repetitions_per_set"]):
            self._begin_step()
            return
        self.backend.event(
            self._current_action().key, "group_end", self.runtime.set_index,
            int(self.config["repetitions_per_set"]),
        )
        if self.runtime.set_index < int(self.config["sets_per_action"]):
            self.runtime.set_index += 1
            self.runtime.screen = "set_ready"
            self._set_text(
                "本组完成", "休息并检查设备位置",
                f"下一组仍是：{self._current_action().title}",
                "确认电极和绑带没有松动，准备好后按空格。", "SPACE",
            )
            return
        self.runtime.action_index += 1
        self.runtime.set_index = 1
        if self.runtime.action_index >= len(ACTIONS):
            self._finish_session()
        else:
            self._show_action_ready()

    def _finish_session(self) -> None:
        try:
            directory = self.backend.finish()
        except Exception as error:  # noqa: BLE001
            self._show_error(str(error))
            return
        self.runtime.screen = "complete"
        self.progress["value"] = 100
        self._set_text(
            "录制流程完成", "数据已保存", str(directory),
            "当前为流程测试版本时，目录会带有 DEMO_ONLY 标记，不能用于训练。",
            "✓",
        )
        self.footer.config(text="按空格退出")
        self._beep(high=True)

    def _tick(self) -> None:
        self._drain_messages()
        now = time.monotonic()
        if self.runtime.screen == "countdown":
            remaining = max(0.0, self.runtime.deadline - now)
            self.timer.config(text=str(max(1, int(remaining + 0.999))))
            if remaining <= 0:
                self._finish_countdown()
        elif self.runtime.screen == "calibrating":
            remaining = max(0.0, self.runtime.deadline - now)
            self.timer.config(text=str(max(1, int(remaining + 0.999))))
            if remaining <= 0:
                self.runtime.screen = "calibration_finishing"
                self.runtime.busy = True
                self._set_text(
                    "零位校准", "正在确认零位", "相机与双IMU正在同步。",
                    "请继续保持不动，界面不会停止响应。", "…",
                )
                threading.Thread(
                    target=self._finish_calibration_worker, daemon=True
                ).start()
        elif self.runtime.screen == "recording":
            remaining = max(0.0, self.runtime.deadline - now)
            self.timer.config(text=str(max(1, int(remaining + 0.999))))
            if remaining <= 0:
                self._advance_step()
        self._update_progress()
        if now - self.last_device_refresh >= 0.50:
            self.last_device_refresh = now
            self._refresh_device_state()
        preview_interval = 1.0 / max(float(self.config.get("live_preview_fps", 3.0)), 0.5)
        if self.preview_enabled and now - self.last_preview_refresh >= preview_interval:
            self.last_preview_refresh = now
            self._refresh_camera_preview()
        if self.root.winfo_exists():
            self.root.after(50, self._tick)

    def _drain_messages(self) -> None:
        while True:
            try:
                kind, value = self.messages.get_nowait()
            except queue.Empty:
                return
            if kind == "status":
                self.instruction.config(text=str(value))
            elif kind == "devices":
                state = value
                assert isinstance(state, DeviceState)
                self._apply_device_state(state)
                self.latest_device_state = state
                self.runtime.busy = False
                if state.ready:
                    self._show_calibration_ready()
                else:
                    self._show_device_error(state.detail or "设备检查未通过")
            elif kind == "device_error":
                self.runtime.busy = False
                self._show_device_error(str(value))
            elif kind == "calibration_done":
                self.runtime.busy = False
                self._show_action_ready()
            elif kind == "calibration_error":
                self.runtime.busy = False
                self._show_device_error(str(value))

    def _refresh_device_state(self) -> None:
        if self.runtime.screen in {"welcome", "device_check", "error", "complete"}:
            return
        try:
            state = self.backend.device_state()
            self.latest_device_state = state
            self._apply_device_state(state)
            self._handle_camera_gate(state, time.monotonic())
        except Exception:
            # The acquisition/quality gates remain authoritative. A transient
            # GUI health read must never interrupt the recorder loop.
            return

    def _apply_device_state(self, state: DeviceState) -> None:
        for key, label in self.device_labels.items():
            ok = bool(getattr(state, key))
            text = state.labels.get(key, self.device_titles[key])
            label.config(text=f"● {text}", fg=GREEN if ok else RED)

    def _update_progress(self) -> None:
        sets = int(self.config["sets_per_action"])
        reps = int(self.config["repetitions_per_set"])
        completed = self.runtime.action_index * sets * reps
        completed += (self.runtime.set_index - 1) * reps
        completed += max(0, self.runtime.repetition - 1)
        total = len(ACTIONS) * sets * reps
        self.progress["value"] = min(100.0, 100.0 * completed / total)

    def _show_error(self, detail: str) -> None:
        self.runtime.screen = "error"
        self._set_text("无法继续", "设备或程序发生错误", detail, "请记录提示并按 Esc 安全退出。", "!", RED)

    def _show_device_error(self, detail: str) -> None:
        self.runtime.screen = "device_error"
        self._set_text(
            "设备尚未全部连接",
            "确认设备开启后重新查找",
            detail,
            "检查电源、蓝牙和USB连接；准备好后按空格重新扫描。",
            "SPACE",
            RED,
        )
        self.footer.config(text="空格：只补连缺失设备｜已连接设备保持在线｜Esc：退出")

    def _on_emergency(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        if self.runtime.emergency:
            return
        self.runtime.emergency = True
        try:
            self.backend.finish("operator_abort")
        finally:
            self.root.destroy()

    def _toggle_fullscreen(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        current = bool(self.root.attributes("-fullscreen"))
        self.root.attributes("-fullscreen", not current)

    @staticmethod
    def _beep(high: bool = False) -> None:
        try:
            import winsound
            winsound.Beep(1100 if high else 800, 90)
        except (ImportError, RuntimeError):
            pass


def load_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config.yaml must contain a mapping")
    required = {
        "subject", "session", "sets_per_action", "repetitions_per_set",
        "countdown_seconds", "move_seconds", "hold_seconds", "return_seconds",
        "rest_seconds", "output_root",
    }
    missing = sorted(required.difference(data))
    if missing:
        raise KeyError(f"config.yaml 缺少字段：{missing}")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="单人三维上肢数据集录制向导")
    if getattr(sys, "frozen", False):
        default_config = Path(sys.executable).resolve().parent / "config.yaml"
    else:
        default_config = Path(__file__).resolve().parent / "config.yaml"
    parser.add_argument(
        "--config", type=Path, default=default_config
    )
    parser.add_argument("--demo", action="store_true", help="不连接硬件，仅测试界面流程")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    demo = args.demo or str(config.get("mode", "hardware")).lower() == "demo"
    root = tk.Tk()
    RecorderApp(root, config, demo)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
