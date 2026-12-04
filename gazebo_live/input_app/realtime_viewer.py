"""Desktop realtime angle and three-view arm animation."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any
from angle_filter import AngleKalman
from arm_geometry import arm_points
from elbow_calibration import CalibrationAnchor, TwoPointElbowCalibration, summarize_anchor
from control_target import ElbowControlTarget
from ground_truth import GroundTruthMatcher
from dynamic_reference import select_dynamic_ninety
from session_log import SessionLog
from sim_udp import SimulationSender


ROOT = Path(__file__).resolve().parent
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else ROOT
BG = "#0b1220"
PANEL = "#142238"
PANEL_2 = "#101b2d"
TEXT = "#ecf4ff"
MUTED = "#8fa4bd"
CYAN = "#4fd1ff"
YELLOW = "#ffd166"
GREEN = "#50e3a4"
RED = "#ff6b7a"
GRID = "#243852"
UPPER_ARM_M = 0.27
FOREARM_M = 0.23
MODEL_CONTEXT_FRAMES = 200
CAPTURE_SECONDS = 1.5
POSE_SETTLING_SECONDS = MODEL_CONTEXT_FRAMES * 0.025
PREPARATION_LIMIT_SECONDS = 300.0


def chart_bounds(values) -> tuple[float, float]:
    """Show signed/extrapolated estimates, rather than silently clipping to zero."""
    finite = [value for value in values if math.isfinite(value)]
    return (min(0.0, math.floor(min(finite, default=0.0) / 30) * 30),
            max(150.0, math.ceil(max(finite, default=150.0) / 30) * 30))


def worker_entry() -> int:
    from device_bridge import main

    return main()


class RealtimeViewer:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("实时三维手臂 · 肘角两点标定版")
        self.root.geometry("1380x860")
        self.root.minsize(1100, 700)
        self.root.configure(bg=BG)
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.reader_thread: threading.Thread | None = None
        self.stop_file: Path | None = None
        self.timestamps: deque[float] = deque(maxlen=400)
        self.shoulders: deque[float] = deque(maxlen=400)
        self.elbows: deque[float] = deque(maxlen=400)
        self.model_elbows: deque[float] = deque(maxlen=400)
        self.wrists: deque[tuple[float, float, float]] = deque(maxlen=120)
        self.latest: dict[str, Any] | None = None
        self.shoulder_filter = AngleKalman()
        self.elbow_filter = AngleKalman()
        self.display_log_path = None
        self.last_worker_error = None
        self.worker_log_path = None
        self.camera_yaw = -0.65
        self.camera_pitch = 0.25
        self.camera_zoom = 1.0
        self.drag_origin = None
        self.phase = "idle"
        self.zero_samples: list[tuple[float, float, float]] = []
        self.elbow_zero_anchor: CalibrationAnchor | None = None
        self.elbow_calibration: TwoPointElbowCalibration | None = None
        self.capture_samples: list[tuple[float, float]] = []
        self.capture_after_timestamp = 0.0
        self.calibration_revision = 0
        self.elbow_control = ElbowControlTarget()
        self.session_demo = True
        self.preparation_started_wall: float | None = None
        self.action_started_wall: float | None = None
        self.orientation_samples = []
        self.orientation_zero = None
        self.orientation_smoothed = None
        self.zero_started_timestamp: float | None = None
        self.action_countdown_until = 0.0
        self.action_started_timestamp: float | None = None
        self.requested_duration = 10.0
        self.gt_process = None
        self.gt_output_dir = None
        self.gt_zero_requested = False
        self.gt_matcher = GroundTruthMatcher()
        self.gt_pending = deque(maxlen=400)
        self.gt_elbows = deque(maxlen=400)
        self.dynamic_ninety = False
        self.dynamic_pairs = []
        self.session_log = None
        self.exporting_log = False
        self.sim_sender = SimulationSender()
        self._build_ui()
        self.root.after(40, self._poll_messages)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Microsoft YaHei UI", 10))
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Card.TLabel", background=PANEL, foreground=TEXT)
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=8)
        style.configure("Accent.TButton", background=CYAN, foreground="#07111f")

        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=20, pady=(16, 10))
        ttk.Label(header, text="实时上肢姿态", style="Title.TLabel").pack(side="left")
        self.status_var = tk.StringVar(value="就绪 · 尚未开始")
        ttk.Label(header, textvariable=self.status_var, style="Muted.TLabel").pack(side="right")

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 18))
        controls = ttk.Frame(body, style="Card.TFrame", width=275)
        controls.pack(side="left", fill="y", padx=(0, 14))
        controls.pack_propagate(False)
        visual = ttk.Frame(body)
        visual.pack(side="left", fill="both", expand=True)

        # Hardware recording is the normal workflow; replay must be explicit.
        self.demo_var = tk.BooleanVar(value=False)
        self.device_var = tk.StringVar(value=os.environ.get("INFERENCE_DEVICE", "cpu"))
        self.action_var = tk.StringVar(value="shoulder_flexion")
        self.duration_var = tk.StringVar(value="3600")
        self.zero_var = tk.StringVar(value="3")
        self.filter_var = tk.StringVar(value="均衡")
        self.output_var = tk.StringVar(value=str(APP_DIR / "logs" / "realtime.jsonl"))
        self.serial_var = tk.StringVar(value=os.environ.get("SEMG_PORT", "/dev/ttyUSB0"))
        self.imu_var = tk.StringVar(value=os.environ.get("IMU_ADDRESS", ""))

        pad = {"padx": 18, "pady": 6}
        ttk.Label(controls, text="运行设置", style="Card.TLabel", font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w", padx=18, pady=(20, 12))
        ttk.Checkbutton(controls, text="DEMO 回放模式", variable=self.demo_var).pack(anchor="w", **pad)
        self._entry(controls, "计算设备", self.device_var)
        self._entry(controls, "动作名称", self.action_var)
        self._entry(controls, "持续时间（秒）", self.duration_var)
        self._entry(controls, "IMU置零保持时间（秒）", self.zero_var)
        ttk.Label(controls, text="角度稳定程度", style="Card.TLabel").pack(anchor="w", padx=18, pady=(6, 2))
        ttk.Combobox(controls, textvariable=self.filter_var, values=("关闭", "灵敏", "均衡", "稳定"), state="readonly").pack(fill="x", padx=18)
        self._entry(controls, "sEMG 串口", self.serial_var)
        self._entry(controls, "大臂 IMU2 地址", self.imu_var)
        self._entry(controls, "日志文件", self.output_var)
        ttk.Button(controls, text="选择日志位置", command=self._choose_output).pack(fill="x", padx=18, pady=(4, 10))
        self.start_button = ttk.Button(controls, text="开始实时显示", style="Accent.TButton", command=self.start)
        self.start_button.pack(fill="x", padx=18, pady=(12, 6))
        self.stop_button = ttk.Button(controls, text="安全停止", command=self.stop, state="disabled")
        self.stop_button.pack(fill="x", padx=18, pady=6)
        ttk.Label(
            controls,
            text="先自然下垂完成IMU置零，再按右侧按钮标定肘角0°和90°。\n用量角器/相机确认参考角度，不能以动画读数为依据。",
            style="Card.TLabel",
            foreground=MUTED,
            wraplength=235,
            justify="left",
        ).pack(side="bottom", anchor="w", padx=18, pady=18)

        metric_row = ttk.Frame(visual)
        metric_row.pack(fill="x", pady=(0, 10))
        self.shoulder_value = self._metric(metric_row, "肩角（IMU倾角）", "--.-°", CYAN)
        self.model_elbow_value = self._metric(metric_row, "肘角模型原值", "--.-°", MUTED)
        self.elbow_value = self._metric(metric_row, "肘角显示值", "--.-°", YELLOW)
        self.fps_value = self._metric(metric_row, "推理耗时", "-- ms", GREEN)
        self.latency_value = self._metric(metric_row, "结果总延迟", "-- ms", MUTED)
        self.valid_value = self._metric(metric_row, "数据状态", "等待", MUTED)
        gt_row = ttk.Frame(visual)
        gt_row.pack(fill="x", pady=(0, 5))
        ttk.Button(gt_row, text="连接深度相机", command=self._start_gt).pack(side="left")
        ttk.Button(gt_row, text="相机参考说明", command=self._zero_gt).pack(side="left", padx=4)
        ttk.Button(gt_row, text="停止相机", command=self._stop_gt).pack(side="left")
        self.gt_value = tk.StringVar(value="相机未连接 · 用于参考/录像及单屈肘90°标定，不输入网络")
        self.gt_status_label = ttk.Label(visual, textvariable=self.gt_value, wraplength=950)
        self.gt_status_label.pack(fill="x", pady=(0, 5))
        self.control_value = tk.StringVar(value='肘控制目标：0.0° · 演示平滑输出，60°/s、180°/s²；非模型原值')
        ttk.Label(visual,textvariable=self.control_value,wraplength=950).pack(fill='x',pady=(0,5))

        calibration_row = ttk.Frame(visual, style="Card.TFrame")
        calibration_row.pack(fill="x", pady=(0, 10))
        self.calibration_var = tk.StringVar(value="肘角未标定 · 不自动减去模型偏移")
        ttk.Label(calibration_row, textvariable=self.calibration_var, style="Card.TLabel",
                  wraplength=740, justify="left").pack(anchor="w", padx=12, pady=(8, 4))
        buttons = ttk.Frame(calibration_row, style="Card.TFrame")
        buttons.pack(fill="x", padx=8, pady=(0, 8))
        self.capture_zero_button = ttk.Button(buttons, text="记录伸直 0°", command=lambda: self._begin_capture(0), state="disabled")
        self.capture_ninety_button = ttk.Button(buttons, text="相机动态标定90°", command=lambda: self._begin_capture(90), state="disabled")
        self.begin_action_button = ttk.Button(buttons, text="回到下垂，开始动作", command=self._begin_action, state="disabled")
        self.skip_calibration_button = ttk.Button(buttons, text="跳过标定（看原值）", command=self._skip_calibration, state="disabled")
        for button in (self.capture_zero_button, self.capture_ninety_button, self.begin_action_button, self.skip_calibration_button):
            button.pack(side="left", padx=4)

        # Preserve the user's original interface: no manual segmentation controls.
        self.log_status = tk.StringVar(value='日志记录中')

        self.canvas = tk.Canvas(visual, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self._render())
        self.canvas.bind("<ButtonPress-1>", self._begin_rotation)
        self.canvas.bind("<B1-Motion>", self._rotate_camera)
        self.canvas.bind("<MouseWheel>", self._zoom_camera)
        self.canvas.bind("<Double-Button-1>", self._reset_camera)

    def _entry(self, parent: ttk.Frame, label: str, variable: tk.StringVar) -> None:
        ttk.Label(parent, text=label, style="Card.TLabel", foreground=MUTED).pack(anchor="w", padx=18, pady=(6, 2))
        entry = tk.Entry(parent, textvariable=variable, bg=PANEL_2, fg=TEXT, insertbackground=TEXT, relief="flat", font=("Segoe UI", 10))
        entry.pack(fill="x", padx=18, ipady=7)

    def _metric(self, parent: ttk.Frame, title: str, value: str, color: str) -> tk.StringVar:
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Label(frame, text=title, style="Card.TLabel", foreground=MUTED).pack(anchor="w", padx=14, pady=(10, 0))
        variable = tk.StringVar(value=value)
        ttk.Label(frame, textvariable=variable, style="Card.TLabel", foreground=color, font=("Segoe UI", 17, "bold")).pack(anchor="w", padx=12, pady=(0, 10))
        return variable

    def _choose_output(self) -> None:
        chosen = filedialog.asksaveasfilename(defaultextension=".jsonl", filetypes=[("JSON Lines", "*.jsonl")])
        if chosen:
            self.output_var.set(chosen)

    def _start_gt(self) -> None:
        if self.gt_process is not None and self.gt_process.poll() is None:
            return
        try:
            project = ROOT.parent
            camera_env = ROOT.parent / ".venv-camera"
            python = (camera_env / "bin" / "python" if (camera_env / ".cuda-ready").is_file()
                      else Path(sys.executable))
            script = ROOT / "ground_truth_worker.py"
            if not python.is_file() or not script.is_file():
                raise RuntimeError("缺少包内相机运行环境，请执行scripts/setup_camera.sh")
            self.gt_output_dir = Path(self.output_var.get()).resolve().parent / ("ground_truth_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
            if self.session_log is not None and not self.session_log.closed:
                self.session_log.metadata.setdefault('ground_truth_directories',[]).append(str(self.gt_output_dir))
                self.session_log._manifest('recording')
                self.session_log.event(dict(event='ground_truth_connection',timestamp_s=time.monotonic(),directory=str(self.gt_output_dir)))
            self.gt_matcher = GroundTruthMatcher()
            self.gt_pending.clear()
            self.gt_process = subprocess.Popen([str(python), str(script), "--output-dir", str(self.gt_output_dir)],
                cwd=str(project), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            process = self.gt_process
            output = self.gt_output_dir
            def read_gt():
                output.mkdir(parents=True, exist_ok=True)
                with (output / "camera.worker.log").open("w", encoding="utf-8", buffering=1) as log:
                    for line in process.stdout:
                        log.write(line)
                        try:
                            message = json.loads(line)
                            if message.get("event") in ("gt_sample", "gt_status"):
                                self.messages.put(message)
                        except (json.JSONDecodeError, AttributeError):
                            pass
                code = process.wait()
                self.messages.put({"event":"gt_status", "message":f"相机已停止，退出代码{code}"})
            threading.Thread(target=read_gt, daemon=True).start()
            self.gt_value.set("相机加载中；请关闭占用相机的其他录制程序")
        except Exception as exc:
            messagebox.showerror("相机启动失败", str(exc))

    def _zero_gt(self) -> None:
        if self.gt_process is None or self.gt_process.poll() is not None:
            messagebox.showinfo("相机置零", "请先连接深度相机")
            return
        if self.gt_zero_requested:
            messagebox.showinfo("相机置零", "本次相机零位已经请求；如需重标定，请先停止相机再重新连接。")
            return
        if messagebox.askyesno("相机独立置零", "请躯干直立、右臂自然下垂、肘伸直，保持3秒。\n此操作仅设置相机参考，不修改模型标定。确认开始？"):
            self.gt_output_dir.mkdir(parents=True, exist_ok=True)
            (self.gt_output_dir / "zero").touch()
            self.gt_zero_requested = True

    def _stop_gt(self) -> None:
        if self.gt_process is not None and self.gt_process.poll() is None:
            self.gt_output_dir.mkdir(parents=True, exist_ok=True)
            (self.gt_output_dir / "stop").touch()

    def _poll_gt_comparisons(self, force=False) -> None:
        while self.gt_pending and (force or time.monotonic() - self.gt_pending[0][0] >= .5):
            _, timestamp, result, displayed, phase = self.gt_pending.popleft()
            record = self.gt_matcher.compare(timestamp, result, displayed)
            if (self.phase == 'capture_ninety' and self.dynamic_ninety
                and self.dynamic_start <= timestamp <= self.dynamic_end
                and phase == 'capture_ninety'
                and int(result.get('buffer_frames',0)) >= MODEL_CONTEXT_FRAMES
                and result.get('result_latency_ms',float('inf')) <= 100):
                self.dynamic_pairs.append(dict(record))
            record.update(phase=phase, filter=self.filter_var.get(),
                          ground_truth_directory=str(self.gt_output_dir),
                          calibration_revision=self.calibration_revision,
                          timing="host_monotonic_acquisition_nearest_75ms; camera reference is filtered")
            with (self.gt_output_dir / "comparison.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if self.session_log is not None:
                self.session_log.comparison(record)
            if record["valid"]:
                raw = record["model_elbow_error_deg"]
                shown = record["display_elbow_error_deg"]
                shown_text = "无有效显示" if shown is None else f"{shown:+.1f}°"
                self.gt_value.set(f"GT肩 {record['gt_shoulder_deg']:.1f}° / 肘 {record['gt_elbow_deg']:.1f}° · 模型误差 肩 {record['model_shoulder_error_deg']:+.1f}° / 肘 {raw:+.1f}° · 肘显示误差 {shown_text} · Δt {record['alignment_delta_s']*1000:+.0f}ms")
                if timestamp in self.timestamps:
                    self.gt_elbows[list(self.timestamps).index(timestamp)] = record["gt_elbow_deg"]
            else:
                self.gt_value.set("GT对比无效：" + record["reason"] + "（不作零值）")
        if self.gt_matcher.samples and time.monotonic() - self.gt_matcher.samples[-1]['timestamp_s'] > 1:
            self.gt_value.set("GT数据过期/相机已停止 · 不显示旧值为当前真值")

    def _worker_command(self) -> list[str]:
        if getattr(sys, "frozen", False):
            project_root = APP_DIR.parents[1]
            python_exe = project_root / "NNtrain" / ".venv" / "Scripts" / "python.exe"
            viewer_script = project_root / "realtime_device_package" / "realtime_viewer.py"
            if not python_exe.is_file() or not viewer_script.is_file():
                raise RuntimeError(
                    "找不到工程运行环境。请保留 dist、NNtrain 和 realtime_device_package "
                    "在当前工程目录结构中。"
                )
            command = [str(python_exe), str(viewer_script), "--bridge-worker"]
        else:
            command = [sys.executable, str(Path(__file__).resolve()), "--bridge-worker"]
        output = Path(self.output_var.get()).resolve()
        if output.exists() or output.with_suffix(".display.jsonl").exists() or output.with_suffix('.session.json').exists():
            tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
            output = output.with_name(f"{output.stem}_{tag}{output.suffix}")
            self.output_var.set(str(output))
        output.parent.mkdir(parents=True, exist_ok=True)
        self.stop_file = output.with_suffix(output.suffix + ".stop")
        self.stop_file.unlink(missing_ok=True)
        command += [
            "--device", self.device_var.get().strip(),
            "--action-name", self.action_var.get().strip() or "realtime_action",
            "--duration", f"{self.requested_duration + PREPARATION_LIMIT_SECONDS + 5.0:g}",
            "--output", str(output),
            "--stop-file", str(self.stop_file),
            "--countdown", "3",
            "--smooth-ms", "0",
        ]
        if self.demo_var.get():
            command.append("--demo")
        else:
            command += ["--serial-port", self.serial_var.get().strip(), "--imu2-address", self.imu_var.get().strip()]
        return command

    def start(self) -> None:
        if self.process is not None or self.exporting_log:
            return
        try:
            self.requested_duration = float(self.duration_var.get())
            zero_seconds = float(self.zero_var.get())
            if not math.isfinite(self.requested_duration) or not math.isfinite(zero_seconds) or self.requested_duration <= 0 or not 1 <= zero_seconds <= 120:
                raise ValueError("持续时间必须大于 0，置零保持时间必须至少 1 秒")
            command = self._worker_command()
        except Exception as exc:
            messagebox.showerror("设置错误", str(exc))
            return
        self.zero_seconds = zero_seconds
        self.timestamps.clear(); self.shoulders.clear(); self.elbows.clear(); self.model_elbows.clear(); self.wrists.clear()
        self.gt_elbows.clear()
        self.gt_pending.clear()
        self.zero_samples.clear()
        self.elbow_zero_anchor = None
        self.elbow_calibration = None
        self.capture_samples.clear()
        self.dynamic_ninety = False
        self.dynamic_pairs.clear()
        self.calibration_revision = 0
        self.session_demo = bool(self.demo_var.get())
        self.preparation_started_wall = None
        self.action_started_wall = None
        self.calibration_var.set("肩部IMU尚未置零 · 肘角尚未标定")
        self.orientation_samples.clear()
        self.orientation_zero = None
        self.orientation_smoothed = None
        self.latest = None
        self.shoulder_filter.reset()
        self.elbow_filter.reset()
        self.elbow_control.reset()
        self.display_log_path = Path(self.output_var.get()).resolve().with_suffix(".display.jsonl")
        self.session_log = SessionLog(Path(self.output_var.get()).resolve(),{
            'mode':'DEMO' if self.session_demo else 'LIVE','action':self.action_var.get(),
            'filter':self.filter_var.get(),'serial_port':self.serial_var.get(),'imu_address':self.imu_var.get(),
            'input_hz':40,'model_context_frames':MODEL_CONTEXT_FRAMES,
            'upper_arm_m':UPPER_ARM_M,'forearm_m':FOREARM_M,
            'ground_truth_directory':str(self.gt_output_dir) if self.gt_output_dir else None,
            'ground_truth_directories':[str(self.gt_output_dir)] if self.gt_output_dir else [],
            'model_xyz_frame':'camera axes, wrist minus shoulder',
            'display_xyz_frame':'IMU schematic; X right Y forward Z up, shoulder origin'})
        self.log_status.set('正在记录；准备/标定与正式动作分开保存')
        with self.display_log_path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "session", "schema_version": 2, "mode": "DEMO" if self.session_demo else "LIVE", "filter": self.filter_var.get(), "shoulder_source": "imu_gravity_tilt", "elbow_source": "uncalibrated_model_raw", "calibration_method": "user_confirmed_two_point_0_90", "model_context_frames": MODEL_CONTEXT_FRAMES, "capture_seconds": CAPTURE_SECONDS, "preparation_limit_s": PREPARATION_LIMIT_SECONDS}, ensure_ascii=False) + "\n")
        self.zero_started_timestamp = None
        self.action_started_timestamp = None
        self.phase = "loading"
        self._update_calibration_buttons()
        self.last_worker_error = None
        self.worker_log_path = Path(self.output_var.get()).resolve().with_suffix(".worker.log")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=flags,
        )
        self.reader_thread = threading.Thread(target=self._read_worker, daemon=True)
        self.reader_thread.start()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set("正在初始化模型与设备……")

    def _read_worker(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        with self.worker_log_path.open("w", encoding="utf-8", buffering=1) as diagnostic:
            for line in self.process.stdout:
                diagnostic.write(line)
                try:
                    self.messages.put(json.loads(line))
                except json.JSONDecodeError:
                    self.messages.put({"event": "text", "message": line.strip()})
        code = self.process.wait()
        self.messages.put({"event": "worker_exit", "code": code})

    def stop(self) -> None:
        if getattr(self,'session_log',None) is not None:
            self.session_log.end_segment(time.monotonic(),'stop_requested')
        if self.stop_file is not None:
            self.stop_file.parent.mkdir(parents=True, exist_ok=True)
            self.stop_file.write_text("stop\n", encoding="utf-8")
            self.status_var.set("正在安全停止并保存日志……")
            self.stop_button.configure(state="disabled")
            self.phase = "stopping"
            self._update_calibration_buttons()

    def _poll_messages(self) -> None:
        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                break
            self._handle_message(message)
            if 'result' in message and self.session_log is not None:
                display = self.latest if self.latest and self.latest.get('timestamp_s')==message.get('timestamp_s') else None
                self.session_log.frame(message,display,self.phase,self.calibration_revision,self.valid_value.get(),self.filter_var.get())
            if "result" in message and self.gt_process is not None and self.gt_process.poll() is None:
                timestamp = float(message["timestamp_s"])
                displayed = self.latest if self.latest and self.latest.get("timestamp_s") == timestamp else None
                if displayed is None or not message["result"].get("valid") or int(message["result"].get("buffer_frames", 0)) < MODEL_CONTEXT_FRAMES:
                    displayed = None
                comparison_model = dict(message['result'], result_latency_ms=max(float(message.get('result_latency_ms',0)), max(0.0,time.monotonic()-timestamp)*1000.0))
                self.gt_pending.append((time.monotonic(), timestamp, comparison_model, displayed, self.phase))
        self._poll_gt_comparisons()
        if self.phase == 'capture_ninety' and self.dynamic_ninety and time.monotonic() >= self.dynamic_end + .75:
            self._finish_dynamic_ninety()
        now = time.monotonic()
        if self.phase == "running" and self.action_started_wall is not None and now - self.action_started_wall >= self.requested_duration:
            self._write_display_log({"event": "action_complete", "elapsed_s": now - self.action_started_wall})
            self.stop()
        elif self.phase not in ("idle", "loading", "running", "stopping") and self.preparation_started_wall is not None and now - self.preparation_started_wall >= PREPARATION_LIMIT_SECONDS:
            self._write_display_log({"event": "preparation_timeout", "limit_s": PREPARATION_LIMIT_SECONDS})
            self.stop()
            self.status_var.set("准备超过5分钟，已请求停止；请重新开始标定")
        self.root.after(40, self._poll_messages)

    def _update_calibration_buttons(self) -> None:
        ready = self.phase in ("calibration_zero_ready", "calibration_ninety_ready", "return_ready")
        preparing = ready or self.phase in ("capture_zero", "capture_ninety")
        self.capture_zero_button.configure(state="normal" if ready else "disabled")
        self.capture_ninety_button.configure(state="normal" if ready and self.elbow_zero_anchor is not None else "disabled")
        self.begin_action_button.configure(state="normal" if self.phase == "return_ready" else "disabled")
        self.skip_calibration_button.configure(state="normal" if preparing else "disabled")

    def _begin_capture(self, reference_deg: int) -> None:
        if self.phase not in ("calibration_zero_ready", "calibration_ninety_ready", "return_ready"):
            return
        if reference_deg == 90 and self.elbow_zero_anchor is None:
            return
        if reference_deg == 90 and not self.session_demo:
            self._begin_dynamic_ninety()
            return
        self.dynamic_ninety = False
        pose = "上臂自然下垂，肘完全伸直（0°）" if reference_deg == 0 else "上臂仍自然下垂，前臂向前，屈肘90°"
        if not messagebox.askyesno("确认外部参考姿态", f"请保持{pose}。\n\n请用量角器或相机确认角度，不要以本程序的模型/动画读数为参考。单个上臂IMU不能确认肘角。\n\n是否已确认并保持该姿态？"):
            return
        self.elbow_calibration = None
        if reference_deg == 0:
            self.elbow_zero_anchor = None
        self.capture_samples.clear()
        self.capture_after_timestamp = time.monotonic()
        self.phase = "capture_zero" if reference_deg == 0 else "capture_ninety"
        self.elbow_filter.reset()
        self._write_display_log({"event": "calibration_capture_start", "reference_deg": reference_deg, "reference_source": "user_confirmed_pose", "timestamp_s": self.capture_after_timestamp})
        self.calibration_var.set(f"正在记录{reference_deg}°参考点 · 先保持{POSE_SETTLING_SECONDS:g}秒替换旧姿态历史，再稳定采样1.5秒")
        self.status_var.set("保持参考姿态不动 · 期间不计算正式动作时长")
        self._update_calibration_buttons()

    def _begin_dynamic_ninety(self) -> None:
        now = time.monotonic()
        samples = getattr(getattr(self, 'gt_matcher', None), 'samples', [])
        process = getattr(self, 'gt_process', None)
        if (process is None or process.poll() is not None or not samples
            or now - samples[-1]['timestamp_s'] > .5 or not samples[-1].get('valid')):
            messagebox.showinfo('需要有效深度参考', '请先连接深度相机并完成下垂置零，确保右肩、肘、腕可见且GT有效，再记录动态90°参考。')
            return
        if not messagebox.askyesno('相机确认的动态90°标定', '先回到右臂自然下垂、肘伸直。\n确认后保持5秒，界面提示后在8秒内屈肘到真实90°；上臂不要抬起。\n仅在相机85～95°的有效配对中取模型单帧最大值，不要求连续3帧。\n单帧峰值可能受尖峰影响；标定不能阻止保持时掉角。\n是否开始？'):
            return
        self.elbow_calibration = None
        self.dynamic_ninety = True
        self.dynamic_pairs = []
        self.capture_samples.clear()
        self.capture_after_timestamp = time.monotonic()
        self.dynamic_start = self.capture_after_timestamp + POSE_SETTLING_SECONDS
        self.dynamic_end = self.dynamic_start + 8.0
        self.phase = 'capture_ninety'
        self.elbow_filter.reset()
        self._write_display_log({'event':'calibration_capture_start','reference_deg':90,
            'reference_source':'camera_confirmed_dynamic','timestamp_s':self.capture_after_timestamp,
            'sampling_start_s':self.dynamic_start,'sampling_end_s':self.dynamic_end,
            'gt_band_deg':[85,95], 'gt_shoulder_max_deg':10})
        self.calibration_var.set('先保持伸直下垂5秒，随后按提示屈肘到90°')
        self.status_var.set('动态标定准备 · 按提示屈肘，不计入正式动作时长')
        self._update_calibration_buttons()

    def _finish_dynamic_ninety(self) -> None:
        try:
            anchor, evidence = select_dynamic_ninety(self.dynamic_pairs,
                shoulder_field=getattr(self,'dynamic_shoulder_field','gt_shoulder_deg'),
                elbow_field=getattr(self,'dynamic_elbow_field','gt_elbow_deg'))
            calibration = TwoPointElbowCalibration.fit(self.elbow_zero_anchor, anchor, allow_single_ninety=True)
        except ValueError as exc:
            self.dynamic_ninety = False
            self._capture_failure(str(exc), time.monotonic())
            return
        self.elbow_calibration = calibration
        self.calibration_revision += 1
        self.phase = 'return_ready'
        self.dynamic_ninety = False
        record = {**calibration.as_record(), 'timestamp_s':time.monotonic(),
            'calibration_revision':self.calibration_revision,'mode':'LIVE',
            'imu_zero_vector':self.imu_zero_vector,'orientation_zero_wxyz':self.orientation_zero,
            'dynamic_evidence':evidence,'sampling_start_s':self.dynamic_start,
            'sampling_end_s':min(self.dynamic_end,time.monotonic()),'sampling_maximum_end_s':self.dynamic_end}
        record['reference'].update(source='zero_user_confirmed; ninety_depth_camera_confirmed_dynamic',
            ninety_source='depth_camera_axes_no_zero_filtered',
            zero_source='automatic_downward_pose' if getattr(self,'auto_flow',None) is not None else 'user_confirmed_straight_pose',
            nominal_ninety_deg=90, accepted_camera_band_deg=[85,95])
        if getattr(self,'dynamic_elbow_field','gt_elbow_deg')=='gt_elbow_relative_deg':
            record['reference'].update(source='stationary_start_and_camera_relative90_dynamic',
                ninety_source='camera_start_relative_filtered',anatomical_angle_accuracy_verified=False,
                camera_start_reference=self.camera_zero.as_record())
        self._write_display_log(record)
        if self.display_log_path is not None:
            export_path = self.display_log_path.with_suffix('.calibration.json')
            export_path.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        self.calibration_var.set(f'动态90°标定完成：m0={calibration.zero.model_deg:.2f}°，m90={anchor.model_deg:.2f}°，比例={calibration.gain:.3f} · 回到下垂后开始动作')
        self.status_var.set('已完成相机动态参考标定；不包含保持锁定')
        self.elbow_filter.reset()
        self._update_calibration_buttons()

    def _capture_failure(self, reason: str, timestamp: float) -> None:
        reference = 0 if self.phase == "capture_zero" else 90
        self.phase = "calibration_zero_ready" if reference == 0 else "calibration_ninety_ready"
        self.capture_samples.clear()
        self._write_display_log({"event": "calibration_capture_rejected", "reference_deg": reference, "timestamp_s": timestamp, "reason": reason})
        self.calibration_var.set(f"{reference}°标定未通过：{reason} · 可重新记录或跳过看原值")
        self.valid_value.set("标定未通过")
        self._update_calibration_buttons()

    def _collect_capture(self, message: dict[str, Any]) -> None:
        if self.phase == 'capture_ninety' and getattr(self,'dynamic_ninety',False):
            now = time.monotonic()
            if now < self.dynamic_start:
                self.calibration_var.set(f'保持下垂伸直 · {self.dynamic_start-now:.1f}秒后开始屈肘')
            elif now <= self.dynamic_end:
                self.calibration_var.set(f'现在屈肘到90°，上臂保持下垂 · 采集剩余{self.dynamic_end-now:.1f}秒')
            else:
                self.calibration_var.set('等待最后的相机对齐结果……')
            return
        timestamp = float(message["timestamp_s"])
        if timestamp < self.capture_after_timestamp:
            return  # A queued frame from before the user's pose confirmation is not a reference.
        settling_remaining = self.capture_after_timestamp + POSE_SETTLING_SECONDS - timestamp
        if settling_remaining > 1e-9:
            self.calibration_var.set(f"请继续保持参考姿态 · 等待旧姿态退出模型历史，还需 {settling_remaining:.1f} 秒")
            return
        result = message.get("result", {})
        count = int(result.get("buffer_frames", 0))
        if not result.get("valid") or count < MODEL_CONTEXT_FRAMES:
            if self.capture_samples:
                self._capture_failure("输入中断或模型重新预热，请保持姿态后重试", timestamp)
            else:
                self.calibration_var.set(f"等待连续完整模型窗口 {count}/{MODEL_CONTEXT_FRAMES} · 请继续保持参考姿态")
            return
        if max(float(message.get("result_latency_ms", 0.0)), max(0.0, time.monotonic() - timestamp) * 1000.0) > 500:
            self._capture_failure("结果总年龄超过500毫秒，请检查采集/推理速度", timestamp)
            return
        features = message.get("features", {})
        gyro = [features.get(f"gyro_{axis}_deg_s_2") for axis in "xyz"]
        acceleration = [features.get(f"acc_{axis}_m_s2_2") for axis in "xyz"]
        if any(value is None or not math.isfinite(value) for value in gyro + acceleration) or math.sqrt(sum(value * value for value in gyro)) > 5 or abs(math.sqrt(sum(value * value for value in acceleration)) - 9.80665) > 1.5:
            self._capture_failure("上臂IMU不稳定，请保持上臂自然下垂不动", timestamp)
            return
        angle = float(result.get("elbow_deg", math.nan))
        if not math.isfinite(angle):
            self._capture_failure("模型肘角不是有效数值", timestamp)
            return
        self.capture_samples.append((timestamp, angle))
        elapsed = timestamp - self.capture_samples[0][0]
        reference = 0 if self.phase == "capture_zero" else 90
        self.calibration_var.set(f"记录{reference}° · 连续稳定采样剩余 {max(0.0, CAPTURE_SECONDS - elapsed):.1f} 秒")
        if elapsed + 1e-9 < CAPTURE_SECONDS:
            return
        try:
            anchor = summarize_anchor(self.capture_samples, min_samples=20, min_duration_s=CAPTURE_SECONDS, max_gap_s=.1)
            if reference == 0:
                self.elbow_zero_anchor = anchor
                self.phase = "calibration_ninety_ready"
                self._write_display_log({"event": "calibration_zero_anchor", "timestamp_s": timestamp, "model_deg": anchor.model_deg, "sample_count": anchor.count, "spread_deg": anchor.spread_deg, "reference_deg": 0, "reference_source": "user_confirmed_pose"})
                self.calibration_var.set(f"0°点记录成功，模型原值 {anchor.model_deg:.2f}° · 先下垂伸直，点击相机动态标定90°后按提示屈肘")
            else:
                calibration = TwoPointElbowCalibration.fit(self.elbow_zero_anchor, anchor)
                self.elbow_calibration = calibration
                self.calibration_revision += 1
                self.phase = "return_ready"
                record = {**calibration.as_record(), "timestamp_s": timestamp, "calibration_revision": self.calibration_revision, "mode": "LIVE", "imu_zero_vector": self.imu_zero_vector, "orientation_zero_wxyz": self.orientation_zero}
                self._write_display_log(record)
                if self.display_log_path is not None:
                    export_path = self.display_log_path.with_suffix(".calibration.json")
                    export_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                    self._write_display_log({"event": "calibration_export", "path": str(export_path), "calibration_revision": self.calibration_revision})
                self.calibration_var.set(f"已完成两点标定 · m0={calibration.zero.model_deg:.2f}°，m90={calibration.ninety.model_deg:.2f}°，比例={calibration.gain:.3f} · 回到下垂后开始正式动作")
        except ValueError as exc:
            self._capture_failure(str(exc), timestamp)
            return
        self.capture_samples.clear()
        self.elbow_filter.reset()
        self._update_calibration_buttons()

    def _skip_calibration(self) -> None:
        if self.phase not in ("calibration_zero_ready", "calibration_ninety_ready", "capture_zero", "capture_ninety", "return_ready"):
            return
        if not messagebox.askyesno("跳过肘角标定", "将直接显示模型原值，不减零偏、不乘比例。\n\n请先回到右臂自然下垂、肘伸直的准备姿态，是否开始？"):
            return
        self.elbow_calibration = None
        self.elbow_zero_anchor = None
        self.dynamic_ninety = False
        self.capture_samples.clear()
        self.calibration_var.set("肘角未标定 · 显示模型原值（仅滤波，不扣零偏、不乘比例）")
        self._write_display_log({"event": "calibration_skipped", "source": "user_choice", "elbow_source": "uncalibrated_model_raw"})
        self._start_action_countdown()

    def _begin_action(self) -> None:
        if self.phase != "return_ready" or self.elbow_calibration is None:
            return
        if messagebox.askyesno("开始正式动作", "请回到躯干直立、右臂自然下垂、肘伸直的姿态。\n\n确认后倒计时3秒，再开始本轮动作。是否已准备好？"):
            self._start_action_countdown()

    def _start_action_countdown(self) -> None:
        self.phase = "action_countdown"
        self.action_countdown_until = time.monotonic() + 3.0
        self.shoulder_filter.reset()
        self.elbow_filter.reset()
        self.status_var.set("3秒后开始本轮正式动作")
        self._write_display_log({"event": "action_countdown", "calibration_revision": self.calibration_revision if self.elbow_calibration else None, "elbow_source": "two_point_calibrated_model" if self.elbow_calibration else "uncalibrated_model_raw"})
        self._update_calibration_buttons()

    def _handle_message(self, message: dict[str, Any]) -> None:
        if message.get('event')=='log_export_done':
            self.exporting_log=False
            self.log_status.set(message['message'])
            if self.process is None:self.start_button.configure(state='normal')
            return
        if message.get("event") == "gt_sample":
            self.gt_matcher.add(message)
            with (self.gt_output_dir / "reference.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n")
            return
        if message.get("event") == "gt_status":
            self.gt_value.set(message.get("message", ""))
            return
        event = message.get("event")
        if event:
            labels = {
                "model_ready": "模型加载完成",
                "devices_ready": "设备检查通过",
                "ready": "准备开始",
                "start": "正在实时推理",
                "complete": "本次动作已完成",
                "stopped": "已安全停止",
                "warning": message.get("message", "DEMO 模式"),
                "error": message.get("message", "运行错误"),
                "text": message.get("message", ""),
            }
            if event == "countdown":
                self.status_var.set(f"{message.get('seconds')} 秒后开始")
            elif event == "worker_exit":
                code = int(message.get("code", 0))
                self.status_var.set("已结束" if code == 0 else f"运行失败：{self.last_worker_error or '请查看后台日志'}")
                self.process = None
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if self.stop_file:
                    self.stop_file.unlink(missing_ok=True)
                self.phase = "idle"
                self._update_calibration_buttons()
                if getattr(self,'session_log',None) is not None:
                    self._poll_gt_comparisons(force=True)
                    logger=self.session_log
                    self.exporting_log=True
                    self.start_button.configure(state='disabled')
                    end=time.monotonic()
                    def export_session():
                        try:
                            logger.close(end,code)
                            text=f'离线候选CSV已保存：{logger.output.with_suffix(".offline.csv").name}'
                        except Exception as exc:
                            text=f'离线CSV导出失败，原始日志保留：{exc}'
                        self.messages.put({'event':'log_export_done','message':text})
                    threading.Thread(target=export_session,daemon=True).start()
                if code != 0:
                    messagebox.showerror("运行失败", f"{self.last_worker_error or ('后台退出代码：' + str(code))}\n\n详细日志：{self.worker_log_path}")
            else:
                self.status_var.set(str(labels.get(event, event)))
                if event == "error":
                    self.last_worker_error = str(message.get("message", "运行错误"))
                if event == "start":
                    self.phase = "zeroing"
                    self.preparation_started_wall = time.monotonic()
                    self.status_var.set("置零准备：躯干直立、右臂自然垂直放下、肘伸直")
            return

        result = message.get("result", {})
        if hasattr(self, 'latency_value'):
            latency = max(float(message.get('result_latency_ms',0.0)), (time.monotonic()-float(message.get('timestamp_s',time.monotonic())))*1000)
            self.latency_value.set(f"{max(0,latency):.0f} ms")
        valid = bool(result.get("valid"))
        timestamp = float(message["timestamp_s"])
        model_elbow = float(result.get("elbow_deg", math.nan))
        if valid and math.isfinite(model_elbow):
            self.model_elbow_value.set(f"{model_elbow:.1f}°")
        else:
            self.model_elbow_value.set("--.-°")
        if self.phase in ("capture_zero", "capture_ninety"):
            self._collect_capture(message)
        features = message.get("features", {})
        acceleration = tuple(features.get(f"acc_{axis}_m_s2_2") for axis in "xyz")
        if any(value is None or not math.isfinite(value) for value in acceleration):
            self.shoulder_filter.reset()
            self.elbow_filter.reset()
            self.valid_value.set("输入中断")
            self._write_display_log({"timestamp_s": timestamp, "valid": False, "reason": result.get("reason", "invalid_imu"), "phase": self.phase})
            if self.phase == "zeroing":
                self.zero_samples.clear()
                self.orientation_samples.clear()
                self.zero_started_timestamp = None
            return
        norm = math.sqrt(sum(value * value for value in acceleration))
        if norm < 1e-6:
            return

        if self.phase == "zeroing":
            if self.zero_started_timestamp is None:
                self.zero_started_timestamp = timestamp
            gyro = [features.get(f"gyro_{axis}_deg_s_2") for axis in "xyz"]
            if any(value is None or not math.isfinite(value) for value in gyro) or math.sqrt(sum(value * value for value in gyro)) > 5 or abs(norm - 9.80665) > 1.5:
                self.zero_samples.clear()
                self.orientation_samples.clear()
                self.zero_started_timestamp = None
                self.status_var.set("IMU置零：请保持自然下垂静止，检测到移动，重新计时")
                return
            self.zero_samples.append(acceleration)
            orientation = message.get('imu_orientation_wxyz')
            if orientation is not None:
                if self.orientation_samples and sum(a*b for a,b in zip(self.orientation_samples[0],orientation)) < 0:
                    orientation = tuple(-value for value in orientation)
                self.orientation_samples.append(orientation)
            elapsed = timestamp - self.zero_started_timestamp
            zero_seconds = getattr(self, "zero_seconds", float(self.zero_var.get()))
            remaining = max(0.0, zero_seconds - elapsed)
            self.valid_value.set("置零中")
            self.status_var.set(f"置零准备：右臂自然垂直放下、肘伸直，保持不动 {remaining:0.1f} 秒")
            if elapsed < zero_seconds:
                return
            if not self.session_demo and len(self.orientation_samples) < 12:
                self.status_var.set('保持自然下垂 · 等待IMU直接四元数完成三维置零')
                return
            if self.orientation_samples:
                q = tuple(sum(item[i] for item in self.orientation_samples)/len(self.orientation_samples) for i in range(4))
                qnorm = math.sqrt(sum(v*v for v in q))
                self.orientation_zero = tuple(v/qnorm for v in q)
            self.imu_zero_vector = tuple(statistics.median(item[axis] for item in self.zero_samples) for axis in range(3))
            self.shoulder_filter.reset()
            self.elbow_filter.reset()
            self._write_display_log({"event": "imu_zero", "timestamp_s": timestamp, "imu_zero_vector": self.imu_zero_vector, "orientation_zero_wxyz": self.orientation_zero, "elbow_offset_applied": False, "elbow_source": "uncalibrated_model_raw"})
            self.shoulder_value.set("0.0°")
            if self.session_demo:
                self.calibration_var.set("DEMO未标定 · CSV没有外部0°/90°参考姿态，直接显示模型原值")
                self._write_display_log({"event": "calibration_skipped", "source": "demo_no_reference", "elbow_source": "uncalibrated_model_raw"})
                self._start_action_countdown()
            else:
                self.phase = "calibration_zero_ready"
                self.calibration_var.set("肩部IMU置零完成 · 肘角未标定，当前显示模型原值；先确认伸直0°并记录")
                self.status_var.set("请按顺序记录肘角0°、90°；准备期间不计入正式动作时间")
                self._update_calibration_buttons()
            return

        if self.phase == "action_countdown":
            remaining = self.action_countdown_until - time.monotonic()
            if remaining > 0:
                self.status_var.set(f"置零完成 · {math.ceil(remaining)} 秒后开始本轮动作")
                return
            self.phase = "running"
            self.action_started_timestamp = timestamp
            self.action_started_wall = time.monotonic()
            if getattr(self,'session_log',None) is not None:
                self.session_log.begin_segment(self.action_var.get(),timestamp,automatic=True)
            self.timestamps.clear(); self.shoulders.clear(); self.elbows.clear(); self.model_elbows.clear(); self.wrists.clear()
            if hasattr(self, 'gt_elbows'):
                self.gt_elbows.clear()
            self.status_var.set("正式动作进行中 · 肘角两点标定值" if self.elbow_calibration else "正式动作进行中 · 肘角未标定原值")
            self._write_display_log({"event": "action_start", "timestamp_s": timestamp, "duration_s": self.requested_duration, "calibration_revision": self.calibration_revision if self.elbow_calibration else None})

        if self.phase not in ("running", "calibration_zero_ready", "calibration_ninety_ready", "capture_zero", "capture_ninety", "return_ready"):
            return
        if not valid or not math.isfinite(model_elbow):
            self.shoulder_filter.reset()
            self.elbow_filter.reset()
            self.orientation_smoothed = None
            reason = result.get("reason", "nonfinite_model_output")
            self.valid_value.set("重新预热" if reason == "warmup" else "输入中断")
            self._write_display_log({"timestamp_s": timestamp, "valid": False, "reason": reason, "phase": self.phase, "buffer_frames": result.get("buffer_frames", 0)})
            return
        if not self.session_demo and int(result.get("buffer_frames", 0)) < MODEL_CONTEXT_FRAMES:
            self.shoulder_filter.reset()
            self.elbow_filter.reset()
            self.valid_value.set(f"恢复 {result.get('buffer_frames', 0)}/200")
            self._write_display_log({"timestamp_s": timestamp, "valid": False, "model_valid": True, "reason": "display_context_warmup", "model_elbow_deg": model_elbow, "buffer_frames": result.get("buffer_frames", 0), "phase": self.phase})
            return
        zero_norm = math.sqrt(sum(value * value for value in self.imu_zero_vector))
        cosine = sum(acceleration[axis] * self.imu_zero_vector[axis] for axis in range(3)) / (norm * zero_norm)
        shoulder = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
        calibrated_elbow = self.elbow_calibration.apply(model_elbow) if self.elbow_calibration else None
        elbow = calibrated_elbow if calibrated_elbow is not None else model_elbow
        raw_shoulder, raw_elbow = shoulder, elbow
        preset = self.filter_var.get()
        if preset != "关闭":
            std, acceleration_std = {"灵敏": (1., 120.), "均衡": (2., 80.), "稳定": (3., 50.)}[preset]
            for estimate in (self.shoulder_filter, self.elbow_filter):
                estimate.r, estimate.q = std ** 2, acceleration_std ** 2
            shoulder = self.shoulder_filter.update(timestamp, shoulder)
            elbow = self.elbow_filter.update(timestamp, elbow)
        else:
            self.shoulder_filter.reset()
            self.elbow_filter.reset()
        orientation = message.get('imu_orientation_wxyz')
        if self.orientation_zero is not None and orientation is None:
            self.valid_value.set('IMU姿态过期')
            self.orientation_smoothed = None
            self.shoulder_filter.reset()
            self.elbow_filter.reset()
            self._write_display_log({"timestamp_s": timestamp, "valid": False, "model_valid": True, "reason": "stale_imu_orientation", "model_elbow_deg": model_elbow, "phase": self.phase})
            return
        source = "two_point_calibrated_model" if self.elbow_calibration else "uncalibrated_model_raw"
        unconstrained_elbow = elbow
        elbow = max(0.0, elbow)
        control_elbow = self.elbow_control.update(timestamp, elbow)
        self.control_value.set(f'肘控制目标：{control_elbow:.1f}° · 演示平滑输出，60°/s、180°/s²；非模型原值')
        self.valid_value.set("已标定" if self.elbow_calibration else "未标定原值")
        display_record = {"timestamp_s": timestamp, "valid": True, "filter": preset, "model_elbow_deg": model_elbow, "calibrated_elbow_deg": calibrated_elbow, "elbow_source": source, "calibration_revision": self.calibration_revision if self.elbow_calibration else None, "raw_shoulder_deg": raw_shoulder, "raw_elbow_deg": raw_elbow, "filtered_shoulder_deg": shoulder, "unconstrained_filtered_elbow_deg":unconstrained_elbow,"filtered_elbow_deg": elbow,"control_elbow_deg":control_elbow,"control_velocity_deg_s":self.elbow_control.velocity,"control_max_speed_deg_s":60.,"control_max_acceleration_deg_s2":180., "buffer_frames": result.get("buffer_frames", 0), "phase": self.phase}
        # The schematic uses display angles; all original model XYZ stays in the raw log.
        forearm_angle = math.radians(shoulder + control_elbow)
        wrist = (
            0.0,
            UPPER_ARM_M * math.sin(math.radians(shoulder)) + FOREARM_M * math.sin(forearm_angle),
            -UPPER_ARM_M * math.cos(math.radians(shoulder)) - FOREARM_M * math.cos(forearm_angle),
        )
        elbow_xyz = (0.0, UPPER_ARM_M * math.sin(math.radians(shoulder)), -UPPER_ARM_M * math.cos(math.radians(shoulder)))
        if self.orientation_zero is not None:
            if self.orientation_smoothed is None:
                self.orientation_smoothed = orientation
            else:
                if sum(a*b for a,b in zip(self.orientation_smoothed,orientation)) < 0:
                    orientation = tuple(-v for v in orientation)
                q = tuple(a + .35*(b-a) for a,b in zip(self.orientation_smoothed,orientation))
                qnorm = math.sqrt(sum(v*v for v in q))
                self.orientation_smoothed = tuple(v/qnorm for v in q)
            elbow_xyz, wrist = arm_points(self.orientation_zero, self.orientation_smoothed, control_elbow, UPPER_ARM_M, FOREARM_M)
            display_record['imu_upper_arm_xyz'] = tuple(value / UPPER_ARM_M for value in elbow_xyz)
        self._write_display_log(display_record)
        self._write_display_log({'timestamp_s':timestamp,'event':'3d_pose','elbow_xyz_m':elbow_xyz,'wrist_xyz_m':wrist,'orientation_wxyz':orientation,'source':'imu_quaternion_and_smoothed_control_target' if self.orientation_zero else 'demo_control_planar','control_elbow_deg':control_elbow,'phase':self.phase})
        self.latest = dict(result)
        self.latest["shoulder_deg"] = shoulder
        self.latest["elbow_deg"] = elbow
        self.latest["wrist_rel_xyz_m"] = wrist
        self.latest['elbow_xyz_m'] = elbow_xyz
        self.latest['control_elbow_deg'] = control_elbow
        if self.phase == "running":
            self.timestamps.append(timestamp)
            self.shoulders.append(shoulder)
            self.elbows.append(elbow)
            self.model_elbows.append(model_elbow)
            if hasattr(self, 'gt_elbows'):
                self.gt_elbows.append(math.nan)
            self.wrists.append(wrist)  # type: ignore[arg-type]
        self.shoulder_value.set(f"{shoulder:5.1f}°")
        self.elbow_value.set(f"{elbow:5.1f}°")
        self.fps_value.set(f"{float(result.get('inference_ms', 0.0)):5.1f} ms")
        self._render()
        if self.phase == "running" and self.action_started_timestamp is not None and timestamp - self.action_started_timestamp >= self.requested_duration:
            self.status_var.set("正式动作完成 · 正在保存日志")
            self.stop()

    def _write_display_log(self, record) -> None:
        self.sim_sender.send(dict(record, mode="DEMO" if self.session_demo else "LIVE"))
        if getattr(self,'session_log',None) is not None and 'event' in record and record['event'] != '3d_pose':
            self.session_log.event(dict(record,timestamp_s=record.get('timestamp_s',time.monotonic())))
        if self.display_log_path is not None:
            with self.display_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _mark_log(self,event):
        logger=self.session_log
        if self.phase!='running' or logger is None or logger.closed:
            self.log_status.set('请先完成准备并开始正式动作，再标记分段')
            return
        now=time.monotonic()
        if event=='segment_start':logger.begin_segment(self.action_var.get().strip() or 'unnamed',now)
        elif event=='segment_end':logger.end_segment(now)
        else:logger.mark_stage(event,now)
        self.log_status.set(f'已标记：{event} · {self.action_var.get()}（人工标记，非自动识别）')

    def _render(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 600)
        height = max(canvas.winfo_height(), 500)
        gap = 12
        top_h = height * 0.58
        self._panel(0, 0, width, top_h, "三维控制目标示意（肘角平滑）· 拖动旋转 / 滚轮缩放 / 双击恢复视角")
        self._draw_arm_3d(width, top_h)
        chart_y = top_h + gap
        chart_h = height - chart_y
        self._panel(0, chart_y, width, height, "实时关节角 · 最近 10 秒")
        self._draw_chart(0, chart_y, width, chart_h)

    def _begin_rotation(self, event) -> None:
        self.drag_origin = (event.x, event.y) if event.y < self.canvas.winfo_height() * .58 else None

    def _rotate_camera(self, event) -> None:
        if self.drag_origin is None:
            return
        x, y = self.drag_origin
        self.camera_yaw += (event.x - x) * .008
        self.camera_pitch = max(-1.2, min(1.2, self.camera_pitch + (event.y - y) * .008))
        self.drag_origin = (event.x, event.y)
        self._render()

    def _zoom_camera(self, event) -> None:
        self.camera_zoom = max(.5, min(1.8, self.camera_zoom * (1.1 if event.delta > 0 else 1 / 1.1)))
        self._render()

    def _reset_camera(self, _event=None) -> None:
        self.camera_yaw, self.camera_pitch, self.camera_zoom = -.65, .25, 1.0
        self._render()

    def _draw_arm_3d(self, width: float, height: float) -> None:
        scale = min(width * .65, height * .85) * self.camera_zoom
        yaw, pitch = self.camera_yaw, self.camera_pitch

        def project(point):
            x, y, z = point
            z += .25
            horizontal = x * math.cos(yaw) - y * math.sin(yaw)
            depth = x * math.sin(yaw) + y * math.cos(yaw)
            vertical = z * math.cos(pitch) - depth * math.sin(pitch)
            distance = 2.5 + depth * math.cos(pitch) + z * math.sin(pitch)
            perspective = 2.5 / distance
            return width * .5 + horizontal * scale * perspective, height * .52 - vertical * scale * perspective

        def segment(p, q, color, thickness=1):
            self.canvas.create_line(*project(p), *project(q), fill=color, width=thickness, capstyle="round")

        for i in range(-4, 5):
            v = i * .15
            segment((v, -.6, -.6), (v, .6, -.6), GRID)
            segment((-.6, v, -.6), (.6, v, -.6), GRID)
        for endpoint, label, color in (((.22,0,0),"X",RED),((0,.22,0),"Y 前方",GREEN),((0,0,.22),"Z 上方",CYAN)):
            segment((0,0,0), endpoint, color, 2)
            self.canvas.create_text(*project(endpoint), text=label, fill=color, anchor="sw")
        shoulder = math.radians(float(self.latest.get("shoulder_deg", 0)) if self.latest else 0)
        flexion = math.radians(float(self.latest.get("elbow_deg", 0)) if self.latest else 0)
        elbow = (0, UPPER_ARM_M * math.sin(shoulder), -UPPER_ARM_M * math.cos(shoulder))
        wrist = (0, elbow[1] + FOREARM_M * math.sin(shoulder + flexion), elbow[2] - FOREARM_M * math.cos(shoulder + flexion))
        if self.latest:
            elbow = self.latest.get('elbow_xyz_m', elbow)
            wrist = self.latest.get('wrist_rel_xyz_m', wrist)
        segment((-.15,0,0), (0,0,0), MUTED, 10)
        segment((-.15,0,.05), (-.15,0,-.5), MUTED, 12)
        trail = list(self.wrists)
        for p, q in zip(trail, trail[1:]):
            segment(p, q, "#3c7896", 2)
        segment((0,0,0), elbow, CYAN, 12)
        segment(elbow, wrist, YELLOW, 10)
        for point, label, color in (((0,0,0),"肩",GREEN),(elbow,"肘",CYAN),(wrist,"腕",YELLOW)):
            x, y = project(point)
            self.canvas.create_oval(x-8,y-8,x+8,y+8,fill=color,outline=TEXT,width=2)
            self.canvas.create_text(x+14,y,text=label,fill=TEXT,anchor="w")
        self.canvas.create_text(14,height-16,text="上臂 27 cm / 前臂 23 cm · 肩肘屈伸构造的示意姿态",fill=MUTED,anchor="sw")

    def _panel(self, x0: float, y0: float, x1: float, y1: float, title: str) -> None:
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=PANEL, outline=GRID, width=1)
        self.canvas.create_text(x0 + 14, y0 + 14, text=title, fill=TEXT, anchor="nw", font=("Microsoft YaHei UI", 10, "bold"))

    def _draw_arm(self, x0: float, y0: float, width: float, height: float, a: int, b: int) -> None:
        cx, cy = x0 + width / 2, y0 + height * 0.52
        scale = min(width, height) * 0.75
        shoulder_angle = float(self.latest.get("shoulder_deg", 0.0)) if self.latest else 0.0
        elbow = (
            0.0,
            UPPER_ARM_M * math.sin(math.radians(shoulder_angle)),
            -UPPER_ARM_M * math.cos(math.radians(shoulder_angle)),
        )
        wrist = tuple(self.latest.get("wrist_rel_xyz_m", (0.0, 0.0, -0.50))) if self.latest else (0.0, 0.0, -0.50)

        def project(point: tuple[float, float, float]) -> tuple[float, float]:
            return cx + point[a] * scale, cy - point[b] * scale

        for radius, color in ((0.30, GRID), (0.15, GRID)):
            self.canvas.create_oval(cx-radius*scale, cy-radius*scale, cx+radius*scale, cy+radius*scale, outline=color)
        trail = list(self.wrists)
        if len(trail) > 1:
            points = [coordinate for point in trail for coordinate in project(point)]
            self.canvas.create_line(*points, fill="#3c7896", width=2, smooth=True)
        shoulder_xy, elbow_xy, wrist_xy = project((0.0, 0.0, 0.0)), project(elbow), project(wrist)
        self.canvas.create_line(*shoulder_xy, *elbow_xy, fill=CYAN, width=7, capstyle="round")
        self.canvas.create_line(*elbow_xy, *wrist_xy, fill=YELLOW, width=7, capstyle="round")
        for point, color in ((shoulder_xy, GREEN), (elbow_xy, CYAN), (wrist_xy, YELLOW)):
            self.canvas.create_oval(point[0]-7, point[1]-7, point[0]+7, point[1]+7, fill=color, outline="#ffffff")

    def _draw_chart(self, x0: float, y0: float, width: float, height: float) -> None:
        left, right, top, bottom = x0 + 54, x0 + width - 18, y0 + 42, y0 + height - 28
        lower, upper = chart_bounds(list(self.shoulders) + list(self.elbows) + list(self.model_elbows) + list(self.gt_elbows))
        step = max(30, math.ceil((upper - lower) / 180) * 30)
        for angle in range(int(lower), int(upper) + 1, step):
            y = bottom - (angle - lower) / (upper - lower) * (bottom - top)
            self.canvas.create_line(left, y, right, y, fill=GRID)
            self.canvas.create_text(left - 10, y, text=str(angle), fill=MUTED, anchor="e", font=("Segoe UI", 8))
        if len(self.shoulders) < 2:
            self.canvas.create_text((left+right)/2, (top+bottom)/2, text="等待有效模型输出……", fill=MUTED)
            return
        count = len(self.shoulders)
        def line(values: deque[float], color: str) -> None:
            points: list[float] = []
            for index, value in enumerate(values):
                if not math.isfinite(value):
                    if len(points) >= 4:
                        self.canvas.create_line(*points, fill=color, width=2)
                    points.clear()
                    continue
                x = left + index / max(count - 1, 1) * (right - left)
                y = bottom - (value - lower) / (upper - lower) * (bottom - top)
                points.extend((x, y))
            if len(points) >= 4:
                self.canvas.create_line(*points, fill=color, width=2)
        line(self.shoulders, CYAN); line(self.model_elbows, MUTED); line(self.elbows, YELLOW)
        line(self.gt_elbows, GREEN)
        self.canvas.create_text(left + 8, top + 8, text="肘GT参考", fill=GREEN, anchor="w")
        self.canvas.create_text(right - 310, top + 8, text="肩角", fill=CYAN, anchor="w")
        self.canvas.create_text(right - 245, top + 8, text="肘模型原值", fill=MUTED, anchor="w")
        self.canvas.create_text(right - 115, top + 8, text="肘显示值", fill=YELLOW, anchor="w")

    def _close(self) -> None:
        self._stop_gt()
        if self.exporting_log or self.process is not None or (self.gt_process is not None and self.gt_process.poll() is None):
            self.stop()
            self.root.after(500, self._wait_then_close)
        else:
            self.root.destroy()

    def _wait_then_close(self) -> None:
        if self.exporting_log or (self.process is not None and self.process.poll() is None) or (self.gt_process is not None and self.gt_process.poll() is None):
            self.root.after(250, self._wait_then_close)
        else:
            self.root.destroy()


def main() -> int:
    root = tk.Tk()
    RealtimeViewer(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--self-check-output":
        # Packaging smoke test: build the actual bundled UI without showing a window
        # or opening any serial/BLE device. This is not a sensor accuracy test.
        check_root = tk.Tk()
        check_root.withdraw()
        check_viewer = RealtimeViewer(check_root)
        check_root.update_idletasks()
        check_report = {
            "ui_initialized": True,
            "frozen": bool(getattr(sys, "frozen", False)),
            "app_dir": str(APP_DIR),
            "calibration_method": "two_point_0_90",
            "calibration_buttons": 4,
            "initial_phase": check_viewer.phase,
            "no_devices_opened": True,
        }
        Path(sys.argv[2]).write_text(json.dumps(check_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        check_root.destroy()
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "--bridge-worker":
        del sys.argv[1]
        raise SystemExit(worker_entry())
    raise SystemExit(main())
