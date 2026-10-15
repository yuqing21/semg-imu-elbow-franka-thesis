"""实时检查六通道 Arduino 包络 sEMG 信号。"""

from __future__ import annotations

import argparse
from collections import deque
import queue
import statistics
import sys
import threading
import time
from typing import Any

from .channel_config import SEMG_MUSCLE_DISPLAY_NAMES
from .formats import parse_semg_line


MUSCLE_NAMES = SEMG_MUSCLE_DISPLAY_NAMES


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _run_text_check(port: str, baudrate: int, seconds: float) -> int:
    """保留无图形界面时可用的文本检查模式。"""
    try:
        import serial
    except ImportError as exc:  # pragma: no cover - depends on hardware environment
        raise SystemExit("缺少 pyserial，请安装 requirements-hardware.txt") from exc

    valid_samples = []
    valid_times: list[float] = []
    invalid_lines: list[tuple[str, str]] = []
    started = time.monotonic()
    with serial.Serial(port, baudrate, timeout=0.5) as device:
        device.reset_input_buffer()
        while time.monotonic() - started < seconds:
            line = device.readline().decode("ascii", errors="replace").strip()
            if not line:
                continue
            try:
                valid_samples.append(parse_semg_line(line))
                valid_times.append(time.monotonic())
            except ValueError as exc:
                if len(invalid_lines) < 5:
                    invalid_lines.append((line, str(exc)))

    elapsed = max(time.monotonic() - started, 1e-9)
    if len(valid_times) >= 2:
        observed_rate = (len(valid_times) - 1) / max(valid_times[-1] - valid_times[0], 1e-9)
    else:
        observed_rate = len(valid_samples) / elapsed
    print(f"串口: {port} @ {baudrate}")
    print(f"有效样本: {len(valid_samples)}")
    print(f"有效数据段采样率: {observed_rate:.1f} Hz")
    if valid_samples:
        print(f"首个样本: {valid_samples[0]}")
        print(f"末个样本: {valid_samples[-1]}")
    if invalid_lines:
        print(f"无法解析的示例: {invalid_lines}")
    if not valid_samples:
        print("未检测到目标格式；请检查串口、波特率和设备输出。")
        return 1
    return 0


class SemgMonitorApp:
    """Tk + Matplotlib 实时监视器；串口读取放在后台线程。"""

    def __init__(self, root: Any, port: str, baudrate: int, history_s: float) -> None:
        import tkinter as tk
        from tkinter import ttk

        from matplotlib import rcParams
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        rcParams["axes.unicode_minus"] = False

        self.root = root
        self.tk = tk
        self.ttk = ttk
        self.port = port
        self.baudrate = baudrate
        self.history_s = history_s
        self.events: queue.Queue[tuple[Any, ...]] = queue.Queue(maxsize=20_000)
        self.stop_event = threading.Event()
        self.reader_thread: threading.Thread | None = None

        max_points = max(2_000, int(history_s * 1_000))
        self.sample_times: deque[float] = deque(maxlen=max_points)
        self.channels = [deque(maxlen=max_points) for _ in range(6)]
        self.rate_times: deque[float] = deque(maxlen=5_000)
        self.baseline: tuple[float, ...] | None = None
        self.baseline_until: float | None = None
        self.baseline_samples: list[list[int]] = [[] for _ in range(6)]
        self.valid_frames = 0
        self.parse_errors = 0
        self.connected = False

        root.title("六通道 sEMG 电极贴放检查")
        root.geometry("1280x860")
        root.minsize(980, 700)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        controls = ttk.Frame(root, padding=(10, 8))
        controls.pack(fill=tk.X)
        ttk.Label(
            controls,
            text=f"设备：{port}  |  {baudrate} baud",
            font=("Microsoft YaHei UI", 11, "bold"),
        ).pack(side=tk.LEFT)

        self.connect_button = ttk.Button(controls, text="连接", command=self._start_reader)
        self.connect_button.pack(side=tk.RIGHT, padx=(6, 0))
        self.disconnect_button = ttk.Button(
            controls, text="断开", command=self._stop_reader, state=tk.DISABLED
        )
        self.disconnect_button.pack(side=tk.RIGHT, padx=(6, 0))
        self.baseline_button = ttk.Button(
            controls, text="记录静息基线（3秒）", command=self._capture_baseline
        )
        self.baseline_button.pack(side=tk.RIGHT, padx=(6, 14))

        self.status_var = tk.StringVar(value="正在连接……")
        ttk.Label(root, textvariable=self.status_var, padding=(10, 0, 10, 5)).pack(fill=tk.X)

        figure = Figure(figsize=(12, 7), dpi=100, constrained_layout=True)
        self.axes = []
        self.lines = []
        self.metric_texts = []
        for index, muscle in enumerate(MUSCLE_NAMES):
            axis = figure.add_subplot(2, 3, index + 1)
            axis.set_title(f"CH{index + 1}  {muscle}", fontsize=11)
            axis.set_xlim(-history_s, 0)
            axis.set_ylim(0, 1023)
            axis.grid(True, alpha=0.25)
            axis.set_xlabel("最近时间（秒）")
            axis.set_ylabel("包络 ADC")
            (line,) = axis.plot([], [], color="#177ddc", linewidth=1.2)
            metric = axis.text(
                0.02,
                0.94,
                "等待数据",
                transform=axis.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
            self.axes.append(axis)
            self.lines.append(line)
            self.metric_texts.append(metric)

        self.canvas = FigureCanvasTkAgg(figure, master=root)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8)

        guide = (
            "使用顺序：放松 → 点击“记录静息基线” → 依次做肩前屈、肩后伸、肘屈曲、"
            "肘伸展、握拳、张手。目标通道应重复升高；持续贴近 0/1023 会显示饱和警告。"
        )
        ttk.Label(root, text=guide, padding=(10, 5, 10, 9), wraplength=1200).pack(fill=tk.X)

        self._start_reader()
        self.root.after(50, self._update)

    def _put_event(self, event: tuple[Any, ...]) -> None:
        try:
            self.events.put_nowait(event)
        except queue.Full:
            pass

    def _start_reader(self) -> None:
        if self.reader_thread is not None and self.reader_thread.is_alive():
            return
        self.stop_event = threading.Event()
        self.status_var.set(f"正在连接 {self.port}……")
        self.connect_button.configure(state=self.tk.DISABLED)
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()

    def _stop_reader(self) -> None:
        self.stop_event.set()
        self.status_var.set("正在断开……")

    def _reader_loop(self) -> None:
        try:
            import serial

            with serial.Serial(self.port, self.baudrate, timeout=0.2) as device:
                device.reset_input_buffer()
                self._put_event(("opened",))
                while not self.stop_event.is_set():
                    line = device.readline().decode("ascii", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        sample = parse_semg_line(line)
                    except ValueError:
                        self._put_event(("parse_error",))
                        continue
                    self._put_event(("sample", time.monotonic(), sample.channels))
        except Exception as exc:  # pragma: no cover - hardware/driver dependent
            self._put_event(("error", str(exc)))
        finally:
            self._put_event(("closed",))

    def _capture_baseline(self) -> None:
        if not self.connected:
            self.status_var.set("设备尚未连接，不能记录基线。")
            return
        self.baseline_samples = [[] for _ in range(6)]
        self.baseline_until = time.monotonic() + 3.0
        self.baseline_button.configure(state=self.tk.DISABLED)
        self.status_var.set("正在记录静息基线：请保持肩膀和手臂完全放松……")

    def _finish_baseline_if_needed(self, now: float) -> None:
        if self.baseline_until is None or now < self.baseline_until:
            return
        self.baseline_until = None
        self.baseline_button.configure(state=self.tk.NORMAL)
        if min((len(values) for values in self.baseline_samples), default=0) < 20:
            self.status_var.set("基线样本不足，请确认设备连接后重试。")
            return
        self.baseline = tuple(statistics.median(values) for values in self.baseline_samples)
        values = ", ".join(f"CH{i + 1}={value:.0f}" for i, value in enumerate(self.baseline))
        self.status_var.set(f"静息基线已保存：{values}")

    def _drain_events(self) -> None:
        for _ in range(5_000):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            kind = event[0]
            if kind == "opened":
                self.connected = True
                self.disconnect_button.configure(state=self.tk.NORMAL)
            elif kind == "sample":
                timestamp = float(event[1])
                values = event[2]
                self.sample_times.append(timestamp)
                self.rate_times.append(timestamp)
                for index, value in enumerate(values):
                    self.channels[index].append(value)
                    if self.baseline_until is not None:
                        self.baseline_samples[index].append(value)
                self.valid_frames += 1
            elif kind == "parse_error":
                self.parse_errors += 1
            elif kind == "error":
                self.status_var.set(f"串口错误：{event[1]}")
            elif kind == "closed":
                self.connected = False
                self.connect_button.configure(state=self.tk.NORMAL)
                self.disconnect_button.configure(state=self.tk.DISABLED)

    def _observed_rate(self, now: float) -> float:
        while self.rate_times and self.rate_times[0] < now - 2.0:
            self.rate_times.popleft()
        if len(self.rate_times) < 2:
            return 0.0
        return (len(self.rate_times) - 1) / max(
            self.rate_times[-1] - self.rate_times[0], 1e-9
        )

    def _refresh_plot(self, now: float) -> None:
        if not self.sample_times:
            return
        times = list(self.sample_times)
        start = 0
        cutoff = now - self.history_s
        while start < len(times) and times[start] < cutoff:
            start += 1
        plot_times = [value - now for value in times[start:]]
        stride = max(1, len(plot_times) // 1_500)

        recent_start = 0
        recent_cutoff = now - 0.5
        while recent_start < len(times) and times[recent_start] < recent_cutoff:
            recent_start += 1

        for index, values_deque in enumerate(self.channels):
            values = list(values_deque)
            plot_values = values[start:]
            self.lines[index].set_data(plot_times[::stride], plot_values[::stride])
            recent = values[recent_start:] or values[-1:]
            current = statistics.median(recent)
            saturation_ratio = sum(value <= 1 or value >= 1022 for value in recent) / len(recent)
            saturated = saturation_ratio >= 0.05

            if self.baseline is None:
                metric = f"当前≈{current:.0f}  |  尚未记录基线"
                color = "#177ddc"
            else:
                delta = current - self.baseline[index]
                metric = f"当前≈{current:.0f}  |  Δ基线={delta:+.0f}"
                color = "#2b8a3e" if delta >= 20 else "#177ddc"
            if saturated:
                metric += "  |  饱和/断路警告"
                color = "#d4380d"

            self.lines[index].set_color(color)
            self.metric_texts[index].set_text(metric)
            self.metric_texts[index].set_color(color)
            self.axes[index].set_xlim(-self.history_s, 0)

        self.canvas.draw_idle()

    def _update(self) -> None:
        self._drain_events()
        now = time.monotonic()
        self._finish_baseline_if_needed(now)
        self._refresh_plot(now)
        if self.connected and self.baseline_until is None:
            rate = self._observed_rate(now)
            baseline_state = "已记录基线" if self.baseline is not None else "未记录基线"
            self.status_var.set(
                f"已连接 {self.port}  |  实测 {rate:.1f} Hz  |  "
                f"{baseline_state}  |  有效帧 {self.valid_frames}  |  解析失败 {self.parse_errors}"
            )
        self.root.after(100, self._update)

    def _on_close(self) -> None:
        self.stop_event.set()
        self.root.destroy()


def _run_gui(port: str, baudrate: int, history_s: float) -> int:
    try:
        import tkinter as tk

        root = tk.Tk()
        SemgMonitorApp(root, port, baudrate, history_s)
        root.mainloop()
    except ImportError as exc:
        raise SystemExit(
            "可视化模式需要 tkinter 和 matplotlib；也可追加 --text 使用文本模式。"
        ) from exc
    return 0


def main() -> int:
    _configure_console_encoding()
    parser = argparse.ArgumentParser(description="检查 Arduino 六通道 sEMG 串口数据")
    parser.add_argument("--port", default="COM5", help="Arduino 串口，默认 COM5")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--history", type=float, default=5.0, help="曲线显示时长（秒）")
    parser.add_argument("--text", action="store_true", help="使用文本模式，不打开实时窗口")
    parser.add_argument("--seconds", type=float, default=4.0, help="文本模式检查时长")
    args = parser.parse_args()

    if args.text:
        return _run_text_check(args.port, args.baudrate, args.seconds)
    return _run_gui(args.port, args.baudrate, max(args.history, 1.0))


if __name__ == "__main__":
    raise SystemExit(main())
