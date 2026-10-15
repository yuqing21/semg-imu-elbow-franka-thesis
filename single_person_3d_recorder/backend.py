"""Backend boundary used by the full-screen recorder.

The demo backend deliberately writes the exact event timing that the hardware
backend will receive.  This lets the one-key workflow be validated without
claiming that hardware data were recorded.
"""

from __future__ import annotations

import csv
import asyncio
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Callable

import yaml


StatusCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class DeviceState:
    semg: bool
    imu1: bool
    imu2: bool
    depth: bool
    detail: str = ""
    labels: dict[str, str] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return self.semg and self.imu1 and self.imu2 and self.depth


class DemoBackend:
    """Non-hardware backend for testing the complete operator workflow."""

    def __init__(
        self, output_root: Path, subject: str, session: str,
        _config: dict[str, object] | None = None,
    ) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.directory = output_root / f"subject_{int(subject):03d}" / f"session_{int(session):03d}" / stamp
        self.directory.mkdir(parents=True, exist_ok=False)
        self._started = time.monotonic()
        self._lock = threading.Lock()
        self._events: list[tuple[float, str, str, int, int]] = []
        self._closed = False

    def check_devices(self, callback: StatusCallback) -> DeviceState:
        callback("正在检查 sEMG……")
        time.sleep(0.35)
        callback("正在检查 IMU1（前臂）……")
        time.sleep(0.35)
        callback("正在检查 IMU2（大臂）……")
        time.sleep(0.35)
        callback("正在检查深度相机……")
        time.sleep(0.35)
        return DeviceState(True, True, True, True, "模拟模式：设备状态仅用于界面测试")

    def calibrate(self, callback: StatusCallback) -> None:
        callback("正在保存自然下垂零位……")
        time.sleep(0.25)

    def device_state(self) -> DeviceState:
        return DeviceState(
            True, True, True, True, "模拟实时状态",
            {
                "semg": "sEMG · 450 Hz",
                "imu1": "IMU1 前臂 · 33 Hz",
                "imu2": "IMU2 大臂 · 33 Hz",
                "depth": "深度相机 · 30 Hz · 标签有效",
            },
        )

    def preview_frame(self) -> object | None:
        return None

    def disable_preview(self) -> None:
        """Demo mode has no live camera frame to disable."""

    def event(self, action: str, phase: str, set_index: int, repetition: int) -> None:
        with self._lock:
            self._events.append(
                (time.monotonic() - self._started, action, phase, set_index, repetition)
            )

    def finish(self, status: str = "demo_complete") -> Path:
        with self._lock:
            if self._closed:
                return self.directory
            path = self.directory / "events.csv"
            with path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp_s", "action", "phase", "set_index", "repetition"])
                for row in self._events:
                    writer.writerow([f"{row[0]:.6f}", *row[1:]])
            (self.directory / "DEMO_ONLY.txt").write_text(
                "This run validates the GUI workflow only; it contains no sensor data.\n"
                f"status={status}\n",
                encoding="utf-8",
            )
            self._closed = True
            return self.directory


class HardwareBackend:
    """sEMG + two direct-quaternion IMUs + filtered RGB-D pose engine."""

    def __init__(
        self, output_root: Path, subject: str, session: str,
        config: dict[str, object] | None = None,
    ) -> None:
        from multimodal_dataset_recorder.record import _identifier

        self.config = dict(config or {})
        self.output_root = output_root.resolve()
        self.subject = _identifier("subject", subject)
        self.session = _identifier("session", session)
        requested_trial = str(self.config.get("trial", "auto")).strip().lower()
        if requested_trial == "auto":
            session_directory = self.output_root / self.subject / self.session
            next_trial = 1
            while (session_directory / f"trial_{next_trial:03d}").exists():
                next_trial += 1
            self.trial = f"trial_{next_trial:03d}"
        else:
            self.trial = _identifier("trial", requested_trial)
        self.split = str(self.config.get("split", "train"))
        self.directory = self.output_root / self.subject / self.session / self.trial
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(
            target=self._run_loop, name="3d-recorder-asyncio", daemon=True
        )
        self.loop_thread.start()
        self.runtimes: list[object] = []
        self.runtime_by_label: dict[str, object] = {}
        self.quaternion_stop: asyncio.Event | None = None
        self.quaternion_tasks: list[asyncio.Task[object]] = []
        self.serial_port: object | None = None
        self.sink: object | None = None
        self.camera: object | None = None
        self.capture_stop: asyncio.Event | None = None
        self.capture_tasks: list[asyncio.Task[object]] = []
        self.semg_monitor_stop: asyncio.Event | None = None
        self.semg_monitor_task: asyncio.Task[object] | None = None
        self.semg_monitor_times: list[float] = []
        self.baselines: dict[str, tuple[float, float, float, float]] = {}
        self.calibration_quality: dict[str, dict[str, float]] = {}
        self.started: float | None = None
        self.phases: list[dict[str, float | str]] = []
        self.events: list[tuple[float, str, str, int, int]] = []
        self.event_live_handle: object | None = None
        self.event_live_writer: object | None = None
        self.active_phase: dict[str, float | str] | None = None
        self.closed = False
        self.status = "initializing"
        self.last_semg_rate = 0.0
        self.last_state_detail = "正在初始化"

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _submit(self, coroutine: object, timeout: float | None = None) -> object:
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)  # type: ignore[arg-type]
        return future.result(timeout=timeout)

    def check_devices(self, callback: StatusCallback) -> DeviceState:
        # One space press performs one BLE scan.  Components that are already
        # connected remain alive; only missing/failed components are retried.
        scan_budget = float(self.config.get("scan_timeout", 15.0))
        return self._submit(  # type: ignore[return-value]
            self._connect(callback), timeout=scan_budget + 360.0
        )

    async def _connect(self, callback: StatusCallback) -> DeviceState:
        import serial

        from multimodal_dataset_recorder.record import (
            DEFAULT_MODEL,
            IMU_ROLES,
            TrialSink,
            _connect_imu,
            _poll_quaternion,
            _rate,
        )
        from multimodal_dataset_recorder.camera import DepthAngleWorker
        from multimodal_dataset_recorder.red_marker_camera import RedMarkerDepthAngleWorker
        from semg_imu_recorder.formats import parse_semg_line

        errors: list[str] = []

        # IMUs are connected independently.  A discovered IMU is retained even
        # when its peer, sEMG, or camera fails later in this pass.
        addresses = {
            "IMU1": str(self.config.get("imu1_address", "")),
            "IMU2": str(self.config.get("imu2_address", "")),
        }
        for label, runtime in list(self.runtime_by_label.items()):
            if not runtime.client.is_connected:  # type: ignore[attr-defined]
                self.runtime_by_label.pop(label, None)
        missing_roles = [role for role in IMU_ROLES if role[0] not in self.runtime_by_label]
        if missing_roles:
            from bleak import BleakScanner

            callback(
                "正在扫描缺失的IMU："
                + "、".join(role[0] for role in missing_roles)
                + "；已连接的设备不会重连……"
            )
            discovered = await BleakScanner.discover(
                timeout=float(self.config.get("scan_timeout", 15.0))
            )
            by_address = {item.address.casefold(): item for item in discovered}
            for role in missing_roles:
                label = role[0]
                device = by_address.get(addresses[label].casefold())
                if device is None:
                    errors.append(f"{label}未扫到")
                    continue
                try:
                    callback(f"已扫到{label}，正在保存连接……")
                    runtime = await _connect_imu(device, role)
                    self.runtime_by_label[label] = runtime
                    if self.quaternion_stop is None:
                        self.quaternion_stop = asyncio.Event()
                    self.quaternion_tasks.append(
                        asyncio.create_task(
                            _poll_quaternion(
                                runtime,
                                float(self.config.get("quaternion_rate", 40.0)),
                                self.quaternion_stop,
                            )
                        )
                    )
                except Exception as error:
                    errors.append(f"{label}连接失败：{error}")
        self.runtimes = [
            self.runtime_by_label[role[0]]
            for role in IMU_ROLES if role[0] in self.runtime_by_label
        ]

        semg_rate = self.last_semg_rate
        if self.serial_port is None:
            try:
                callback("正在检查COM5的5通道sEMG数据……")
                self.serial_port = serial.Serial(
                    str(self.config.get("serial_port", "COM5")),
                    int(self.config.get("baud", 115200)),
                    timeout=0.2,
                    write_timeout=1.0,
                )
                self.serial_port.reset_input_buffer()  # type: ignore[union-attr]
                semg_times: list[float] = []
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    raw = await asyncio.to_thread(self.serial_port.readline)  # type: ignore[union-attr]
                    received = time.monotonic()
                    if not raw:
                        continue
                    try:
                        parse_semg_line(raw.decode("ascii").strip())
                    except (UnicodeDecodeError, ValueError):
                        continue
                    semg_times.append(received)
                semg_rate = _rate(semg_times)
                self.last_semg_rate = semg_rate
                minimum_rate = float(self.config.get("minimum_semg_rate", 420.0))
                if semg_rate < minimum_rate:
                    raise RuntimeError(f"实测{semg_rate:.1f}Hz，低于{minimum_rate:.1f}Hz")
                self.semg_monitor_times = semg_times[-1000:]
                self.semg_monitor_stop = asyncio.Event()
                self.semg_monitor_task = asyncio.create_task(self._monitor_semg())
            except Exception as error:
                errors.append(f"sEMG连接失败：{error}")
                if self.serial_port is not None:
                    try:
                        self.serial_port.close()
                    except Exception:
                        pass
                self.serial_port = None
        pose_backend = str(self.config.get("pose_backend", "red_marker")).strip().lower()
        callback(
            "正在打开RealSense和YOLO Pose；请保持单人正对相机、右臂完整入镜"
            if pose_backend == "yolo_pose"
            else "正在打开RealSense和OpenPose；请保持单人正对相机、右臂完整入镜"
            if pose_backend == "openpose" else
            "正在打开RealSense；请在弹出的RGB窗口依次点击：肩 → 肘 → 腕红点"
        )
        if self.sink is None:
            if self.directory.exists():
                raise FileExistsError(f"trial目录已存在，请修改trial编号：{self.directory}")
            self.sink = TrialSink(self.directory)
        common_camera_args = (
            self.directory / "depth_angles.csv",
            0.0,
            Path(str(self.config.get("pose_model", DEFAULT_MODEL))),
            int(self.config.get("camera_fps", 30)),
            None if not self.config.get("camera_serial") else str(self.config["camera_serial"]),
        )
        if self.camera is not None and not self.camera.is_alive():
            self.camera = None
        if self.camera is None and pose_backend == "openpose":
            self.camera = DepthAngleWorker(
                *common_camera_args, show_preview=True, pose_backend="openpose",
                openpose_model_folder=Path(str(self.config.get("openpose_model_folder", ""))),
                openpose_minimum_confidence=float(self.config.get("openpose_minimum_confidence", 0.35)),
                openpose_maximum_jump_px=float(self.config.get("openpose_maximum_jump_px", 90.0)),
            )
        elif self.camera is None and pose_backend == "yolo_pose":
            self.camera = DepthAngleWorker(
                *common_camera_args,
                show_preview=True,
                pose_backend="yolo_pose",
                yolo_model_path=Path(str(self.config.get("yolo_model_path", ""))),
                yolo_minimum_confidence=float(self.config.get("yolo_minimum_confidence", 0.20)),
                yolo_maximum_prediction_frames=int(
                    self.config.get("yolo_maximum_prediction_frames", 6)
                ),
                yolo_image_size=int(self.config.get("yolo_image_size", 320)),
                embedded_preview=True,
                video_fps=int(self.config.get("depth_video_fps", 10)),
                preview_fps=float(self.config.get("live_preview_fps", 3.0)),
            )
        elif self.camera is None and pose_backend == "red_marker":
            self.camera = RedMarkerDepthAngleWorker(*common_camera_args, show_preview=True)
        elif self.camera is None:
            raise ValueError("pose_backend只支持red_marker、openpose或yolo_pose")
        if not self.camera.is_alive():  # type: ignore[union-attr]
            self.camera.start()  # type: ignore[union-attr]
        ready = await asyncio.to_thread(self.camera.ready_event.wait, 20.0)  # type: ignore[union-attr]
        if not ready or self.camera.failure is not None:  # type: ignore[union-attr]
            errors.append(
                f"深度相机启动失败：{self.camera.failure or '20秒内未就绪'}"  # type: ignore[union-attr]
            )
            if self.camera.is_alive():  # type: ignore[union-attr]
                self.camera.stop()  # type: ignore[union-attr]
                await asyncio.to_thread(self.camera.join, 5.0)  # type: ignore[union-attr]
            self.camera = None
            state = self.device_state()
            detail = "；".join(errors)
            self.last_state_detail = detail
            return DeviceState(
                state.semg, "IMU1" in self.runtime_by_label,
                "IMU2" in self.runtime_by_label, False, detail, state.labels,
            )
        callback(
            "YOLO Pose GPU已启动，正在锁定右肩、右肘、右腕……"
            if pose_backend == "yolo_pose"
            else "OpenPose已启动，正在锁定稳定的肩肘腕关节……"
            if pose_backend == "openpose" else
            "RGB窗口已打开：依次点击肩、肘、腕三个红点；选错可按C重选"
        )
        markers_ready = await asyncio.to_thread(
            self.camera.markers_ready_event.wait, 180.0  # type: ignore[union-attr]
        )
        if not markers_ready or self.camera.failure is not None:  # type: ignore[union-attr]
            errors.append(
                f"姿态关节锁定失败：{self.camera.failure or '180秒内未获得稳定的肩肘腕'}"  # type: ignore[union-attr]
            )
        if self.serial_port is not None:
            self.serial_port.reset_input_buffer()  # type: ignore[union-attr]
        snapshot = self.device_state()
        all_connected = (
            self.serial_port is not None
            and "IMU1" in self.runtime_by_label
            and "IMU2" in self.runtime_by_label
            and markers_ready
            and self.camera.failure is None  # type: ignore[union-attr]
        )
        self.status = "devices_ready" if all_connected else "devices_partial"
        detail = (
            f"sEMG={semg_rate:.1f}Hz；{pose_backend} shoulder/elbow/wrist 已锁定"
            if all_connected else "；".join(errors) or "仍有设备未连接"
        )
        state = DeviceState(
            self.serial_port is not None,
            "IMU1" in self.runtime_by_label,
            "IMU2" in self.runtime_by_label,
            bool(markers_ready and self.camera.failure is None),  # type: ignore[union-attr]
            detail,
            snapshot.labels,
        )
        self.last_state_detail = state.detail
        return state

    async def _monitor_semg(self) -> None:
        """Keep a real serial heartbeat before synchronized recording starts."""
        from semg_imu_recorder.formats import parse_semg_line

        while self.semg_monitor_stop is not None and not self.semg_monitor_stop.is_set():
            raw = await asyncio.to_thread(self.serial_port.readline)  # type: ignore[union-attr]
            received = time.monotonic()
            if not raw:
                continue
            try:
                parse_semg_line(raw.decode("ascii").strip())
            except (UnicodeDecodeError, ValueError):
                continue
            self.semg_monitor_times.append(received)
            if len(self.semg_monitor_times) > 2000:
                del self.semg_monitor_times[:1000]

    @staticmethod
    def _recent_rate(timestamps: list[float], now: float, window_s: float = 2.0) -> float:
        recent = [value for value in timestamps if value >= now - window_s]
        if len(recent) < 2:
            return 0.0
        return (len(recent) - 1) / max(recent[-1] - recent[0], 1e-9)

    def device_state(self) -> DeviceState:
        """Return a non-blocking live health snapshot for the GUI status bar."""
        now = time.monotonic()
        labels: dict[str, str] = {}

        if self.started is not None and self.sink is not None:
            elapsed = now - self.started
            # Health display needs only the recent two-second tail.  Rebuilding
            # a list from every sEMG timestamp at each GUI refresh made this
            # path O(total recording duration), progressively starving the BLE
            # event loop and pose thread during long sessions.
            semg_tail = list(self.sink.semg_times)[-2000:]
            semg_absolute = [self.started + float(value) for value in semg_tail]
            semg_rate = self._recent_rate(semg_absolute, now)
            semg_age = (
                float("inf") if not self.sink.semg_times
                else elapsed - float(self.sink.semg_times[-1])
            )
        else:
            monitor_times = list(self.semg_monitor_times)
            semg_rate = self._recent_rate(monitor_times, now)
            semg_age = float("inf") if not monitor_times else now - monitor_times[-1]
        semg_ok = self.serial_port is not None and semg_age < 1.0 and semg_rate >= 20.0
        labels["semg"] = (
            f"sEMG · {semg_rate:.0f} Hz"
            if semg_ok else f"sEMG · 无数据 {semg_age:.1f}s"
        )

        imu_ok: list[bool] = []
        for index, source_label in enumerate(("IMU1", "IMU2"), start=1):
            runtime = self.runtime_by_label.get(source_label)
            role = "前臂" if index == 1 else "大臂"
            if runtime is None:
                imu_ok.append(False)
                labels[f"imu{index}"] = f"IMU{index} {role} · 未连接"
                continue
            samples = list(runtime.recent)[-256:]
            times = [float(item.received_monotonic) for item in samples]
            rate = self._recent_rate(times, now)
            age = float("inf") if not times else now - times[-1]
            ok = age < 1.0 and rate >= 5.0
            imu_ok.append(ok)
            labels[f"imu{index}"] = (
                f"IMU{index} {role} · {rate:.1f} Hz"
                if ok else f"IMU{index} {role} · 离线 {age:.1f}s"
            )

        camera_alive = self.camera is not None and self.camera.is_alive()
        frame_times = [] if self.camera is None else list(self.camera.recent_frame_monotonic)
        camera_rate = self._recent_rate(frame_times, now)
        camera_age = (
            float("inf") if self.camera is None or self.camera.latest_frame_monotonic <= 0
            else now - self.camera.latest_frame_monotonic
        )
        quality = "未启动" if self.camera is None else self.camera.latest_quality_reason
        depth_ok = camera_alive and camera_age < 1.0 and quality == "ok"
        labels["depth"] = (
            f"深度相机 · {camera_rate:.1f} Hz · 标签有效"
            if depth_ok else f"深度相机 · {camera_rate:.1f} Hz · {quality}"
        )
        detail = "全部硬件在线，深度标签有效" if (
            semg_ok and all(imu_ok) and depth_ok
        ) else "硬件或标签状态异常；红色项目不会作为有效数据通过质量门槛"
        return DeviceState(semg_ok, imu_ok[0], imu_ok[1], depth_ok, detail, labels)

    def preview_frame(self) -> object | None:
        if self.camera is None or not hasattr(self.camera, "get_preview_frame"):
            return None
        return self.camera.get_preview_frame()  # type: ignore[union-attr]

    def disable_preview(self) -> None:
        """Disable only GUI image publishing; preserve RGB-D label capture."""
        if self.camera is not None and hasattr(self.camera, "disable_live_preview"):
            self.camera.disable_live_preview()  # type: ignore[union-attr]

    def calibrate(self, callback: StatusCallback) -> None:
        if self.status != "devices_ready":
            raise RuntimeError("设备尚未准备完成，不能置零")
        callback("同步采集相机三维肢段方向与双IMU自然下垂零位……")
        for runtime in self.runtimes:
            runtime.recent.clear()  # type: ignore[attr-defined]
            runtime.motion_recent.clear()  # type: ignore[attr-defined]
        self.camera.request_zero_calibration()  # type: ignore[union-attr]
        self.status = "calibrating"

    def _finish_calibration(self) -> None:
        from multimodal_dataset_recorder.record import _synchronize_imu_zero_from_recent

        ready = self.camera.zero_ready_event.wait(10.0)  # type: ignore[union-attr]
        if not ready or self.camera.failure is not None:  # type: ignore[union-attr]
            raise RuntimeError(
                "姿态相机置零失败："
                f"{self.camera.failure or self.camera.latest_quality_reason}"  # type: ignore[union-attr]
            )
        self.baselines = _synchronize_imu_zero_from_recent(self.runtimes)  # type: ignore[arg-type]
        self.calibration_quality = {
            runtime.label: {  # type: ignore[attr-defined]
                "samples": float(len(runtime.recent)),  # type: ignore[attr-defined]
            }
            for runtime in self.runtimes
        }
        self._submit(self._start_capture(), timeout=10.0)
        self.status = "recording"

    async def _start_capture(self) -> None:
        from multimodal_dataset_recorder.record import (
            _consume_imu,
            _consume_semg,
            _fuse_imus,
        )

        if self.semg_monitor_stop is not None:
            self.semg_monitor_stop.set()
        if self.semg_monitor_task is not None:
            await self.semg_monitor_task
            self.semg_monitor_task = None
        for runtime in self.runtimes:
            runtime.queue = asyncio.Queue(maxsize=2000)  # type: ignore[attr-defined]
        self.serial_port.reset_input_buffer()  # type: ignore[union-attr]
        self.started = time.monotonic()
        self._open_recovery_files()
        self.camera.begin(self.started)  # type: ignore[union-attr]
        self.capture_stop = asyncio.Event()
        self.capture_tasks = [
            asyncio.create_task(
                _consume_semg(self.serial_port, self.sink, self.started, self.capture_stop)
            )
        ]
        self.capture_tasks.extend(
            asyncio.create_task(
                _consume_imu(runtime, self.sink, self.started, self.capture_stop)
            )
            for runtime in self.runtimes
        )
        self.capture_tasks.append(
            asyncio.create_task(
                _fuse_imus(
                    self.runtimes,
                    self.sink,
                    self.baselines,
                    self.started,
                    float(self.config.get("fusion_rate", 40.0)),
                    float(self.config.get("maximum_imu_age", 0.08)),
                    self.capture_stop,
                )
            )
        )

    def event(self, action: str, phase: str, set_index: int, repetition: int) -> None:
        if action == "calibration" and phase == "end":
            self._finish_calibration()
            return
        timestamp = 0.0 if self.started is None else time.monotonic() - self.started
        self.events.append((timestamp, action, phase, set_index, repetition))
        if self.event_live_writer is not None and self.event_live_handle is not None:
            self.event_live_writer.writerow(  # type: ignore[union-attr]
                [f"{timestamp:.6f}", action, phase, set_index, repetition]
            )
            self.event_live_handle.flush()  # type: ignore[union-attr]
        if phase == "group_start":
            self.active_phase = {
                "name": action,
                "set_index": str(set_index),
                "wall_start_s": timestamp,
            }
        elif phase == "group_end" and self.active_phase is not None:
            self.active_phase["wall_end_s"] = timestamp
            self.phases.append(self.active_phase)
            self.active_phase = None
            self._write_recovery_state("recording")

    def _open_recovery_files(self) -> None:
        """Create a durable event journal and recovery marker for live capture."""
        path = self.directory / "events_live.csv"
        self.event_live_handle = path.open("w", newline="", encoding="utf-8-sig")
        self.event_live_writer = csv.writer(self.event_live_handle)
        self.event_live_writer.writerow(  # type: ignore[union-attr]
            ["wall_timestamp_s", "action", "phase", "set_index", "repetition"]
        )
        self.event_live_handle.flush()  # type: ignore[union-attr]
        self._write_recovery_state("recording")

    def _write_recovery_state(self, state: str) -> None:
        if not self.directory.exists():
            return
        payload = {
            "schema": "single_person_3d_live_recovery_v1",
            "state": state,
            "trial_id": self.trial,
            "updated_at": datetime.now().astimezone().isoformat(),
            "completed_groups": len(self.phases),
            "last_event": None if not self.events else {
                "wall_timestamp_s": self.events[-1][0],
                "action": self.events[-1][1],
                "phase": self.events[-1][2],
                "set_index": self.events[-1][3],
                "repetition": self.events[-1][4],
            },
            "live_files": [
                "semg.csv", "imu_raw.csv", "imu_fused.csv",
                "depth_angles.csv", "depth_video.mp4", "events_live.csv",
            ],
        }
        path = self.directory / "recording_state.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)

    async def _stop_capture(self) -> None:
        if self.capture_stop is not None:
            self.capture_stop.set()
        if self.camera is not None:
            self.camera.stop()
        if self.capture_tasks:
            await asyncio.gather(*self.capture_tasks, return_exceptions=False)
        if self.camera is not None:
            await asyncio.to_thread(self.camera.join, 10.0)
            if self.camera.is_alive():
                raise RuntimeError("深度相机线程未能及时停止")

    def finish(self, status: str = "complete") -> Path:
        if self.closed:
            return self.directory
        try:
            if self.started is not None:
                self._submit(self._stop_capture(), timeout=20.0)
            self._write_outputs(status)
            self._write_recovery_state(self.status)
            return self.directory
        finally:
            self._shutdown_connections()
            self.closed = True

    def _write_outputs(self, requested_status: str) -> None:
        from multimodal_dataset_recorder.record import (
            FUSED_IMU_COLUMNS,
            SEMG_CHANNELS,
            SEMG_CHANNEL_MUSCLES,
            _append_manifest,
            _compact_csv_to_phases,
            _rate,
        )
        from .depth_postprocess import interpolate_short_depth_gaps

        if self.sink is None:
            return
        if self.event_live_handle is not None:
            self.event_live_handle.flush()  # type: ignore[union-attr]
            self.event_live_handle.close()  # type: ignore[union-attr]
            self.event_live_handle = None
            self.event_live_writer = None
        self.sink.close()  # type: ignore[union-attr]
        if self.phases:
            for filename in ("semg.csv", "imu_raw.csv", "imu_fused.csv", "depth_angles.csv"):
                path = self.directory / filename
                if path.exists():
                    _compact_csv_to_phases(path, self.phases)
            self.sink.retain_and_compact_phases(self.phases)  # type: ignore[union-attr]
        summary = self.sink.summary()  # type: ignore[union-attr]
        summary["imu_motion_observed_rate_hz"] = {
            runtime.label: _rate(list(runtime.motion_recent))  # type: ignore[attr-defined]
            for runtime in self.runtimes
        }
        depth_path = self.directory / "depth_angles.csv"
        training_depth_path = self.directory / "depth_skeleton.csv"
        interpolation_summary: dict[str, float | int] = {}
        depth_count = 0
        depth_valid_count = 0
        depth_first: float | None = None
        depth_last: float | None = None
        previous_valid: float | None = None
        maximum_gap = 0.0
        if depth_path.exists():
            interpolation_summary = interpolate_short_depth_gaps(
                depth_path,
                training_depth_path,
                float(self.config.get("maximum_short_gap_interpolation_s", 0.10)),
            )
            with training_depth_path.open("r", newline="", encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    timestamp = float(row["timestamp_s"])
                    depth_count += 1
                    if depth_first is None:
                        depth_first = timestamp
                    depth_last = timestamp
                    if row.get("valid") == "1":
                        depth_valid_count += 1
                        if previous_valid is not None:
                            maximum_gap = max(maximum_gap, timestamp - previous_valid)
                        previous_valid = timestamp
        depth_rate = (
            0.0 if depth_count < 2 or depth_first is None or depth_last is None
            else (depth_count - 1) / max(depth_last - depth_first, 1e-9)
        )
        valid_ratio = depth_valid_count / max(depth_count, 1)
        if depth_valid_count < 2:
            maximum_gap = float("inf")
        summary["depth"] = {
            "samples": depth_count,
            "valid_samples": depth_valid_count,
            "valid_ratio": valid_ratio,
            "observed_rate_hz": depth_rate,
            "maximum_valid_gap_s": maximum_gap,
            **interpolation_summary,
        }
        quality_passed = (
            requested_status == "complete"
            and summary["semg_observed_rate_hz"] >= float(self.config.get("minimum_semg_rate", 420.0))
            and all(
                value >= float(self.config.get("minimum_quaternion_rate", 20.0))
                for value in summary["imu_observed_rate_hz"].values()
            )
            and all(
                value >= float(self.config.get("minimum_imu_rate", 45.0))
                for value in summary["imu_motion_observed_rate_hz"].values()
            )
            and depth_rate >= float(self.config.get("minimum_camera_rate", 15.0))
            and valid_ratio >= float(self.config.get("minimum_camera_valid_ratio", 0.90))
            and maximum_gap <= float(self.config.get("maximum_camera_gap", 0.50))
        )
        final_status = "complete" if quality_passed else (
            "operator_abort" if requested_status != "complete" else "quality_failed"
        )
        self.status = final_status
        self._write_events()
        if (self.directory / "imu_fused.csv").exists():
            shutil.copy2(self.directory / "imu_fused.csv", self.directory / "imu.csv")
        pose_backend = str(self.config.get("pose_backend", "red_marker"))
        tracker_name = {
            "yolo_pose": "yolo26_pose_gpu_right_arm_constant_velocity_kalman",
            "openpose": "openpose_body25_stabilized",
            "red_marker": "manual_fixed_red_marker_ids_flow_kalman_csrt",
        }.get(pose_backend, pose_backend)
        metadata = {
            "schema": "single_person_3d_multimodal_v2",
            "status": final_status,
            "created_at": datetime.now().astimezone().isoformat(),
            "subject_id": self.subject,
            "session_id": self.session,
            "trial_id": self.trial,
            "split": self.split,
            "arm": "right",
            "trunk_constraint": "standing_still_facing_camera",
            "timestamps": "seconds_from_one_pc_monotonic_clock",
            "protocol_phases_s": self.phases,
            "semg": {
                "mode": "envelope",
                "sample_rate_hz": 450.0,
                "channels": list(SEMG_CHANNELS),
                "muscles": {
                    channel: key
                    for channel, (key, _display) in zip(
                        SEMG_CHANNELS, SEMG_CHANNEL_MUSCLES, strict=True
                    )
                },
            },
            "imu": {
                "sample_rate_hz": float(self.config.get("fusion_rate", 40.0)),
                "channels": FUSED_IMU_COLUMNS,
                "roles": {"IMU1": "forearm", "IMU2": "upper_arm"},
                "orientation_source": "direct_device_quaternion_register_0x51_wxyz",
                "baselines_wxyz": {key: list(value) for key, value in self.baselines.items()},
                "uses_euler_subtraction": False,
            },
            "depth": {
                "sample_rate_hz": depth_rate,
                "tracker": tracker_name,
                "click_order": (
                    ["shoulder", "elbow", "wrist"] if pose_backend == "red_marker" else []
                ),
                "pose_backend": pose_backend,
                "uses_mediapipe": False,
                "target_points": ["right_shoulder_xyz_m", "right_elbow_xyz_m", "right_wrist_xyz_m"],
                "recorded_video": "depth_video.mp4",
                "rgb_saved": False,
                "maximum_gap_s": float(self.config.get("maximum_camera_gap", 0.50)),
                "point_filter": (
                    "YOLO26_GPU_then_constant_velocity_Kalman_then_3D_OneEuro"
                    if pose_backend == "yolo_pose"
                    else
                    "OpenPose_confidence_identity_jump_median_then_3D_OneEuro"
                    if pose_backend == "openpose"
                    else "OneEuroVectorFilter_after_robust_temporal_depth"
                ),
                "angle_filter": "OneEuroScalarFilter_after_filtered_3d_geometry",
                "training_target_policy": "filtered_3d_points_and_filtered_angles_only",
                "predicted_or_missing_joint_frames_are_invalid": True,
                "raw_observations": "depth_angles.csv",
                "training_labels": "depth_skeleton.csv",
                "short_gap_interpolation_s": float(
                    self.config.get("maximum_short_gap_interpolation_s", 0.10)
                ),
                "interpolation_policy": (
                    "bounded_linear_interpolation_on_original_timestamps; "
                    "long_or_unbounded_gaps_remain_invalid"
                ),
            },
            "summary": summary,
        }
        (self.directory / "metadata.yaml").write_text(
            yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        (self.directory / "quality_report.json").write_text(
            json.dumps(
                {"passed": quality_passed, "status": final_status, "summary": summary},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        # Persist the terminal state before a quality-gate exception is raised,
        # so the recovery marker never incorrectly remains at "recording".
        self._write_recovery_state(final_status)
        if quality_passed:
            _append_manifest(
                self.output_root,
                {
                    "subject_id": self.subject,
                    "session_id": self.session,
                    "trial_id": self.trial,
                    "split": self.split,
                    "use": "1",
                },
            )
        elif requested_status == "complete":
            raise RuntimeError(
                "录制完成但未通过质量门槛，不会加入manifest："
                + json.dumps(summary, ensure_ascii=False)
            )

    def _write_events(self) -> None:
        path = self.directory / "events.csv"

        def compact_time(value: float) -> float | None:
            offset = 0.0
            for phase in self.phases:
                start = float(phase["wall_start_s"])
                end = float(phase["wall_end_s"])
                if start <= value <= end:
                    return offset + value - start
                offset += end - start
            return None

        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp_s", "action", "phase", "set_index", "repetition"])
            for timestamp, action, phase, set_index, repetition in self.events:
                compacted = compact_time(timestamp)
                if compacted is not None:
                    writer.writerow(
                        [f"{compacted:.6f}", action, phase, set_index, repetition]
                    )

    def _shutdown_connections(self) -> None:
        try:
            if self.semg_monitor_stop is not None:
                self.loop.call_soon_threadsafe(self.semg_monitor_stop.set)
            if self.quaternion_stop is not None:
                self.loop.call_soon_threadsafe(self.quaternion_stop.set)
            if self.quaternion_tasks:
                async def wait_quaternion_tasks() -> None:
                    await asyncio.gather(*self.quaternion_tasks, return_exceptions=True)

                self._submit(wait_quaternion_tasks(), timeout=5.0)
            if self.semg_monitor_task is not None:
                async def wait_semg_monitor() -> None:
                    await asyncio.gather(self.semg_monitor_task, return_exceptions=True)

                self._submit(wait_semg_monitor(), timeout=3.0)
            if self.runtimes:
                from multimodal_dataset_recorder.record import _disconnect_imus
                self._submit(_disconnect_imus(self.runtimes), timeout=10.0)
        except Exception:
            pass
        if self.camera is not None and self.camera.is_alive():
            self.camera.stop()
            self.camera.join(5.0)
        if self.sink is not None:
            self.sink.close()
        if self.event_live_handle is not None:
            try:
                self.event_live_handle.flush()  # type: ignore[union-attr]
                self.event_live_handle.close()  # type: ignore[union-attr]
            except Exception:
                pass
            self.event_live_handle = None
            self.event_live_writer = None
        if self.serial_port is not None:
            self.serial_port.close()
        self.loop.call_soon_threadsafe(self.loop.stop)
        if self.loop_thread.is_alive() and threading.current_thread() is not self.loop_thread:
            self.loop_thread.join(3.0)

    def _safe_close_after_failure(self) -> None:
        try:
            self._shutdown_connections()
        finally:
            self.closed = True
