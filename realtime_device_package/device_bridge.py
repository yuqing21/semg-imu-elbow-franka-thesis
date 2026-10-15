"""Run one timed action from a real device (when configured) or an explicit demo replay.

The package intentionally does not invent a hardware protocol.  Until a device adapter is
implemented, normal mode validates the configuration and exits with an actionable message.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from runtime.decoder import Decoder, EMG, FEATURES, IMU
from runtime.preprocess import FrameBuilder


ROOT = Path(__file__).resolve().parent
FRAME_PERIOD_S = 0.025


class AsyncDecoder:
    """Run a stateful decoder serially without blocking sensor reception.

    The sensor buffers remain owned by the event loop. Only an immutable-in-practice
    frame snapshot crosses into the dedicated, single inference worker.
    """

    def __init__(self, decoder: Decoder) -> None:
        self.decoder = decoder
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="angle-inference")
        self.lock = asyncio.Lock()
        self.closed = False

    async def push(self, timestamp_s: float, values: Any, valid: bool) -> dict[str, Any]:
        snapshot = values.copy() if hasattr(values, "copy") else tuple(values)
        async with self.lock:
            if self.closed:
                raise RuntimeError("inference worker is closed")
            return await asyncio.get_running_loop().run_in_executor(
                self.executor, self.decoder.push, timestamp_s, snapshot, valid,
            )

    async def close(self) -> None:
        async with self.lock:
            if self.closed:
                return
            self.closed = True
            # A cancelled await cannot interrupt a model already running in its worker.
            # Wait for that work to finish, without blocking the sensor/event-loop thread.
            await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=False)

    async def push_batch(self, frames) -> dict[str, Any]:
        snapshots = [(t, values.copy(), valid) for t, values, valid in frames]
        async with self.lock:
            if self.closed:
                raise RuntimeError("inference worker is closed")
            return await asyncio.get_running_loop().run_in_executor(
                self.executor, self.decoder.push_batch, snapshots)


def orientation_for_frame(
    timestamp_s: float,
    history: Any,
) -> tuple[float, float, float, float] | None:
    """Select a recent causal quaternion, never a pose from after this frame."""
    for received, quaternion in reversed(history):
        if received <= timestamp_s + 1e-9:
            if timestamp_s - received <= .1 + 1e-9:
                return tuple(quaternion)
            return None
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="40 Hz sEMG + upper-arm IMU inference bridge."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "device_config.json")
    parser.add_argument("--serial-port", help="Override the sEMG serial port in the config")
    parser.add_argument("--imu2-address", help="Override the upper-arm IMU2 BLE address")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    parser.add_argument("--action-name", required=True)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--smooth-ms", type=float, default=50.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--stop-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Replay examples/trial.csv; never connects to hardware.",
    )
    parser.add_argument(
        "--demo-speed",
        type=float,
        default=1.0,
        help="Replay speed multiplier; 0 runs without waiting (test use only).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a positive finite number")
    if args.countdown < 0:
        parser.error("--countdown must be >= 0")
    if not math.isfinite(args.demo_speed) or args.demo_speed < 0:
        parser.error("--demo-speed must be a finite number >= 0")
    return args


def emit_status(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def load_device_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(
            f"device config not found: {path}. Copy device_config.example.json to "
            "device_config.json and fill in the real device details."
        )
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read device config {path}: {exc}") from exc

    missing: list[str] = []

    def check(value: Any, name: str) -> None:
        if value is None or value == "" or value == 0 or (
            isinstance(value, str) and "TODO" in value
        ):
            missing.append(name)

    check(config.get("emg", {}).get("serial_port"), "emg.serial_port")
    check(config.get("emg", {}).get("baudrate"), "emg.baudrate")
    check(config.get("upper_arm_imu", {}).get("model"), "upper_arm_imu.model")
    check(config.get("upper_arm_imu", {}).get("ble_address"), "upper_arm_imu.ble_address")
    check(config.get("clock", {}).get("device_timestamp_unit"), "clock.device_timestamp_unit")
    check(config.get("emg", {}).get("source_is_envelope"), "emg.source_is_envelope")
    check(config.get("emg", {}).get("sample_rate_hz"), "emg.sample_rate_hz")
    for key, value in config.get("emg", {}).get("channel_map", {}).items():
        check(value, f"emg.channel_map.{key}")
    check(config.get("upper_arm_imu", {}).get("sample_rate_hz"), "upper_arm_imu.sample_rate_hz")
    check(config.get("upper_arm_imu", {}).get("accelerometer_unit"), "upper_arm_imu.accelerometer_unit")
    check(config.get("upper_arm_imu", {}).get("gyroscope_unit"), "upper_arm_imu.gyroscope_unit")
    check(config.get("upper_arm_imu", {}).get("axis_and_mounting"), "upper_arm_imu.axis_and_mounting")
    for key, value in config.get("upper_arm_imu", {}).get("field_map", {}).items():
        check(value, f"upper_arm_imu.field_map.{key}")
    if missing:
        raise RuntimeError("device config is incomplete: " + ", ".join(missing))
    if config["emg"].get("source_is_envelope") is not True:
        raise RuntimeError("emg.source_is_envelope must be true for this trained model")
    if config["upper_arm_imu"].get("accelerometer_unit") != "m/s^2":
        raise RuntimeError("upper_arm_imu.accelerometer_unit must be m/s^2")
    if config["upper_arm_imu"].get("gyroscope_unit") != "deg/s":
        raise RuntimeError("upper_arm_imu.gyroscope_unit must be deg/s")
    return config


def make_record(
    args: argparse.Namespace,
    mode: str,
    frame_index: int,
    timestamp_s: float,
    values: Any,
    input_valid: bool,
    result: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    def finite_or_none(value: Any) -> float | None:
        number = float(value)
        return number if math.isfinite(number) else None

    return {
        "mode": mode,
        "action_name": args.action_name,
        "frame_index": frame_index,
        "timestamp_s": timestamp_s,
        "input_valid": input_valid,
        "features": {name: finite_or_none(value) for name, value in zip(FEATURES, values)},
        "result": result,
        **extra,
    }


def countdown(seconds: int, demo: bool) -> None:
    mode = "DEMO" if demo else "LIVE"
    emit_status("ready", mode=mode)
    for remaining in range(seconds, 0, -1):
        emit_status("countdown", mode=mode, seconds=remaining)
        time.sleep(1)
    emit_status("start", mode=mode)


async def async_countdown(seconds: int) -> None:
    emit_status("ready", mode="LIVE")
    for remaining in range(seconds, 0, -1):
        emit_status("countdown", mode="LIVE", seconds=remaining)
        await asyncio.sleep(1)
    emit_status("start", mode="LIVE")


def sleep_until(deadline: float) -> None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.01))


def run_demo(args: argparse.Namespace, decoder: Decoder) -> int:
    csv_path = ROOT / "examples" / "trial.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        frame_table = list(csv.DictReader(handle))
    columns = set(frame_table[0]) if frame_table else set()
    missing = [name for name in FEATURES if name not in columns]
    if missing:
        raise RuntimeError(f"demo CSV is missing columns: {missing}")

    if not frame_table:
        raise RuntimeError("demo CSV contains no frames")
    max_frames = int(math.ceil(args.duration / FRAME_PERIOD_S))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    decoder.reset()
    start_s = time.monotonic()
    builder = FrameBuilder(start_s)
    written = 0

    with args.output.open("w", encoding="utf-8", buffering=1) as log:
        for frame_index in range(max_frames):
            index = frame_index % len(frame_table)
            row = frame_table[index]
            if args.stop_file and args.stop_file.exists():
                break
            target_s = start_s + (written + 1) * FRAME_PERIOD_S
            if args.demo_speed > 0:
                replay_deadline = start_s + (written + 1) * FRAME_PERIOD_S / args.demo_speed
                sleep_until(replay_deadline)

            # Demo packets are stamped on the same monotonic grid. The original recording
            # timestamp is retained separately in the log for traceability.
            emg = [float(row[name]) for name in EMG]
            imu = [float(row[name]) for name in IMU]
            builder.add("emg", target_s, emg)
            builder.add("imu", target_s, imu)
            frame = builder.emit(target_s, model="fusion")
            if frame is None:  # Defensive: target_s is exactly the next 40 Hz deadline.
                raise RuntimeError("internal scheduler failed to emit a due frame")
            timestamp_s, values, input_valid = frame
            result = decoder.push(timestamp_s, values, input_valid)
            record = make_record(
                args, "DEMO", written, timestamp_s, values, input_valid, result,
                source_row=int(index),
                source_timestamp_s=float(row["timestamp_s"]) if row.get("timestamp_s") else None,
            )
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            written += 1

    emit_status(
        "complete",
        mode="DEMO",
        frames=written,
        output=str(args.output.resolve()),
        stopped_reason="duration" if written == max_frames else "requested_stop",
    )
    return written


async def run_live(args: argparse.Namespace, decoder: Decoder, config: dict[str, Any]) -> int:
    """Read the existing Arduino envelope stream and upper-arm WT901 BLE stream."""
    try:
        import serial
        from runtime.hardware import UpperArmImu, observed_rate, parse_semg_line
    except ImportError as exc:
        raise RuntimeError(
            "missing hardware dependency; install requirements-hardware.txt with the NNtrain environment"
        ) from exc

    semg_cfg = config["emg"]
    imu_cfg = config["upper_arm_imu"]
    serial_port_name = args.serial_port or str(semg_cfg["serial_port"])
    imu_address = args.imu2_address or str(imu_cfg["ble_address"])
    scan_timeout = float(imu_cfg.get("scan_timeout_s", 15.0))
    check_seconds = float(config.get("connection_check_seconds", 2.0))
    minimum_semg_rate = float(semg_cfg.get("minimum_total_rate_hz", 420.0))
    minimum_imu_rate = float(imu_cfg.get("minimum_motion_rate_hz", 45.0))

    serial_port = None
    runtime = UpperArmImu(imu_address)
    stop = asyncio.Event()
    tasks: list[asyncio.Task[Any]] = []
    inference: AsyncDecoder | None = None
    dropped = {"semg": 0, "imu": 0}
    try:
        serial_port = serial.Serial(
            serial_port_name,
            int(semg_cfg.get("baudrate", 115200)),
            timeout=0.05,
        )
        serial_port.reset_input_buffer()
        await runtime.connect(scan_timeout, attempts=3)

        runtime.motion_times.clear()
        valid_semg_times: list[float] = []
        check_started = time.monotonic()
        while time.monotonic() - check_started < check_seconds:
            raw = await asyncio.to_thread(serial_port.readline)
            if raw:
                try:
                    parse_semg_line(raw.decode("ascii", errors="strict"))
                    valid_semg_times.append(time.monotonic())
                except (UnicodeDecodeError, ValueError):
                    pass
        semg_rate = observed_rate(valid_semg_times)
        imu_rate = observed_rate(list(runtime.motion_times))
        if semg_rate < minimum_semg_rate:
            raise RuntimeError(
                f"sEMG observed rate {semg_rate:.1f} Hz is below {minimum_semg_rate:.1f} Hz"
            )
        if imu_rate < minimum_imu_rate:
            raise RuntimeError(
                f"IMU2 motion rate {imu_rate:.1f} Hz is below {minimum_imu_rate:.1f} Hz; "
                "set the WT901 return rate to 50 Hz and save its configuration"
            )
        emit_status(
            "devices_ready",
            mode="LIVE",
            semg_port=serial_port_name,
            semg_rate_hz=semg_rate,
            imu2_address=imu_address,
            imu2_rate_hz=imu_rate,
            accelerometer_unit="m/s^2",
            gyroscope_unit="deg/s",
            clock="time.monotonic",
        )
        await async_countdown(args.countdown)

        decoder.reset()
        start_s = time.monotonic()
        builder = FrameBuilder(start_s)
        serial_port.reset_input_buffer()
        orientation_history: deque[Any] = deque(maxlen=256)
        inference = AsyncDecoder(decoder)

        async def read_semg() -> None:
            while not stop.is_set():
                raw = await asyncio.to_thread(serial_port.readline)
                if not raw:
                    continue
                received = time.monotonic()
                try:
                    channels = parse_semg_line(raw.decode("ascii", errors="strict"))
                    # Arduino CH1/2/4/6 -> trained emg_1/emg_2/emg_4/emg_6.
                    values = [channels[index] for index in (0, 1, 3, 5)]
                    builder.add("emg", received, values)
                except (UnicodeDecodeError, ValueError):
                    dropped["semg"] += 1

        async def read_imu() -> None:
            last_timestamp = -math.inf
            last_orientation_timestamp = -math.inf
            while not stop.is_set():
                latest = runtime.latest_motion
                if latest is not None and latest[0] > last_timestamp:
                    received, sample = latest
                    last_timestamp = received
                    values = [
                        sample.acc_x_m_s2, sample.acc_y_m_s2, sample.acc_z_m_s2,
                        sample.gyro_x_deg_s, sample.gyro_y_deg_s, sample.gyro_z_deg_s,
                    ]
                    try:
                        builder.add("imu", received, values)
                    except ValueError:
                        dropped["imu"] += 1
                orientation = runtime.latest_orientation
                if orientation is not None and orientation[0] > last_orientation_timestamp:
                    received, quaternion = orientation
                    last_orientation_timestamp = received
                    orientation_history.append((received, tuple(quaternion)))
                if not runtime.connected:
                    raise RuntimeError("IMU2 BLE connection lost")
                if runtime.poll_task is not None and runtime.poll_task.done():
                    runtime.poll_task.result()
                    raise RuntimeError('IMU2 quaternion polling stopped')
                await asyncio.sleep(0.002)

        tasks = [asyncio.create_task(read_semg()), asyncio.create_task(read_imu())]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        end_s = start_s + args.duration
        pending = []
        available = asyncio.Event()
        acquisition_done = asyncio.Event()
        results_written = 0
        with args.output.open("w", encoding="utf-8", buffering=1) as log, args.output.with_suffix('.inputs.jsonl').open('w', encoding='utf-8', buffering=1) as inputs_log:
            async def infer_latest():
                nonlocal results_written
                while not acquisition_done.is_set() or pending:
                    if not pending:
                        await available.wait()
                        available.clear()
                        continue
                    batch = pending[:]
                    pending.clear()
                    latest_frame = batch[-1]
                    result = await inference.push_batch([
                        (item['timestamp_s'], item['values'], item['valid']) for item in batch])
                    timestamp_s = latest_frame['timestamp_s']
                    latency_ms = max(0.0, (time.monotonic() - timestamp_s) * 1000.0)
                    record = make_record(
                        args, "LIVE", latest_frame['frame_index'], timestamp_s,
                        latest_frame['values'], latest_frame['valid'], result,
                        dropped_packets=latest_frame['dropped_packets'],
                        imu_orientation_wxyz=latest_frame['orientation'],
                        result_latency_ms=latency_ms,
                        inference_batch_frames=len(batch),
                        scheduler='continuous_40hz_inputs_latest_window_inference',
                        latency_warning="result_over_100ms_old" if latency_ms > 100.0 else None)
                    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
                    print(line, flush=True)
                    log.write(line + '\n')
                    results_written += 1
            compute_task = asyncio.create_task(infer_latest())
            tasks.append(compute_task)
            while start_s + (written + 1) * FRAME_PERIOD_S <= end_s + 1e-9:
                if args.stop_file and args.stop_file.exists():
                    break
                deadline = start_s + (written + 1) * FRAME_PERIOD_S
                await asyncio.sleep(max(0.0, deadline - time.monotonic()))
                # Allow event-loop delivery jitter without moving the 40Hz
                # acquisition timestamp or accepting future-dated packets.
                await asyncio.sleep(max(0.0, deadline + .030 - time.monotonic()))
                for task in tasks:
                    if task.done():
                        task.result()
                frame = builder.emit(time.monotonic(), model="fusion")
                if frame is None:
                    continue
                timestamp_s, values, input_valid = frame
                # Snapshot both the inputs and their causal pose before yielding to inference.
                # New sensor packets may arrive while the model is running, but must not
                # change the already-emitted frame or attach a later pose to it.
                values = values.copy()
                orientation = orientation_for_frame(timestamp_s, orientation_history)
                if len(pending) >= 400:
                    raise RuntimeError('推理超过10秒未响应，已停止；原始采集已落盘')
                pending.append(dict(timestamp_s=timestamp_s, values=values,
                    valid=input_valid, orientation=orientation, frame_index=written,
                    dropped_packets=dict(dropped)))
                inputs_log.write(json.dumps(dict(timestamp_s=timestamp_s,
                    frame_index=written, input_valid=input_valid,
                    features={k:float(v) if math.isfinite(float(v)) else None for k,v in zip(FEATURES,values)},
                    imu_orientation_wxyz=orientation,dropped_packets=dict(dropped),
                    sensor_quality=builder.last_quality),
                    ensure_ascii=False,allow_nan=False)+'\n')
                available.set()
                written += 1
            acquisition_done.set()
            available.set()
            await compute_task
        emit_status("complete", mode="LIVE", frames=written, inference_results=results_written, output=str(args.output.resolve()))
        return written
    finally:
        stop.set()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            if serial_port is not None:
                serial_port.close()
            if runtime is not None:
                await runtime.disconnect()
        finally:
            if inference is not None:
                await inference.close()


def main() -> int:
    args = parse_args()
    torch.set_num_threads(args.threads)
    try:
        decoder = Decoder(
            model="fusion",
            device=args.device,
            window=args.window,
            warmup=args.warmup,
            smooth_ms=args.smooth_ms,
        )
        warm_started = time.perf_counter()
        decoder.predict_sequence([[0.0] * len(FEATURES)])
        decoder.reset()
        emit_status(
            "model_ready",
            device=args.device,
            initialization_ms=(time.perf_counter() - warm_started) * 1000.0,
        )
        if args.demo:
            emit_status("warning", mode="DEMO", message="CSV replay only; no hardware is connected")
            countdown(args.countdown, demo=True)
            run_demo(args, decoder)
        else:
            config = load_device_config(args.config)
            asyncio.run(run_live(args, decoder, config))
        return 0
    except KeyboardInterrupt:
        emit_status("stopped", reason="keyboard_interrupt", output=str(args.output.resolve()))
        return 130
    except Exception as exc:
        emit_status("error", error_type=type(exc).__name__, message=str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
