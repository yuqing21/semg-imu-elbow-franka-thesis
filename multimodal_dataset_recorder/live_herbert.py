"""Stream two-IMU Raw or IMU-only shoulder/elbow angles to Herbert in real time."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import csv
from datetime import datetime
import json
from pathlib import Path
import socket
import time

import numpy as np

from msc_cali.imu_angle_protocol import encode_angle_preview, make_angle_preview, make_ping

from .geometry import joint_angles_from_quaternions
from .record import (
    DEFAULT_IMU1_ADDRESS,
    DEFAULT_IMU2_ADDRESS,
    ImuRuntime,
    _calibrate_and_check_imus,
    _connect_imus,
    _disconnect_imus,
    _find_devices,
    _poll_quaternion,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "NNtrain/demo_outputs/checkpoints/self_recorded_shoulder_elbow_demo_imu_only_best.pt"
)
DEFAULT_LOG_ROOT = PROJECT_ROOT / "NNtrain/demo_outputs/live_logs"


def imu_feature_vector(
    runtimes: list[ImuRuntime], baselines: dict[str, tuple[float, float, float, float]]
) -> np.ndarray:
    if len(runtimes) != 2 or any(runtime.latest is None for runtime in runtimes):
        raise RuntimeError("双IMU尚无完整四元数")
    forearm = runtimes[0].latest.sample
    upper_arm = runtimes[1].latest.sample
    shoulder, elbow = joint_angles_from_quaternions(
        baselines["IMU1"], baselines["IMU2"], forearm.quaternion, upper_arm.quaternion
    )
    values: list[float] = []
    for sample in (forearm, upper_arm):
        values.extend(
            (
                sample.acc_x_m_s2,
                sample.acc_y_m_s2,
                sample.acc_z_m_s2,
                sample.gyro_x_deg_s,
                sample.gyro_y_deg_s,
                sample.gyro_z_deg_s,
                sample.q_w,
                sample.q_x,
                sample.q_y,
                sample.q_z,
            )
        )
    values.extend((shoulder, elbow))
    return np.asarray(values, dtype=np.float32)


class IMUOnlyPredictor:
    def __init__(self, checkpoint_path: Path) -> None:
        import torch
        from bishe_ai.models import build_model

        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = payload["config"]
        dataset_path = Path(config["data"]["path"])
        if not dataset_path.is_absolute():
            dataset_path = PROJECT_ROOT / "NNtrain" / dataset_path
        with np.load(dataset_path, allow_pickle=True) as archive:
            self.imu_mean = archive["imu_mean"].astype(np.float32)
            self.imu_scale = archive["imu_scale"].astype(np.float32)
            self.target_mean = archive["target_mean"].astype(np.float32)
            self.target_scale = archive["target_scale"].astype(np.float32)
            self.window_steps = int(archive["imu_train"].shape[1])
            imu_channels = int(archive["imu_train"].shape[2])
            semg_channels = int(archive["semg_train"].shape[2])
            output_dim = int(archive["target_train"].shape[1])
        self.torch = torch
        self.model = build_model(
            config["model"],
            semg_channels=semg_channels,
            imu_channels=imu_channels,
            output_dim=output_dim,
        )
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()

    def predict(self, window: np.ndarray) -> np.ndarray:
        standardized = (window - self.imu_mean) / self.imu_scale
        tensor = self.torch.from_numpy(standardized[None, ...])
        with self.torch.inference_mode():
            output = self.model({"imu": tensor}).numpy()[0]
        return output * self.target_scale + self.target_mean


class PersistentHerbertClient:
    def __init__(self, host: str, port: int) -> None:
        self.socket = socket.create_connection((host, port), timeout=3.0)
        self.socket.settimeout(3.0)
        self.pending = b""
        started = time.time()
        pong = self.request(make_ping(sent_at_s=started))
        finished = time.time()
        if pong.get("type") != "pong":
            raise RuntimeError(f"Herbert时钟同步失败：{pong}")
        self.clock_offset_s = float(pong["received_at_s"]) - (started + finished) / 2.0
        self.round_trip_s = finished - started

    def request(self, message: dict) -> dict:
        self.socket.sendall(encode_angle_preview(message))
        while b"\n" not in self.pending:
            chunk = self.socket.recv(4096)
            if not chunk:
                raise ConnectionError("Herbert关闭了实时连接")
            self.pending += chunk
        line, self.pending = self.pending.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def send_angles(self, source: str, shoulder: float, elbow: float) -> dict:
        message = make_angle_preview(
            source,
            shoulder,
            elbow,
            confidence=1.0,
            sent_at_s=time.time() + self.clock_offset_s,
        )
        response = self.request(message)
        if response.get("type") != "ack":
            raise RuntimeError(f"Herbert拒绝目标：{response}")
        return response

    def close(self) -> None:
        self.socket.close()


def _limited_angles(values: np.ndarray, previous: np.ndarray | None, interval_s: float) -> np.ndarray:
    clipped = np.clip(values.astype(np.float64), 0.0, 90.0)
    if previous is None:
        return clipped
    maximum_step = 120.0 * interval_s
    return previous + np.clip(clipped - previous, -maximum_step, maximum_step)


async def run(args: argparse.Namespace) -> None:
    devices = await _find_devices(
        [args.imu1_address, args.imu2_address], args.scan_timeout, args.scan_attempts
    )
    runtimes = await _connect_imus(devices)
    stop = asyncio.Event()
    poll_tasks = [
        asyncio.create_task(_poll_quaternion(runtime, args.quaternion_rate, stop))
        for runtime in runtimes
    ]
    client: PersistentHerbertClient | None = None
    try:
        print(
            "两枚IMU已连接。摆好训练零位：躯干直立、右臂自然下垂、肘伸直；\n"
            "姿态稳定后按Enter，再保持3秒不要移动。"
        )
        await asyncio.to_thread(input)
        baselines, _ = await _calibrate_and_check_imus(
            runtimes,
            seconds=3.0,
            minimum_rate_hz=45.0,
            minimum_quaternion_rate_hz=20.0,
        )
        predictor = IMUOnlyPredictor(args.checkpoint) if args.mode == "model" else None
        window_steps = predictor.window_steps if predictor is not None else 25
        window: deque[np.ndarray] = deque(maxlen=window_steps)
        client = await asyncio.to_thread(PersistentHerbertClient, args.host, args.port)
        print(
            f"Herbert已连接：时钟偏移{client.clock_offset_s:+.3f}s，"
            f"往返{client.round_trip_s * 1000:.1f}ms。"
        )
        print(
            f"模式={args.mode.upper()}；只做肩前平举、屈肘、肩肘联合，范围0–90°。\n"
            "IMU训练零位已经在自然下垂姿态完成。现在把右臂向正前方平举、肘伸直，\n"
            "让Herbert末端与指尖方向平行；姿态稳定后按Enter。首个输出将作为控制Delta参考，"
            "Ctrl+C停止。"
        )
        await asyncio.to_thread(input)

        args.log_root.mkdir(parents=True, exist_ok=True)
        log_path = args.log_root / f"herbert_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with log_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "local_time_s",
                    "mode",
                    "raw_shoulder_deg",
                    "raw_elbow_deg",
                    "sent_shoulder_deg",
                    "sent_elbow_deg",
                    "inference_ms",
                ]
            )
            loop = asyncio.get_running_loop()
            next_sample = loop.time()
            next_send = loop.time()
            previous_sent: np.ndarray | None = None
            send_interval = 1.0 / args.output_rate
            while True:
                now = loop.time()
                if now < next_sample:
                    await asyncio.sleep(next_sample - now)
                next_sample += 1.0 / 50.0
                latest_ages = [
                    time.monotonic() - runtime.latest.received_monotonic
                    if runtime.latest is not None
                    else float("inf")
                    for runtime in runtimes
                ]
                if max(latest_ages) > 0.20:
                    raise RuntimeError(f"IMU数据中断或过旧：age={max(latest_ages):.3f}s")
                features = imu_feature_vector(runtimes, baselines)
                window.append(features)
                if loop.time() < next_send or len(window) < window_steps:
                    continue
                next_send += send_interval
                raw = features[-2:].astype(np.float64)
                inference_ms = 0.0
                if predictor is None:
                    output = raw
                else:
                    started = time.perf_counter()
                    output = predictor.predict(np.stack(window))
                    inference_ms = (time.perf_counter() - started) * 1000.0
                sent = _limited_angles(output, previous_sent, send_interval)
                previous_sent = sent
                await asyncio.to_thread(
                    client.send_angles, args.mode, float(sent[0]), float(sent[1])
                )
                writer.writerow(
                    [
                        f"{time.time():.6f}",
                        args.mode,
                        f"{raw[0]:.5f}",
                        f"{raw[1]:.5f}",
                        f"{sent[0]:.5f}",
                        f"{sent[1]:.5f}",
                        f"{inference_ms:.4f}",
                    ]
                )
                handle.flush()
                print(
                    f"\r{args.mode.upper()} 肩={sent[0]:5.1f}° 肘={sent[1]:5.1f}° "
                    f"推理={inference_ms:5.2f}ms",
                    end="",
                    flush=True,
                )
    finally:
        print("\n停止发送；Herbert端将在250ms内进入平滑停止。")
        stop.set()
        await asyncio.gather(*poll_tasks, return_exceptions=True)
        await _disconnect_imus(runtimes)
        if client is not None:
            client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="双IMU实时驱动Herbert J4/J6输入")
    parser.add_argument("--mode", choices=("raw", "model"), required=True)
    parser.add_argument("--host", default="100.68.210.77")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--imu1-address", default=DEFAULT_IMU1_ADDRESS)
    parser.add_argument("--imu2-address", default=DEFAULT_IMU2_ADDRESS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-rate", type=float, default=10.0)
    parser.add_argument("--quaternion-rate", type=float, default=40.0)
    parser.add_argument("--scan-timeout", type=float, default=8.0)
    parser.add_argument("--scan-attempts", type=int, default=3)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    args = parser.parse_args()
    if not 5.0 <= args.output_rate <= 20.0:
        parser.error("--output-rate必须在5–20Hz")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"错误：{error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
