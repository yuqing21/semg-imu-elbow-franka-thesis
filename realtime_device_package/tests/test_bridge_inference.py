"""No-device checks for event-loop reception and ordered inference snapshots."""

from argparse import Namespace
import asyncio
from collections import deque
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import device_bridge
from device_bridge import AsyncDecoder, orientation_for_frame
from runtime.hardware import MotionSample


class SlowDecoder:
    def __init__(self, delay: float = .035) -> None:
        self.delay = delay
        self.executing = threading.Event()
        self.calls = []
        self.active = 0
        self.max_active = 0

    def reset(self) -> None:
        pass

    def push(self, timestamp_s, values, valid):
        self.active += 1
        self.max_active = max(self.active, self.max_active)
        self.executing.set()
        self.calls.append((timestamp_s, list(values), valid, threading.get_ident()))
        try:
            time.sleep(self.delay)
            return {"timestamp_s": timestamp_s, "valid": valid, "elbow_deg": values[0]}
        finally:
            self.active -= 1
            self.executing.clear()

    def push_batch(self, frames):
        self.active += 1
        self.max_active = max(self.active,self.max_active)
        self.executing.set()
        try:
            for t,values,valid in frames:
                self.calls.append((t,list(values),valid,threading.get_ident()))
            time.sleep(self.delay)
            t,values,valid=frames[-1]
            return {'timestamp_s':t,'valid':valid,'elbow_deg':values[0], 'buffer_frames':len(self.calls)}
        finally:
            self.active -= 1
            self.executing.clear()


def test_slow_inference_keeps_event_loop_responsive_and_preserves_order() -> None:
    async def exercise():
        owner_thread = threading.get_ident()
        decoder = SlowDecoder()
        worker = AsyncDecoder(decoder)
        ticks_during_inference = 0

        async def event_loop_sensor():
            nonlocal ticks_during_inference
            while not worker.closed:
                if decoder.executing.is_set():
                    ticks_during_inference += 1
                await asyncio.sleep(.002)

        sensor_task = asyncio.create_task(event_loop_sensor())
        try:
            results = await asyncio.gather(*(
                worker.push(index * .025, [index], True) for index in range(4)
            ))
        finally:
            await worker.close()
            await sensor_task

        assert ticks_during_inference >= 5
        assert decoder.max_active == 1
        assert [call[0] for call in decoder.calls] == pytest.approx([0, .025, .05, .075])
        assert [result["elbow_deg"] for result in results] == list(range(4))
        assert len({call[3] for call in decoder.calls}) == 1
        assert decoder.calls[0][3] != owner_thread
        with pytest.raises(RuntimeError, match="closed"):
            await worker.push(.1, [0], True)

    asyncio.run(exercise())


def test_worker_copies_waiting_frames_and_propagates_real_errors() -> None:
    async def exercise():
        decoder = SlowDecoder(.04)
        worker = AsyncDecoder(decoder)
        first = asyncio.create_task(worker.push(0, [1], True))
        second_values = [2]
        second = asyncio.create_task(worker.push(.025, second_values, True))
        # Both calls start and the second frame waits for the first inference.
        await asyncio.sleep(.005)
        second_values[0] = 99
        try:
            assert (await first)["elbow_deg"] == 1
            assert (await second)["elbow_deg"] == 2
        finally:
            await worker.close()

        class FailingDecoder:
            def push(self, *args):
                raise ValueError("actual model failure")

        failed_worker = AsyncDecoder(FailingDecoder())
        try:
            with pytest.raises(ValueError, match="actual model failure"):
                await failed_worker.push(.05, [0], True)
        finally:
            await failed_worker.close()

    asyncio.run(exercise())


def test_orientation_snapshot_is_causal_and_expires() -> None:
    old_pose = (1.0, 0.0, 0.0, 0.0)
    newer_pose = (0.0, 1.0, 0.0, 0.0)
    future_pose = (0.0, 0.0, 1.0, 0.0)
    history = deque([(1.0, old_pose), (1.05, newer_pose), (1.10, future_pose)])
    assert orientation_for_frame(1.075, history) == newer_pose
    assert orientation_for_frame(.99, history) is None
    assert orientation_for_frame(1.205, history) is None
    assert orientation_for_frame(1.20, history) == future_pose
    assert orientation_for_frame(1.0, deque([(1.01, future_pose)])) is None


def test_cancelled_push_finishes_before_worker_shutdown_returns() -> None:
    async def exercise():
        decoder = SlowDecoder(.05)
        worker = AsyncDecoder(decoder)
        pending = asyncio.create_task(worker.push(0, [1], True))
        while not decoder.executing.is_set():
            await asyncio.sleep(.001)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await worker.close()
        assert not decoder.executing.is_set()
        assert decoder.active == 0
        # Closing is idempotent, including after cancellation.
        await worker.close()

    asyncio.run(exercise())


@pytest.mark.parametrize('delay,duration',[(.035,.1),(.065,1.0)])
def test_live_bridge_keeps_sensor_builder_event_loop_owned(tmp_path, monkeypatch, delay, duration) -> None:
    """Exercise the real live scheduler with fake serial/BLE devices, not hardware."""
    owner_thread = threading.get_ident()
    decoder = SlowDecoder(delay)
    builder_threads = []
    sensor_adds_during_inference = []
    serial_instances = []
    imu_instances = []
    original_builder = device_bridge.FrameBuilder

    class OwnedBuilder(original_builder):
        def add(self, sensor, timestamp_s, values):
            builder_threads.append(threading.get_ident())
            if decoder.executing.is_set():
                sensor_adds_during_inference.append(sensor)
            return super().add(sensor, timestamp_s, values)

        def emit(self, *args, **kwargs):
            builder_threads.append(threading.get_ident())
            return super().emit(*args, **kwargs)

    class FakeSerial:
        def __init__(self, *args, **kwargs):
            self.closed = False
            self.active_reads = 0
            self.max_active_reads = 0
            self.reader_threads = set()
            serial_instances.append(self)

        def reset_input_buffer(self):
            pass

        def readline(self):
            self.active_reads += 1
            self.max_active_reads = max(self.active_reads, self.max_active_reads)
            self.reader_threads.add(threading.get_ident())
            try:
                time.sleep(.001)
                return b"1,2,3,4,5,6\n" if not self.closed else b""
            finally:
                self.active_reads -= 1

        def close(self):
            self.closed = True

    class FakeImu:
        def __init__(self, address):
            self.connected = False
            self.latest_motion = None
            self.latest_orientation = None
            self.motion_times = deque()
            self.poll_task = None
            imu_instances.append(self)

        async def connect(self, *args, **kwargs):
            self.connected = True

            async def packets():
                while self.connected:
                    now = time.monotonic()
                    self.latest_motion = (now, MotionSample(0, 0, 9.80665, 0, 0, 0))
                    self.latest_orientation = (now, (1.0, 0.0, 0.0, 0.0))
                    self.motion_times.append(now)
                    await asyncio.sleep(.002)

            self.poll_task = asyncio.create_task(packets())

        async def disconnect(self):
            self.connected = False
            if self.poll_task:
                self.poll_task.cancel()
                await asyncio.gather(self.poll_task, return_exceptions=True)

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=FakeSerial))
    monkeypatch.setattr("runtime.hardware.UpperArmImu", FakeImu)
    monkeypatch.setattr(device_bridge, "FrameBuilder", OwnedBuilder)
    monkeypatch.setattr(device_bridge, "emit_status", lambda *args, **kwargs: None)
    args = Namespace(
        serial_port=None, imu2_address=None, countdown=0, duration=duration,
        output=tmp_path / "live.jsonl", stop_file=None, action_name="test",
    )
    config = {
        "emg": {"serial_port": "FAKE", "minimum_total_rate_hz": 0},
        "upper_arm_imu": {"ble_address": "FAKE", "minimum_motion_rate_hz": 0},
        "connection_check_seconds": .02,
    }

    count = asyncio.run(device_bridge.run_live(args, decoder, config))
    rows = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
    inputs=[json.loads(line) for line in args.output.with_suffix('.inputs.jsonl').read_text().splitlines()]
    assert count == len(inputs) == len(decoder.calls) == round(duration*40)
    assert 0 < len(rows) <= count
    assert set(builder_threads) == {owner_thread}
    assert set(sensor_adds_during_inference) == {"emg", "imu"}
    assert len({call[3] for call in decoder.calls}) == 1
    assert decoder.calls[0][3] != owner_thread
    assert decoder.max_active == 1
    assert [row["frame_index"] for row in inputs] == list(range(count))
    assert rows[-1]['frame_index']==count-1
    assert max(row['result_latency_ms'] for row in rows)<300
    if duration>=1:
        assert len(rows)<count
        assert max(row['inference_batch_frames'] for row in rows)>=2
    assert all(row["input_valid"] for row in rows)
    assert all(row["imu_orientation_wxyz"] == [1, 0, 0, 0] for row in rows)
    assert all(row["result_latency_ms"] >= 0 for row in rows)
    assert serial_instances[0].closed
    assert serial_instances[0].max_active_reads == 1
    assert decoder.calls[0][3] not in serial_instances[0].reader_threads
    assert not imu_instances[0].connected
    timestamps = [row["timestamp_s"] for row in inputs]
    assert [b - a for a, b in zip(timestamps, timestamps[1:])] == pytest.approx([.025] * (count-1))
