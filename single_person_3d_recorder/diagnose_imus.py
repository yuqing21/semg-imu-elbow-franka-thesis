"""Short dual-IMU connection diagnostic used before a recording session."""

from __future__ import annotations

import asyncio

from multimodal_dataset_recorder.record import (
    _connect_imus,
    _disconnect_imus,
    _find_devices,
    _poll_quaternion,
    _rate,
)


async def main() -> None:
    addresses = ["", ""]
    devices = await _find_devices(addresses, 30.0, 1)
    print("扫描成功：", [(item.name, item.address) for item in devices], flush=True)
    runtimes = await _connect_imus(devices)
    stop = asyncio.Event()
    tasks = [asyncio.create_task(_poll_quaternion(item, 40.0, stop)) for item in runtimes]
    try:
        await asyncio.sleep(5.0)
        for runtime in runtimes:
            quaternion_times = [item.received_monotonic for item in runtime.recent]
            print(
                f"{runtime.label} connected={runtime.client.is_connected} "
                f"quaternion={len(quaternion_times)} rate={_rate(quaternion_times):.1f}Hz "
                f"motion_rate={_rate(list(runtime.motion_recent)):.1f}Hz",
                flush=True,
            )
    finally:
        stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await _disconnect_imus(runtimes)


if __name__ == "__main__":
    asyncio.run(main())
