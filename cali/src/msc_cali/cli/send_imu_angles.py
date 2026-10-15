from __future__ import annotations

import argparse
import json
import socket
import time

from msc_cali.imu_angle_protocol import encode_angle_preview, make_angle_preview, make_ping


def request(host: str, port: int, message: dict) -> dict:
    with socket.create_connection((host, port), timeout=3.0) as connection:
        connection.settimeout(3.0)
        connection.sendall(encode_angle_preview(message))
        response = connection.recv(4096).split(b"\n", 1)[0]
    return json.loads(response.decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a non-moving IMU angle preview to Herbert")
    parser.add_argument("--source", choices=("raw", "model"), required=True)
    parser.add_argument("--shoulder", type=float, required=True)
    parser.add_argument("--elbow", type=float, required=True)
    parser.add_argument("--confidence", type=float, default=1.0)
    parser.add_argument("--host", default="100.68.210.77")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    started = time.time()
    pong = request(args.host, args.port, make_ping(sent_at_s=started))
    finished = time.time()
    if pong.get("type") != "pong":
        print(json.dumps(pong, indent=2, ensure_ascii=False))
        return 2
    offset = float(pong["received_at_s"]) - (started + finished) / 2.0
    result = request(
        args.host,
        args.port,
        make_angle_preview(
            args.source, args.shoulder, args.elbow, args.confidence,
            sent_at_s=time.time() + offset,
        ),
    )
    result["estimated_herbert_clock_offset_s"] = offset
    result["clock_sync_round_trip_s"] = finished - started
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("type") == "ack" else 2


if __name__ == "__main__":
    raise SystemExit(main())
