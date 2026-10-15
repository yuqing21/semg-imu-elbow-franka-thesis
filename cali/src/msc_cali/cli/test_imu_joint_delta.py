"""Send one small, deterministic shoulder-delta trajectory to Herbert."""

from __future__ import annotations

import argparse
import time

from multimodal_dataset_recorder.live_herbert import PersistentHerbertClient


def trajectory(reference_deg: float, delta_deg: float, ramp_s: float, rate_hz: float):
    steps = max(2, round(ramp_s * rate_hz))
    yield from (
        reference_deg + delta_deg * index / steps for index in range(steps + 1)
    )
    yield from (reference_deg + delta_deg for _ in range(round(rate_hz)))
    yield from (
        reference_deg + delta_deg * (1.0 - index / steps)
        for index in range(1, steps + 1)
    )
    yield from (reference_deg for _ in range(round(rate_hz)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Herbert J4 three-degree guarded test input")
    parser.add_argument("--host", default="100.68.210.77")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--reference-shoulder", type=float, default=45.0)
    parser.add_argument("--human-delta", type=float, default=30.0)
    parser.add_argument("--elbow", type=float, default=0.0)
    parser.add_argument("--ramp-seconds", type=float, default=3.0)
    parser.add_argument("--rate", type=float, default=10.0)
    args = parser.parse_args()
    if not 0.0 <= args.reference_shoulder <= 60.0:
        parser.error("reference shoulder must lie in [0, 60] deg")
    if not 0.0 < args.human_delta <= 30.0:
        parser.error("human delta must lie in (0, 30] deg")
    if args.reference_shoulder + args.human_delta > 90.0:
        parser.error("trajectory must remain inside the trained [0, 90] deg range")
    if args.ramp_seconds < 2.0 or not 5.0 <= args.rate <= 20.0:
        parser.error("ramp must be >=2 s and rate must lie in [5, 20] Hz")

    client = PersistentHerbertClient(args.host, args.port)
    interval = 1.0 / args.rate
    try:
        for shoulder in trajectory(
            args.reference_shoulder, args.human_delta, args.ramp_seconds, args.rate
        ):
            client.send_angles("raw", shoulder, args.elbow)
            print(f"\rtest input shoulder={shoulder:5.1f} deg elbow={args.elbow:4.1f} deg", end="", flush=True)
            time.sleep(interval)
    finally:
        client.close()
    print("\ninput returned to reference; stream closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
