"""Read-only offline audit unless an explicit separate output path is supplied."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .calibration import load_calibration
from .processing import SafetyProcessor
from .source_io import load_replay


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit raw model JSONL without ROS or robot commands")
    parser.add_argument("--input", required=True, help="one raw bridge .jsonl recording")
    parser.add_argument("--output", help="new processed JSONL; never overwrites existing files")
    parser.add_argument("--calibration", help="exported measured 0/90 calibration JSON")
    parser.add_argument("--full-buffer", type=int, default=200)
    options = parser.parse_args(argv)
    if options.output and Path(options.output).resolve() == Path(options.input).resolve():
        parser.error("output must differ from input")
    try:
        frames = load_replay(options.input)
        calibration = load_calibration(options.calibration) if options.calibration else None
        processor = SafetyProcessor({"require_full_buffer_frames": options.full_buffer}, calibration)
        output = Path(options.output).open("x", encoding="utf-8") if options.output else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    counts, reasons = Counter(), Counter()
    try:
        origin = frames[0]["timestamp_s"]
        for frame in frames:
            # Synthetic local arrival timeline is for an OFFLINE audit only, never transmitted.
            result = processor.process(frame, arrival_time_s=frame["timestamp_s"] - origin)
            counts[result["status"]] += 1
            if result.get("reason"):
                reasons[result["reason"]] += 1
            if output is not None:
                output.write(json.dumps({"raw": frame, "processed": result,
                                         "offline_audit": True}, ensure_ascii=False, allow_nan=False) + "\n")
    finally:
        if output is not None:
            output.close()
    print(json.dumps({"frames": len(frames), "statuses": dict(counts), "reasons": dict(reasons),
                      "calibrated": calibration is not None, "robot_commands": 0,
                      "accuracy_claim": "none_without_independent_ground_truth"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
