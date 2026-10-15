import csv

from multimodal_dataset_recorder.record import _compact_csv_to_phases
from multimodal_dataset_recorder.record import TrialSink


def test_streaming_compaction_keeps_only_active_ranges(tmp_path):
    path = tmp_path / "samples.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp_s", "value"])
        for timestamp in range(7):
            writer.writerow([timestamp, f"v{timestamp}"])

    phases = [
        {"wall_start_s": 1.0, "wall_end_s": 3.0},
        {"wall_start_s": 5.0, "wall_end_s": 6.5},
    ]
    _compact_csv_to_phases(path, phases)

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["timestamp_s"], row["value"]) for row in rows] == [
        ("0.000000", "v1"),
        ("1.000000", "v2"),
        ("2.000000", "v5"),
        ("3.000000", "v6"),
    ]
    assert phases[0]["start_s"] == 0.0
    assert phases[0]["end_s"] == 2.0
    assert phases[1]["start_s"] == 2.0
    assert phases[1]["end_s"] == 3.5


def test_trial_sink_keeps_bounded_recent_timestamps(tmp_path):
    sink = TrialSink(tmp_path / "trial")
    for index in range(2500):
        sink.write_semg(index / 500.0, f"{index},1,2,3,4,5,6")
    summary = sink.summary()
    sink.close()

    assert len(sink.semg_times) == 2000
    assert summary["semg_samples"] == 2500
    assert 499.0 < summary["semg_observed_rate_hz"] < 501.0
