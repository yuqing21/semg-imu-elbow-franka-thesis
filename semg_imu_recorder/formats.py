"""Shared stream formats for the Arduino and desktop recorder."""

from __future__ import annotations

from dataclasses import dataclass


SEMG_CHANNELS = tuple(f"emg_{index}" for index in range(1, 7))


@dataclass(frozen=True, slots=True)
class SemgSample:
    device_time_us: int | None
    channels: tuple[int, int, int, int, int, int]


def parse_semg_line(line: str) -> SemgSample:
    """Parse either ``micros,ch1,...,ch6`` or the vendor ``ch1,...,ch6,``."""

    parts = [part.strip() for part in line.strip().split(",")]
    while parts and not parts[-1]:
        parts.pop()
    if len(parts) not in (6, 7):
        raise ValueError(f"expected 6 or 7 comma-separated values, received {len(parts)}")
    try:
        device_time_us = int(parts[0]) if len(parts) == 7 else None
        values = tuple(int(part) for part in parts[-6:])
    except ValueError as error:
        raise ValueError("sEMG line contains a non-integer value") from error
    if device_time_us is not None and device_time_us < 0:
        raise ValueError("device timestamp must be non-negative")
    if any(value < 0 or value > 1023 for value in values):
        raise ValueError("Arduino ADC values must be between 0 and 1023")
    return SemgSample(device_time_us, values)  # type: ignore[arg-type]
