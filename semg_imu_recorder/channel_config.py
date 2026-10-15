"""Fixed six-channel sEMG electrode mapping used by the recorder."""

from __future__ import annotations


RECORDING_SCHEMA_VERSION = "semg_imu_recording_v1"

# This order is shared by electrode placement, Arduino A0-A5, CSV emg_1..emg_6,
# and the live monitor. Keep it fixed across recording sessions.
SEMG_CHANNEL_MUSCLES = (
    ("anterior_deltoid", "前束三角肌"),
    ("posterior_deltoid", "后束三角肌"),
    ("biceps_brachii", "肱二头肌"),
    ("triceps_brachii", "肱三头肌"),
    ("forearm_flexors", "前臂屈肌群"),
    ("forearm_extensors", "前臂伸肌群"),
)

SEMG_MUSCLE_KEYS = tuple(item[0] for item in SEMG_CHANNEL_MUSCLES)
SEMG_MUSCLE_DISPLAY_NAMES = tuple(item[1] for item in SEMG_CHANNEL_MUSCLES)
