"""三台IMU在整条上肢方案中的固定物理顺序。"""

from __future__ import annotations


IMU_SEGMENTS = (
    ("upper_arm", "上臂"),
    ("forearm", "前臂"),
    ("hand", "手背"),
)

IMU_IDS = tuple(f"IMU{index}" for index in range(1, len(IMU_SEGMENTS) + 1))

