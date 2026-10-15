from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Sequence


class RemoteFollowExecutor(threading.Thread):
    """Run guarded, one-shot Franka motions on Herbert without blocking camera capture."""

    def __init__(
        self,
        log_path: Path,
        remote: str = "liuy@100.68.210.77",
        robot_ip: str = "172.16.0.2",
        helper: str = "/home/liuy/msc_thesis/bin/cartesian_follow_once",
        standoff_m: float = 0.15,
        max_speed_m_s: float = 0.03,
        execute: bool = False,
    ) -> None:
        super().__init__(name="remote-follow-executor", daemon=True)
        self.remote = remote
        self.robot_ip = robot_ip
        self.helper = helper
        self.standoff_m = standoff_m
        self.max_speed_m_s = max_speed_m_s
        self.execute = execute
        self.log_path = log_path
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {"state": "IDLE", "execute": execute}

    def submit(self, wrist_base_m: Sequence[float], captured_at_s: float) -> bool:
        values = [float(value) for value in wrist_base_m]
        if len(values) != 3:
            raise ValueError("wrist_base_m must contain three values")
        request = {"wrist_base_m": values, "captured_at_s": float(captured_at_s)}
        try:
            self._queue.put_nowait(request)
        except queue.Full:
            return False
        with self._lock:
            self._status = {"state": "QUEUED", "execute": self.execute, **request}
        return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _write_log(self, payload: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")

    def run(self) -> None:
        while True:
            request = self._queue.get()
            if request is None:
                return
            started_at_s = time.time()
            with self._lock:
                self._status = {"state": "RUNNING", "execute": self.execute, **request}
            wrist = request["wrist_base_m"]
            token = "ENABLE_CARTESIAN_FOLLOW" if self.execute else "DRY_RUN"
            command = [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", self.remote,
                self.helper, self.robot_ip,
                *(f"{value:.9f}" for value in wrist),
                f"{self.standoff_m:.6f}", f"{self.max_speed_m_s:.6f}", token,
            ]
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True, timeout=30.0, check=False
                )
                state = "DONE" if completed.returncode == 0 else "REJECTED"
                result = {
                    "state": state,
                    "execute": self.execute,
                    **request,
                    "started_at_s": started_at_s,
                    "finished_at_s": time.time(),
                    "returncode": completed.returncode,
                    "stdout": completed.stdout.strip(),
                    "stderr": completed.stderr.strip(),
                }
            except Exception as exc:
                result = {
                    "state": "ERROR", "execute": self.execute, **request,
                    "started_at_s": started_at_s, "finished_at_s": time.time(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            self._write_log(result)
            with self._lock:
                self._status = result

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
