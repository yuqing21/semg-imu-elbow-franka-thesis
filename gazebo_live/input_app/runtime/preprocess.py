"""Causal sensor aggregation for a fixed 25 ms grid; all times share one clock."""
import math
import numpy as np
from .decoder import EMG, IMU

class FrameBuilder:
    def __init__(self, start_s):
        self.start = float(start_s)
        if not math.isfinite(self.start):
            raise ValueError('invalid start time')
        self.frame = 1
        self.emg = []
        self.imu = []
        self.last_added = {'emg': -float('inf'), 'imu': -float('inf')}
        self.last_emg = None
        self.last_imu = None
        self.emitted = self.start - 1e-9

    def add(self, sensor, timestamp_s, values):
        if sensor not in ('emg', 'imu'):
            raise ValueError('sensor must be emg or imu')
        t = float(timestamp_s)
        x = np.asarray(values, dtype=float)
        if not math.isfinite(t) or x.shape != ((4,) if sensor == 'emg' else (6,)):
            raise ValueError('bad sensor timestamp or feature count')
        if t < self.start or t <= self.emitted or t < self.last_added[sensor]:
            raise ValueError('late or unordered packet; align sensor clocks before aggregation')
        self.last_added[sensor] = t
        getattr(self, sensor).append((t, x))

    def emit(self, now_s, model='fusion'):
        """Emit exactly one grid frame once its deadline is reached; None if too early.
        Call repeatedly if needed, adding all packets available by each deadline.
        Future timestamped packets remain queued and never enter the current output.
        """
        if model not in ('fusion', 'imu_only', 'semg_only'):
            raise ValueError('unknown model')
        end = self.start + self.frame * .025
        if not math.isfinite(float(now_s)):
            raise ValueError('nonfinite current time')
        if now_s + 1e-9 < end:
            return None
        es = [x for t, x in self.emg if t <= end + 1e-9]
        self.emg = [(t, x) for t, x in self.emg if t > end + 1e-9]
        if es:
            self.last_emg = (end, np.mean(es, axis=0))
        ims = [(t, x) for t, x in self.imu if t <= end + 1e-9]
        self.imu = [(t, x) for t, x in self.imu if t > end + 1e-9]
        if ims:
            latest = max(t for t, _ in ims)
            self.last_imu = (latest, np.mean([x for t, x in ims if t == latest], axis=0))
        def get(item, n):
            if item is None:
                return np.full(n, np.nan), False
            t, x = item
            return x, end - t <= .100000001 and np.isfinite(x).all()
        e, eg = get(self.last_emg, 4)
        i, ig = get(self.last_imu, 6)
        self.last_quality = {'semg_valid':bool(eg),'imu_valid':bool(ig),
                             'semg_age_ms':(end-self.last_emg[0])*1000 if self.last_emg else None,
                             'imu_age_ms':(end-self.last_imu[0])*1000 if self.last_imu else None}
        self.emitted = end
        self.frame += 1
        values = np.r_[e, i] if model == 'fusion' else i if model == 'imu_only' else e
        valid = eg and ig if model == 'fusion' else ig if model == 'imu_only' else eg
        return end, values, bool(valid)
