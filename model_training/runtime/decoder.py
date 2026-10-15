"""Frame-by-frame adapter for the original OFFLINE-trained checkpoints."""
from collections import deque
from pathlib import Path
import math
import time
import numpy as np
import torch
from .model import WholeTrial

ROOT = Path(__file__).resolve().parents[1]
EMG = ['emg_1', 'emg_2', 'emg_4', 'emg_6']
IMU = [f'acc_{a}_m_s2_2' for a in 'xyz'] + [f'gyro_{a}_deg_s_2' for a in 'xyz']
FEATURES = EMG + IMU

class Decoder:
    def __init__(self, model='fusion', device='cpu', window=200, warmup=12, smooth_ms=50):
        if model not in ('fusion', 'imu_only', 'semg_only'):
            raise ValueError('model must be fusion / imu_only / semg_only')
        if not 1 <= warmup <= window <= 1024 or not math.isfinite(smooth_ms) or smooth_ms < 0:
            raise ValueError('require 1 <= warmup <= window <= 1024 and smooth_ms >= 0')
        self.device = torch.device(device)
        self.model_name = model
        self.features = FEATURES if model == 'fusion' else IMU if model == 'imu_only' else EMG
        # The included original checkpoints contain NumPy statistics: load only trusted files.
        c = torch.load(ROOT / 'weights' / model / 'model.pt', map_location='cpu', weights_only=False)
        self.net = WholeTrial(c['config']['modality'], causal=c['config']['causal']).to(self.device).eval()
        self.net.load_state_dict(c['state_dict'], strict=True)
        self.xm = np.asarray(c['input_mean'], dtype=np.float32)
        self.xs = np.asarray(c['input_std'], dtype=np.float32)
        self.ym = np.asarray(c['target_mean'], dtype=np.float32)
        self.ys = np.asarray(c['target_std'], dtype=np.float32)
        self.vs = np.asarray(c['velocity_std'], dtype=np.float32)
        if len(self.xm) != len(self.features) or np.any(self.xs <= 0):
            raise ValueError('checkpoint input statistics mismatch')
        self.window, self.warmup, self.smooth_ms = window, warmup, smooth_ms
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.window)
        self.last_t = None
        self.smoothed = None

    @torch.inference_mode()
    def predict_sequence(self, raw):
        """Whole supplied sequence; may use later samples inside this sequence."""
        x = np.asarray(raw, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.features) or not 1 <= len(x) <= 1024:
            raise ValueError('expected [1..1024, feature_count] array')
        if not np.isfinite(x).all():
            raise ValueError('nonfinite inputs')
        a, v = self.net(torch.from_numpy((x - self.xm) / self.xs)[None].to(self.device))
        return a[0].cpu().numpy() * self.ys + self.ym, v[0].cpu().numpy() * self.vs

    def push(self, timestamp_s, values, valid=True):
        """Accept an aligned 40 Hz frame. No future samples; emit ONLY the last output.

        Older hidden states may attend to newer samples within the observed buffer.
        This does not turn the checkpoint into a causally trained Transformer.
        """
        t = float(timestamp_s)
        if not math.isfinite(t):
            raise ValueError('timestamp must be finite')
        x = np.asarray(values, dtype=np.float32)
        if x.shape != (len(self.features),):
            raise ValueError(f'expected {self.features}')
        dt = None if self.last_t is None else t - self.last_t
        if dt is not None and dt <= 0:
            raise ValueError('timestamps must strictly increase; reset at a new trial/session')
        if not valid or not np.isfinite(x).all():
            self.reset()
            return {'timestamp_s': t, 'valid': False, 'reason': 'missing_or_stale_input'}
        # Do not silently interpret a dropped frame as a 25 ms step.
        if dt is not None and abs(dt - .025) > .003:
            self.reset()
            self.last_t = t
            self.history.append(x.copy())
            return {'timestamp_s': t, 'valid': False, 'reason': 'timing_gap_reset', 'buffer_frames': 1}
        self.last_t = t
        self.history.append(x.copy())
        if len(self.history) < self.warmup:
            return {'timestamp_s': t, 'valid': False, 'reason': 'warmup', 'buffer_frames': len(self.history)}
        start = time.perf_counter()
        a, v = self.predict_sequence(np.stack(self.history))
        raw, vel = a[-1], v[-1]
        # One-sided exponential smoothing. No offline Gaussian/future samples.
        alpha = 1.0 if self.smooth_ms == 0 else 1 - math.exp(-.025 / (self.smooth_ms / 1000))
        self.smoothed = raw.copy() if self.smoothed is None else self.smoothed + alpha * (raw - self.smoothed)
        return {'timestamp_s': t, 'valid': True, 'model': self.model_name,
                'mode': 'observed_window_last_frame_offline_weights', 'buffer_frames': len(self.history),
                'shoulder_deg': float(self.smoothed[0]), 'elbow_deg': float(self.smoothed[1]),
                'wrist_rel_xyz_m': self.smoothed[2:].tolist(),
                'raw_output': raw.tolist(), 'velocity_raw': vel.tolist(),
                'inference_ms': (time.perf_counter() - start) * 1000}
