from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal


def _as_time_channels(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"Expected [time, channels], got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Signal contains NaN or infinite values")
    return array


def _validate_cutoff(sample_rate: float, cutoff: float, name: str) -> None:
    nyquist = sample_rate / 2
    if not 0 < cutoff < nyquist:
        raise ValueError(
            f"{name}={cutoff} Hz must be between 0 and Nyquist ({nyquist} Hz) "
            f"for sample_rate={sample_rate} Hz"
        )


def resample_antialiased(
    values: np.ndarray, source_rate: float, target_rate: float
) -> np.ndarray:
    array = _as_time_channels(values)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sampling rates must be positive")
    if np.isclose(source_rate, target_rate):
        return array.astype(np.float32)
    ratio = Fraction(target_rate / source_rate).limit_denominator(10_000)
    return signal.resample_poly(array, ratio.numerator, ratio.denominator, axis=0).astype(
        np.float32
    )


def preprocess_semg_envelope(
    values: np.ndarray,
    sample_rate: float,
    target_rate: float = 100.0,
    bandpass_hz: tuple[float, float] = (20.0, 450.0),
    line_frequency_hz: float | None = 60.0,
    rms_window_ms: float = 50.0,
    filter_order: int = 4,
) -> np.ndarray:
    """Convert raw high-rate sEMG into an anti-aliased low-frequency RMS envelope."""
    array = _as_time_channels(values)
    low, high = bandpass_hz
    _validate_cutoff(sample_rate, low, "bandpass low")
    _validate_cutoff(sample_rate, high, "bandpass high")
    if low >= high:
        raise ValueError(f"bandpass low must be below high, got {bandpass_hz}")
    centered = array - array.mean(axis=0, keepdims=True)
    sos = signal.butter(filter_order, bandpass_hz, btype="bandpass", fs=sample_rate, output="sos")
    filtered = signal.sosfiltfilt(sos, centered, axis=0)
    if line_frequency_hz is not None:
        _validate_cutoff(sample_rate, line_frequency_hz, "line frequency")
        b_notch, a_notch = signal.iirnotch(line_frequency_hz, Q=30.0, fs=sample_rate)
        filtered = signal.filtfilt(b_notch, a_notch, filtered, axis=0)
    squared = filtered**2
    rms_samples = max(1, round(sample_rate * rms_window_ms / 1000.0))
    kernel = np.ones(rms_samples, dtype=np.float64) / rms_samples
    mean_square = signal.convolve(squared, kernel[:, None], mode="same")
    envelope = np.sqrt(np.maximum(mean_square, 0.0))
    return resample_antialiased(envelope, sample_rate, target_rate)


def preprocess_imu(
    values: np.ndarray,
    sample_rate: float,
    target_rate: float = 100.0,
    lowpass_hz: float = 20.0,
    filter_order: int = 4,
) -> np.ndarray:
    array = _as_time_channels(values)
    _validate_cutoff(sample_rate, lowpass_hz, "IMU lowpass")
    sos = signal.butter(filter_order, lowpass_hz, btype="lowpass", fs=sample_rate, output="sos")
    filtered = signal.sosfiltfilt(sos, array, axis=0)
    return resample_antialiased(filtered, sample_rate, target_rate)


def find_quietest_window(energy_channels: np.ndarray, window_frames: int) -> tuple[int, int]:
    """Locate the contiguous window with the lowest summed squared energy.

    ``energy_channels`` is a ``[time, channels]`` array restricted to whatever
    signal should define "quiet" (e.g. gyroscope-only channels). Returns the
    ``[start, end)`` frame indices of the quietest window found. Does not
    assume the quiet segment sits at the start of the trial.
    """
    array = _as_time_channels(energy_channels)
    total = array.shape[0]
    if window_frames <= 0:
        raise ValueError("window_frames must be positive")
    window_frames = min(window_frames, total)
    energy = np.sum(array**2, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(energy)))
    window_sums = cumulative[window_frames:] - cumulative[:-window_frames]
    if len(window_sums) == 0:
        return 0, total
    best_start = int(np.argmin(window_sums))
    return best_start, best_start + window_frames


def remove_gyro_bias_per_trial(
    imu: np.ndarray,
    *,
    sensors: int = 6,
    channels_per_sensor: int = 6,
    sample_rate: float = 100.0,
    quiet_window_ms: float = 200.0,
) -> tuple[np.ndarray, dict]:
    """Subtract a per-trial, per-axis gyroscope bias estimated at rest.

    IMU channels are assumed ordered per sensor block as
    ``[ACCX, ACCY, ACCZ, GYROX, GYROY, GYROZ]`` (ULTRA-MoCap's ``IMU_CHANNELS``
    convention), repeated for ``sensors`` sensors. The bias is estimated from
    the quietest contiguous window of the trial's own gyroscope signal (lowest
    summed squared angular rate), so it does not assume the rest segment is at
    the start of the trial. Only gyroscope channels are corrected -- the
    accelerometer channels read gravity at rest and must not be touched.
    """
    array = np.asarray(imu, dtype=np.float64)
    expected_channels = sensors * channels_per_sensor
    if array.ndim != 2 or array.shape[1] != expected_channels:
        raise ValueError(
            f"Expected IMU array with {expected_channels} channels, got shape {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("IMU array contains NaN or infinite values")
    if channels_per_sensor < 6:
        raise ValueError("channels_per_sensor must be at least 6 (3 accel + 3 gyro)")

    gyro_indices = [
        sensor * channels_per_sensor + axis
        for sensor in range(sensors)
        for axis in range(3, 6)
    ]
    gyro = array[:, gyro_indices]
    window_frames = max(1, round(quiet_window_ms * sample_rate / 1000.0))
    start, end = find_quietest_window(gyro, window_frames)
    bias = gyro[start:end].mean(axis=0)

    corrected = array.copy()
    corrected[:, gyro_indices] = gyro - bias[None, :]

    report = {
        "gyro_quiet_window_start_frame": int(start),
        "gyro_quiet_window_end_frame": int(end),
        "gyro_quiet_window_frames": int(window_frames),
        "gyro_bias_per_channel_deg_s": bias.tolist(),
        "gyro_bias_norm_deg_s": float(np.linalg.norm(bias)),
    }
    return corrected.astype(np.float32), report


def normalize_semg_envelope_per_trial(
    envelope: np.ndarray,
    *,
    mad_epsilon: float = 1e-6,
    envelope_floor: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    """Compress and robustly re-centre a trial's sEMG RMS envelope.

    The raw RMS envelope is in volts, typically ~1e-5-1e-4 V for surface EMG --
    far too small for ``log1p(x)`` to do any real compression (``log1p`` only
    curves once its argument is order-1; near zero it is indistinguishable from
    the identity). To make the compression scale-independent, each channel is
    first divided by its own per-trial median (floored at ``envelope_floor`` to
    avoid dividing by ~0 on a near-silent channel), so ``log1p`` operates on a
    unitless ratio centred near 1 where it actually curves: a burst 10x above
    this trial's typical level is compressed to ``log1p(10) ~= 2.4`` rather than
    passed through linearly. A per-trial, per-channel median/MAD normalization
    (a robust analogue of z-scoring) is then applied to the compressed ratio so
    cross-subject and cross-session amplitude differences do not dominate the
    features handed to the global standardizer downstream. Uses only this
    trial's own frames -- no cross-trial or cross-subject statistics leak in.
    """
    array = np.asarray(envelope, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Expected [time, channels], got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("sEMG envelope contains NaN or infinite values")
    if (array < 0).any():
        raise ValueError("sEMG envelope must be non-negative before log1p compression")

    reference = np.maximum(np.median(array, axis=0), envelope_floor)
    ratio = array / reference[None, :]
    log_ratio = np.log1p(ratio)
    median = np.median(log_ratio, axis=0)
    mad = np.median(np.abs(log_ratio - median[None, :]), axis=0)
    scale = np.maximum(1.4826 * mad, mad_epsilon)
    normalized = (log_ratio - median[None, :]) / scale[None, :]

    report = {
        "semg_reference_median_per_channel": reference.tolist(),
        "semg_log1p_ratio_median_per_channel": median.tolist(),
        "semg_log1p_ratio_mad_per_channel": mad.tolist(),
        "semg_normalization_scale_per_channel": scale.tolist(),
    }
    return normalized.astype(np.float32), report

