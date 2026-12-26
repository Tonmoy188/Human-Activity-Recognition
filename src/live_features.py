"""Features for the live model.

Training (raw dataset recordings) and live phone input both go through
window_features(), so the two are computed the same way.

Input units: acceleration including gravity in g, rotation in rad/s, at 50 Hz.
"""
import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi, medfilt

RATE = 50          # Hz
WINDOW = 128       # 2.56 s
STEP = 64          # 50% overlap
G = 9.80665        # m/s^2 per g

NOISE_FILTER = butter(3, 20 / (RATE / 2))
GRAVITY_FILTER = butter(3, 0.3 / (RATE / 2))
AXES = "XYZ"
PAIRS = ((0, 1), (0, 2), (1, 2))


def _lowpass(coefficients, x):
    """Causal filter, started in the steady state of the first sample."""
    b, a = coefficients
    zi = lfilter_zi(b, a)[:, None] * x[0]
    return lfilter(b, a, x, axis=0, zi=zi)[0]


def signals(acc, gyro):
    """Filter one continuous recording and derive the five 3-axis signals."""
    clean = lambda x: _lowpass(NOISE_FILTER, medfilt(x, (3, 1)))
    acc, gyro = clean(acc), clean(gyro)
    gravity = _lowpass(GRAVITY_FILTER, acc)
    body = acc - gravity
    jerk = lambda x: np.diff(x, axis=0, prepend=x[:1]) * RATE
    return {"body_acc": body, "gravity_acc": gravity, "body_acc_jerk": jerk(body),
            "gyro": gyro, "gyro_jerk": jerk(gyro)}


def _statistics(x):
    q25, q75 = np.percentile(x, [25, 75], axis=0)
    return {"mean": x.mean(0), "std": x.std(0),
            "mad": np.median(np.abs(x - np.median(x, 0)), 0),
            "max": x.max(0), "min": x.min(0),
            "energy": (x ** 2).mean(0), "iqr": q75 - q25}


def window_features(sig, start):
    """Named features of the window that begins at sample `start`."""
    features = {}
    for name, values in sig.items():
        x = values[start:start + WINDOW]
        if len(x) != WINDOW:
            raise ValueError("Incomplete window")
        magnitude = np.linalg.norm(x, axis=1)[:, None]
        for stat, v in _statistics(x).items():
            for i, axis in enumerate(AXES):
                features[f"{name}_{stat}_{axis}"] = v[i]
        for stat, v in _statistics(magnitude).items():
            features[f"{name}_magnitude_{stat}"] = v[0]
        features[f"{name}_sma"] = np.abs(x).sum(1).mean()
        std = x.std(0)
        for i, j in PAIRS:
            covariance = ((x[:, i] - x[:, i].mean()) * (x[:, j] - x[:, j].mean())).mean()
            flat = std[i] < 1e-9 or std[j] < 1e-9   # a still phone can give constant axes
            features[f"{name}_corr_{AXES[i]}{AXES[j]}"] = 0.0 if flat else covariance / (std[i] * std[j])
    return features


def resample(t_ms, values, grid_ms):
    """Linear interpolation of an N x 3 sensor stream onto the given times."""
    return np.column_stack([np.interp(grid_ms, t_ms, values[:, i]) for i in range(3)])


def phone_to_50hz(acc_t_ms, acc_ms2, gyro_t_ms, gyro_rad_s):
    """Put two phone streams on one 50 Hz grid, in the units used for training.

    The caller must not pass streams with long gaps: they would be interpolated over.
    """
    start = max(acc_t_ms[0], gyro_t_ms[0])
    end = min(acc_t_ms[-1], gyro_t_ms[-1])
    grid = np.arange(start, end, 1000 / RATE)
    return resample(acc_t_ms, acc_ms2, grid) / G, resample(gyro_t_ms, gyro_rad_s, grid)
