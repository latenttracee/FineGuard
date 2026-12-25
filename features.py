"""Handcrafted motion features and optional frozen language-model embeddings."""

import numpy as np


FEATURE_NAMES = tuple("""
acc_mean acc_std pitch_mean yaw_mean roll_mean pitch_std yaw_std roll_std
pitch_min yaw_min roll_min pitch_max yaw_max roll_max pitch_RMS yaw_RMS roll_RMS
pitch_ad yaw_ad roll_ad acc_peak acc_range acc_skew acc_kurtosis acc_energy
acc_mean_square gyro_mean gyro_std gyro_peak gyro_range gyro_skew gyro_kurtosis gyro_energy
acc_spectral_centroid acc_spectral_energy acc_spectral_entropy acc_frequency_range acc_spectral_peak
gyro_spectral_centroid gyro_spectral_energy gyro_spectral_entropy gyro_frequency_range gyro_spectral_peak
tilt_angle rotation_rate direction_change angular_velocity direction_consistency
acc_signal_entropy acc_autocorrelation acc_lag_1 acc_lag_2 acc_lag_3
gyro_signal_entropy gyro_autocorrelation gyro_lag_1 gyro_lag_2 gyro_lag_3
acc_drift acc_stability_score gyro_drift gyro_stability_score
""".split())


def _moments(x):
    """Bias-corrected sample skewness and excess kurtosis."""
    n = len(x)
    d = x - x.mean()
    m2, m3, m4 = (np.sum(d ** k) for k in (2, 3, 4))
    skew = kurt = 0.0
    if m2 >= 1e-14 and abs(m3) >= 1e-14:
        skew = n * np.sqrt(n - 1) * m3 / ((n - 2) * m2 ** 1.5)
    denom = (n - 2) * (n - 3) * m2 ** 2
    if denom >= 1e-14:
        kurt = (n - 1) * (n * (n + 1) * m4 - 3 * (n - 1) * m2 ** 2) / denom
    return x.max(), np.ptp(x), skew, kurt, np.mean(x ** 2)


def _spectrum(x, rate):
    stop = len(x) // 2
    magnitude = np.abs(np.fft.fft(x)[:stop])
    frequency = np.fft.fftfreq(len(x), d=1 / rate)[:stop]
    total = magnitude.sum()
    p = magnitude / total if total else np.zeros_like(magnitude)
    entropy = -np.sum(p * np.log2(p + 1e-12))
    return p @ frequency, magnitude @ magnitude, entropy, frequency[-1], magnitude.max()


def _temporal(x):
    counts, edges = np.histogram(x, bins=10)
    # Equivalent to adding 1e-6 to each density in the equal-width histogram.
    smoothed = counts + 1e-6 * len(x) * (edges[-1] - edges[0]) / 10
    p = smoothed / smoothed.sum()
    a, b = x[:-1], x[1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = np.corrcoef(a, b)[0, 1]
    return -np.sum(p * np.log(p)), corr, x[-1], x[-2], x[-3]


def _stability(x):
    mean = x.mean()
    return 1 - x.std() / mean if mean else 0.0


def handcrafted(window, sample_rate=60.0):
    """Return 62 record-level features from [time, acc XYZ, gyro XYZ, pitch, yaw, roll].

    Time is relative to the start of this record. Drift uses the supplied time unit.
    The FFT uses sample_rate in Hz. Tilt is in degrees.
    """
    w = np.asarray(window, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 10 or len(w) < 4 or not np.isfinite(w).all():
        raise ValueError("Expected a finite [T, 10] sensor window with T >= 4")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive and finite")

    time = w[:, 0] - w[:, 0].mean()
    acc = np.linalg.norm(w[:, 1:4], axis=1)
    gyro = np.linalg.norm(w[:, 4:7], axis=1)
    angles = w[:, 7:10]
    mean = angles.mean(axis=0)
    tilt = np.degrees(np.arctan2(np.hypot(w[:, 1], w[:, 2]), w[:, 3]))
    direction = np.arctan2(w[:, 5], w[:, 4])
    yaw_change = np.abs(np.diff(w[:, 8])).sum()

    def drift(x):
        return time @ (x - x.mean()) / (time @ time) if np.ptp(time) else 0.0

    # Keep the original energy/mean-square and rotation-rate/angular-velocity pairs.
    values = [
        acc.mean(), acc.std(), *mean, *angles.std(axis=0),
        *angles.min(axis=0), *angles.max(axis=0),
        *np.sqrt(np.mean(angles ** 2, axis=0)), *np.abs(angles - mean).mean(axis=0),
        *_moments(acc), np.mean(acc ** 2), gyro.mean(), gyro.std(), *_moments(gyro),
        *_spectrum(acc, sample_rate), *_spectrum(gyro, sample_rate),
        tilt.mean(), gyro.mean(), yaw_change, gyro.mean(), _stability(direction),
        *_temporal(acc), *_temporal(gyro),
        drift(acc), _stability(acc), drift(gyro), _stability(gyro),
    ]
    return np.asarray(values, dtype=np.float64)


def window_features(records):
    """Average records in tens, then average blocks, skipping undefined correlations."""
    hand = np.ma.masked_invalid(np.stack([handcrafted(r) for r in records]))
    blocks = [hand[i:i + 10].mean(0) for i in range(0, len(hand), 10)]
    return np.ma.stack(blocks).mean(0).filled(0).astype(np.float32)


def sensor_text(records):
    """Format statistics from a block of up to ten records in training order."""
    axes = ("accex", "accey", "accez", "gyrox", "gyroy", "gyroz")
    names = [f"{a}_{stat}" for stat in ("mean", "max", "min") for a in axes]
    moments = []
    for record in records:
        x = np.ascontiguousarray(record[:, 1:7].T, dtype=np.float64)
        moments.append(np.concatenate((x.mean(1), x.max(1), x.min(1))))
    return ", ".join(f"{k} = {v:.4f}" for k, v in zip(names, np.mean(moments, axis=0)))


def prompts(records):
    return [sensor_text(records[i:i + 10]) for i in range(0, len(records), 10)]


def cached_encoder(path):
    """Reuse only the projected TableGPT vectors for matching sensor statistics."""
    from hashlib import sha256

    with np.load(path, allow_pickle=False) as data:
        lookup = dict(zip(data["keys"], data["vectors"]))

    def encode(records):
        keys = [sha256(text.encode()).hexdigest() for text in prompts(records)]
        if not all(key in lookup for key in keys):
            raise ValueError("Sensor statistics missing from the cache. Use --tablegpt with a local model.")
        return np.mean([lookup[key] for key in keys], axis=0)

    return encode


def tablegpt_encoder(path, pca):
    """Run the frozen TableGPT-2-7B model and apply the training projection."""
    import torch
    try:
        from transformers import AutoModel, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise ImportError("The optional TableGPT path requires transformers") from exc

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype="auto")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    mean, projection, bias = (pca[k].cpu().numpy() for k in ("mean", "projection", "bias"))

    @torch.inference_mode()
    def encode(records):
        vectors = []
        for text in prompts(records):
            tokens = tokenizer([text], return_tensors="pt").to(model.device)
            with torch.autocast("cuda", enabled=model.device.type == "cuda"):
                hidden = model(**tokens, use_cache=False).last_hidden_state
            pooled = hidden.float().mean(1)[0].cpu().numpy()
            vectors.append((pooled - mean) @ projection + bias)
        return np.mean(vectors, axis=0).astype(np.float32)

    return encode
