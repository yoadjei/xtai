"""Download and preprocess BCI Competition IV 2a via MOABB."""

import os
import numpy as np
import moabb
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.preprocessing import LabelEncoder

moabb.set_log_level("warning")

SFREQ = 250
TMIN, TMAX = 0.5, 4.0
FMIN, FMAX = 8.0, 30.0
SUBJECTS = list(range(1, 10))  # A01–A09


def load_subject(subject_id: int):
    """Return (X_train, y_train, X_test, y_test) for one subject.

    Train = session 1 (80/20 split for val), Test = session 2.
    X shape: (n_trials, 22, n_times). Labels: 0–3.
    """
    dataset = BNCI2014_001()
    paradigm = MotorImagery(
        n_classes=4,
        fmin=FMIN,
        fmax=FMAX,
        tmin=TMIN,
        tmax=TMAX,
        resample=SFREQ,
    )

    X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject_id])

    # keep only EEG channels (first 22)
    X = X[:, :22, :]

    le = LabelEncoder()
    y = le.fit_transform(y)

    sess = meta["session"].values
    train_mask = sess == "0train"
    test_mask = sess == "1test"

    X_tr, y_tr = X[train_mask], y[train_mask]
    X_te, y_te = X[test_mask], y[test_mask]

    # per-channel z-score anchored to training statistics
    mean = X_tr.mean(axis=(0, 2), keepdims=True)
    std = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
    X_tr = (X_tr - mean) / std
    X_te = (X_te - mean) / std

    return X_tr, y_tr, X_te, y_te


def inject_artefact(X: np.ndarray, family: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Inject one artefact family at given severity (0–4) into X (n, C, T)."""
    X = X.copy()
    if severity == 0 or family == "clean":
        return X

    alpha = severity / 4.0  # 0.25 … 1.0

    if family == "channel_dropout":
        n_drop = max(1, int(alpha * 22))
        ch_idx = rng.choice(22, n_drop, replace=False)
        X[:, ch_idx, :] = 0.0

    elif family == "eog":
        snr_lin = 10 ** ((1 - alpha) * 2)  # SNR 100→0 dB approx
        burst_amp = X.std() / (snr_lin + 1e-8)
        frontal = [0, 1, 2, 3]
        for i in range(X.shape[0]):
            t0 = rng.integers(0, X.shape[2] // 2)
            dur = int(0.3 * SFREQ)
            burst = burst_amp * np.exp(-np.linspace(0, 5, dur))
            X[i, frontal, t0: t0 + dur] += burst

    elif family == "emg":
        snr_lin = 10 ** ((1 - alpha) * 2)
        noise_amp = X.std() / (snr_lin + 1e-8)
        X += noise_amp * rng.standard_normal(X.shape)

    elif family == "line_noise":
        snr_lin = 10 ** ((1 - alpha) * 2)
        t = np.arange(X.shape[2]) / SFREQ
        line = np.sin(2 * np.pi * 50 * t)
        noise_amp = X.std() / (snr_lin + 1e-8)
        X += noise_amp * line[None, None, :]

    elif family == "bandpass_mismatch":
        from scipy.signal import butter, filtfilt
        fmin_new = FMIN + alpha * 4
        fmax_new = FMAX - alpha * 10
        fmin_new = min(fmin_new, fmax_new - 2)
        b, a = butter(4, [fmin_new / (SFREQ / 2), fmax_new / (SFREQ / 2)], btype="band")
        for i in range(X.shape[0]):
            X[i] = filtfilt(b, a, X[i], axis=-1)

    return X


ARTEFACT_FAMILIES = ["channel_dropout", "eog", "emg", "line_noise", "bandpass_mismatch"]
SEVERITIES = list(range(5))
