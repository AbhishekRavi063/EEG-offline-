"""Time-domain features: mean, variance, Hjorth parameters, entropy."""

import numpy as np
from scipy import stats


def hjorth_mobility(signal: np.ndarray) -> np.ndarray:
    """Hjorth mobility: sqrt(var(dx)/var(x))."""
    dx = np.diff(signal, axis=-1)
    var_x = np.var(signal, axis=-1)
    var_dx = np.var(dx, axis=-1)
    return np.sqrt(np.clip(var_dx / (var_x + 1e-10), 0, None))


def hjorth_complexity(signal: np.ndarray) -> np.ndarray:
    """Hjorth complexity: mobility of dx / mobility of x."""
    dx = np.diff(signal, axis=-1)
    mob_x = hjorth_mobility(signal)
    mob_dx = hjorth_mobility(dx)
    return np.clip(mob_dx / (mob_x + 1e-10), 0, 100)


def shannon_entropy(signal: np.ndarray, bins: int = 20) -> np.ndarray:
    """Shannon entropy of amplitude distribution per channel."""
    def _entropy(x):
        h, _ = np.histogram(x, bins=bins, density=True)
        h = h[h > 0]
        return -np.sum(h * np.log2(h + 1e-10))
    if signal.ndim == 1:
        return np.array([_entropy(signal)])
    return np.array([_entropy(signal[i]) for i in range(signal.shape[0])])


def extract_time_features(X: np.ndarray) -> np.ndarray:
    """
    X: (n_epochs, n_ch, n_times) or (n_ch, n_times).
    Returns (n_epochs, n_features) or (n_features,) per epoch.
    """
    single = X.ndim == 2
    if single:
        X = X[np.newaxis, ...]
    n_epochs, n_ch, n_times = X.shape
    features = []
    for i in range(n_epochs):
        d = X[i]
        mean_ch = np.mean(d, axis=1)
        var_ch = np.var(d, axis=1)
        mob = hjorth_mobility(d)
        compl = hjorth_complexity(d)
        ent = np.array([shannon_entropy(d[j]) for j in range(n_ch)])
        feat = np.concatenate([mean_ch, var_ch, mob, compl, ent.squeeze()])
        features.append(feat)
    out = np.array(features)
    if single:
        out = out[0]
    return out
