"""Time-frequency: CWT and DWT."""

import numpy as np
import pywt
from scipy import signal as scipy_signal


def extract_cwt_features(
    X: np.ndarray,
    sfreq: float,
    wavelet: str = "morl",
    scales: np.ndarray = None,
    n_scales: int = 8,
) -> np.ndarray:
    """
    Continuous Wavelet Transform: energy per scale (summary per channel).
    X: (n_epochs, n_ch, n_times). Returns (n_epochs, n_ch * n_scales).
    """
    if scales is None:
        scales = np.arange(4, 4 + n_scales)
    single = X.ndim == 2
    if single:
        X = X[np.newaxis, ...]
    n_epochs, n_ch, n_times = X.shape
    features = []
    for i in range(n_epochs):
        ch_feat = []
        for c in range(n_ch):
            coeffs, _ = pywt.cwt(X[i, c], scales, wavelet, 1.0 / sfreq)
            energy = np.mean(np.abs(coeffs) ** 2, axis=1)
            ch_feat.append(energy)
        features.append(np.concatenate(ch_feat))
    out = np.array(features)
    if single:
        out = out[0]
    return out


def extract_dwt_features(
    X: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
) -> np.ndarray:
    """
    Discrete Wavelet Transform: energy of detail and approximation coefficients.
    X: (n_epochs, n_ch, n_times). Returns (n_epochs, n_ch * (level+1)).
    """
    single = X.ndim == 2
    if single:
        X = X[np.newaxis, ...]
    n_epochs, n_ch, n_times = X.shape
    features = []
    for i in range(n_epochs):
        ch_feat = []
        for c in range(n_ch):
            coeffs = pywt.wavedec(X[i, c], wavelet, level=min(level, pywt.dwt_max_level(n_times, wavelet)))
            energy = [np.sum(np.array(d) ** 2) for d in coeffs]
            ch_feat.extend(energy)
        features.append(np.array(ch_feat))
    out = np.array(features)
    if single:
        out = out[0]
    return out
