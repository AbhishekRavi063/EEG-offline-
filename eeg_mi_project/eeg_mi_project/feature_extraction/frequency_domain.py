"""Frequency-domain: PSD, band power (mu, beta, gamma)."""

import numpy as np
from scipy import signal as scipy_signal
from scipy.integrate import trapezoid


def compute_psd(
    data: np.ndarray,
    sfreq: float,
    fmin: float = 0.5,
    fmax: float = 45.0,
    method: str = "welch",
    nperseg: int = None,
) -> tuple:
    """Power spectral density. Returns (psd_array, freqs)."""
    if nperseg is None:
        nperseg = min(256, data.shape[-1] // 2)
    if method == "welch":
        freqs, psd = scipy_signal.welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
    else:
        freqs = np.fft.rfftfreq(data.shape[-1], 1.0 / sfreq)
        psd = np.abs(np.fft.rfft(data, axis=-1)) ** 2 / data.shape[-1]
    idx = (freqs >= fmin) & (freqs <= fmax)
    return psd[..., idx], freqs[idx]


def band_power(
    psd: np.ndarray,
    freqs: np.ndarray,
    band: tuple,
) -> np.ndarray:
    """Integrate PSD over band (low, high) Hz."""
    idx = (freqs >= band[0]) & (freqs <= band[1])
    return trapezoid(psd[..., idx], freqs[idx], axis=-1)


def extract_psd_features(
    X: np.ndarray,
    sfreq: float,
    fmin: float = 0.5,
    fmax: float = 45.0,
    n_bands: int = 8,
) -> np.ndarray:
    """
    X: (n_epochs, n_ch, n_times). Returns (n_epochs, n_ch * n_bands) log PSD in bands.
    """
    single = X.ndim == 2
    if single:
        X = X[np.newaxis, ...]
    n_epochs, n_ch, n_times = X.shape
    band_edges = np.linspace(fmin, fmax, n_bands + 1)
    features = []
    for i in range(n_epochs):
        psd, freqs = compute_psd(X[i], sfreq, fmin=fmin, fmax=fmax)
        # (n_ch, n_freqs)
        fp = []
        for b in range(n_bands):
            pw = band_power(psd, freqs, (band_edges[b], band_edges[b + 1]))
            fp.append(np.log1p(pw))
        features.append(np.concatenate(fp, axis=0))
    out = np.array(features)
    if single:
        out = out[0]
    return out


def extract_band_power(
    X: np.ndarray,
    sfreq: float,
    bands: list = None,
) -> np.ndarray:
    """
    Band power for mu (8–12), low beta (12–16), high beta (16–24), gamma (24–32).
    X: (n_epochs, n_ch, n_times). Returns (n_epochs, n_ch * len(bands)).
    """
    if bands is None:
        bands = [(8, 12), (12, 16), (16, 24), (24, 32)]
    single = X.ndim == 2
    if single:
        X = X[np.newaxis, ...]
    n_epochs = X.shape[0]
    n_ch = X.shape[1]
    features = []
    for i in range(n_epochs):
        psd, freqs = compute_psd(X[i], sfreq, fmin=0.5, fmax=45)
        fp = [np.log1p(band_power(psd, freqs, b)) for b in bands]
        features.append(np.concatenate(fp, axis=0))
    out = np.array(features)
    if single:
        out = out[0]
    return out
