"""Feature extraction pipeline: time, frequency, time-frequency, spatial (CSP/FBCSP)."""

from pathlib import Path
from typing import Optional, List, Literal

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .time_domain import extract_time_features
from .frequency_domain import extract_psd_features, extract_band_power
from .time_frequency import extract_cwt_features, extract_dwt_features
from .spatial import extract_csp_features, extract_fbcsp_features, CSPTransformer


def extract_all_features(
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    use_time: bool = True,
    use_freq: bool = True,
    use_time_freq: bool = True,
    use_csp: bool = True,
    use_fbcsp: bool = False,
    csp_components: int = 4,
    bands: list = None,
) -> np.ndarray:
    """
    Concatenate selected feature sets. X: (n_epochs, n_ch, n_times), y labels.
    """
    if bands is None:
        bands = [(8, 12), (12, 16), (16, 24), (24, 32)]
    feats = []
    if use_time:
        feats.append(extract_time_features(X))
    if use_freq:
        feats.append(extract_band_power(X, sfreq, bands=bands))
    if use_time_freq:
        feats.append(extract_dwt_features(X, level=4))
    if use_csp:
        f, _ = extract_csp_features(X, y, n_components=csp_components)
        feats.append(f)
    if use_fbcsp:
        f, _ = extract_fbcsp_features(X, y, sfreq, bands=bands, n_components=csp_components)
        feats.append(f)
    return np.concatenate(feats, axis=1)


class FeatureExtractor:
    """
    Configurable feature extractor with optional scaling.
    """

    def __init__(
        self,
        sfreq: float = 250.0,
        use_time: bool = True,
        use_freq: bool = True,
        use_time_freq: bool = True,
        use_spatial: Literal["csp", "fbcsp", "none"] = "csp",
        csp_components: int = 4,
        bands: list = None,
        scale: bool = True,
    ):
        self.sfreq = sfreq
        self.use_time = use_time
        self.use_freq = use_freq
        self.use_time_freq = use_time_freq
        self.use_spatial = use_spatial
        self.csp_components = csp_components
        self.bands = bands or [(8, 12), (12, 16), (16, 24), (24, 32)]
        self.scale = scale
        self.scaler_ = StandardScaler() if scale else None
        self.csp_ = CSPTransformer(n_components=csp_components) if use_spatial == "csp" else None
        self._n_features = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FeatureExtractor":
        F = self._extract(X, y, fit_csp=True)
        if self.scaler_ is not None:
            self.scaler_.fit(F)
        return self

    def _extract(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        fit_csp: bool = False,
    ) -> np.ndarray:
        feats = []
        if self.use_time:
            feats.append(extract_time_features(X))
        if self.use_freq:
            feats.append(extract_band_power(X, self.sfreq, bands=self.bands))
        if self.use_time_freq:
            feats.append(extract_dwt_features(X, level=4))
        if self.use_spatial == "csp":
            if fit_csp and y is not None:
                self.csp_.fit(X, y)
            if self.csp_ is not None:
                feats.append(self.csp_.transform(X))
        elif self.use_spatial == "fbcsp" and y is not None:
            f, _ = extract_fbcsp_features(X, y, self.sfreq, bands=self.bands, n_components=self.csp_components)
            feats.append(f)
        F = np.concatenate(feats, axis=1)
        self._n_features = F.shape[1]
        return F

    def transform(self, X: np.ndarray, y: np.ndarray = None) -> np.ndarray:
        F = self._extract(X, y=y, fit_csp=False)
        if self.scaler_ is not None:
            F = self.scaler_.transform(F)
        return F

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X, y)
