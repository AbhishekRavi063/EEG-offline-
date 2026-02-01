"""Spatial features: Common Spatial Patterns (CSP), Filter Bank CSP (FBCSP)."""

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def _cov_whiten(X: np.ndarray) -> np.ndarray:
    """Normalized covariance (average over trials)."""
    n_trials, n_ch, n_times = X.shape
    cov = np.zeros((n_ch, n_ch))
    for i in range(n_trials):
        cov += np.cov(X[i])
    return cov / n_trials


def fit_csp(
    X1: np.ndarray,
    X2: np.ndarray,
    n_components: int = 4,
) -> np.ndarray:
    """
    CSP: X1 (n_trials, n_ch, n_times) class 1, X2 class 2.
    Returns projection matrix W (n_ch, n_components*2): first n_components for class1, last for class2.
    """
    cov1 = _cov_whiten(X1)
    cov2 = _cov_whiten(X2)
    cov_sum = cov1 + cov2
    evals, evecs = eigh(cov1, cov_sum)
    evals = np.clip(evals, 1e-10, 1 - 1e-10)
    idx = np.argsort(evals)
    # First m and last m
    n_ch = X1.shape[1]
    m = min(n_components, n_ch // 2)
    sel = np.concatenate([idx[:m], idx[-m:]])
    W = evecs[:, sel]
    return W


def apply_csp(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """X: (n_trials, n_ch, n_times). W: (n_ch, n_comp). Returns (n_trials, n_comp) log variance."""
    Z = np.einsum("ict,cp->ipt", X, W)  # (n_trials, n_comp, n_times)
    var_z = np.var(Z, axis=2)
    return np.log1p(var_z)


def extract_csp_features(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int = 4,
    fit_per_class_pair: bool = True,
) -> tuple:
    """
    For 2-class: fit CSP and return (features, W).
    For 4-class: fit one-vs-rest CSPs and concatenate (or use multiclass CSP).
    Simplified: 2-class only; multi-class would use OneVsRestClassifier over CSP.
    """
    classes = np.unique(y)
    if len(classes) == 2:
        X1 = X[y == classes[0]]
        X2 = X[y == classes[1]]
        W = fit_csp(X1, X2, n_components=n_components)
        feat = apply_csp(X, W)
        return feat, W
    # 4-class: pairwise CSP and concatenate (simplified: use first vs rest)
    X1 = X[y == classes[0]]
    X_rest = X[y != classes[0]]
    W = fit_csp(X1, X_rest, n_components=n_components)
    feat = apply_csp(X, W)
    return feat, W


class CSPTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-style CSP: fit on (X, y), transform X."""

    def __init__(self, n_components: int = 4):
        self.n_components = n_components
        self.W_ = None
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        classes = np.unique(y)
        if len(classes) != 2:
            # Multiclass: take first two
            classes = classes[:2]
        X1 = X[y == classes[0]]
        X2 = X[y == classes[1]]
        self.W_ = fit_csp(X1, X2, n_components=self.n_components)
        self.classes_ = classes
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return apply_csp(X, self.W_)


def extract_fbcsp_features(
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    bands: list = None,
    n_components: int = 4,
) -> tuple:
    """
    Filter Bank CSP: band-pass in each band, then CSP; concatenate features.
    bands: list of (low, high) Hz. Default: (8,12), (12,16), (16,24), (24,32).
    """
    from scipy.signal import butter, filtfilt

    if bands is None:
        bands = [(8, 12), (12, 16), (16, 24), (24, 32)]
    feats = []
    for low, high in bands:
        b, a = butter(4, [low / (sfreq / 2), high / (sfreq / 2)], btype="band")
        X_f = filtfilt(b, a, X, axis=-1)
        f, W = extract_csp_features(X_f, y, n_components=n_components)
        feats.append(f)
    return np.concatenate(feats, axis=1), None
