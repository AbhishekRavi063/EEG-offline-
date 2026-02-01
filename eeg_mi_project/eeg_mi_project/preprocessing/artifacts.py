"""
Artifact removal: ICA, ASR, bad channel detection, trial rejection.

A) ICA: detect eye blink, ECG, EMG; remove via MNE automatic component classification.
B) ASR: detect high-variance contaminated segments; replace corrupted subspaces.
C) Bad channel: variance & kurtosis; interpolate.
D) Trial rejection: amplitude threshold and z-score.
"""

from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import mne
from mne.io import BaseRaw
from mne.preprocessing import ICA
from scipy import stats
from scipy.linalg import eigh

from ..utils.io_utils import ensure_dir
from ..utils.plot_utils import plot_pipeline_stage


def run_ica(
    raw: BaseRaw,
    n_components: Optional[int] = None,
    method: str = "fastica",
    reject_by_annotation: bool = True,
    random_state: int = 42,
    plot_components: bool = False,
    results_dir: Optional[Path] = None,
) -> Tuple[BaseRaw, ICA]:
    """
    ICA for ocular/ECG/EMG. MNE automatic component classification (EOG/ECG) can be used.
    n_components: None -> use all channels minus one.
    """
    raw = raw.copy()
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    if n_components is None:
        n_components = min(20, len(picks) - 1)
    ica = ICA(n_components=n_components, method=method, random_state=random_state)
    ica.fit(raw, picks=picks, reject_by_annotation=reject_by_annotation, verbose=False)
    # Automatic exclusion: find EOG/ECG-like components (skip if no EOG/ECG channels)
    exclude = []
    try:
        eog_inds, _ = ica.find_bads_eog(raw, ch_name=None, verbose=False)
        exclude.extend(eog_inds)
    except Exception:
        pass
    try:
        ecg_inds, _ = ica.find_bads_ecg(raw, method="correlation", verbose=False)
        exclude.extend(ecg_inds)
    except Exception:
        pass
    ica.exclude = list(set(exclude))[:5]  # limit to 5 components
    raw = ica.apply(raw, verbose=False)
    if plot_components and results_dir:
        ensure_dir(results_dir / "plots" / "preprocessing")
        fig = ica.plot_components(picks=range(min(8, n_components)), show=False)
        if isinstance(fig, list):
            for i, f in enumerate(fig):
                plot_pipeline_stage(f"ica_components_{i}", f, save_dir=results_dir / "plots" / "preprocessing")
        else:
            plot_pipeline_stage("ica_components", fig, save_dir=results_dir / "plots" / "preprocessing")
    return raw, ica


def asr_calibrate(
    data: np.ndarray,
    cutoff: float = 20.0,
) -> Tuple[np.ndarray, float]:
    """
    Artifact Subspace Reconstruction: calibrate on clean segment.
    Returns mixing matrix (eigenvectors) and cutoff threshold (eigenvalue).
    Calibration: fit on clean data; cutoff = percentile of eigenvalues (high = more conservative).
    """
    cov = np.cov(data)
    evals, evecs = eigh(cov)
    evals = np.clip(evals, 1e-10, None)
    # Threshold: reject dimensions with eigenvalue > cutoff * median
    threshold = np.median(evals) * cutoff
    return evecs, threshold


def asr_process(
    data: np.ndarray,
    evecs: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Replace contaminated subspace: project out high-variance components."""
    # Whitened space: components with variance > threshold are replaced by reconstruction
    n_ch, n_t = data.shape
    proj = evecs.T @ data
    var_per_component = np.var(proj, axis=1)
    bad_dims = var_per_component > threshold
    proj[bad_dims] = np.median(proj[bad_dims])
    return (evecs @ proj).reshape(data.shape)


def detect_bad_channels(
    raw: BaseRaw,
    variance_threshold: float = 3.0,
    kurtosis_threshold: float = 3.0,
    picks: Optional[list] = None,
) -> List[int]:
    """Bad channel detection using variance and kurtosis z-scores."""
    if picks is None:
        picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    data, times = raw.get_data(picks=picks, return_times=True)
    var_per_ch = np.var(data, axis=1)
    kurt_per_ch = stats.kurtosis(data, axis=1)
    var_z = np.abs(stats.zscore(var_per_ch))
    kurt_z = np.abs(stats.zscore(kurt_per_ch))
    bad = np.where((var_z > variance_threshold) | (kurt_z > kurtosis_threshold))[0]
    return [int(picks[b]) for b in bad]


def interpolate_bads(raw: BaseRaw, bad_ch_names: Optional[List[str]] = None) -> BaseRaw:
    """Interpolate bad channels from neighbors when digitization is available; else drop bads."""
    raw = raw.copy()
    if bad_ch_names:
        raw.info["bads"] = list(set(raw.info.get("bads", []) + bad_ch_names))
    if raw.info["bads"]:
        if raw.info.get("dig") is not None:
            raw.interpolate_bads(reset_bads=True, verbose=False)
        else:
            raw.drop_channels(raw.info["bads"])
    return raw


def reject_epochs_by_amplitude(
    epochs: mne.Epochs,
    peak_to_peak_uv: float = 100.0,
) -> mne.Epochs:
    """Reject epochs with peak-to-peak amplitude > threshold (µV)."""
    return epochs.drop_bad(reject={"eeg": peak_to_peak_uv * 1e-6})


def reject_epochs_by_zscore(
    data: np.ndarray,
    z_threshold: float = 3.0,
    axis: int = 0,
) -> np.ndarray:
    """Return boolean mask of epochs to KEEP (False = reject)."""
    # data: (n_epochs, n_ch, n_times)
    var_epoch = np.var(data.reshape(data.shape[0], -1), axis=1)
    z = np.abs(stats.zscore(var_epoch))
    return z <= z_threshold
