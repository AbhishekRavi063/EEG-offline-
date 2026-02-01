"""Epoching and data segmentation: MI window 0.5–2.5s, sliding windows, baseline correction."""

from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import mne
from mne import Epochs
from mne.io import BaseRaw

from ..utils.io_utils import ensure_dir
from ..utils.plot_utils import plot_pipeline_stage
from .artifacts import reject_epochs_by_amplitude, reject_epochs_by_zscore


def create_epochs(
    raw: BaseRaw,
    events: np.ndarray,
    event_id: dict,
    tmin: float = 0.5,
    tmax: float = 2.5,
    baseline: Optional[Tuple[float, float]] = (0.5, 0.5),
    reject_uv: Optional[float] = 100.0,
    reject_z: Optional[float] = 3.0,
    decim: Optional[int] = None,
    picks: Optional[list] = None,
    results_dir: Optional[Path] = None,
) -> Epochs:
    """
    Extract motor imagery epochs: 0.5–2.5 s after cue onset.
    Baseline correction and optional trial rejection (amplitude + z-score).
    If results_dir is set, save PSD plot of epochs to results_dir/plots/epochs/epochs_psd.png.
    """
    if baseline is not None and baseline[0] == baseline[1]:
        baseline = None  # no baseline correction
    kwargs = dict(
        raw=raw, events=events, event_id=event_id,
        tmin=tmin, tmax=tmax, baseline=baseline,
        preload=True, picks=picks, verbose=False,
    )
    if decim is not None:
        kwargs["decim"] = decim
    epochs = Epochs(**kwargs)
    if reject_uv is not None:
        epochs = reject_epochs_by_amplitude(epochs, peak_to_peak_uv=reject_uv)
    if reject_z is not None:
        data = epochs.get_data()
        keep = reject_epochs_by_zscore(data, z_threshold=reject_z)
        epochs = epochs[keep]
    if results_dir is not None:
        save_dir = Path(results_dir) / "plots" / "epochs"
        ensure_dir(save_dir)
        try:
            fig = epochs.plot_psd(average=True, fmax=45, show=False)
            if isinstance(fig, list) and fig:
                fig = fig[0]
            if fig is not None:
                plot_pipeline_stage("epochs_psd", fig, save_dir=save_dir)
        except Exception:
            pass
    return epochs


def sliding_windows(
    raw: BaseRaw,
    events: np.ndarray,
    event_id: dict,
    tmin: float = 0.5,
    tmax: float = 2.5,
    window_len: float = 1.0,
    overlap: float = 0.5,
    sfreq: float = 250.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sliding windows for augmentation: 1 s windows with 50% overlap within [tmin, tmax].
    Returns (X_windows, y_labels) where each window is (n_ch, n_samples).
    """
    step = window_len * (1 - overlap)
    n_samples_window = int(window_len * sfreq)
    X_list = []
    y_list = []
    for ev in events:
        onset = ev[0] / sfreq
        label = ev[2]
        t_start = onset + tmin
        t_end = onset + tmax
        t = t_start
        while t + window_len <= t_end:
            start_samp = int(t * sfreq)
            data = raw.get_data(start=start_samp, stop=start_samp + n_samples_window)
            if data.shape[1] == n_samples_window:
                X_list.append(data)
                y_list.append(label)
            t += step
    return np.array(X_list), np.array(y_list)


def epochs_to_sliding(
    epochs: Epochs,
    window_len: float = 1.0,
    overlap: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """From Epochs object, create sliding windows (augmentation)."""
    data = epochs.get_data()  # (n_epochs, n_ch, n_times)
    labels = epochs.events[:, 2]
    sfreq = epochs.info["sfreq"]
    n_samples_window = int(window_len * sfreq)
    step = int(n_samples_window * (1 - overlap))
    X_list = []
    y_list = []
    for i in range(data.shape[0]):
        d = data[i]
        n_t = d.shape[1]
        for start in range(0, n_t - n_samples_window + 1, step):
            X_list.append(d[:, start : start + n_samples_window])
            y_list.append(labels[i])
    return np.array(X_list), np.array(y_list)
