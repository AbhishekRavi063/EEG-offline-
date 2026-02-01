"""Basic filtering: band-pass, notch, common average reference."""

from pathlib import Path
from typing import Optional

import mne
from mne.io import BaseRaw


def _save_psd_plot(raw: BaseRaw, save_dir, name: str):
    """Save PSD plot for raw to save_dir/name.png (used after each filter step)."""
    if save_dir is None:
        return
    from ..utils.io_utils import ensure_dir
    from ..utils.plot_utils import plot_pipeline_stage
    ensure_dir(save_dir)
    fig = raw.plot_psd(fmax=45, average=True, show=False)
    plot_pipeline_stage(name, fig, save_dir=save_dir)


def bandpass_filter(
    raw: BaseRaw,
    l_freq: float = 0.5,
    h_freq: float = 45.0,
    picks: Optional[list] = None,
    n_jobs: int = 1,
) -> BaseRaw:
    """Band-pass filter 0.5–45 Hz (reduces drift and high-frequency noise)."""
    raw = raw.copy()
    raw.filter(l_freq=l_freq, h_freq=h_freq, picks=picks, n_jobs=n_jobs, verbose=False)
    return raw


def notch_filter(
    raw: BaseRaw,
    freqs: float | list = 50.0,
    picks: Optional[list] = None,
    n_jobs: int = 1,
) -> BaseRaw:
    """Notch filter for line noise (50 Hz EU / 60 Hz US)."""
    raw = raw.copy()
    if isinstance(freqs, (int, float)):
        freqs = [freqs]
    for f in freqs:
        raw.notch_filter(freqs=f, picks=picks, n_jobs=n_jobs, verbose=False)
    return raw


def common_average_reference(raw: BaseRaw, picks: Optional[list] = None) -> BaseRaw:
    """Common Average Reference (CAR): subtract mean across channels per time point."""
    raw = raw.copy()
    raw.set_eeg_reference(ref_channels="average", verbose=False)
    return raw


def apply_basic_filtering(
    raw: BaseRaw,
    l_freq: float = 0.5,
    h_freq: float = 45.0,
    notch_freq: float = 50.0,
    car: bool = True,
    picks: Optional[list] = None,
    results_dir=None,
) -> BaseRaw:
    """Full basic pipeline: band-pass → notch → CAR. If results_dir is set, save PSD after each step."""
    save_dir = Path(results_dir) / "plots" / "preprocessing" if results_dir else None
    raw = bandpass_filter(raw, l_freq=l_freq, h_freq=h_freq, picks=picks)
    _save_psd_plot(raw, save_dir, "psd_after_bandpass")
    raw = notch_filter(raw, freqs=notch_freq, picks=picks)
    _save_psd_plot(raw, save_dir, "psd_after_notch")
    if car:
        raw = common_average_reference(raw, picks=picks)
        _save_psd_plot(raw, save_dir, "psd_after_car")
    return raw
