"""
Dataset loaders for PhysioNet EEG Motor Movement/Imagery and BCI Competition IV 2a/2b.

=== WHO CALLS THIS FILE ===
  run_full_test.py → load_data() → load_physionet_mi() or load_bci_iv_2a() (this file).

=== DATASET FEATURES (what we load) ===
  PhysioNet (default): 64 channels, 160 Hz, 2-class (left hand vs right hand).
  BCI IV 2a: 22 ch, 250 Hz, 4-class (left, right, feet, tongue).
  BCI IV 2b: 3 ch, 250 Hz, 2-class.
  Events: each trial has a marker (e.g. T1=left, T2=right). We return raw (continuous EEG),
  events (array of [sample_index, 0, event_code]), and event_id (e.g. {"left_hand": 1, "right_hand": 2}).
"""

from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import mne
from mne.io import BaseRaw

from ..utils.io_utils import get_project_root, ensure_dir
from ..utils.plot_utils import plot_pipeline_stage


# BCI IV 2a channel names (22 EEG)
BCI_2A_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz",
    "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "EOG"
]

# Event ids for BCI IV 2a (GDF: 769=left, 770=right, 771=feet, 772=tongue)
BCI_2A_EVENT_IDS = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}


def get_dataset_info(dataset_name: str) -> Dict[str, Any]:
    """Return dataset structure, trial markers, sessions, and labels."""
    if dataset_name.lower() in ("physionet", "eegmmidb", "eegbci"):
        return {
            "name": "PhysioNet EEG Motor Movement/Imagery",
            "channels": 64,
            "sampling_rate": 160,
            "classes": ["left_hand", "right_hand"],
            "n_classes": 2,
            "trial_markers": "Annotations T1 (left/both fists), T2 (right/both feet); MI runs 4,8,12 or 6,10,14",
            "sessions": "14 runs per subject; runs 4,8,12 = MI left/right hand; 6,10,14 = MI hands/feet",
            "labels": "T0=rest, T1=left or both fists, T2=right or both feet (run-dependent)",
        }
    if dataset_name.lower() in ("bci_iv_2a", "2a"):
        return {
            "name": "BCI Competition IV Dataset 2a",
            "channels": 22,
            "sampling_rate": 250,
            "classes": ["left_hand", "right_hand", "feet", "tongue"],
            "n_classes": 4,
            "trial_markers": "Cue at t=0; MI period 0–4s; use 0.5–2.5s for analysis",
            "sessions": "2 sessions per subject (T, E); 6 runs each, 48 trials/run",
            "labels": "769=left, 770=right, 771=feet, 772=tongue (in GDF)",
        }
    if dataset_name.lower() in ("bci_iv_2b", "2b"):
        return {
            "name": "BCI Competition IV Dataset 2b",
            "channels": 3,
            "sampling_rate": 250,
            "classes": ["left_hand", "right_hand"],
            "n_classes": 2,
            "trial_markers": "Cue at t=0; MI 0–4s",
            "sessions": "5 sessions per subject; 2-class",
            "labels": "769=left, 770=right",
        }
    return {"name": dataset_name, "channels": None, "sampling_rate": None, "classes": []}


def load_physionet_mi(
    subject: int,
    runs: Optional[List[int]] = None,
    path: Optional[str | Path] = None,
    task: str = "left_right",
    plot_raw: bool = False,
    results_dir: Optional[Path] = None,
) -> Tuple[BaseRaw, np.ndarray, dict]:
    """
    Load PhysioNet EEG Motor Movement/Imagery via MNE (auto-downloads if needed).
    Called from run_full_test.py → load_data() when dataset is "physionet".

    Returns:
      raw: MNE Raw object (continuous EEG, 64 ch, 160 Hz).
      events: (n_events, 3) array; each row = [sample_index, 0, event_code].
      event_id: e.g. {"left_hand": 1, "right_hand": 2}.

    subject: 1–109
    runs: which runs to load. Default: [4, 8, 12] for MI left/right hand.
    path: where to store/download data (default: ./data/physionet_eegbci)
    task: "left_right" (2-class left/right) or "hands_feet" (2-class hands/feet)
    """
    try:
        from mne.datasets import eegbci
    except ImportError:
        raise ImportError("MNE is required for PhysioNet. pip install mne")

    if path is None:
        path = Path(get_project_root()) / "data" / "physionet_eegbci"
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    if runs is None:
        runs = [4, 8, 12] if task == "left_right" else [6, 10, 14]

    # Download EDF files if not present (runs 4, 8, 12 = motor imagery left/right hand)
    file_paths = eegbci.load_data(subject, runs, path=str(path), update_path=False, verbose=False)
    if not file_paths:
        raise FileNotFoundError(
            f"PhysioNet EEGBCI: no files for subject {subject} runs {runs}. "
            "Data is downloaded automatically on first run; check network and path."
        )

    # We'll concatenate all runs into one continuous raw and one events list
    all_raws = []
    all_events = []
    event_id = {"left_hand": 1, "right_hand": 2} if task == "left_right" else {"hands": 1, "feet": 2}
    offset = 0  # Sample offset when we glue runs together (event indices must be shifted)

    for fpath in file_paths:
        raw = mne.io.read_raw_edf(fpath, preload=True, verbose=False)
        if raw.info["sfreq"] != 160:
            raw.resample(160)
        evs, ann_id = mne.events_from_annotations(raw, verbose=False)
        if evs.size == 0:
            offset += raw.n_times
            all_raws.append(raw)
            continue
        # Map PhysioNet annotations to our labels: T0=rest (skip), T1=left hand (1), T2=right hand (2)
        code_to_class = {}
        for k, v in ann_id.items():
            kstr = str(k).upper()
            if "T1" in kstr:
                code_to_class[v] = 1
            elif "T2" in kstr:
                code_to_class[v] = 2
        evs[:, 2] = np.array([code_to_class.get(int(c), 0) for c in evs[:, 2]])
        evs = evs[evs[:, 2] > 0]  # Keep only T1/T2; drop rest (T0)
        if evs.size > 0:
            evs = evs.copy()
            evs[:, 0] += offset  # Shift sample indices for concatenated data
            all_events.append(evs)
        offset += raw.n_times
        all_raws.append(raw)

    if not all_events:
        raise ValueError(f"No motor imagery events found for subject {subject} runs {runs}")

    # Stitch all runs into one Raw and one events array (sorted by sample index)
    raw = mne.concatenate_raws(all_raws)
    events = np.concatenate(all_events, axis=0)
    events = events[np.argsort(events[:, 0])]

    if plot_raw and results_dir:
        ensure_dir(results_dir / "plots" / "data")
        fig = raw.plot_psd(fmax=45, average=True, show=False)
        plot_pipeline_stage("raw_psd_physionet", fig, save_dir=results_dir / "plots" / "data")

    return raw, events, event_id


def _read_gdf_events(raw: mne.io.Raw) -> Tuple[np.ndarray, dict]:
    """Extract events from GDF; map to 1–4 for 2a."""
    events, event_id = mne.events_from_annotations(raw)
    mapping = {}
    if "769" in event_id:
        mapping[event_id["769"]] = 1
    if "770" in event_id:
        mapping[event_id["770"]] = 2
    if "771" in event_id:
        mapping[event_id["771"]] = 3
    if "772" in event_id:
        mapping[event_id["772"]] = 4
    for old_id, new_id in mapping.items():
        events[events[:, 2] == old_id, 2] = new_id
    return events, BCI_2A_EVENT_IDS.copy()


def load_bci_iv_2a(
    data_dir: str | Path,
    subject: int,
    session: int = 1,
    run_list: Optional[List[int]] = None,
    plot_raw: bool = False,
    results_dir: Optional[Path] = None,
) -> Tuple[BaseRaw, np.ndarray, dict]:
    """
    Load BCI IV 2a subject/session. data_dir should contain A01T.gdf, A01E.gdf, etc.
    Download from https://www.bbci.de/competition/iv/
    """
    data_dir = Path(data_dir)
    suffix = "T" if session == 1 else "E"
    subj_str = f"A{subject:02d}"
    fname = data_dir / f"{subj_str}{suffix}.gdf"
    if not fname.exists():
        raise FileNotFoundError(
            f"BCI IV 2a file not found: {fname}. "
            "Download from https://www.bbci.de/competition/iv/desc_2a.html"
        )
    raw = mne.io.read_raw_gdf(fname, preload=True, verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    raw.pick(picks)
    if raw.info["sfreq"] != 250:
        raw.resample(250)
    events, event_id = _read_gdf_events(raw)
    if plot_raw and results_dir:
        ensure_dir(results_dir / "plots" / "data")
        fig = raw.plot_psd(fmax=45, average=True, show=False)
        plot_pipeline_stage("raw_psd_2a", fig, save_dir=results_dir / "plots" / "data")
    return raw, events, event_id


def load_bci_iv_2b(
    data_dir: str | Path,
    subject: int,
    session: int = 1,
    plot_raw: bool = False,
    results_dir: Optional[Path] = None,
) -> Tuple[BaseRaw, np.ndarray, dict]:
    """Load BCI IV 2b (3 channels, 2-class)."""
    data_dir = Path(data_dir)
    fname = data_dir / f"B{subject:02d}{'0' + str(session)}T.gdf"
    if not fname.exists():
        fname = data_dir / f"B{subject:02d}S{session:02d}T.gdf"
    if not fname.exists():
        raise FileNotFoundError(f"BCI IV 2b file not found in {data_dir}")
    raw = mne.io.read_raw_gdf(fname, preload=True, verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    raw.pick(picks)
    if raw.info["sfreq"] != 250:
        raw.resample(250)
    events, event_id = mne.events_from_annotations(raw)
    for i in range(len(events)):
        if events[i, 2] == 769 or events[i, 2] == 1:
            events[i, 2] = 1
        elif events[i, 2] == 770 or events[i, 2] == 2:
            events[i, 2] = 2
    event_id = {"left_hand": 1, "right_hand": 2}
    if plot_raw and results_dir:
        ensure_dir(results_dir / "plots" / "data")
        fig = raw.plot_psd(fmax=45, average=True, show=False)
        plot_pipeline_stage("raw_psd_2b", fig, save_dir=results_dir / "plots" / "data")
    return raw, events, event_id
