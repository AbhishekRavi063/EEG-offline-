"""Single preprocessing pipeline: filtering → artifact (ICA/ASR) → bad channels → (epoching uses Epochs)."""

from pathlib import Path
from typing import Optional, List, Literal

import mne
from mne.io import BaseRaw

from .filtering import apply_basic_filtering
from .artifacts import (
    run_ica,
    detect_bad_channels,
    interpolate_bads,
    asr_calibrate,
    asr_process,
)


class PreprocessingPipeline:
    """
    Industry-grade preprocessing:
    - Band-pass 0.5–45 Hz, notch 50/60 Hz, CAR
    - Artifact: ICA or ASR or none
    - Bad channel detection and interpolation
    """

    def __init__(
        self,
        bandpass: tuple = (0.5, 45.0),
        notch_freq: float = 50.0,
        car: bool = True,
        artifact_removal: Literal["ICA", "ASR", "none"] = "ICA",
        ica_components: Optional[int] = None,
        asr_cutoff: float = 20.0,
        bad_channel_var_z: float = 3.0,
        bad_channel_kurt_z: float = 3.0,
        random_state: int = 42,
        results_dir: Optional[Path] = None,
        plot: bool = False,
    ):
        self.bandpass = bandpass
        self.notch_freq = notch_freq
        self.car = car
        self.artifact_removal = artifact_removal
        self.ica_components = ica_components
        self.asr_cutoff = asr_cutoff
        self.bad_channel_var_z = bad_channel_var_z
        self.bad_channel_kurt_z = bad_channel_kurt_z
        self.random_state = random_state
        self.results_dir = Path(results_dir) if results_dir else None
        self.plot = plot
        self._asr_evecs = None
        self._asr_threshold = None
        self._ica = None

    def fit(self, raw: BaseRaw) -> "PreprocessingPipeline":
        """Fit ASR on clean segment if ASR is used."""
        if self.artifact_removal == "ASR":
            picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
            data = raw.get_data(picks=picks)
            self._asr_evecs, self._asr_threshold = asr_calibrate(data, cutoff=self.asr_cutoff)
        return self

    def transform(self, raw: BaseRaw) -> BaseRaw:
        """Apply full pipeline to raw. If results_dir is set, save PSD after each sub-step."""
        from ..utils.io_utils import ensure_dir
        from ..utils.plot_utils import plot_pipeline_stage
        save_dir = self.results_dir / "plots" / "preprocessing" if self.results_dir else None

        # 1) Basic filtering (saves psd_after_bandpass, psd_after_notch, psd_after_car inside apply_basic_filtering)
        raw = apply_basic_filtering(
            raw,
            l_freq=self.bandpass[0],
            h_freq=self.bandpass[1],
            notch_freq=self.notch_freq,
            car=self.car,
            results_dir=self.results_dir,
        )
        # 2) Artifact removal
        if self.artifact_removal == "ICA":
            raw, self._ica = run_ica(
                raw,
                n_components=self.ica_components,
                random_state=self.random_state,
                plot_components=self.plot,
                results_dir=self.results_dir,
            )
        elif self.artifact_removal == "ASR" and self._asr_evecs is not None:
            picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
            data = raw.get_data(picks=picks)
            data_clean = asr_process(data, self._asr_evecs, self._asr_threshold)
            raw._data[picks] = data_clean
        if save_dir and self.artifact_removal in ("ICA", "ASR"):
            fig = raw.plot_psd(fmax=45, average=True, show=False)
            plot_pipeline_stage("psd_after_artifact", fig, save_dir=save_dir)
        # 3) Bad channels
        bad_inds = detect_bad_channels(
            raw,
            variance_threshold=self.bad_channel_var_z,
            kurtosis_threshold=self.bad_channel_kurt_z,
        )
        bad_names = [raw.ch_names[i] for i in bad_inds if i < len(raw.ch_names)]
        raw = interpolate_bads(raw, bad_ch_names=bad_names)
        if save_dir:
            fig = raw.plot_psd(fmax=45, average=True, show=False)
            plot_pipeline_stage("psd_after_bad_channels", fig, save_dir=save_dir)
        return raw

    def fit_transform(self, raw: BaseRaw) -> BaseRaw:
        self.fit(raw)
        return self.transform(raw)


def run_preprocessing(
    raw: BaseRaw,
    config: Optional[dict] = None,
    results_dir: Optional[Path] = None,
) -> BaseRaw:
    """Run pipeline from config dict."""
    if config is None:
        from ..utils.io_utils import load_config
        config = load_config()
    preproc = config.get("preprocessing", {})
    pipeline = PreprocessingPipeline(
        bandpass=(preproc.get("bandpass_low", 0.5), preproc.get("bandpass_high", 45.0)),
        notch_freq=float(preproc.get("notch_freq", 50)),
        car=True,
        artifact_removal=preproc.get("artifact_removal", "ICA"),
        asr_cutoff=float(preproc.get("asr_cutoff", 20)),
        bad_channel_var_z=float(preproc.get("bad_channel_threshold_var", 3.0)),
        bad_channel_kurt_z=float(preproc.get("bad_channel_threshold_kurt", 3.0)),
        results_dir=results_dir,
        plot=bool(results_dir),
    )
    pipeline.fit(raw)
    return pipeline.transform(raw)
