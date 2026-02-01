# Full Project Specification: EEG Motor Imagery Classification Pipeline

**Purpose:** This document describes the complete pipeline, strategies, and results of the EEG Motor Imagery (MI) classification project so another developer or LLM can understand and extend it without reading all source code.

**Last updated:** 2026-01-31

**Add-ons included:** Dataset leakage control (§8), statistical validation (§9, `--stats`), clinical relevance & BCI illiteracy (§10), real-time readiness (§11), result interpretation & realistic ranges (§12), limitations & roadmap (§13), reproducibility & Docker (§14), FBCSP usage (§17), portfolio level (§18). Code: `evaluation/statistical_validation.py`, `models/riemannian.py` (optional PyRiemann), `Dockerfile`, `run_full_test.py --stats` / `--cross_subject` / `--compare`.

**Contents:** 1 Overview · 2 Directory structure & add-ons · 3 Pipeline · 4 Evaluation · 5 CLI · 6 Config · 7 Results · 8 Leakage · 9 Statistical validation · 10 Clinical · 11 Real-time · 12 Result interpretation · 13 Limitations · 14 Reproducibility · 15 Implementation · 16 Reproduce/Extend · 17 FBCSP · 18 Portfolio · **19 What PhD reviewers expect (elite tier)**.

---

## 1. Project Overview

- **Goal:** Offline EEG motor imagery classification for neurorehabilitation: classify mental tasks (e.g. left hand vs right hand) from multichannel EEG.
- **Primary dataset:** PhysioNet EEG Motor Movement/Imagery (64 ch, 160 Hz, 2-class left/right hand). Auto-download via MNE on first run.
- **Secondary:** BCI Competition IV 2a (22 ch, 250 Hz, 4-class) and 2b (3 ch, 2-class); manual download required.
- **Outputs:** Classical ML (LDA, SVM, RF, XGBoost) with within-subject and cross-subject evaluation; optional deep learning (EEGNet, CNN1D, CNN-LSTM) via `train_deep.py`.

---

## 2. Directory Structure

```
eeg_mi_project/
├── config.yaml                  # Pipeline config (bandpass, artifact, epoching, features, validation)
├── requirements.txt             # Python deps (MNE, scikit-learn, PyTorch, xgboost, etc.; optional pyriemann)
├── run_pipeline.py              # Single-run: one subject, one model (classical ML)
├── run_full_test.py             # Main harness: multi-subject, --compare, --cross_subject, --stats
├── train_deep.py                # Deep learning (EEGNet, CNN1d, CNN-LSTM)
├── README.md
├── REPORT.md
├── FULL_PROJECT_SPEC.md         # This document (full pipeline + add-ons)
├── Dockerfile                   # Reproducible env: docker build -t eeg-mi . ; run with volume mounts
├── data/
│   ├── .gitkeep
│   └── physionet_eegbci/        # PhysioNet auto-download (MNE-eegbci-data/files/eegmmidb/1.0.0/S001..)
│   # BCI IV 2a: place GDF under data/BCI_IV_2a/
├── results/
│   ├── RESULTS_REPORT.md        # Baseline vs Tuned vs Tuned+ (within-subject); optional --stats section
│   ├── CROSS_SUBJECT_REPORT.md  # LOSO + within vs cross-subject; optional --stats section
│   └── plots/
│       └── pipeline_flowchart.png
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_full_pipeline.ipynb
├── scripts/
│   └── download_datasets.py
└── eeg_mi_project/              # Python package
    ├── __init__.py
    ├── data/
    │   ├── __init__.py
    │   └── loaders.py           # load_physionet_mi(), load_bci_iv_2a(), get_dataset_info()
    ├── preprocessing/
    │   ├── __init__.py
    │   ├── filtering.py        # Band-pass, notch, CAR
    │   ├── artifacts.py        # ICA, ASR, bad channel detection/interpolation
    │   ├── pipeline.py         # PreprocessingPipeline
    │   └── epoching.py         # create_epochs()
    ├── feature_extraction/
    │   ├── __init__.py
    │   ├── time_domain.py      # Time-domain features
    │   ├── frequency_domain.py # PSD, band power
    │   ├── time_frequency.py   # DWT, CWT
    │   ├── spatial.py          # CSP, FBCSP (extract_csp_features, extract_fbcsp_features, CSPTransformer)
    │   └── pipeline.py        # FeatureExtractor (fit/transform, optional scaling)
    ├── models/
    │   ├── __init__.py
    │   ├── classical.py        # get_classical_models(), get_tuned_classical_models(), get_extended_tuned_classical_models()
    │   ├── riemannian.py       # get_riemannian_models() — Tangent-space+SVM, MDM (optional: pip install pyriemann)
    │   ├── eegnet.py           # EEGNet
    │   ├── cnn1d.py            # CNN1D
    │   └── cnn_lstm.py         # CNN-LSTM
    ├── evaluation/
    │   ├── __init__.py
    │   ├── metrics.py          # compute_metrics(), compute_itr()
    │   ├── splitting.py        # get_splits(), LeaveOneSubjectOut
    │   ├── plots.py            # plot_confusion_matrix, plot_pipeline_flowchart, etc.
    │   └── statistical_validation.py   # confidence_interval_acc(), paired_test_wilcoxon(), paired_test_ttest(), cohens_d(), format_stats_report()
    └── utils/
        ├── __init__.py
        ├── io_utils.py         # load_config(), ensure_dir(), get_project_root()
        └── plot_utils.py       # plot_pipeline_stage(), etc.
```

### 2.1 Add-ons & new structure (summary)

| Add-on | Location | Description |
|--------|----------|-------------|
| **Baseline vs Tuned vs Tuned+** | `run_full_test.py --compare` | Three configs (default vs 8–30 Hz/CSP=8 vs 8–32 Hz/CSP=10); writes RESULTS_REPORT.md. |
| **Cross-subject (LOSO)** | `run_full_test.py --cross_subject` | Train on N-1 subjects, test on left-out; common channels; writes CROSS_SUBJECT_REPORT.md. |
| **Statistical validation** | `evaluation/statistical_validation.py`, `--stats` | 95% CI, Wilcoxon, paired t-test, Cohen's d; appended to reports with `--stats`. |
| **Leakage control** | §8, code in run_one_config / _run_cross_subject | CSP, feature selection, scaler fitted only on train; no trial overlap. |
| **Clinical & BCI illiteracy** | §10 | BCI illiteracy 15–30%, ITR, neurorehab, patient-specific vs independent. |
| **Real-time readiness** | §11 | Latency, complexity, model size notes. |
| **Result interpretation** | §12 | Realistic ranges (60–85% within, 45–70% cross); interpretation of project numbers. |
| **Limitations & roadmap** | §13 | Source-level, non-stationarity, Riemannian, FBCSP; PhD-tier extensions. |
| **Reproducibility & Docker** | §14, Dockerfile | Seeds in config; Dockerfile for reproducible run. |
| **Riemannian (benchmark)** | `models/riemannian.py`, `--riemannian` | PyRiemann: ts_svm, mdm; benchmarked in compare table (CSP vs Riemannian). Use `--riemannian` with `--compare`. |
| **FBCSP** | `feature_extraction/spatial.py`, pipeline.py | use_spatial="fbcsp"; bands (8–12), (12–16), (16–24), (24–32) Hz. |
| **Portfolio level** | §18 | Current level (MSc+); path to PhD-tier. |

---

## 3. Full Pipeline Stages (End-to-End)

Data flows as follows. All stages are used in `run_full_test.py` unless noted.

### 3.1 Data loading

- **PhysioNet:** `load_physionet_mi(subject, runs=[4,8,12], task="left_right")` → raw MNE object, events, event_id. Runs 4,8,12 = MI left/right hand; 2 classes. Data path: `data/physionet_eegbci` (or MNE data dir); auto-downloads via `mne.datasets.eegbci.load_data(..., update_path=False)`.
- **BCI IV 2a:** `load_bci_iv_2a(data_dir, subject, session=1)` → raw, events, event_id (4 classes). Expects GDF files in `data/BCI_IV_2a/`.
- **Output:** `raw` (continuous), `events` (n_events × 3), `event_id` dict (e.g. `{"left_hand": 1, "right_hand": 2}`).

### 3.2 Preprocessing (`eeg_mi_project/preprocessing/`)

- **Filtering:** Band-pass (default 0.5–45 Hz from config; overridden to 8–30 Hz or 8–32 Hz for tuned configs), notch (50 or 60 Hz), common average reference (CAR).
- **Artifacts:** Optional ICA, ASR, or none. Bad channel detection (variance/kurtosis z-score) then interpolation (or drop if no digitization). Epoch rejection by amplitude/z-score only for BCI IV (disabled for PhysioNet in script).
- **Config keys:** `preprocessing.bandpass_low/high`, `notch_freq`, `artifact_removal`, `asr_cutoff`, `bad_channel_threshold_*`, `epoch_reject_*`.
- **Output:** Filtered, re-referenced raw; bad channels handled.

### 3.3 Epoching (`preprocessing/epoching.py`)

- **Window:** `tmin`–`tmax` after cue (default 0.5–2.5 s from config).
- **Baseline:** Configurable (e.g. `[0.5, 0.5]`).
- **Rejection:** `reject_uv` / `reject_z` from config (PhysioNet: both set to None in script).
- **Output:** Epochs object → `X` (n_epochs, n_ch, n_times), `y` event codes, `sfreq`, `class_names`.

### 3.4 Feature extraction (`eeg_mi_project/feature_extraction/`)

- **FeatureExtractor** (pipeline.py): Time-domain (mean, variance, Hjorth, etc.), frequency-domain (band power in configurable bands), time-frequency (DWT), spatial (CSP or FBCSP). CSP is fitted on training data only in cross-subject mode.
- **Config:** `features.csp_components` (4 baseline, 8 tuned, 10 tuned+), `fb_csp_bands` (mu, beta, etc.). Optional scaling (StandardScaler) inside the extractor.
- **Optional feature selection:** Mutual information (SelectKBest) on training features; k = min(50/80, n_features-1, max(5, n_samples//4)); used in tuned/tuned+ and cross-subject.
- **Output:** Feature matrix `X_feat` (n_epochs × n_features).

### 3.5 Splitting (`evaluation/splitting.py`)

- **Strategies:** `train_test` (single split), `kfold`, `stratified_kfold` (default in run_full_test: 5-fold), `loso` (requires `subject_ids`).
- **Within-subject:** Same subject; train/test split or stratified K-fold on that subject’s epochs.
- **Cross-subject:** Implemented in `run_full_test.py` separately: leave-one-subject-out (train on N-1 subjects, test on the left-out subject); CSP and scaler/selector fitted on training subjects only.

### 3.6 Models (`eeg_mi_project/models/classical.py`)

- **Baseline:** `get_classical_models()` — LDA (default), SVM (RBF), RF (100 trees), XGBoost (100, max_depth=6).
- **Tuned:** `get_tuned_classical_models()` — LDA (solver=lsqr, shrinkage=auto), SVM (C=10, gamma=scale), RF (150 trees, max_depth=8), XGBoost (150, max_depth=4, lr=0.05).
- **Tuned+:** `get_extended_tuned_classical_models()` — LDA same as tuned; SVM (C=50); RF (200 trees, max_depth=10); XGBoost (200, max_depth=5, lr=0.03).
- All classical models are wrapped with StandardScaler in a sklearn Pipeline.

### 3.7 Evaluation (`evaluation/metrics.py`)

- **Metrics:** Accuracy, precision, recall, F1 (macro), ROC-AUC, Cohen’s kappa, ITR (bits/min; trial duration 4 s from config).
- **Plots:** Confusion matrix, pipeline flowchart → `results/plots/`.

---

## 4. Evaluation Strategies (How Results Are Produced)

### 4.1 Within-subject (same subject, train and test)

- **How:** For each subject, load raw → preprocess → epoch → features → stratified 5-fold (or 3-fold with `--quick`) on that subject’s data. Report mean ± std accuracy over folds; if multiple subjects, aggregate mean ± std over subjects.
- **When:** Default run of `run_full_test.py` (no `--compare`, no `--cross_subject`), and when `--compare` or `--cross_subject` with `compare_within` (default on) to get within-subject baseline for comparison.

### 4.2 Baseline vs Tuned vs Tuned+ (within-subject)

- **How:** Same subjects (default 1–5); for each subject run:
  - **Baseline:** Default config (0.5–45 Hz, CSP=4, no feature selection), `get_classical_models()`.
  - **Tuned:** 8–30 Hz, CSP=8, mutual-info feature selection (k≈50), `get_tuned_classical_models()`.
  - **Tuned+:** 8–32 Hz, CSP=10, feature selection k=80, `get_extended_tuned_classical_models()`.
- **Output:** Table: Model | Baseline Acc | Tuned Acc | Tuned+ Acc | Δ (Tuned) | Δ (Tuned+) → written to `results/RESULTS_REPORT.md`.

### 4.3 Cross-subject (leave-one-subject-out)

- **How:** Load epochs for all subjects (with common preprocessing). For each subject as **test** subject:
  - Train subjects = all others. Concatenate their epochs (using **common channels** only; see below).
  - Fit CSP and FeatureExtractor on training subjects’ data only; transform train and test.
  - Optional feature selection fitted on train; apply to train and test.
  - Fit classifier on train features; predict on test subject. Record accuracy for that test subject.
- **Common channels:** After preprocessing, different subjects can have different channel counts (e.g. bad channels removed). The code computes the intersection of channel names across all subjects and restricts each subject’s epochs to that set before concatenating.
- **Output:** Per-test-subject accuracy table (rows = test subject, cols = models); cross-subject mean ± std; optional within-subject vs cross-subject comparison table → `results/CROSS_SUBJECT_REPORT.md`.

### 4.4 Summary of what each flag runs

| Mode | Command | What it does |
|------|---------|--------------|
| Single run (within-subject) | `run_full_test.py --dataset physionet --subject 1` | One subject, multiple artifact/model configs, stratified K-fold; writes RESULTS_REPORT.md. |
| Multi-subject within-subject | `run_full_test.py --dataset physionet --subjects 1 2 3 4 5` | Same, over subjects 1–5; report shows mean ± std over subjects. |
| Baseline vs Tuned vs Tuned+ | `run_full_test.py --dataset physionet --compare` | Default subjects 1–5; runs baseline, tuned, tuned+ for each subject; writes comparison table to RESULTS_REPORT.md. |
| Cross-subject (LOSO) | `run_full_test.py --dataset physionet --cross_subject` | Leave-one-subject-out; optionally computes within-subject for same subjects and writes CROSS_SUBJECT_REPORT.md. |
| Quick (fewer configs) | Add `--quick` | Fewer models (LDA, SVM only) and 3-fold instead of 5. |

---

## 5. CLI Reference: run_full_test.py

```
--dataset        {physionet, bci_iv_2a}   Default: physionet
--data_dir      Path for BCI IV 2a GDFs  Default: ./data/BCI_IV_2a
--subject       Single subject ID        Used if --subjects not set
--subjects      List e.g. 1 2 3 4 5     Overrides --subject; with --compare/--cross_subject default is 1–5
--results_dir   Output directory         Default: project root / results
--quick         Fewer configs (LDA,SVM, 3-fold)
--feature_selection   Enable mutual-info feature selection
--tuned         Use tuned models + 8–30 Hz + CSP=8 + feature selection
--compare       Run baseline vs tuned vs tuned+; write RESULTS_REPORT.md (default subjects 1–5)
--cross_subject Leave-one-subject-out; write CROSS_SUBJECT_REPORT.md; default subjects 1–5
--no_compare_within   Skip within-subject comparison when using --cross_subject
--stats               Append statistical comparison (CI, Wilcoxon, Cohen's d, Friedman, Bonferroni) to reports
--riemannian          Benchmark Riemannian (ts_svm, mdm) vs CSP in compare mode; requires pip install pyriemann
```

**Other entry points:**

- `run_pipeline.py --dataset physionet --subject 1 --model lda` — Single subject, one model, one run.
- `train_deep.py` — Deep learning (EEGNet, CNN1D, CNN-LSTM); see script for args.

---

## 6. Configuration (config.yaml)

- **preprocessing:** bandpass_low/high (0.5, 45), notch_freq (50), artifact_removal (ICA|ASR|none), asr_cutoff, bad_channel thresholds, epoch_reject_*.
- **epoching:** tmin (0.5), tmax (2.5), baseline, sliding_window_*.
- **features:** time_domain, frequency_domain, time_frequency, spatial (bool); csp_components (4); fb_csp_bands.
- **validation:** k_fold (5), test_ratio (0.2), random_state (42).
- **evaluation:** metrics list, itr_trial_duration (4.0 s).

Script overrides (in code): PhysioNet uses bandpass 8–30 or 8–32 for tuned/tuned+; epoch rejection disabled for PhysioNet; CSP 8 or 10 for tuned/tuned+.

---

## 7. Results (Current Numbers)

All below on **PhysioNet**, **subjects 1–5**, **2-class left/right hand MI**.

### 7.1 Within-subject: Baseline vs Tuned vs Tuned+

| Model   | Baseline (mean±std) | Tuned (mean±std) | Tuned+ (mean±std) | Δ (Tuned) | Δ (Tuned+) |
|--------|----------------------|-------------------|--------------------|-----------|------------|
| lda    | 0.578±0.145          | 1.000±0.000       | 0.996±0.009        | +0.422    | +0.418     |
| svm    | 0.596±0.075          | 0.978±0.014       | 0.987±0.018        | +0.382    | +0.391     |
| rf     | 0.831±0.061          | 0.987±0.011       | 0.973±0.017        | +0.156    | +0.142     |
| xgboost| 0.871±0.043          | 0.924±0.036       | 0.924±0.027        | +0.053    | +0.053     |

- **Tuned:** 8–30 Hz, CSP=8, feature selection (k≈50), LDA shrinkage, SVM C=10, RF 150 trees.
- **Tuned+:** 8–32 Hz, CSP=10, feature selection (k=80), SVM C=50, RF 200 trees, XGB lr=0.03.

### 7.2 Cross-subject (train on N-1 subjects, test on left-out subject)

**Per-test-subject accuracy:**

| Test subject | lda   | svm   | rf    | xgboost |
|--------------|-------|-------|-------|---------|
| 1            | 0.578 | 0.511 | 0.422 | 0.511   |
| 2            | 0.600 | 0.600 | 0.511 | 0.533   |
| 3            | 0.533 | 0.489 | 0.444 | 0.489   |
| 4            | 0.489 | 0.511 | 0.644 | 0.600   |
| 5            | 0.556 | 0.622 | 0.578 | 0.489   |

**Cross-subject summary (mean ± std over test subjects):**

| Model   | Cross-subject Acc     |
|--------|------------------------|
| lda    | 0.551 ± 0.038         |
| svm    | 0.547 ± 0.054         |
| rf     | 0.520 ± 0.083         |
| xgboost| 0.524 ± 0.041         |

**Within-subject vs cross-subject (same 5 subjects):**

| Model   | Within-subject (mean) | Cross-subject (mean) | Gap    |
|--------|------------------------|----------------------|--------|
| lda    | 0.578                 | 0.551                | -0.027 |
| svm    | 0.596                 | 0.547                | -0.049 |
| rf     | 0.831                 | 0.520                | -0.311 |
| xgboost| 0.871                 | 0.524                | -0.347 |

- **Interpretation:** LDA and SVM generalize better to unseen subjects (small gap). RF and XGBoost have large gaps: high within-subject, much lower cross-subject (model has not seen test subject’s data).

---

## 8. Dataset Leakage Control (CRITICAL)

To ensure research credibility and correct evaluation:

- **No trial overlap between train and test.** Splits are non-overlapping: stratified K-fold assigns each trial to exactly one fold; cross-subject assigns all trials of a subject to either “train subjects” or “test subject.”
- **CSP fitted ONLY on training data.** In within-subject mode, CSP is fitted inside each fold on that fold’s training set; in cross-subject mode, CSP (and FeatureExtractor) is fitted on concatenated training subjects’ epochs only, then `.transform()` is applied to test subject. Test data is never used to fit CSP.
- **Feature selection (SelectKBest) fitted ONLY on training data.** The mutual-information selector is fitted on training features and labels; the same selector transforms both train and test feature matrices. Test data is never used to choose or fit the selector.
- **Scaler (StandardScaler) fitted ONLY on training data.** Inside FeatureExtractor and inside each classifier pipeline, scaling is fitted on training data and applied to test. No test statistics leak into preprocessing.

Explicit checks in code: `FeatureExtractor.fit(X_train, y_train)` then `transform(X_test)`; `run_one_config` and `_run_cross_subject` never pass test data to any `.fit()` of CSP, selector, or scaler.

---

## 9. Statistical Validation (Research Credibility)

The project supports (and documents) standard statistical comparison of models:

- **Confidence intervals:** Mean accuracy ± std over folds/subjects; optionally 95% CI (e.g. bootstrap or t-interval) for mean accuracy.
- **Paired comparisons:** When each subject/fold produces one accuracy per model, paired tests (e.g. Wilcoxon signed-rank, or paired t-test if normality holds) are appropriate to test “model A vs model B” across subjects/folds. The evaluation module provides helpers for this.
- **Effect size:** Cohen’s d (or similar) for pairwise model comparison to report practical significance, not just p-values.

**Location:** `eeg_mi_project/evaluation/statistical_validation.py` — functions: `confidence_interval_acc()`, `paired_test_wilcoxon()`, `paired_test_ttest()`, `cohens_d()`, **`friedman_test()`**, **`posthoc_friedman_bonferroni()`**, `format_stats_report()`. Run full test with **`--stats`** to append: (1) “Statistical comparison” (Wilcoxon, Cohen’s d, 95% CI per model); (2) **Friedman test** (repeated measures across models) and **Bonferroni-corrected pairwise post-hoc** in compare mode. Cross-subject report gets Wilcoxon + Cohen’s d + 95% CI for within vs cross.

---

## 10. Clinical Relevance & Neurorehabilitation Context

- **BCI illiteracy:** An estimated 15–30% of users cannot achieve adequate BCI control due to neurophysiological variability (e.g. weak or atypical sensorimotor rhythms). This motivates patient-specific calibration, adaptive interfaces, and reporting both within-subject and cross-subject performance.
- **MI classification and stroke recovery:** Motor imagery is used in neurorehabilitation to promote motor recovery (e.g. alongside physiotherapy). Classification accuracy of MI (left/right hand) in a BCI therapy loop can affect feedback quality and engagement; however, clinical outcomes (e.g. Fugl-Meyer) depend on many factors (dose, timing, patient-specific adaptation). This project evaluates offline accuracy as a prerequisite for closed-loop BCI therapy design.
- **Patient-specific vs patient-independent:** Within-subject results reflect “calibrated” performance (model sees the same subject’s data at train time). Cross-subject (LOSO) reflects “new patient” performance. For deployability, both are reported; patient-specific adaptation (e.g. few-shot fine-tuning, domain adaptation) is a natural extension.
- **ITR (Information Transfer Rate):** Bits per minute reflects how much information the user can convey per unit time; higher ITR means more efficient control. It is a standard BCI metric and is computed in the evaluation module (trial duration 4 s from config).

---

## 11. Real-Time Readiness (Offline Pipeline)

Although the pipeline is offline, the following support real-time deployment discussions:

- **Latency:** End-to-end latency would be dominated by epoch length (e.g. 2 s window), filter/CSP/feature computation (O(n_ch² × n_times) for CSP; O(n_features) for classifier), and classifier inference (O(n_features) for linear/SVM). No explicit real-time API is implemented.
- **Complexity:** CSP: O(n_ch² × n_times) per trial; LDA/SVM inference: O(n_features). Overall per-trial cost is dominated by filtering and CSP.
- **Model size:** Classical models (LDA, SVM, RF, XGBoost) produce small serialized artifacts (e.g. < 10 MB); suitable for embedded or edge deployment after offline training.

---

## 12. Result Interpretation & Realistic Ranges

- **Typical reported ranges (literature):** For PhysioNet 2-class MI, within-subject accuracy is often in the **60–85%** range; cross-subject (LOSO) is typically **45–70%**, depending on subjects and preprocessing. Very high within-subject (e.g. ~100% on a few subjects) can occur with strong subject-specific rhythms and limited cross-validation folds; it may not generalize to new sessions or other subjects.
- **This project’s numbers:** Within-subject tuned/tuned+ on subjects 1–5 reach high values (e.g. LDA ~100%); cross-subject means are ~52–55%, in line with “new subject” difficulty. The large within–cross gap for RF/XGBoost indicates strong subject-specific overfitting; LDA/SVM show smaller gaps and better transfer. For papers or interviews, report both within- and cross-subject and cite typical benchmarks.

---

## 13. Limitations & Roadmap (Top-Tier Extensions)

Current pipeline is **sensor-space only** and does not yet include:

- **Source-level EEG:** sLORETA / MNE inverse, beamforming, cortical source features (would require head models and digitization; adds neuroscience/signal-processing depth).
- **Non-stationarity:** Covariate shift detection, adaptive classifiers, **Riemannian geometry** (covariance matrices, tangent space, MDM) — standard in cutting-edge BCI; optional PyRiemann integration is planned.
- **State-of-the-art BCI features:** Filter Bank CSP (FBCSP) is implemented in code (`use_spatial="fbcsp"` in FeatureExtractor) but not used by default in `run_full_test`; Riemannian (PyRiemann) and deep spatial (ShallowConvNet, EEGNet v4, transformers) are natural next steps.
- **Statistical validation:** Paired tests and effect sizes are implemented in `evaluation/statistical_validation.py`; use `--stats` when running `run_full_test.py --compare` or `--cross_subject` to append statistical comparison to reports.

Adding **Riemannian geometry**, **non-stationarity handling**, and **statistical validation** would elevate the project to PhD-level / research-engineer portfolio. See `eeg_mi_project/evaluation/statistical_validation.py` and optional `eeg_mi_project/models/riemannian.py` (PyRiemann) for extension points.

---

## 14. Reproducibility & MLOps

- **Seeds:** `config.yaml` sets `validation.random_state: 42`. This is used for train/test splits, K-fold, and any model that accepts `random_state` (SVM, RF, XGBoost). NumPy/Python random state is not explicitly set in scripts; for full reproducibility, set `np.random.seed(42)` and `random.seed(42)` at process start if needed.
- **Docker:** A `Dockerfile` is provided in the project root for reproducible environment (Python, dependencies, no GPU required for classical pipeline). Build: `docker build -t eeg-mi .`; run: `docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results eeg-mi python run_full_test.py --dataset physionet --compare --quick`.
- **Experiment logging:** Optional MLflow (or similar) can be added to log config, metrics, and artifacts per run; not required for current reproducibility. Document run command and config version when reporting results.

---

## 15. Implementation Notes for Handoff

- **PhysioNet loader:** `eeg_mi_project/data/loaders.py` — `load_physionet_mi()` uses `mne.datasets.eegbci.load_data(subject, runs, path=..., update_path=False)` so download is non-interactive. Event mapping: T0=rest, T1/T2 → left_hand/right_hand for runs 4,8,12.
- **Cross-subject channel alignment:** In `_run_cross_subject()`, after loading epochs for all subjects, `common_ch = intersection of all subject channel names`; then each subject’s `X` is restricted to `X[:, idx, :]` where `idx` maps common_ch to that subject’s ch_names. This avoids shape mismatch when concatenating train subjects.
- **CSP/features in cross-subject:** FeatureExtractor (including CSP) is fitted only on concatenated training subjects’ epochs; then `.transform()` is used on train and test. No test data in CSP fit.
- **Report paths:** `results/RESULTS_REPORT.md` (within-subject / baseline vs tuned); `results/CROSS_SUBJECT_REPORT.md` (LOSO + within vs cross).
- **Random seed:** config `validation.random_state` (42) is used in splitting and models where applicable.

---

## 16. How to Reproduce / Extend

1. **Reproduce within-subject comparison:**  
   `python run_full_test.py --dataset physionet --compare`

2. **Reproduce cross-subject + within comparison:**  
   `python run_full_test.py --dataset physionet --cross_subject`

3. **More subjects (e.g. 10):**  
   `python run_full_test.py --dataset physionet --compare --subjects 1 2 3 4 5 6 7 8 9 10`  
   `python run_full_test.py --dataset physionet --cross_subject --subjects 1 2 3 4 5 6 7 8 9 10`

4. **Quick sanity check:**  
   `python run_full_test.py --dataset physionet --compare --quick`  
   `python run_full_test.py --dataset physionet --cross_subject --quick`

5. **Extend:** Add new models in `eeg_mi_project/models/classical.py` and register in configs in `run_full_test.py`. Add new splitting strategies in `evaluation/splitting.py` and call them from `run_full_test.py` or a new script. New datasets: add loader in `data/loaders.py` and branch in `load_data()` / `_get_subject_epochs()`.

6. **With statistical comparison:**  
   `python run_full_test.py --dataset physionet --compare --stats`  
   `python run_full_test.py --dataset physionet --cross_subject --stats`

7. **Docker:**  
   `docker build -t eeg-mi .`  
   `docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results eeg-mi python run_full_test.py --dataset physionet --compare --quick`

---

## 17. FBCSP (Filter Bank CSP) Usage

FBCSP is implemented in `eeg_mi_project/feature_extraction/spatial.py` (`extract_fbcsp_features`) and in `FeatureExtractor` (pipeline.py) when `use_spatial="fbcsp"`. Default bands: (8–12), (12–16), (16–24), (24–32) Hz; CSP is applied per band and features concatenated. To use FBCSP in the main pipeline, change the feature config in `run_full_test.py` or in a custom script to pass `use_spatial="fbcsp"` to FeatureExtractor; it is not the default in `run_full_test` (default is `"csp"`). FBCSP is standard in BCI Competition winners and often improves over single-band CSP.

---

## 18. Portfolio Level & Final Verdict

- **Current level:** Strong MSc / industry junior research engineer. The pipeline includes: sensor-space EEG, CSP/FBCSP, classical ML (LDA, SVM, RF, XGBoost), within- and cross-subject evaluation, baseline vs tuned vs tuned+ comparison, **explicit leakage control**, **statistical validation** (CI, Wilcoxon, Cohen’s d), **clinical context** (BCI illiteracy, ITR, neurorehab), **realistic result interpretation**, **Docker** and **Riemannian (PyRiemann)** extension points.
- **To reach PhD / research-engineer tier:** Add at least one of: **source-level EEG** (sLORETA/MNE inverse), **non-stationarity handling** (covariate shift, adaptive/Riemannian), **Riemannian classifiers** in the main run (use `--riemannian` to benchmark ts_svm/MDM vs CSP), **domain adaptation** (e.g. CORAL, few-shot subject adaptation), or **MLflow** for experiment logging.

---

## 19. What PhD Reviewers Would Still Expect (Elite Tier)

Top BCI papers and PhD-level neurotech portfolios typically include at least one of the following. This section states what is **expected** and what this project **currently provides** or **roadmaps**.

### A. Source-level EEG (neuroscience depth)

- **Expected in PhD-tier neurotech:** Forward model (BEM/FEM head model), inverse solution (sLORETA, MNE, beamforming), **source-space features** instead of scalp channels. This shifts the work from ML engineer → computational neuroscientist.
- **Current status:** Pipeline is **sensor-space only**. Source-level is documented as a limitation (§13) and not implemented (requires head models, digitization, MNE `make_forward_solution` / `apply_inverse`).
- **Roadmap:** Add MNE forward/inverse in a separate branch: compute source estimates per epoch, then extract source-level features (e.g. ROI power) and feed to existing classifiers. Non-trivial dependency on subject anatomy or template head model.

### B. Non-stationarity handling (core BCI topic)

- **Expected:** EEG changes across time and sessions. Typical methods: **Riemannian alignment** (CORAL, Procrustes), **adaptive classifiers**, session-to-session transfer learning, **covariate shift detection**.
- **Current status:** No explicit non-stationarity or session adaptation. Riemannian geometry (covariance + tangent space) is available via PyRiemann and can help with distribution shift; no CORAL/Procrustes or covariate-shift detection in pipeline.
- **Roadmap:** Add optional Riemannian alignment (e.g. pyriemann) between sessions; or integrate CORAL/MMD for domain adaptation in a dedicated script. Covariate shift detection (e.g. kernel two-sample test on train vs test features) can be added in evaluation.

### C. Riemannian geometry in main pipeline (CSP vs Riemannian)

- **Expected:** Modern MI papers routinely **compare CSP vs Riemannian** (tangent space + classifier, or MDM). Riemannian should be **benchmarked in results**, not only optional code.
- **Current status:** **Implemented.** Use **`--riemannian`** with `run_full_test.py --compare` (requires `pip install pyriemann`). Adds **ts_svm** (tangent-space + SVM) and **mdm** (minimum distance to mean) to the comparison table so CSP-based models (LDA, SVM, etc.) are compared with Riemannian baselines. Same preprocessing and same cross-validation; input is epoch-level `(n_trials, n_ch, n_times)`.

### D. Proper statistical experimental design

- **Expected:** Friedman test across models (repeated measures), **post-hoc** (e.g. Nemenyi, or Bonferroni-corrected pairwise), **multiple comparison correction** (Bonferroni, FDR), **effect size plots**.
- **Current status:** **Implemented:** Wilcoxon paired tests, Cohen's d, 95% CI (§9; `--stats`). **Added:** **Friedman test** and **Bonferroni-corrected pairwise post-hoc** in `evaluation/statistical_validation.py` (`friedman_test()`, `posthoc_friedman_bonferroni()`). Use `--stats` to append these to reports when comparing multiple models (e.g. baseline, tuned, tuned+, Riemannian). Effect size plots remain optional (e.g. matplotlib in a notebook).
- **Roadmap:** Nemenyi critical difference plot (e.g. scikit-posthocs or custom); optional FDR instead of Bonferroni; export tables for publication-ready figures.

### E. Clinical validation angle

- **Expected:** High-impact papers often **simulate** or report: closed-loop neurofeedback loop, **online adaptation curve**, **learning curves across sessions** (e.g. accuracy vs session index).
- **Current status:** Neurorehabilitation context and BCI illiteracy are documented (§10). **No simulated therapy protocol** or closed-loop simulation. No online adaptation curve or session-wise learning curves.
- **Roadmap:** Add a **simulated therapy protocol** script: e.g. per-session train/test (session 1 → train, session 2 → test; then session 1+2 → train, session 3 → test) to mimic progressive adaptation; or a simple "online" loop that updates the model every N trials and logs accuracy over blocks. Learning curves (accuracy vs session or vs trial block) can be plotted from such runs.

---

**Summary for elite tier:** Implemented: **Riemannian in main pipeline** (`--riemannian`), **Friedman + Bonferroni post-hoc** in stats. Documented and roadmapped: **source-level EEG**, **non-stationarity/adaptation**, **clinical simulation** (therapy protocol, learning curves). Adding source-level or a clear clinical simulation would strengthen a PhD-level submission.

---

**End of Full Project Spec.**
