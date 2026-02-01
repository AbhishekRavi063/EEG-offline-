# EEG Motor Imagery Classification Pipeline — Methodology & Results Report

## 1. Introduction

This document describes the **offline EEG motor imagery (MI) classification pipeline** built for neurorehabilitation-oriented BCI research. The pipeline implements dataset loading (BCI Competition IV 2a/2b, PhysioNet), preprocessing (filtering, ICA/ASR, bad channel handling), epoching, feature extraction (time, frequency, time-frequency, spatial), multiple validation strategies, and both classical and deep learning classifiers, with full evaluation metrics and plots.

---

## 2. Dataset

- **BCI Competition IV Dataset 2a:** 9 subjects, 2 sessions (T: train, E: evaluation), 22 EEG channels, 250 Hz. Four classes: left hand, right hand, feet, tongue. Cue onset at t=0; MI period 0–4 s; we use **0.5–2.5 s** for epoching.
- **BCI IV 2b:** 3 channels (C3, Cz, C4), 2-class (left/right hand).
- **PhysioNet EEG Motor Movement/Imagery:** 64 channels, 160 Hz; optional for secondary experiments.

Trial markers and event IDs are documented in `eeg_mi_project/data/loaders.py` and `get_dataset_info()`.

---

## 3. Preprocessing

### 3.1 Basic filtering

- **Band-pass:** 0.5–45 Hz (removes drift and high-frequency noise).  
- **Notch:** 50 Hz (or 60 Hz) to suppress line noise.  
- **Re-reference:** Common average reference (CAR).

### 3.2 Artifact removal (industry-level options)

- **A) ICA:** MNE-Python ICA; automatic EOG/ECG component detection; excluded components removed.  
- **B) ASR:** Calibration on clean segment; high-variance subspace replaced (cutoff threshold configurable).  
- **C) None:** Only filtering and CAR.

### 3.3 Channel and trial quality

- **Bad channel detection:** Variance and kurtosis z-scores; channels exceeding thresholds marked bad and **interpolated**.  
- **Trial rejection:** Peak-to-peak amplitude (µV) and variance z-score; epochs exceeding thresholds dropped.

Plots: raw PSD and (if enabled) ICA components in `results/plots/data/` and `results/plots/preprocessing/`.

---

## 4. Epoching and segmentation

- **Fixed window:** 0.5–2.5 s after cue onset (2 s duration).  
- **Baseline:** Optional baseline correction.  
- **Sliding windows (augmentation):** e.g. 1 s windows with 50% overlap for data augmentation (used in feature/training scripts as needed).

---

## 5. Feature extraction

| Type            | Features                                                                 |
|-----------------|--------------------------------------------------------------------------|
| Time-domain     | Mean, variance, Hjorth mobility/complexity, Shannon entropy per channel  |
| Frequency       | Log band power in mu (8–12), low beta (12–16), high beta (16–24), gamma (24–32) Hz |
| Time-frequency  | DWT (db4, level 4) energy; optional CWT                                   |
| Spatial         | Common Spatial Patterns (CSP); optional Filter Bank CSP (FBCSP)          |

Features are concatenated and optionally **z-score normalized** (StandardScaler) before classification.

---

## 6. Data splitting and validation

- **Beginner:** Single train/test (e.g. 80/20), stratified.  
- **Intermediate:** K-Fold (K=5, 10), Stratified K-Fold.  
- **Advanced:** Leave-One-Subject-Out (LOSO), cross-session, cross-subject (for transfer learning evaluation).

LOSO and cross-session require subject/session indices (supported in `evaluation/splitting.py`).

---

## 7. Models

### Classical

- **LDA** — Linear Discriminant Analysis.  
- **SVM** — RBF kernel, probability estimates for ROC-AUC.  
- **Random Forest** — 100 trees.  
- **XGBoost** — Gradient boosting (if installed).

### Deep learning

- **EEGNet** — Temporal → depthwise → separable conv; compact and standard for EEG.  
- **1D CNN** — Convolutions over time.  
- **CNN-LSTM** — 1D conv + LSTM for sequence context.

Architectures and hyperparameters are in `eeg_mi_project/models/`. Training loop for deep models: `train_deep.py`.

---

## 8. Evaluation metrics

- **Accuracy, precision, recall, F1 (macro for multi-class).**  
- **Confusion matrix.**  
- **ROC-AUC (OvR, macro).**  
- **Cohen’s Kappa.**  
- **Information Transfer Rate (ITR)** in bits/min, using trial duration and number of classes.

Plots: confusion matrix, learning curves (deep), subject-wise bar plots, and pipeline flowchart in `results/plots/evaluation/` and `results/plots/`.

---

## 9. Experimental comparisons (design)

The pipeline supports systematic comparison of:

1. **ICA vs ASR vs no artifact removal** — Same data, same features/model; compare accuracy/Kappa/ITR.  
2. **CSP vs wavelet vs PSD** — Toggle feature sets in config and compare.  
3. **Classical ML vs deep learning** — Same epochs; classical on hand-crafted features, deep on raw/short-window epochs.  
4. **Within-subject vs cross-subject** — Within: subject-specific train/test split; cross: LOSO or leave-one-session-out.

Statistical analysis (e.g. paired t-test or Wilcoxon across subjects/folds) can be added on top of the saved metrics.

---

## 10. Neurorehabilitation and limitations

- **Motor imagery in rehab:** MI is used as an adjunct to physical therapy in stroke; BCI can provide feedback (e.g. movement of a virtual limb) to reinforce motor circuits.  
- **Closed-loop BCI:** Classification accuracy and ITR determine feasibility of real-time neurofeedback.  
- **Patient-independent BCI:** High between-subject variability (“BCI illiteracy”) makes transfer learning and domain adaptation (e.g. CORAL, MMD) relevant; the codebase is structured to add such experiments.  
- **Limitations:** Single-dataset defaults (BCI IV 2a); real-time and hardware integration not included; clinical validation would require separate studies.

---

## 11. Reproducibility and code

- **Environment:** `requirements.txt` (MNE, NumPy, SciPy, scikit-learn, PyTorch, matplotlib, seaborn, etc.).  
- **Config:** `config.yaml` drives preprocessing, epoching, features, and validation.  
- **Entry points:** `run_pipeline.py` (classical), `train_deep.py` (deep); notebooks for exploration and full pipeline runs.  
- **Plots:** Each stage can write to `results/plots/` for a clear, stage-wise visualization of the pipeline.

---

## 12. Summary

The project delivers a **research-grade, industry-style** offline EEG motor imagery pipeline: from raw data (BCI IV 2a/2b, PhysioNet) through preprocessing, epoching, feature extraction, multiple validation schemes, and classical + deep learning models, with comprehensive metrics and plots. It is suitable as a portfolio project for neurorehabilitation and BCI roles and as a base for publication-oriented experiments (with added statistical reporting and optional transfer learning modules).
