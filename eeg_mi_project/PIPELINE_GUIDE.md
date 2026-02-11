# Full Pipeline Guide — Beginner-Friendly

This document explains **what data we use**, **what features we extract**, **where the process starts**, and **how it flows from file to file and function to function**. Read this first if you are new to the project.

---

## 1. The Dataset (What We Use)

### PhysioNet EEG Motor Movement/Imagery (default)

- **What it is:** Public EEG recordings while people imagine moving their **left hand** or **right hand** (motor imagery, MI). Used for brain–computer interfaces (BCI) and neurorehabilitation research.
- **Where it lives:** Downloaded automatically to `data/physionet_eegbci/` on first run (or use MNE’s data folder).
- **Features of the dataset:**
  - **64 channels** (electrodes on the scalp)
  - **160 Hz** sampling rate (160 samples per second per channel)
  - **2 classes:** left hand vs right hand
  - **Runs 4, 8, 12:** MI left/right hand (we use these by default)
  - **Event markers:** T0 = rest, T1 = left/both fists, T2 = right/both feet. We keep only T1 and T2 as our two classes.
- **Which file loads it:** `eeg_mi_project/data/loaders.py` → function **`load_physionet_mi()`**. It calls MNE’s `eegbci.load_data()` to download and return paths, then reads EDF files and builds one continuous `raw` and an `events` array.

### BCI Competition IV 2a (optional)

- **What it is:** Another public MI dataset: **22 channels**, **250 Hz**, **4 classes** (left hand, right hand, feet, tongue).
- **Where it lives:** You must download it and place GDF files in `data/BCI_IV_2a/`.
- **Which file loads it:** Same file `eeg_mi_project/data/loaders.py` → function **`load_bci_iv_2a()`**.

---

## 2. Dataset Features (Numbers That Describe the Data)

- **Channels:** 64 (PhysioNet) or 22 (BCI 2a) — each channel is one time series (voltage over time).
- **Sampling rate:** 160 Hz (PhysioNet) or 250 Hz (BCI 2a) — samples per second per channel.
- **Events:** Each row is [sample_index, 0, event_code]. Event codes 1 = left hand, 2 = right hand (PhysioNet).
- **Epochs:** After we cut the continuous signal into segments (e.g. 0.5 s–2.5 s after each cue), we get a 3D array: **(n_epochs, n_channels, n_time_points)**. That is the main “trial” data we use for features and classification.

---

## 3. Where Does the Process Start?

The **main entry point** is:

- **File:** `run_full_test.py` (in the project root)
- **Function:** `main()` at the bottom of the file (`if __name__ == "__main__":` runs `main()`).

When you run:

```bash
python run_full_test.py --dataset physionet --subject 1
```

the flow is:

1. **`main()`** in `run_full_test.py`  
   - Parses command-line arguments (dataset, subject, etc.).  
   - Loads `config.yaml` via `load_config()`.  
   - Decides what to run: normal run, `--compare`, or `--cross_subject`.  
   - For a normal run, it loops over subjects and calls **`run_one_config()`** for each (artifact, model) combination.  
   - **`run_one_config()`** is where the full pipeline for one subject and one model runs (see below).

---

## 4. Full Process: From Which File/Function to Which Next

High-level flow (same order as in the code):

```
run_full_test.py  main()
       │
       ▼
   load_data()  ──────────────────────────────────────────────────────────►  loaders.py
   (in run_full_test.py)                                                       load_physionet_mi()  or  load_bci_iv_2a()
       │                                                                       Returns: raw, events, event_id
       │
       ▼
   PreprocessingPipeline  ─────────────────────────────────────────────────►  preprocessing/pipeline.py
   preproc.fit(raw); preproc.transform(raw)                                    PreprocessingPipeline  (bandpass, notch, CAR, ICA/ASR)
       │                                                                       Returns: filtered raw
       │
       ▼
   create_epochs()  ───────────────────────────────────────────────────────►  preprocessing/epoching.py
   (raw_p, events, event_id, tmin, tmax, ...)                                  create_epochs()
       │                                                                       Returns: MNE Epochs object
       │
       ▼
   epochs.get_data()  →  X (n_epochs, n_ch, n_times),  y = event codes
       │
       ├── If model is ts_svm or mdm (Riemannian):
       │       └── get_riemannian_models()  ──────────────────────────────►  models/riemannian.py
       │             StratifiedKFold on X, y_enc; fit/predict per fold          Returns: accuracy mean ± std
       │
       ▼
   FeatureExtractor  ─────────────────────────────────────────────────────►  feature_extraction/pipeline.py
   fe.fit_transform(X, y)  →  X_feat (n_epochs, n_features)                   FeatureExtractor  (time, freq, DWT, CSP)
       │
       ▼
   Optional: SelectKBest(mutual_info_classif)  on X_feat, y  (feature selection)
       │
       ▼
   get_splits(X_feat, y_enc, strategy="stratified_kfold", n_splits=5)  ───►  evaluation/splitting.py
       │                                                                       get_splits()  → yields (X_train, X_test, y_train, y_test) per fold
       ▼
   For each fold:  clf.fit(X_train, y_train);  y_pred = clf.predict(X_test)
   clf from  ─────────────────────────────────────────────────────────────►  models/classical.py
   get_classical_models() / get_tuned_classical_models() / get_extended_tuned_classical_models()
       │
       ▼
   compute_metrics(y_test, y_pred, ...)  ─────────────────────────────────►  evaluation/metrics.py
       │                                                                       compute_metrics()  → accuracy, F1, kappa, ITR, etc.
       ▼
   Return  { accuracy_mean, accuracy_std, f1_mean, kappa_mean, itr_mean, ... }
```

So in one sentence: **`main()`** → **`load_data()`** (→ **loaders.py**) → **PreprocessingPipeline** (→ **preprocessing/pipeline.py**) → **create_epochs()** (→ **epoching.py**) → **FeatureExtractor** (→ **feature_extraction/pipeline.py**) → **get_splits()** (→ **splitting.py**) → **classifier** (→ **models/classical.py**) → **compute_metrics()** (→ **metrics.py**).

---

## 5. File-by-File Role (Where to Look)

| File | Role |
|------|------|
| **run_full_test.py** | Entry point. `main()` parses args and calls `run_one_config()` or `_run_compare()` / `_run_cross_subject()`. `load_data()` and `run_one_config()` orchestrate the full pipeline. |
| **eeg_mi_project/data/loaders.py** | Loads dataset: `load_physionet_mi()`, `load_bci_iv_2a()`, `get_dataset_info()`. Returns raw, events, event_id. |
| **eeg_mi_project/preprocessing/pipeline.py** | `PreprocessingPipeline`: bandpass filter, notch, common average reference (CAR), optional ICA/ASR. |
| **eeg_mi_project/preprocessing/epoching.py** | `create_epochs()`: cuts raw into segments (e.g. 0.5–2.5 s after cue), baseline correction, optional rejection. |
| **eeg_mi_project/feature_extraction/pipeline.py** | `FeatureExtractor`: time-domain, frequency (band power), DWT, CSP. `fit_transform(X, y)` → feature matrix. |
| **eeg_mi_project/evaluation/splitting.py** | `get_splits()`: train/test or K-fold splits. Yields (X_train, X_test, y_train, y_test) per fold. |
| **eeg_mi_project/models/classical.py** | `get_classical_models()`, `get_tuned_classical_models()`, `get_extended_tuned_classical_models()`: LDA, SVM, RF, XGBoost. |
| **eeg_mi_project/models/riemannian.py** | `get_riemannian_models()`: tangent-space + SVM, MDM (needs PyRiemann). Used when model is ts_svm or mdm. |
| **eeg_mi_project/evaluation/metrics.py** | `compute_metrics()`: accuracy, F1, kappa, ITR, confusion matrix. |
| **config.yaml** | Bandpass, notch, epoching (tmin, tmax), CSP components, validation (k_fold, random_state). |

---

## 6. What Gets Written Where

- **results/RESULTS_REPORT.md** — Baseline vs Tuned vs Tuned+ (and optional Riemannian) when you use `--compare`.
- **results/CROSS_SUBJECT_REPORT.md** — Leave-one-subject-out and within vs cross-subject when you use `--cross_subject`.
- **results/plots/** — Pipeline flowchart, confusion matrices (if generated).

---

## 7. Quick Commands (From Project Root)

```bash
# One subject, all configs, writes RESULTS_REPORT.md
python run_full_test.py --dataset physionet --subject 1

# Compare baseline vs tuned vs tuned+ on subjects 1–5
python run_full_test.py --dataset physionet --compare

# Add Riemannian (ts_svm, mdm) to the comparison (requires: pip install pyriemann)
python run_full_test.py --dataset physionet --compare --riemannian

# Add statistical tests (Wilcoxon, Friedman, Bonferroni) to the report
python run_full_test.py --dataset physionet --compare --stats

# Cross-subject: train on N-1 subjects, test on left-out subject
python run_full_test.py --dataset physionet --cross_subject
```

---

## 7b. How to Try One Model or a Different Splitting Strategy

### Use one classification model only

Use **`run_pipeline.py`** and set **`--model`** to the model you want. It runs the full pipeline once with that model.

```bash
# LDA only (default)
python run_pipeline.py --dataset physionet --subject 1 --model lda

# SVM only
python run_pipeline.py --dataset physionet --subject 1 --model svm

# Random Forest only
python run_pipeline.py --dataset physionet --subject 1 --model rf

# XGBoost only
python run_pipeline.py --dataset physionet --subject 1 --model xgboost
```

You can also set **`--artifact none`** (or `ICA` / `ASR`) and **`--strategy`** / **`--n_splits`** as needed.

---

### Use a different splitting strategy (train/test, K-fold, stratified K-fold)

**`run_pipeline.py`** supports three strategies via **`--strategy`**:

| Strategy            | Meaning                                      | Example |
|---------------------|----------------------------------------------|--------|
| **stratified_kfold** | 5 folds, class balance in train/test (default) | `--strategy stratified_kfold --n_splits 5` |
| **kfold**           | 5 folds, no class balance guarantee          | `--strategy kfold --n_splits 5` |
| **train_test**     | Single 80/20 split                           | `--strategy train_test` (uses `--n_splits` only for compatibility; split uses `test_ratio` from config) |

Examples:

```bash
# Single 80/20 train/test split (default test_ratio from config, usually 0.2)
python run_pipeline.py --dataset physionet --subject 1 --strategy train_test --model lda

# Plain 5-fold (no stratification)
python run_pipeline.py --dataset physionet --subject 1 --strategy kfold --n_splits 5 --model svm

# Stratified 10-fold (default strategy, more folds)
python run_pipeline.py --dataset physionet --subject 1 --strategy stratified_kfold --n_splits 10 --model lda
```

---

### Use LOSO (Leave-One-Subject-Out)

**LOSO here means: leave one subject out for testing, train on all other subjects.** That is implemented in **`run_full_test.py`** as **cross-subject** evaluation, not in `run_pipeline.py` (which runs one subject at a time).

```bash
# LOSO: for each subject, train on the other 4, test on that subject (uses subjects 1–5 by default)
python run_full_test.py --dataset physionet --cross_subject
```

So: **to try “LOSO only”**, run **`run_full_test.py --cross_subject`**. You are not choosing a splitting strategy inside a single subject; you are choosing a subject-level evaluation (train on N−1 subjects, test on the left-out subject).

**Note:** The **`loso`** option in **`evaluation/splitting.py`** is for when you have **one dataset with trials from multiple subjects and a `subject_ids` array per trial**. The main scripts do not use that trial-level LOSO by default; **`--cross_subject`** implements subject-level LOSO.

---

## 8. Unwanted Files (What We Removed / Ignore)

- **Removed:** Stale `eeg_mi_project/data/__pycache__/synthetic.cpython-314.pyc` (leftover from when synthetic data existed). There is no `synthetic.py` anymore.
- **Ignore:** `__pycache__/` folders and `*.pyc` files are Python’s cache; they are recreated when you run the code. You can add `__pycache__/` to `.gitignore` if you use Git.
- **Keep:** All `.py` files under `eeg_mi_project/`, `run_full_test.py`, `run_pipeline.py`, `train_deep.py`, `config.yaml`, `requirements.txt`, and the docs (README, PIPELINE_GUIDE, FULL_PROJECT_SPEC). Do not delete these for the pipeline to work.

---

**Summary:** The process **starts** in **`run_full_test.py`** → **`main()`**. It **loads data** via **`loaders.py`**, **preprocesses** in **preprocessing/**, **epochs** in **epoching.py**, **extracts features** in **feature_extraction/pipeline.py**, **splits** in **splitting.py**, **trains** models from **models/classical.py** (or **riemannian.py** for ts_svm/mdm), and **evaluates** with **metrics.py**. The dataset is PhysioNet (or BCI 2a); its features are 64 channels, 160 Hz, 2-class MI; epochs are (n_trials, n_ch, n_times); then we get a feature matrix and run classifiers.
