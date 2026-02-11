# LinkedIn Post — EEG Motor Imagery Pipeline (Scientific / Technical)

**Use this for a technical/scientific LinkedIn post.** Copy the section you prefer (short or long) and add your repo link in a comment.

---

## Option A — Short (technical summary)

---

**EEG motor imagery classification pipeline: configurable pipeline, multiple strategies and models, and reproducible results**

I built an offline EEG motor imagery (MI) classification pipeline for BCI and neurorehabilitation research. Here’s a concise technical overview.

**Pipeline (default):**  
Raw EEG (PhysioNet, 64 ch, 160 Hz) → bandpass + notch + CAR → optional ICA/ASR → epoching (0.5–2.5 s) → features (time, band power, DWT, CSP) → stratified 5-fold CV → classical/Riemannian classifiers → accuracy, F1, kappa, ITR, confusion matrix.

**Configurable options (switch methods via CLI or config):**
- **Data:** dataset (PhysioNet / BCI IV 2a), subject(s), runs.
- **Preprocessing:** artifact removal (ICA | ASR | none), bandpass range, notch.
- **Splitting:** strategy (stratified_kfold | kfold | train_test), n_splits.
- **Models:** LDA, SVM, RF, XGBoost; optional Riemannian (tangent-space SVM, MDM).
- **Evaluation:** within-subject (baseline vs tuned vs tuned+), cross-subject (leave-one-subject-out).

**Results (PhysioNet, subjects 1–5):**
- **Within-subject (stratified 5-fold):** Baseline LDA 57.8% ± 14.5%, SVM 59.6% ± 7.5%. Tuned: LDA 100%, SVM 97.8%. Tuned+: LDA 99.6%, SVM 98.7%. Riemannian (ts_svm, mdm) benchmarked for comparison.
- **Cross-subject (LOSO):** LDA 55.1% ± 3.8%, SVM 54.7% ± 5.4% (train on N−1, test on held-out subject). Within–cross gap ~3–5%.

**Rigor:** No data leakage (CSP, feature selection, scaler fitted on train only). Statistical validation (95% CI, Wilcoxon, Cohen’s d, Friedman + Bonferroni). Reproducible via config + seed + Docker.

Repo and full reports in the comments.

#BCI #EEG #MotorImagery #MachineLearning #Neurorehabilitation #Python #SignalProcessing #ReproducibleResearch

---

## Option B — Long (full technical post)

---

**EEG motor imagery classification: configurable pipeline, all strategies and options, and results across methods**

I developed an offline EEG motor imagery (MI) classification pipeline aimed at BCI and neurorehabilitation applications. Below is a technical summary of the pipeline, the options you can switch, the default setup, and the results we get with different methods.

**1. Pipeline stages (default flow)**  
1. **Data:** PhysioNet EEG Motor Movement/Imagery (64 ch, 160 Hz, 2-class left/right hand); optional BCI IV 2a.  
2. **Preprocessing:** Bandpass (default 0.5–45 Hz; tuned: 8–30 Hz or 8–32 Hz), notch (50/60 Hz), common average reference (CAR), optional artifact removal (ICA, ASR, or none), bad-channel detection and interpolation.  
3. **Epoching:** 0.5–2.5 s after cue, baseline correction, optional trial rejection.  
4. **Features:** Time-domain, band power (mu, beta, etc.), DWT, CSP (or FBCSP); optional mutual-information-based feature selection.  
5. **Splitting:** Default: stratified 5-fold CV; alternatively train_test or kfold; cross-subject: leave-one-subject-out (LOSO).  
6. **Models:** LDA, SVM (RBF), Random Forest, XGBoost; optional Riemannian (tangent-space SVM, MDM).  
7. **Evaluation:** Accuracy, precision, recall, F1, Cohen’s kappa, ITR (bits/min), confusion matrix, optional ROC-AUC.  
8. **Output:** RESULTS_REPORT.md (and/or CROSS_SUBJECT_REPORT.md), pipeline flowchart, per-stage plots.

**2. Configurable options (how to switch methods)**  
- **Dataset:** `--dataset physionet` | `bci_iv_2a`; `--subject` / `--subjects`.  
- **Artifact:** `--artifact none` | `ICA` | `ASR` (run_pipeline.py); or multiple (none, ICA, ASR) in run_full_test configs.  
- **Splitting:** `--strategy stratified_kfold` | `kfold` | `train_test`; `--n_splits` (e.g. 5 or 10).  
- **Model:** `--model lda` | `svm` | `rf` | `xgboost` (run_pipeline.py); or all in run_full_test.  
- **Tuning:** Baseline vs Tuned (8–30 Hz, CSP=8, feature selection) vs Tuned+ (8–32 Hz, CSP=10, more features); `--compare` runs all three.  
- **Cross-subject:** `--cross_subject` for LOSO (train on N−1 subjects, test on one).  
- **Statistics:** `--stats` for 95% CI, Wilcoxon, Cohen’s d, Friedman, Bonferroni post-hoc.

**3. Default pipeline (single run)**  
- **run_pipeline.py** (default): PhysioNet, subject 1, artifact=ICA, strategy=stratified_kfold, n_splits=5, model=LDA.  
- **run_full_test.py** (normal): Multiple (artifact, model) configs, all with stratified_kfold, n_splits=5.

**4. Results (PhysioNet, subjects 1–5)**  
- **Within-subject (stratified 5-fold):**  
  - Baseline: LDA 57.8% ± 14.5%, SVM 59.6% ± 7.5%.  
  - Tuned: LDA 100%, SVM 97.8%.  
  - Tuned+: LDA 99.6%, SVM 98.7%.  
  - Riemannian (ts_svm, mdm) included for comparison.  
- **Cross-subject (LOSO):** LDA 55.1% ± 3.8%, SVM 54.7% ± 5.4%. Within–cross gap ~3–5%.  
- **Statistical comparison:** Wilcoxon (paired), 95% CI, Cohen’s d; Friedman + Bonferroni across models (reported when `--stats` is used).

**5. Reproducibility and rigor**  
- No data leakage: CSP, feature selection, and scaler fitted only on training data.  
- Fixed random seed in config; Dockerfile for reproducible environment.  
- Full project spec and pipeline guide in the repo for reproducibility and extension.

If you work on BCI, EEG signal processing, or neurorehabilitation, I’m happy to share more details or the repository link in the comments.

#BCI #EEG #MotorImagery #MachineLearning #Neurorehabilitation #Python #MNE #SignalProcessing #ReproducibleResearch #OpenScience

---

## Option C — Bullet-only (max density)

---

**EEG motor imagery classification pipeline — technical summary**

• **Pipeline:** Raw EEG → bandpass + notch + CAR → ICA/ASR/none → epoching → time + band power + DWT + CSP → stratified K-fold (or train_test/kfold) → LDA/SVM/RF/XGBoost (optional Riemannian) → accuracy, F1, kappa, ITR.  
• **Options:** Dataset (PhysioNet / BCI IV 2a), artifact (ICA | ASR | none), strategy (stratified_kfold | kfold | train_test), model (lda | svm | rf | xgboost), baseline vs tuned vs tuned+, LOSO (`--cross_subject`).  
• **Default (run_pipeline):** PhysioNet, subject 1, ICA, stratified_kfold, n_splits=5, LDA.  
• **Results:** Within-subject tuned LDA/SVM ~98–100%; cross-subject LOSO ~55%; within–cross gap ~3–5%. Statistical validation (95% CI, Wilcoxon, Cohen’s d, Friedman).  
• **Rigor:** No leakage; config + seed + Docker for reproducibility.

Repo link in comments.

#BCI #EEG #MotorImagery #MachineLearning #Neurorehabilitation #Python

---

**Tip:** Post Option A or B, then add a first comment: “Repository: [your link]. RESULTS_REPORT.md and CROSS_SUBJECT_REPORT.md contain full tables; PIPELINE_GUIDE.md explains the flow and options.”
