# Offline EEG Motor Imagery Classification Pipeline for Neurorehabilitation

Research-grade, industry-ready pipeline for motor imagery (MI) BCI using public datasets (BCI Competition IV 2a/2b, PhysioNet). Designed for neurorehabilitation applications and portfolio-ready deliverables.

---

## Project structure

```
eeg_mi_project/
├── config.yaml                 # Pipeline configuration
├── requirements.txt           # Python dependencies
├── run_pipeline.py             # Main entry (classical ML)
├── train_deep.py               # Deep learning training
├── README.md
├── REPORT.md                   # Methodology & results report
├── data/                       # Place BCI IV 2a/2b GDF files here
├── results/
│   └── plots/                  # Stage-wise and evaluation plots
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_full_pipeline.ipynb
└── eeg_mi_project/             # Package
    ├── data/                   # Dataset loaders (BCI IV 2a/2b, PhysioNet)
    ├── preprocessing/          # Filtering, ICA, ASR, bad channels, epoching
    ├── feature_extraction/      # Time, PSD, DWT, CSP, FBCSP
    ├── models/                  # LDA, SVM, RF, XGBoost, EEGNet, CNN, CNN-LSTM
    ├── evaluation/              # Metrics, splitting, plots
    └── utils/
```

---

## Datasets (public only, no synthetic)

- **Primary — PhysioNet EEG Motor Movement/Imagery:** 64 channels, 160 Hz, 2-class MI (left/right hand or hands/feet). Auto-downloaded via MNE on first run. [PhysioNet](https://physionet.org/content/eegmmidb/)
- **BCI Competition IV 2a:** 22 channels, 250 Hz, 4-class MI. Manual download: [BCI Competition IV](https://www.bbci.de/competition/iv/). Place GDF files in `data/BCI_IV_2a/`.
- **BCI IV 2b:** 3 channels, 2-class. Same source.
- **Other public MI datasets:** [MOABB](https://moabb.neurotechx.com/) (e.g. BNCI2014_001, OpenBMI, PhysionetMI) — install `moabb` for more benchmarks.

Trial structure: PhysioNet uses annotation markers (T1/T2); BCI 2a cue at t=0. Epoching window **0.5–2.5 s** after cue.

---

## Quick start

```bash
cd eeg_mi_project
pip install -r requirements.txt

# Run with PhysioNet (auto-downloads on first run)
python run_pipeline.py --dataset physionet --subject 1 --model lda

# Run with BCI IV 2a (place GDF files in data/BCI_IV_2a/)
python run_pipeline.py --dataset bci_iv_2a --data_dir ./data/BCI_IV_2a --subject 1 --model lda

# Full test (multiple configs, writes results/RESULTS_REPORT.md)
python run_full_test.py --dataset physionet --subject 1
```

---

## Pipeline stages (with plots)

1. **Data** — Load GDF, plot raw PSD → `results/plots/data/`
2. **Preprocessing** — Band-pass 0.5–45 Hz, notch 50/60 Hz, CAR; ICA or ASR; bad channel detection & interpolation → `results/plots/preprocessing/`
3. **Epoching** — 0.5–2.5 s after cue, baseline correction, trial rejection (amplitude + z-score)
4. **Features** — Time-domain (mean, variance, Hjorth, entropy), band power (mu, beta, gamma), DWT, CSP / FBCSP
5. **Splitting** — Train/test, K-Fold, Stratified K-Fold, or LOSO (with subject IDs)
6. **Models** — Classical: LDA, SVM (RBF), Random Forest, XGBoost. Deep: EEGNet, 1D CNN, CNN-LSTM
7. **Evaluation** — Accuracy, precision, recall, F1, ROC-AUC, Cohen’s Kappa, ITR; confusion matrix and pipeline flowchart → `results/plots/evaluation/`

---

## Configuration

Edit `config.yaml` for:

- Band-pass / notch / CAR  
- Artifact removal: ICA vs ASR vs none  
- Epoch window (tmin, tmax), sliding windows  
- Feature flags (time, freq, CSP, FBCSP)  
- Validation strategy and random seed  

---

## Neurorehabilitation context

- **Motor imagery** is used in stroke rehabilitation to promote motor recovery (e.g. alongside physiotherapy).
- **Closed-loop BCI** provides neurofeedback (e.g. cursor or avatar control) driven by MI classification.
- **Accuracy** directly affects usability and perceived control; **ITR** reflects information throughput per unit time.
- **Patient-independent (cross-subject)** performance is challenging (“BCI illiteracy”); the pipeline supports LOSO and cross-session evaluation for transfer learning studies.

---

## Full project specification (for handoff / other LLMs)

See **`FULL_PROJECT_SPEC.md`** for:

- Pipeline stages, evaluation strategies (within-subject, baseline vs tuned vs tuned+, cross-subject LOSO), CLI reference, config, and results.
- **Dataset leakage control** (no trial overlap; CSP, feature selection, scaler fitted only on train).
- **Statistical validation** (95% CI, Wilcoxon, Cohen’s d); use `--stats` with `run_full_test.py --compare` or `--cross_subject`.
- **Clinical relevance** (BCI illiteracy, ITR, neurorehab), **realistic accuracy ranges**, **real-time readiness**, **reproducibility** (Dockerfile, seeds).
- **Limitations & roadmap** (source-level EEG, non-stationarity, Riemannian, FBCSP usage) and **portfolio level** (MSc+ / path to PhD-tier).

---

## Reproducibility

- `requirements.txt` pins major versions.  
- `config.yaml` and `run_pipeline.py` / `train_deep.py` allow full reproduction of preprocessing, features, and validation.  
- For BCI IV 2a, report subject-wise and average accuracy plus confidence intervals when comparing methods.

---

## References

- BCI Competition IV: [bbci.de/competition/iv](https://www.bbci.de/competition/iv/)
- MNE-Python: [mne.tools](https://mne.tools/)
- Lawhern et al., EEGNet (J. Neural Eng., 2018)
