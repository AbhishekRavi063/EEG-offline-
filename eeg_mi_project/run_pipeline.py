"""
Offline EEG Motor Imagery Pipeline — Main entry point.

Usage:
  python run_pipeline.py --dataset physionet --subject 1
  python run_pipeline.py --dataset bci_iv_2a --data_dir ./data/BCI_IV_2a --subject 1 --artifact none --model lda
"""

import argparse
from pathlib import Path

import numpy as np

from eeg_mi_project.data.loaders import load_physionet_mi, load_bci_iv_2a, get_dataset_info
from eeg_mi_project.preprocessing.pipeline import PreprocessingPipeline
from eeg_mi_project.preprocessing.epoching import create_epochs
from eeg_mi_project.feature_extraction.pipeline import FeatureExtractor
from eeg_mi_project.models.classical import get_classical_models
from eeg_mi_project.evaluation.metrics import compute_metrics, compute_itr
from eeg_mi_project.evaluation.splitting import get_splits
from eeg_mi_project.evaluation.plots import plot_confusion_matrix, plot_subject_results, plot_pipeline_flowchart, plot_features_overview
from eeg_mi_project.utils.io_utils import load_config, ensure_dir, get_project_root


def main():
    parser = argparse.ArgumentParser(description="EEG Motor Imagery Classification Pipeline")
    parser.add_argument("--dataset", type=str, default="physionet", choices=["physionet", "bci_iv_2a"], help="Dataset: physionet (auto-download) or bci_iv_2a")
    parser.add_argument("--data_dir", type=str, default="./data/BCI_IV_2a", help="Path to BCI IV 2a GDF files (only if --dataset bci_iv_2a)")
    parser.add_argument("--subject", type=int, default=1, help="Subject ID (1-109 for PhysioNet, 1-9 for BCI 2a)")
    parser.add_argument("--artifact", type=str, default="ICA", choices=["ICA", "ASR", "none"])
    parser.add_argument("--model", type=str, default="lda", choices=["lda", "svm", "rf", "xgboost"])
    parser.add_argument("--strategy", type=str, default="stratified_kfold", choices=["train_test", "kfold", "stratified_kfold"])
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir) if args.results_dir else get_project_root() / "results"
    ensure_dir(results_dir / "plots" / "data")
    ensure_dir(results_dir / "plots" / "preprocessing")
    ensure_dir(results_dir / "plots" / "epochs")
    ensure_dir(results_dir / "plots" / "features")
    ensure_dir(results_dir / "plots" / "evaluation")

    config = load_config(args.config) if args.config else {}
    cfg_prep = config.get("preprocessing", {})
    cfg_epoch = config.get("epoching", {})
    cfg_feat = config.get("features", {})
    cfg_val = config.get("validation", {})

    # 1) Dataset info
    info = get_dataset_info(args.dataset)
    print("Dataset:", info["name"])
    print("Classes:", info["classes"])

    # 2) Load data (PhysioNet auto-downloads via MNE; BCI IV 2a requires manual download)
    if args.dataset == "physionet":
        raw, events, event_id = load_physionet_mi(
            args.subject,
            runs=[4, 8, 12],
            path=None,
            task="left_right",
            plot_raw=True,
            results_dir=results_dir,
        )
    else:
        raw, events, event_id = load_bci_iv_2a(
            args.data_dir,
            args.subject,
            session=1,
            plot_raw=True,
            results_dir=results_dir,
        )

    # 3) Preprocess
    preproc = PreprocessingPipeline(
        bandpass=(cfg_prep.get("bandpass_low", 0.5), cfg_prep.get("bandpass_high", 45)),
        notch_freq=float(cfg_prep.get("notch_freq", 50)),
        artifact_removal=args.artifact,
        asr_cutoff=float(cfg_prep.get("asr_cutoff", 20)),
        results_dir=results_dir,
        plot=True,
    )
    preproc.fit(raw)
    raw = preproc.transform(raw)

    # Optional: plot PSD after preprocessing
    try:
        fig = raw.plot_psd(fmax=45, average=True, show=False)
        from eeg_mi_project.utils.plot_utils import plot_pipeline_stage
        plot_pipeline_stage("psd_after_preprocessing", fig, save_dir=results_dir / "plots" / "preprocessing")
    except Exception:
        pass

    # 4) Epochs
    tmin = cfg_epoch.get("tmin", 0.5)
    tmax = cfg_epoch.get("tmax", 2.5)
    baseline = cfg_epoch.get("baseline")
    reject_uv = cfg_prep.get("epoch_reject_amplitude_uv")
    reject_z = cfg_prep.get("epoch_reject_zscore")
    epochs = create_epochs(
        raw,
        events,
        event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=baseline,
        reject_uv=reject_uv,
        reject_z=reject_z,
        results_dir=results_dir,
    )
    X = epochs.get_data()
    y = epochs.events[:, 2]
    sfreq = epochs.info["sfreq"]
    class_names = list(event_id.keys())
    # Encode labels 0, 1 for feature plot
    classes = np.unique(y)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_enc = np.array([label_to_idx[yi] for yi in y])

    # 5) Features
    fe = FeatureExtractor(
        sfreq=sfreq,
        use_time=True,
        use_freq=True,
        use_time_freq=True,
        use_spatial="csp",
        csp_components=cfg_feat.get("csp_components", 4),
        scale=True,
    )
    X_feat = fe.fit_transform(X, y)
    plot_features_overview(
        X_feat, y_enc, class_names,
        save_path=results_dir / "plots" / "features" / "features_overview.png",
    )

    # 6) Split & train
    models = get_classical_models(n_classes=len(class_names), random_state=cfg_val.get("random_state", 42))
    clf = models[args.model]
    all_metrics = []
    for X_tr, X_te, y_tr, y_te in get_splits(
        X_feat,
        y_enc,
        strategy=args.strategy,
        n_splits=args.n_splits,
        test_ratio=cfg_val.get("test_ratio", 0.2),
        random_state=cfg_val.get("random_state", 42),
    ):
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te) if hasattr(clf, "predict_proba") else None
        m = compute_metrics(
            y_te.astype(int) if hasattr(y_te, "astype") else y_te,
            y_pred,
            y_prob=y_prob,
            n_classes=len(class_names),
            trial_duration_sec=cfg_epoch.get("tmax", 2.5) + 0.5,
            class_names=class_names,
        )
        all_metrics.append(m)

    # 7) Aggregate & report
    accs = [m["accuracy"] for m in all_metrics]
    print(f"\n{args.model} | {args.strategy} n_splits={args.n_splits}")
    print(f"Accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print(f"F1 (macro): {np.mean([m['f1'] for m in all_metrics]):.3f}")
    print(f"Kappa: {np.mean([m['kappa'] for m in all_metrics]):.3f}")
    print(f"ITR (bits/min): {np.mean([m['itr_bits_per_min'] for m in all_metrics]):.2f}")

    # Confusion matrix (last fold)
    cm = all_metrics[-1]["confusion_matrix"]
    plot_confusion_matrix(
        cm,
        class_names,
        title=f"Confusion Matrix — {args.model} (Subject {args.subject})",
        save_path=results_dir / "plots" / "evaluation" / "confusion_matrix.png",
    )
    plot_pipeline_flowchart(save_path=results_dir / "plots" / "pipeline_flowchart.png")
    print(f"Plots saved to {results_dir / 'plots'}")
    return all_metrics


if __name__ == "__main__":
    main()
