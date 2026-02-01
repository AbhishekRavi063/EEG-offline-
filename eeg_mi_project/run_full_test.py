"""
Full pipeline test: run multiple configs, collect metrics, write RESULTS_REPORT.md.
Uses PhysioNet EEG Motor Movement/Imagery by default (auto-download via MNE).

=== WHERE THE PROCESS STARTS ===
  Run:  python run_full_test.py --dataset physionet --subject 1
  Entry: main() at the bottom of this file (if __name__ == "__main__").
  Flow: main() → load_data() [loaders.py] → run_one_config() [this file]
        → PreprocessingPipeline → create_epochs() → FeatureExtractor → get_splits() → classifier → compute_metrics()
  See PIPELINE_GUIDE.md for a full file-to-file and function-to-function flow.
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

import numpy as np

# Ensure package on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eeg_mi_project.data.loaders import load_physionet_mi, load_bci_iv_2a, get_dataset_info
from eeg_mi_project.preprocessing.pipeline import PreprocessingPipeline
from eeg_mi_project.preprocessing.epoching import create_epochs
from eeg_mi_project.feature_extraction.pipeline import FeatureExtractor
from eeg_mi_project.models.classical import (
    get_classical_models,
    get_tuned_classical_models,
    get_extended_tuned_classical_models,
)
from eeg_mi_project.models.riemannian import get_riemannian_models
from eeg_mi_project.evaluation.metrics import compute_metrics
from eeg_mi_project.evaluation.splitting import get_splits
from eeg_mi_project.evaluation.statistical_validation import (
    confidence_interval_acc,
    paired_test_wilcoxon,
    cohens_d,
    friedman_test,
    posthoc_friedman_bonferroni,
    format_stats_report,
)
from eeg_mi_project.evaluation.plots import plot_confusion_matrix, plot_pipeline_flowchart
from eeg_mi_project.utils.io_utils import load_config, ensure_dir, get_project_root


def load_data(data_dir: Path, subject: int, results_dir: Path, dataset: str):
    """Load raw EEG and events for one subject. Jumps to loaders.py (load_physionet_mi or load_bci_iv_2a)."""
    if dataset == "physionet":
        raw, events, event_id = load_physionet_mi(
            subject, runs=[4, 8, 12], path=None, task="left_right",
            plot_raw=False, results_dir=results_dir,
        )
        return raw, events, event_id
    raw, events, event_id = load_bci_iv_2a(
        str(data_dir), subject=subject, session=1, plot_raw=False, results_dir=results_dir
    )
    return raw, events, event_id


def _get_subject_epochs(
    data_dir: Path,
    subject: int,
    results_dir: Path,
    dataset: str,
    config: dict,
    artifact: str = "none",
    bandpass_mi: tuple = None,
):
    """
    Load one subject, preprocess, epoch. Returns (X, y, sfreq, class_names)
    for use in cross-subject evaluation. X: (n_epochs, n_ch, n_times), y: event codes.
    """
    cfg_prep = config.get("preprocessing", {})
    cfg_epoch = config.get("epoching", {})
    bandpass = bandpass_mi or (cfg_prep.get("bandpass_low", 0.5), cfg_prep.get("bandpass_high", 45))
    raw, events, event_id = load_data(data_dir, subject, results_dir, dataset)
    preproc = PreprocessingPipeline(
        bandpass=bandpass,
        notch_freq=float(cfg_prep.get("notch_freq", 50)),
        artifact_removal=artifact,
        asr_cutoff=float(cfg_prep.get("asr_cutoff", 20)),
        results_dir=results_dir,
        plot=False,
    )
    preproc.fit(raw)
    raw_p = preproc.transform(raw)
    reject_uv = cfg_prep.get("epoch_reject_amplitude_uv") if dataset != "physionet" else None
    reject_z = cfg_prep.get("epoch_reject_zscore") if dataset != "physionet" else None
    epochs = create_epochs(
        raw_p, events, event_id,
        tmin=cfg_epoch.get("tmin", 0.5), tmax=cfg_epoch.get("tmax", 2.5),
        baseline=cfg_epoch.get("baseline"), reject_uv=reject_uv, reject_z=reject_z,
    )
    X = epochs.get_data()
    y = epochs.events[:, 2]
    sfreq = epochs.info["sfreq"]
    class_names = list(event_id.keys())
    ch_names = list(epochs.ch_names)
    return X, y, sfreq, class_names, ch_names


def run_one_config(
    raw, events, event_id,
    artifact: str,
    model_name: str,
    strategy: str,
    n_splits: int,
    results_dir: Path,
    config: dict,
    use_feature_selection: bool = False,
    dataset: str = "physionet",
    tuned: bool = False,
    tuned_plus: bool = False,
    csp_components: int = None,
    bandpass_mi: tuple = None,
    n_feat_sel: int = None,
):
    """
    Run the full pipeline for one subject and one model: preprocess → epoch → features → split → train/test → metrics.
    Flow: PreprocessingPipeline (preprocessing/pipeline.py) → create_epochs (epoching.py) →
          FeatureExtractor (feature_extraction/pipeline.py) → get_splits (splitting.py) →
          classifier (models/classical.py or riemannian.py) → compute_metrics (metrics.py).
    """
    cfg_prep = config.get("preprocessing", {})
    cfg_epoch = config.get("epoching", {})
    cfg_val = config.get("validation", {})

    bandpass = bandpass_mi or (cfg_prep.get("bandpass_low", 0.5), cfg_prep.get("bandpass_high", 45))
    # Step 1: Preprocess raw (filter, notch, CAR, optional ICA/ASR) → preprocessing/pipeline.py
    preproc = PreprocessingPipeline(
        bandpass=bandpass,
        notch_freq=float(cfg_prep.get("notch_freq", 50)),
        artifact_removal=artifact,
        asr_cutoff=float(cfg_prep.get("asr_cutoff", 20)),
        results_dir=results_dir,
        plot=False,
    )
    preproc.fit(raw)
    raw_p = preproc.transform(raw)

    # Step 2: Cut continuous signal into epochs (e.g. 0.5–2.5 s after cue) → preprocessing/epoching.py
    reject_uv = cfg_prep.get("epoch_reject_amplitude_uv")
    reject_z = cfg_prep.get("epoch_reject_zscore")
    if dataset == "physionet":
        reject_uv = None
        reject_z = None
    epochs = create_epochs(
        raw_p, events, event_id,
        tmin=cfg_epoch.get("tmin", 0.5), tmax=cfg_epoch.get("tmax", 2.5),
        baseline=cfg_epoch.get("baseline"), reject_uv=reject_uv, reject_z=reject_z,
    )
    X = epochs.get_data()   # Shape: (n_epochs, n_channels, n_time_points)
    y = epochs.events[:, 2] # Event code per epoch (1=left hand, 2=right hand)
    sfreq = epochs.info["sfreq"]
    class_names = list(event_id.keys())
    classes = np.unique(y)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_enc = np.array([label_to_idx[yi] for yi in y])  # Labels 0, 1 for classifier

    # Step 3a (Riemannian only): If model is ts_svm or mdm, use epoch-level X → models/riemannian.py; same CV splits
    if model_name in ("ts_svm", "mdm"):
        try:
            from sklearn.model_selection import StratifiedKFold
            riem_models = get_riemannian_models(n_classes=len(class_names), random_state=cfg_val.get("random_state", 42))
            clf = riem_models.get(model_name)
            if clf is None:
                raise RuntimeError(f"Riemannian model {model_name} not available (install pyriemann?)")
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg_val.get("random_state", 42))
            accs = []
            for train_idx, test_idx in skf.split(X, y_enc):
                clf.fit(X[train_idx], y_enc[train_idx])
                y_pred = clf.predict(X[test_idx])
                accs.append(float(np.mean(y_pred == y_enc[test_idx])))
            return {
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_std": float(np.std(accs)),
                "f1_mean": np.nan,
                "kappa_mean": np.nan,
                "itr_mean": np.nan,
                "confusion_matrix": None,
                "class_names": class_names,
            }
        except Exception as e:
            raise e

    # Step 3b (CSP path): Extract features from epochs → feature_extraction/pipeline.py (time, freq, DWT, CSP)
    n_csp = csp_components or config.get("features", {}).get("csp_components", 4)
    fe = FeatureExtractor(
        sfreq=sfreq, use_time=True, use_freq=True, use_time_freq=True,
        use_spatial="csp", csp_components=n_csp,
        scale=True,
    )
    X_feat = fe.fit_transform(X, y)  # Now shape: (n_epochs, n_features)

    # Optional: Keep only top-k features by mutual information → reduces overfitting
    use_fs = use_feature_selection or config.get("feature_selection", {}).get("use_mutual_info", False)
    max_k = min(X_feat.shape[1] - 1, max(5, X_feat.shape[0] // 4))
    if n_feat_sel is not None:
        feat_sel_k = min(n_feat_sel, max_k)
    else:
        feat_sel_k = min(80 if tuned_plus else 50, max_k)
    if use_fs and feat_sel_k >= 5:
        from sklearn.feature_selection import SelectKBest, mutual_info_classif
        selector = SelectKBest(mutual_info_classif, k=feat_sel_k).fit(X_feat, y)
        X_feat = selector.transform(X_feat)

    # Step 4: Choose classifier (LDA, SVM, RF, XGBoost) → models/classical.py
    if tuned_plus:
        model_dict = get_extended_tuned_classical_models
    elif tuned:
        model_dict = get_tuned_classical_models
    else:
        model_dict = get_classical_models
    models = model_dict(n_classes=len(class_names), random_state=cfg_val.get("random_state", 42))
    clf = models.get(model_name)
    if clf is None:
        clf = models["lda"]

    # Step 5: Split data (e.g. 5-fold) → evaluation/splitting.py; train and test per fold
    all_metrics = []
    for X_tr, X_te, y_tr, y_te in get_splits(
        X_feat, y_enc, strategy=strategy, n_splits=n_splits,
        test_ratio=cfg_val.get("test_ratio", 0.2), random_state=cfg_val.get("random_state", 42),
    ):
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te) if hasattr(clf, "predict_proba") else None
        # Step 6: Compute accuracy, F1, kappa, ITR → evaluation/metrics.py
        m = compute_metrics(
            y_te, y_pred, y_prob=y_prob, n_classes=len(class_names),
            trial_duration_sec=4.0, class_names=class_names,
        )
        all_metrics.append(m)

    accs = [m["accuracy"] for m in all_metrics]
    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_mean": float(np.mean([m["f1"] for m in all_metrics])),
        "kappa_mean": float(np.mean([m["kappa"] for m in all_metrics])),
        "itr_mean": float(np.mean([m["itr_bits_per_min"] for m in all_metrics])),
        "confusion_matrix": all_metrics[-1]["confusion_matrix"],
        "class_names": class_names,
    }


def main():
    """Entry point: parse args, load config, then run normal / compare / cross_subject mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="physionet", choices=["physionet", "bci_iv_2a"])
    parser.add_argument("--data_dir", type=str, default="./data/BCI_IV_2a")
    parser.add_argument("--subject", type=int, default=None, help="Single subject (used if --subjects not set)")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="Multiple subjects e.g. 1 2 3 4 5")
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true", help="Fewer configs for quick run")
    parser.add_argument("--feature_selection", action="store_true")
    parser.add_argument("--tuned", action="store_true", help="Use tuned models + 8-30Hz band + CSP=8 + feature selection")
    parser.add_argument("--compare", action="store_true", help="Run baseline, tuned, and tuned+; write comparison (default subjects 1–5)")
    parser.add_argument("--cross_subject", action="store_true", help="Leave-one-subject-out: train on N-1 subjects, test on unseen subject; compare with within-subject")
    parser.add_argument("--no_compare_within", action="store_true", help="Skip within-subject comparison when using --cross_subject")
    parser.add_argument("--stats", action="store_true", help="Append statistical comparison (CI, Wilcoxon, Cohen's d, Friedman, Bonferroni) to reports")
    parser.add_argument("--riemannian", action="store_true", help="Benchmark Riemannian (ts_svm, mdm) vs CSP in compare mode; requires pip install pyriemann")
    args = parser.parse_args()

    # When comparing or cross_subject, default to more subjects (1–5) for robust evaluation
    if (args.compare or args.cross_subject) and args.subjects is None and args.subject is None:
        subjects = [1, 2, 3, 4, 5]
    else:
        subjects = args.subjects if args.subjects is not None else [args.subject if args.subject is not None else 1]
    results_dir = Path(args.results_dir) if args.results_dir else get_project_root() / "results"
    ensure_dir(results_dir)
    ensure_dir(results_dir / "plots" / "evaluation")
    config = load_config()

    # --- Branch 1: Compare baseline vs tuned vs tuned+ (writes RESULTS_REPORT.md) ---
    if args.compare:
        _run_compare(args, subjects, results_dir, config)
        return

    # --- Branch 2: Cross-subject (train on N-1 subjects, test on one; writes CROSS_SUBJECT_REPORT.md) ---
    if args.cross_subject:
        args.compare_within = not args.no_compare_within
        args.tuned = getattr(args, "tuned", True)
        _run_cross_subject(args, subjects, results_dir, config)
        return

    # --- Branch 3: Normal run — one or more subjects, multiple (artifact, model) configs ---
    data_dir = Path(args.data_dir)
    all_subject_results = []

    if args.quick:
        configs = [
            ("none", "lda", "stratified_kfold", 3),
            ("none", "svm", "stratified_kfold", 3),
        ]
    else:
        configs = [
            ("none", "lda", "stratified_kfold", 5),
            ("none", "svm", "stratified_kfold", 5),
            ("none", "rf", "stratified_kfold", 5),
            ("none", "xgboost", "stratified_kfold", 5),
            ("ICA", "lda", "stratified_kfold", 5),
            ("ICA", "svm", "stratified_kfold", 5),
            ("ASR", "lda", "stratified_kfold", 5),
        ]

    per_subject_results = []
    for subj in subjects:
        raw, events, event_id = load_data(data_dir, subj, results_dir, args.dataset)
        print(f"  Subject {subj} ...")
        results = []
        for artifact, model_name, strategy, n_splits in configs:
            try:
                r = run_one_config(
                    raw.copy(), events, event_id, artifact, model_name, strategy, n_splits, results_dir, config,
                    use_feature_selection=args.feature_selection or args.tuned,
                    dataset=args.dataset,
                    tuned=args.tuned,
                    csp_components=8 if args.tuned else None,
                    bandpass_mi=(8.0, 30.0) if args.tuned else None,
                )
                r["artifact"] = artifact
                r["model"] = model_name
                r["strategy"] = strategy
                r["n_splits"] = n_splits
                r["subject"] = subj
                results.append(r)
            except Exception as e:
                print(f"    FAILED {artifact}/{model_name}: {e}")
                results.append({
                    "artifact": artifact, "model": model_name, "strategy": strategy, "n_splits": n_splits,
                    "subject": subj, "accuracy_mean": None, "accuracy_std": None, "f1_mean": None, "kappa_mean": None, "itr_mean": None,
                    "error": str(e),
                })
        per_subject_results.append((subj, results))

    # Aggregate: if multiple subjects, compute mean±std per (artifact, model)
    if len(subjects) > 1:
        results = _aggregate_multi_subject(per_subject_results, configs)
    else:
        results = per_subject_results[0][1]

    mode = "tuned" if args.tuned else "baseline"
    report_path = results_dir / "RESULTS_REPORT.md"
    _write_report(report_path, results, args.dataset, subjects, mode, len(subjects) > 1, per_subject_results)

    print(f"\nReport written to {report_path}")
    plot_pipeline_flowchart(save_path=results_dir / "plots" / "pipeline_flowchart.png")
    return results, report_path


def _aggregate_multi_subject(per_subject_results, configs):
    """Across subjects: for each (artifact, model) compute mean±std of accuracy."""
    from collections import defaultdict
    key_to_accs = defaultdict(list)
    key_to_f1 = defaultdict(list)
    key_to_kappa = defaultdict(list)
    key_to_itr = defaultdict(list)
    for subj, results in per_subject_results:
        for r in results:
            if r.get("error") or r.get("accuracy_mean") is None:
                continue
            key = (r["artifact"], r["model"], r["strategy"], r["n_splits"])
            key_to_accs[key].append(r["accuracy_mean"])
            key_to_f1[key].append(r["f1_mean"])
            key_to_kappa[key].append(r["kappa_mean"])
            key_to_itr[key].append(r["itr_mean"])
    aggregated = []
    for (artifact, model_name, strategy, n_splits) in configs:
        key = (artifact, model_name, strategy, n_splits)
        accs = key_to_accs.get(key, [])
        if not accs:
            aggregated.append({
                "artifact": artifact, "model": model_name, "strategy": strategy, "n_splits": n_splits,
                "accuracy_mean": None, "accuracy_std": None, "f1_mean": None, "kappa_mean": None, "itr_mean": None,
                "error": "no valid subjects",
            })
            continue
        aggregated.append({
            "artifact": artifact, "model": model_name, "strategy": strategy, "n_splits": n_splits,
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "f1_mean": float(np.mean(key_to_f1[key])), "kappa_mean": float(np.mean(key_to_kappa[key])),
            "itr_mean": float(np.mean(key_to_itr[key])),
            "confusion_matrix": None, "class_names": [],
        })
    return aggregated


def _write_report(report_path, results, dataset, subjects, mode, multi_subject, per_subject_results=None):
    with open(report_path, "w") as f:
        f.write("# Full Pipeline Test — Results Report\n\n")
        f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
        f.write(f"**Data source:** {dataset} | **Mode:** {mode}\n\n")
        f.write(f"**Subjects:** {subjects}\n\n")
        f.write("## Summary\n\n")
        f.write("| Artifact | Model | Strategy | n_splits | Accuracy (mean±std) | F1 (macro) | Kappa | ITR (bits/min) |\n")
        f.write("|----------|-------|----------|----------|---------------------|------------|-------|------------------|\n")
        for r in results:
            if r.get("error"):
                f.write(f"| {r['artifact']} | {r['model']} | {r['strategy']} | {r['n_splits']} | FAILED | - | - | - |\n")
                continue
            acc = f"{r['accuracy_mean']:.3f}±{r['accuracy_std']:.3f}"
            f.write(f"| {r['artifact']} | {r['model']} | {r['strategy']} | {r['n_splits']} | {acc} | {r['f1_mean']:.3f} | {r['kappa_mean']:.3f} | {r['itr_mean']:.2f} |\n")
        f.write("\n## Best configuration\n\n")
        valid = [r for r in results if r.get("accuracy_mean") is not None]
        if valid:
            best = max(valid, key=lambda x: x["accuracy_mean"])
            f.write(f"- **Artifact:** {best['artifact']}, **Model:** {best['model']}, **Strategy:** {best['strategy']}\n")
            f.write(f"- **Accuracy:** {best['accuracy_mean']:.3f} ± {best['accuracy_std']:.3f}\n")
            f.write(f"- **F1:** {best['f1_mean']:.3f}, **Kappa:** {best['kappa_mean']:.3f}, **ITR:** {best['itr_mean']:.2f} bits/min\n")
        if multi_subject and per_subject_results:
            f.write("\n## Per-subject accuracy (best model)\n\n")
            best_key = (best["artifact"], best["model"]) if valid else None
            if best_key:
                f.write("| Subject | Accuracy |\n|---------|----------|\n")
                for subj, res_list in per_subject_results:
                    subj_best = [r for r in res_list if r.get("artifact") == best_key[0] and r.get("model") == best_key[1] and r.get("accuracy_mean") is not None]
                    acc = f"{subj_best[0]['accuracy_mean']:.3f}" if subj_best else "-"
                    f.write(f"| {subj} | {acc} |\n")
        f.write("\n")


def _run_compare(args, subjects, results_dir, config):
    """Run baseline, tuned, and tuned+ across subjects; write comparison table (mean over subjects)."""
    data_dir = Path(args.data_dir)
    configs = (
        [("none", "lda", "stratified_kfold", 5), ("none", "svm", "stratified_kfold", 5)]
        if args.quick
        else [
            ("none", "lda", "stratified_kfold", 5),
            ("none", "svm", "stratified_kfold", 5),
            ("none", "rf", "stratified_kfold", 5),
            ("none", "xgboost", "stratified_kfold", 5),
        ]
    )
    if getattr(args, "riemannian", False):
        configs = list(configs) + [("none", "ts_svm", "stratified_kfold", 5), ("none", "mdm", "stratified_kfold", 5)]
    baseline_by_model = {m: [] for (_, m, _, _) in configs}
    tuned_by_model = {m: [] for (_, m, _, _) in configs}
    tuned_plus_by_model = {m: [] for (_, m, _, _) in configs}
    for subj in subjects:
        raw, events, event_id = load_data(data_dir, subj, results_dir, args.dataset)
        print(f"  Subject {subj} baseline ...")
        for artifact, model_name, strategy, n_splits in configs:
            try:
                r = run_one_config(
                    raw.copy(), events, event_id, artifact, model_name, strategy, n_splits, results_dir, config,
                    use_feature_selection=False, dataset=args.dataset, tuned=False, tuned_plus=False,
                    csp_components=None, bandpass_mi=None,
                )
                baseline_by_model[model_name].append(r["accuracy_mean"])
            except Exception as e:
                print(f"    baseline {model_name}: {e}")
        print(f"  Subject {subj} tuned ...")
        for artifact, model_name, strategy, n_splits in configs:
            try:
                r = run_one_config(
                    raw.copy(), events, event_id, artifact, model_name, strategy, n_splits, results_dir, config,
                    use_feature_selection=True, dataset=args.dataset, tuned=True, tuned_plus=False,
                    csp_components=8, bandpass_mi=(8.0, 30.0),
                )
                tuned_by_model[model_name].append(r["accuracy_mean"])
            except Exception as e:
                print(f"    tuned {model_name}: {e}")
        print(f"  Subject {subj} tuned+ ...")
        for artifact, model_name, strategy, n_splits in configs:
            try:
                r = run_one_config(
                    raw.copy(), events, event_id, artifact, model_name, strategy, n_splits, results_dir, config,
                    use_feature_selection=True, dataset=args.dataset, tuned=False, tuned_plus=True,
                    csp_components=10, bandpass_mi=(8.0, 32.0), n_feat_sel=80,
                )
                tuned_plus_by_model[model_name].append(r["accuracy_mean"])
            except Exception as e:
                print(f"    tuned+ {model_name}: {e}")
    report_path = results_dir / "RESULTS_REPORT.md"
    with open(report_path, "w") as f:
        f.write("# Baseline vs Tuned vs Tuned+ — Comparison Report\n\n")
        f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
        f.write(f"**Data source:** {args.dataset} | **Subjects:** {subjects} (n={len(subjects)})\n\n")
        f.write("## Baseline vs Tuned vs Tuned+ (mean ± std over subjects)\n\n")
        f.write("| Model | Baseline | Tuned | Tuned+ | Δ (Tuned) | Δ (Tuned+) |\n")
        f.write("|-------|----------|-------|--------|------------|------------|\n")
        for (_, model_name, _, _) in configs:
            bl = baseline_by_model[model_name]
            tl = tuned_by_model[model_name]
            tpl = tuned_plus_by_model[model_name]
            ba = np.mean(bl) if bl else 0
            ta = np.mean(tl) if tl else 0
            tpa = np.mean(tpl) if tpl else 0
            bs = np.std(bl) if bl else 0
            ts = np.std(tl) if tl else 0
            tps = np.std(tpl) if tpl else 0
            delta_t = ta - ba
            delta_tp = tpa - ba
            f.write(f"| {model_name} | {ba:.3f}±{bs:.3f} | {ta:.3f}±{ts:.3f} | {tpa:.3f}±{tps:.3f} | {delta_t:+.3f} | {delta_tp:+.3f} |\n")
        f.write("\n**Tuned:** 8–30 Hz, CSP=8, feature selection (k≈50), LDA shrinkage, SVM C=10, RF 150 trees.\n")
        f.write("\n**Tuned+:** 8–32 Hz, CSP=10, feature selection (k=80), SVM C=50, RF 200 trees, XGB lr=0.03.\n")
        if getattr(args, "stats", False):
            f.write("\n## Statistical comparison (paired across subjects)\n\n")
            for (_, model_name, _, _) in configs:
                bl = baseline_by_model[model_name]
                tl = tuned_by_model[model_name]
                tpl = tuned_plus_by_model[model_name]
                if len(bl) >= 2 and len(tl) >= 2:
                    _, p_bt = paired_test_wilcoxon(bl, tl)
                    d_bt = cohens_d(bl, tl, paired=True)
                    _, p_bp = paired_test_wilcoxon(bl, tpl)
                    d_bp = cohens_d(bl, tpl, paired=True)
                    _, p_tp = paired_test_wilcoxon(tl, tpl)
                    d_tp = cohens_d(tl, tpl, paired=True)
                    mean_bl, lo_bl, hi_bl = confidence_interval_acc(bl)
                    mean_tl, lo_tl, hi_tl = confidence_interval_acc(tl)
                    mean_tpl, lo_tpl, hi_tpl = confidence_interval_acc(tpl)
                    f.write(f"**{model_name}** — Baseline vs Tuned: Wilcoxon p = {p_bt:.4f}, Cohen's d = {d_bt:.3f}. ")
                    f.write(f"Baseline vs Tuned+: p = {p_bp:.4f}, d = {d_bp:.3f}. ")
                    f.write(f"Tuned vs Tuned+: p = {p_tp:.4f}, d = {d_tp:.3f}. ")
                    f.write(f"95% CI: baseline [{lo_bl:.3f}, {hi_bl:.3f}], tuned [{lo_tl:.3f}, {hi_tl:.3f}], tuned+ [{lo_tpl:.3f}, {hi_tpl:.3f}].\n\n")
        if getattr(args, "stats", False) and len(configs) >= 2:
            f.write("\n## Friedman test (repeated measures across models) + Bonferroni post-hoc\n\n")
            model_names = [m for (_, m, _, _) in configs]
            acc_per_model = [tuned_by_model[m] for m in model_names]
            if all(len(a) >= 2 for a in acc_per_model):
                chi2, p_friedman = friedman_test(acc_per_model)
                f.write(f"Friedman (tuned acc across models): chi2 = {chi2:.4f}, p = {p_friedman:.4f}\n\n")
                posthoc = posthoc_friedman_bonferroni(model_names, acc_per_model, alpha=0.05)
                for ma, mb, p_corr, sig in posthoc:
                    f.write(f"  {ma} vs {mb}: p_corrected = {p_corr:.4f}, significant = {sig}\n")
    print(f"Comparison report written to {report_path}")


def _run_cross_subject(args, subjects, results_dir, config):
    """
    Cross-subject evaluation: train on N-1 subjects, test on the left-out subject
    (model never sees test subject's data). Reports per-test-subject accuracy and
    mean±std, and optionally compares with within-subject results.
    """
    data_dir = Path(args.data_dir)
    cfg_val = config.get("validation", {})
    random_state = cfg_val.get("random_state", 42)
    models_to_run = ["lda", "svm"] if args.quick else ["lda", "svm", "rf", "xgboost"]
    artifact = "none"
    tuned = getattr(args, "tuned", True)
    bandpass_mi = (8.0, 30.0) if tuned else None
    n_csp = 8 if tuned else 4
    use_feature_selection = tuned
    n_feat_sel = 80 if getattr(args, "tuned_plus", False) else 50

    # Load epochs for all subjects (same preprocessing per subject)
    print("Loading epochs for all subjects ...")
    subject_data = []
    for subj in subjects:
        try:
            X, y, sfreq, class_names, ch_names = _get_subject_epochs(
                data_dir, subj, results_dir, args.dataset, config,
                artifact=artifact, bandpass_mi=bandpass_mi,
            )
            subject_data.append((subj, X, y, sfreq, class_names, ch_names))
        except Exception as e:
            print(f"  Subject {subj} failed to load: {e}")
    if len(subject_data) < 2:
        print("Need at least 2 subjects for cross-subject evaluation.")
        return

    # Use common channels across all subjects so we can concatenate (different subjects may have different n_ch after preprocessing)
    common_ch = sorted(set(subject_data[0][5]) & set.intersection(*[set(s[5]) for s in subject_data[1:]]))
    if not common_ch:
        print("No common channels across subjects; cannot run cross-subject evaluation.")
        return
    for i in range(len(subject_data)):
        subj_id, X, y, sfreq, class_names, ch_names = subject_data[i]
        idx = [ch_names.index(c) for c in common_ch]
        X_common = X[:, idx, :]
        subject_data[i] = (subj_id, X_common, y, sfreq, class_names, ch_names)

    n_classes = len(class_names)
    model_dict = get_tuned_classical_models(n_classes=n_classes, random_state=random_state)
    if not model_dict.get("xgboost") and "xgboost" in models_to_run:
        models_to_run = [m for m in models_to_run if m != "xgboost"]

    # Leave-one-subject-out: for each test subject, train on others
    results_by_model = {m: {"acc_per_test_subject": [], "test_subject_ids": []} for m in models_to_run}
    for test_idx in range(len(subject_data)):
        test_subj_id = subject_data[test_idx][0]
        X_test = subject_data[test_idx][1]
        y_test_raw = subject_data[test_idx][2]
        sfreq = subject_data[test_idx][3]
        class_names = subject_data[test_idx][4]

        train_idxs = [i for i in range(len(subject_data)) if i != test_idx]
        X_train = np.concatenate([subject_data[i][1] for i in train_idxs], axis=0)
        y_train_raw = np.concatenate([subject_data[i][2] for i in train_idxs], axis=0)

        # Encode labels 0..n_classes-1 (consistent across subjects)
        classes = np.unique(y_train_raw)
        label_to_idx = {c: i for i, c in enumerate(classes)}
        y_train = np.array([label_to_idx.get(yi, 0) for yi in y_train_raw])
        y_test = np.array([label_to_idx.get(yi, 0) for yi in y_test_raw])

        # Fit feature extractor on train only; transform train and test
        fe = FeatureExtractor(
            sfreq=sfreq, use_time=True, use_freq=True, use_time_freq=True,
            use_spatial="csp", csp_components=n_csp, scale=True,
        )
        X_train_feat = fe.fit_transform(X_train, y_train)
        X_test_feat = fe.transform(X_test)

        max_k = min(X_train_feat.shape[1] - 1, max(5, X_train_feat.shape[0] // 4))
        k_sel = min(n_feat_sel, max_k) if use_feature_selection else max_k
        if use_feature_selection and k_sel >= 5:
            from sklearn.feature_selection import SelectKBest, mutual_info_classif
            selector = SelectKBest(mutual_info_classif, k=k_sel).fit(X_train_feat, y_train)
            X_train_feat = selector.transform(X_train_feat)
            X_test_feat = selector.transform(X_test_feat)

        print(f"  Test subject {test_subj_id} (train on {[subject_data[i][0] for i in train_idxs]}) ...")
        for model_name in models_to_run:
            clf = model_dict.get(model_name)
            if clf is None:
                continue
            clf.fit(X_train_feat, y_train)
            y_pred = clf.predict(X_test_feat)
            acc = float(np.mean(y_pred == y_test))
            results_by_model[model_name]["acc_per_test_subject"].append(acc)
            results_by_model[model_name]["test_subject_ids"].append(test_subj_id)

    # Optional: within-subject mean for same subjects (for comparison)
    within_by_model = {m: [] for m in models_to_run}
    if getattr(args, "compare_within", True):
        print("Computing within-subject (train & test same subject) means for comparison ...")
        for subj in subjects:
            raw, events, event_id = load_data(data_dir, subj, results_dir, args.dataset)
            for model_name in models_to_run:
                try:
                    r = run_one_config(
                        raw.copy(), events, event_id, artifact, model_name,
                        "stratified_kfold", 5, results_dir, config,
                        use_feature_selection=use_feature_selection, dataset=args.dataset,
                        tuned=tuned, tuned_plus=False,
                        csp_components=n_csp, bandpass_mi=bandpass_mi,
                    )
                    within_by_model[model_name].append(r["accuracy_mean"])
                except Exception:
                    within_by_model[model_name].append(None)
        for m in models_to_run:
            within_by_model[m] = (within_by_model[m] + [None] * len(subjects))[:len(subjects)]

    report_path = results_dir / "CROSS_SUBJECT_REPORT.md"
    with open(report_path, "w") as f:
        f.write("# Cross-Subject Evaluation Report\n\n")
        f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
        f.write(f"**Data source:** {args.dataset} | **Subjects:** {subjects} (n={len(subjects)})\n\n")
        f.write("**Protocol:** Leave-one-subject-out — train on N-1 subjects, test on the held-out subject (model never sees test subject data).\n\n")
        f.write("## Per-test-subject accuracy (train on other subjects, test on this subject)\n\n")
        # Table: rows = test subject, cols = models
        f.write("| Test subject ")
        for m in models_to_run:
            f.write(f"| {m} ")
        f.write("|\n")
        f.write("|" + "-------------|" * (len(models_to_run) + 1) + "\n")
        for test_idx, subj_id in enumerate(subjects):
            f.write(f"| {subj_id} ")
            for m in models_to_run:
                by_subj = results_by_model[m]
                if subj_id in by_subj["test_subject_ids"]:
                    idx = by_subj["test_subject_ids"].index(subj_id)
                    acc = by_subj["acc_per_test_subject"][idx]
                    f.write(f"| {acc:.3f} ")
                else:
                    f.write("| - ")
            f.write("|\n")
        f.write("\n## Cross-subject summary (mean ± std over test subjects)\n\n")
        f.write("| Model | Cross-subject Acc (train others, test unseen) |\n")
        f.write("|-------|-----------------------------------------------|\n")
        for m in models_to_run:
            accs = results_by_model[m]["acc_per_test_subject"]
            if accs:
                f.write(f"| {m} | {np.mean(accs):.3f} ± {np.std(accs):.3f} |\n")
            else:
                f.write(f"| {m} | - |\n")

        if within_by_model:
            f.write("\n## Within-subject vs cross-subject comparison\n\n")
            f.write("| Model | Within-subject (mean) | Cross-subject (mean) | Gap |\n")
            f.write("|-------|------------------------|----------------------|-----|\n")
            for m in models_to_run:
                w_accs = [a for a in within_by_model.get(m, []) if a is not None]
                c_accs = results_by_model[m]["acc_per_test_subject"]
                w_mean = np.mean(w_accs) if w_accs else 0
                c_mean = np.mean(c_accs) if c_accs else 0
                gap = c_mean - w_mean
                f.write(f"| {m} | {w_mean:.3f} | {c_mean:.3f} | {gap:+.3f} |\n")
            f.write("\n*Within-subject:* train and test on same subject (stratified 5-fold). ")
            f.write("*Cross-subject:* train on N-1 subjects, test on left-out subject. ")
            f.write("A negative gap means the model performs worse on a new unseen subject.\n")

        if getattr(args, "stats", False) and within_by_model:
            f.write("\n## Statistical comparison (within vs cross-subject, paired over subjects)\n\n")
            for m in models_to_run:
                w_accs = [a for a in within_by_model.get(m, []) if a is not None]
                c_accs = results_by_model[m]["acc_per_test_subject"]
                if len(w_accs) >= 2 and len(c_accs) >= 2 and len(w_accs) == len(c_accs):
                    _, p = paired_test_wilcoxon(w_accs, c_accs)
                    d = cohens_d(w_accs, c_accs, paired=True)
                    _, lo_w, hi_w = confidence_interval_acc(w_accs)
                    _, lo_c, hi_c = confidence_interval_acc(c_accs)
                    f.write(f"**{m}** — Within vs cross: Wilcoxon p = {p:.4f}, Cohen's d = {d:.3f}. ")
                    f.write(f"95% CI within [{lo_w:.3f}, {hi_w:.3f}], cross [{lo_c:.3f}, {hi_c:.3f}].\n\n")

        f.write("\n**Config:** artifact=none, bandpass=8–30 Hz, CSP=8, feature selection, tuned models.\n")
    print(f"Cross-subject report written to {report_path}")


if __name__ == "__main__":
    main()
