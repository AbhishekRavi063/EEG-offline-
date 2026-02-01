"""
Statistical validation for BCI research: confidence intervals, paired tests, effect size.
Use for model comparison (e.g. baseline vs tuned, within vs cross-subject) to report
p-values and Cohen's d alongside mean accuracy.
"""

from typing import List, Optional, Tuple

import numpy as np
from scipy import stats


def confidence_interval_acc(
    accuracies: List[float],
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Mean accuracy and (1 - alpha) confidence interval.
    Uses t-interval if n >= 2; returns (mean, lower, upper).
    """
    acc = np.asarray(accuracies, dtype=float)
    n = len(acc)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(acc))
    if n < 2:
        return mean, mean, mean
    sem = float(np.std(acc, ddof=1) / np.sqrt(n))
    half = sem * stats.t.ppf((1 + confidence) / 2, df=n - 1)
    return mean, float(mean - half), float(mean + half)


def paired_test_wilcoxon(
    acc_a: List[float],
    acc_b: List[float],
) -> Tuple[float, float]:
    """
    Wilcoxon signed-rank test (paired). Use when comparing two models
    on the same subjects/folds (same order). Returns (statistic, p_value).
    """
    a, b = np.asarray(acc_a), np.asarray(acc_b)
    if len(a) != len(b) or len(a) < 2:
        return np.nan, np.nan
    try:
        stat, p = stats.wilcoxon(a, b, alternative="two-sided")
        return float(stat), float(p)
    except Exception:
        return np.nan, np.nan


def paired_test_ttest(
    acc_a: List[float],
    acc_b: List[float],
) -> Tuple[float, float]:
    """
    Paired t-test. Returns (t_statistic, p_value).
    Use when differences are approximately normal.
    """
    a, b = np.asarray(acc_a), np.asarray(acc_b)
    if len(a) != len(b) or len(a) < 2:
        return np.nan, np.nan
    stat, p = stats.ttest_rel(a, b)
    return float(stat), float(p)


def cohens_d(
    acc_a: List[float],
    acc_b: List[float],
    paired: bool = True,
) -> float:
    """
    Cohen's d effect size for paired (or unpaired) comparison.
    d = (mean_a - mean_b) / std_of_difference (paired) or pooled_std (unpaired).
    """
    a, b = np.asarray(acc_a), np.asarray(acc_b)
    if len(a) != len(b) or len(a) < 2:
        return np.nan
    if paired:
        diff = a - b
        return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
    # Unpaired: pooled std
    n1, n2 = len(a), len(b)
    var1 = np.var(a, ddof=1)
    var2 = np.var(b, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return float((np.mean(a) - np.mean(b)) / (pooled_std + 1e-12))


def friedman_test(
    acc_per_model: List[List[float]],
) -> Tuple[float, float]:
    """
    Friedman test (repeated measures across models). Each row = subject/fold, each column = model.
    Returns (chi2_statistic, p_value). Use when comparing k>=2 models on the same N subjects/folds.
    """
    arr = np.asarray(acc_per_model, dtype=float).T  # (n_subjects, n_models)
    if arr.size == 0 or arr.shape[1] < 2:
        return np.nan, np.nan
    try:
        stat, p = stats.friedmanchisquare(*[arr[:, i] for i in range(arr.shape[1])])
        return float(stat), float(p)
    except Exception:
        return np.nan, np.nan


def posthoc_friedman_bonferroni(
    model_names: List[str],
    acc_per_model: List[List[float]],
    alpha: float = 0.05,
) -> List[Tuple[str, str, float, bool]]:
    """
    Post-hoc pairwise Wilcoxon after Friedman, with Bonferroni correction.
    Returns list of (model_a, model_b, p_corrected, significant).
    """
    n_models = len(model_names)
    if n_models != len(acc_per_model) or n_models < 2:
        return []
    n_pairs = n_models * (n_models - 1) // 2
    bonferroni_alpha = alpha / max(n_pairs, 1)
    results = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            _, p = paired_test_wilcoxon(acc_per_model[i], acc_per_model[j])
            p_corrected = min(p * n_pairs, 1.0)  # Bonferroni
            results.append((model_names[i], model_names[j], p_corrected, p_corrected < alpha))
    return results


def format_stats_report(
    model_names: List[str],
    acc_per_model: List[List[float]],
    alpha: float = 0.05,
    include_friedman: bool = True,
) -> str:
    """
    Build a text report: mean ± std, 95% CI, pairwise Wilcoxon p-values and Cohen's d.
    If include_friedman and >=2 models: add Friedman test and Bonferroni post-hoc.
    acc_per_model[i] = list of accuracies for model i (same length = same subjects/folds).
    """
    lines = []
    n_models = len(model_names)
    if n_models != len(acc_per_model):
        return "Length mismatch."
    for i in range(n_models):
        mean, lo, hi = confidence_interval_acc(acc_per_model[i], confidence=1 - alpha)
        std = float(np.std(acc_per_model[i])) if len(acc_per_model[i]) > 1 else 0.0
        lines.append(f"{model_names[i]}: mean = {mean:.3f} ± {std:.3f}, 95% CI = [{lo:.3f}, {hi:.3f}]")
    lines.append("")
    if include_friedman and n_models >= 2:
        chi2, p_friedman = friedman_test(acc_per_model)
        lines.append(f"Friedman test (repeated measures): chi2 = {chi2:.4f}, p = {p_friedman:.4f}")
        posthoc = posthoc_friedman_bonferroni(model_names, acc_per_model, alpha)
        for ma, mb, p_corr, sig in posthoc:
            lines.append(f"  Post-hoc (Bonferroni) {ma} vs {mb}: p_corrected = {p_corr:.4f}, significant = {sig}")
        lines.append("")
    for i in range(n_models):
        for j in range(i + 1, n_models):
            _, p = paired_test_wilcoxon(acc_per_model[i], acc_per_model[j])
            d = cohens_d(acc_per_model[i], acc_per_model[j], paired=True)
            lines.append(f"{model_names[i]} vs {model_names[j]}: Wilcoxon p = {p:.4f}, Cohen's d = {d:.3f}")
    return "\n".join(lines)
