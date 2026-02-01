"""Evaluation plots: confusion matrix, learning curves, subject-wise results."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from ..utils.io_utils import ensure_dir
from ..utils import plot_utils as _pu


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[Path] = None,
):
    if save_path is None:
        save_path = Path("results/plots/evaluation/confusion_matrix.png")
    ensure_dir(save_path.parent)
    _pu.plot_confusion_matrix(cm, class_names, title, save_path)


def plot_learning_curves(history: Dict, save_path: Optional[Path] = None):
    if save_path is None:
        save_path = Path("results/plots/evaluation/learning_curves.png")
    ensure_dir(save_path.parent)
    _pu.plot_learning_curves(history, save_path)


def plot_subject_results(
    scores: Dict[str, float],
    metric: str = "accuracy",
    save_path: Optional[Path] = None,
):
    if save_path is None:
        save_path = Path("results/plots/evaluation/subject_results.png")
    ensure_dir(save_path.parent)
    _pu.plot_subject_results(scores, metric, save_path)


def plot_features_overview(
    X_feat: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    n_features: int = 9,
    save_path: Optional[Path] = None,
):
    """Plot distribution of first n_features (boxplot by class) for feature-stage visualization."""
    if save_path is None or X_feat.size == 0:
        return
    ensure_dir(save_path.parent)
    n_show = min(n_features, X_feat.shape[1], 9)
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    axes = axes.flatten()
    for i in range(n_show):
        ax = axes[i]
        for c in np.unique(y):
            mask = y == c
            label = class_names[c] if c < len(class_names) else str(c)
            ax.hist(X_feat[mask, i], bins=15, alpha=0.6, label=label, density=True)
        ax.set_title(f"Feature {i + 1}")
        ax.legend(fontsize=6)
    for j in range(n_show, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature distributions by class (first 9)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_flowchart(save_path: Optional[Path] = None):
    """Draw pipeline flowchart: Data -> Preprocess -> Epoch -> Features -> Model -> Eval."""
    try:
        import matplotlib.patches as mpatches
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")
    stages = [
        (1.5, "Raw EEG\n(BCI IV 2a/2b)", "#E8F4F8"),
        (3.5, "Filter\nNotch CAR", "#D4E6F1"),
        (5.5, "ICA/ASR\nBad Ch", "#A9CCE3"),
        (7.5, "Epoch\n0.5-2.5s", "#7FBDD9"),
        (9.5, "Features\nCSP PSD DWT", "#5499C7"),
        (11, "Model\nLDA/SVM/DL", "#2980B9"),
        (12.5, "Metrics\nAcc ITR Kappa", "#1A5276"),
    ]
    for i, (x, label, color) in enumerate(stages):
        rect = mpatches.FancyBboxPatch((x - 0.5, 1.5), 1.2, 1, boxstyle="round,pad=0.05", facecolor=color, edgecolor="black")
        ax.add_patch(rect)
        ax.text(x, 2, label, ha="center", va="center", fontsize=8, wrap=True)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + 0.7, 2), xytext=(x + 0.2, 2), arrowprops=dict(arrowstyle="->"))
    ax.set_title("EEG Motor Imagery Pipeline")
    if save_path:
        ensure_dir(save_path.parent)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
