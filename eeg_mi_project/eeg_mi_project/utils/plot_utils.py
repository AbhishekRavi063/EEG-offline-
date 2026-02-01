"""Plotting utilities for pipeline stages."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List, Any

from .io_utils import ensure_dir, get_project_root

# Style
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("seaborn-whitegrid")
sns.set_palette("husl")


def plot_pipeline_stage(
    name: str,
    fig: plt.Figure = None,
    save_dir: Optional[str] = None,
    subdir: str = "plots",
) -> Path:
    """Save a pipeline stage figure and return path."""
    if save_dir is None:
        save_dir = get_project_root() / "results" / subdir
    out = ensure_dir(save_dir)
    fname = f"{name}.png"
    path = out / fname
    if fig is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return path


def plot_raw_psd(psd: np.ndarray, freqs: np.ndarray, ch_names: List[str], title: str, save_path: Path):
    """Plot PSD for channels (mean or single)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    if psd.ndim == 1:
        ax.plot(freqs, psd, "b-", linewidth=1.5)
    else:
        for i, ch in enumerate(ch_names[:min(8, len(ch_names))]):
            ax.plot(freqs, psd[i] if psd.shape[0] > 1 else psd, label=ch, alpha=0.8)
        ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (dB)")
    ax.set_title(title)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str, save_path: Path):
    """Plot normalized confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", xticklabels=class_names, yticklabels=class_names,
                ax=ax, cmap="Blues", cbar_kws={"label": "Normalized"})
    ax.set_title(title)
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(history: dict, save_path: Path):
    """Plot train/val loss and accuracy from history dict."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if "loss" in history:
        axes[0].plot(history["loss"], label="Train Loss")
        if "val_loss" in history:
            axes[0].plot(history["val_loss"], label="Val Loss")
        axes[0].set_title("Loss")
        axes[0].legend()
    if "accuracy" in history:
        axes[1].plot(history["accuracy"], label="Train Acc")
        if "val_accuracy" in history:
            axes[1].plot(history["val_accuracy"], label="Val Acc")
        axes[1].set_title("Accuracy")
        axes[1].legend()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_subject_results(scores: dict, metric: str, save_path: Path):
    """Bar plot of per-subject metric."""
    fig, ax = plt.subplots(figsize=(12, 5))
    subjects = list(scores.keys())
    values = [scores[s] for s in subjects]
    ax.bar(range(len(subjects)), values, color="steelblue", edgecolor="black")
    ax.axhline(np.mean(values), color="red", linestyle="--", label=f"Mean = {np.mean(values):.3f}")
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels(subjects, rotation=45, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"Per-Subject {metric}")
    ax.legend()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
