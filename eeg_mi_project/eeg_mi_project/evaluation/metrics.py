"""Performance metrics: accuracy, precision, recall, F1, ROC-AUC, Cohen's Kappa, ITR."""

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    cohen_kappa_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_itr(
    accuracy: float,
    n_classes: int,
    trial_duration_sec: float,
) -> float:
    """
    Information Transfer Rate (bits/min):
    ITR = (60 / T) * (log2(N) + p*log2(p) + (1-p)*log2((1-p)/(N-1)))
    where p = accuracy, N = n_classes, T = trial duration in seconds.
    """
    if accuracy <= 0 or accuracy >= 1:
        return 0.0
    N = n_classes
    p = accuracy
    if N == 2:
        B = p * np.log2(p) + (1 - p) * np.log2(1 - p)
    else:
        B = p * np.log2(p) + (1 - p) * np.log2((1 - p) / (N - 1))
    bits_per_trial = np.log2(N) + B
    trials_per_min = 60.0 / trial_duration_sec
    return bits_per_trial * trials_per_min


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    n_classes: Optional[int] = None,
    trial_duration_sec: float = 4.0,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float | np.ndarray]:
    """
    Returns dict: accuracy, precision, recall, f1, roc_auc (if y_prob), kappa, itr, confusion_matrix.
    """
    acc = accuracy_score(y_true, y_pred)
    avg = "macro" if (n_classes or len(np.unique(y_true))) > 2 else "binary"
    prec = precision_score(y_true, y_pred, average=avg, zero_division=0)
    rec = recall_score(y_true, y_pred, average=avg, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=avg, zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    N = n_classes or len(np.unique(y_true))
    itr = compute_itr(acc, N, trial_duration_sec)

    out = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "kappa": kappa,
        "itr_bits_per_min": itr,
        "confusion_matrix": cm,
    }
    if y_prob is not None and y_prob.ndim >= 2:
        try:
            y_true_bin = label_binarize(y_true, classes=np.arange(y_prob.shape[1]))
            out["roc_auc"] = roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
        except Exception:
            out["roc_auc"] = 0.0
    else:
        out["roc_auc"] = 0.0
    return out
