"""Data splitting: train/test, K-Fold, Stratified K-Fold, LOSO, cross-session."""

from typing import Generator, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import (
    train_test_split,
    KFold,
    StratifiedKFold,
)


def get_splits(
    X: np.ndarray,
    y: np.ndarray,
    strategy: str = "kfold",
    n_splits: int = 5,
    test_ratio: float = 0.2,
    random_state: int = 42,
    subject_ids: Optional[np.ndarray] = None,
) -> Generator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None]:
    """
    Yields (X_train, X_test, y_train, y_test) for each fold.
    strategy: "train_test" | "kfold" | "stratified_kfold" | "loso"
    LOSO requires subject_ids (length = len(y)).
    """
    if strategy == "train_test":
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_ratio, stratify=y, random_state=random_state
        )
        yield X_tr, X_te, y_tr, y_te
        return

    if strategy == "kfold":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for train_idx, test_idx in kf.split(X):
            yield X[train_idx], X[test_idx], y[train_idx], y[test_idx]
        return

    if strategy == "stratified_kfold":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for train_idx, test_idx in skf.split(X, y):
            yield X[train_idx], X[test_idx], y[train_idx], y[test_idx]
        return

    if strategy == "loso" and subject_ids is not None:
        for subj in np.unique(subject_ids):
            test_mask = subject_ids == subj
            train_mask = ~test_mask
            if train_mask.sum() < 2 or test_mask.sum() < 1:
                continue
            yield X[train_mask], X[test_mask], y[train_mask], y[test_mask]
        return

    # Default: stratified kfold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, test_idx in skf.split(X, y):
        yield X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class LeaveOneSubjectOut:
    """Leave-One-Subject-Out: each subject is test once; train on all others."""

    def __init__(self, subject_ids: np.ndarray):
        self.subject_ids = np.asarray(subject_ids)
        self.unique_subjects = np.unique(self.subject_ids)

    def split(self, X, y=None, groups=None):
        for subj in self.unique_subjects:
            test_mask = self.subject_ids == subj
            train_mask = ~test_mask
            if np.sum(train_mask) < 2 or np.sum(test_mask) < 1:
                continue
            yield np.where(train_mask)[0], np.where(test_mask)[0]

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.unique_subjects)
