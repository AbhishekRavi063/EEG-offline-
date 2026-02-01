"""
Riemannian geometry classifiers for EEG (optional PyRiemann).
Covariance matrices + tangent space features or Minimum Distance to Mean (MDM).
Install: pip install pyriemann
"""

from typing import Dict, Any, Optional

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from pyriemann.classification import MDM
    HAS_PYRIEMANN = True
except ImportError:
    HAS_PYRIEMANN = False


def get_riemannian_models(
    n_classes: int = 2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Riemannian-geometry models for EEG: covariance + tangent space + SVM, or MDM.
    Input X must be (n_trials, n_ch, n_times). Covariances are estimated per trial.
    Returns dict of name -> pipeline or classifier; empty if PyRiemann not installed.
    """
    if not HAS_PYRIEMANN:
        return {}

    models = {}

    # Tangent space + SVM (standard in BCI)
    models["ts_svm"] = Pipeline([
        ("cov", Covariances(estimator="lwf")),
        ("ts", TangentSpace()),
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=random_state)),
    ])

    # Minimum Distance to Mean (MDM) on covariance matrices
    models["mdm"] = Pipeline([
        ("cov", Covariances(estimator="lwf")),
        ("clf", MDM(metric="riemann")),
    ])

    return models


def get_riemannian_feature_transform():
    """
    Return a (cov, tangent_space) pipeline to get tangent-space features from (n_trials, n_ch, n_times).
    Use with get_riemannian_models() or your own classifier.
    """
    if not HAS_PYRIEMANN:
        return None
    return Pipeline([
        ("cov", Covariances(estimator="lwf")),
        ("ts", TangentSpace()),
    ])
