"""Classical ML: LDA, SVM, Random Forest, XGBoost."""

from typing import Dict, Any

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def get_classical_models(
    n_classes: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Return dict of name -> (model, param_grid for optional tuning).
    All use StandardScaler in pipeline for feature-based input.
    """
    common = {"random_state": random_state}
    models = {}

    # LDA (no random_state in sklearn LDA)
    models["lda"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearDiscriminantAnalysis()),
    ])

    # SVM RBF
    models["svm"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=True, **common)),
    ])

    # Random Forest
    models["rf"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, **common)),
    ])

    if HAS_XGB:
        models["xgboost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                use_label_encoder=False,
                eval_metric="mlogloss",
                **common,
            )),
        ])
    return models


def get_tuned_classical_models(
    n_classes: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Fine-tuned models for EEG MI: LDA with shrinkage, SVM with C=10, RF/XGBoost tuned.
    Use for comparison vs baseline get_classical_models().
    """
    common = {"random_state": random_state}
    models = {}

    # LDA: shrinkage helps with high-dim / few samples
    models["lda"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])

    # SVM: C=10 often better for MI; gamma=scale
    models["svm"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, **common)),
    ])

    models["rf"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, **common)),
    ])

    if HAS_XGB:
        models["xgboost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", xgb.XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                use_label_encoder=False,
                eval_metric="mlogloss",
                **common,
            )),
        ])
    return models


def get_extended_tuned_classical_models(
    n_classes: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Extended fine-tuning for EEG MI: slightly wider band (8–32 Hz in pipeline),
    more CSP components, stronger SVM (C=50), lower XGBoost LR for stability.
    Use with bandpass=(8, 32), CSP=10, and higher feature selection in run_full_test.
    """
    common = {"random_state": random_state}
    models = {}

    models["lda"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])
    # Stronger SVM for when features are well selected (8–32 Hz, more CSP)
    models["svm"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=50.0, gamma="scale", probability=True, **common)),
    ])
    models["rf"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=10, **common)),
    ])
    if HAS_XGB:
        models["xgboost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", xgb.XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.03,
                use_label_encoder=False,
                eval_metric="mlogloss",
                **common,
            )),
        ])
    return models


def get_param_grids() -> Dict[str, dict]:
    """Parameter grids for GridSearchCV (optional)."""
    return {
        "lda": {"clf__solver": ["svd", "lsqr"]},
        "svm": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", "auto"]},
        "rf": {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [5, 10, None]},
        "xgboost": {"clf__max_depth": [4, 6, 8], "clf__learning_rate": [0.05, 0.1]},
    }
