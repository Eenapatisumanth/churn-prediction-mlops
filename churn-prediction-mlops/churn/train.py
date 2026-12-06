"""Train, compare and register churn models.

    python -m churn.train

Compares several models with stratified cross-validation, picks the best by
ROC-AUC, tunes the decision threshold for a business cost, evaluates once on a
held-out test set, and saves the model with its metadata. If MLflow is
installed, every run is also logged to ./mlruns.
"""
from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .data import FEATURES, TARGET, load
from .features import build_preprocessor

MODEL_DIR = Path("models")
SEED = 42

# Business assumption: a missed churner costs a lost customer (~5x the cost of a
# retention offer sent to someone who would have stayed anyway).
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0


def candidates() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", random_state=SEED, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                 max_leaf_nodes=15, l2_regularization=1.0,
                                                                 class_weight="balanced", random_state=SEED),
    }


def best_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Pick the probability cut-off that minimises expected misclassification cost."""
    best_t, best_cost = 0.5, float("inf")
    for t in np.linspace(0.05, 0.95, 91):
        pred = proba >= t
        fn = np.sum((pred == 0) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        cost = COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t, best_cost


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _mlflow_log(name: str, params: dict, metrics: dict) -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_experiment("churn")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def main() -> dict:
    df = load()
    X, y = df[FEATURES], df[TARGET].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train,
                                                random_state=SEED)
    print(f"train={len(X_tr)} val={len(X_val)} test={len(X_test)} churn_rate={y.mean():.3f}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    comparison = {}
    for name, clf in candidates().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        comparison[name] = {"cv_roc_auc_mean": round(scores.mean(), 4), "cv_roc_auc_std": round(scores.std(), 4)}
        _mlflow_log(name, clf.get_params(), comparison[name])
        print(f"{name:<24} CV ROC-AUC {scores.mean():.4f} ± {scores.std():.4f}")

    best_name = max(comparison, key=lambda n: comparison[n]["cv_roc_auc_mean"])
    model = Pipeline([("prep", build_preprocessor()), ("clf", candidates()[best_name])])

    # tune the threshold on a validation split the model has not been trained on
    model.fit(X_tr, y_tr)
    threshold, _ = best_threshold(y_val, model.predict_proba(X_val)[:, 1])

    # refit on all training data, then evaluate once on the untouched test set
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    test_metrics = {
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "f1_at_0.5": round(f1_score(y_test, (proba >= 0.5).astype(int)), 4),
    }
    print(f"\nSelected {best_name}, threshold={threshold:.2f}")
    print("Test:", test_metrics)

    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    metadata = {
        "model_name": best_name,
        "version": version,
        "git_sha": git_sha(),
        "threshold": threshold,
        "features": FEATURES,
        "cv_comparison": comparison,
        "test_metrics": test_metrics,
        "train_rows": len(X_train),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    X_train.to_csv(MODEL_DIR / "reference.csv", index=False)  # baseline for drift monitoring
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metadata, indent=2))
    _mlflow_log(f"{best_name}-final", {"threshold": threshold}, test_metrics)
    return metadata


if __name__ == "__main__":
    main()
