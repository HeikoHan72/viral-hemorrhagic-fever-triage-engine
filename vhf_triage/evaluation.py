"""Per-disease test: positive against negative inside one data source.

Rules:
* complete cases only: a row with a missing required measurement is *not assessable* and is
  excluded from training and evaluation (never imputed);
* patient-wise cross-validation: all rows of one patient stay in the same fold;
* out-of-fold probabilities: every prediction comes from a model that never saw that patient.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from vhf_triage.config import EVAL_SEEDS, MODEL_PARAMS, N_SPLITS, SEED, THRESHOLD_TARGET_SENSITIVITY


def complete_cases(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, int]:
    """Keep rows where every required feature was measured. Returns (frame, number removed)."""
    mask = frame[features].notna().all(axis=1)
    return frame[mask].reset_index(drop=True), int((~mask).sum())


def out_of_fold_probabilities(frame: pd.DataFrame, features: list[str], seed: int = SEED) -> np.ndarray:
    """Probability of 'positive' for every row, predicted by a model trained on other patients."""
    X = frame[features]
    y = frame["positive"].astype(int)
    folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    proba = np.zeros(len(frame))
    for train_idx, test_idx in folds.split(X, y, groups=frame["patient_id"]):
        model = xgb.XGBClassifier(random_state=seed, **MODEL_PARAMS)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    return proba


def confusion_summary(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    """Sensitivity, specificity and counts at a probability threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "tp": int(tp),
        "fn": int(fn),
        "tn": int(tn),
        "fp": int(fp),
    }


def specificity_at_sensitivity(y_true, proba, target: float) -> dict[str, float]:
    """Best specificity that still reaches the target sensitivity on the out-of-fold scores.

    Descriptive only: the threshold is chosen on the same scores it is reported on.
    """
    fpr, tpr, thresholds = roc_curve(y_true, proba, drop_intermediate=False)
    ok = np.where(tpr >= target)[0]
    i = ok[0]
    return {"target_sensitivity": target, "specificity": float(1 - fpr[i]), "threshold": float(thresholds[i])}


def threshold_for_sensitivity(y_true, proba, target: float) -> float:
    """Highest threshold t such that 'positive if proba >= t' still reaches the target sensitivity."""
    return specificity_at_sensitivity(y_true, proba, target)["threshold"]


def nested_exclusion_evaluation(
    frame: pd.DataFrame, features: list[str], seed: int = SEED, target: float = THRESHOLD_TARGET_SENSITIVITY
) -> dict:
    """Evaluate the complete exclusion rule without letting the threshold see its test patients.

    For every outer fold the threshold is chosen on out-of-fold scores of the outer *training*
    patients only (inner cross-validation), the model is trained on all outer training patients and
    applied to the outer test patients. A sample counts as *excluded* if its probability is below the
    threshold. Sensitivity = share of true cases NOT excluded; specificity = share of negatives excluded.
    """
    data, _ = complete_cases(frame, features)
    X = data[features]
    y = data["positive"].astype(int).to_numpy()
    excluded = np.zeros(len(data), dtype=bool)
    thresholds = []
    folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    for train_idx, test_idx in folds.split(X, y, groups=data["patient_id"]):
        train = data.iloc[train_idx].reset_index(drop=True)
        inner = out_of_fold_probabilities(train, features, seed)
        threshold = threshold_for_sensitivity(train["positive"].astype(int), inner, target)
        model = xgb.XGBClassifier(random_state=seed, **MODEL_PARAMS)
        model.fit(X.iloc[train_idx], y[train_idx])
        excluded[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1] < threshold
        thresholds.append(float(threshold))
    positives, negatives = y == 1, y == 0
    return {
        "sensitivity": float((~excluded[positives]).mean()),
        "specificity": float(excluded[negatives].mean()),
        "overlooked_cases": int(excluded[positives].sum()),
        "excluded_negatives": int(excluded[negatives].sum()),
        "fold_thresholds": thresholds,
    }


def evaluate_disease(frame: pd.DataFrame, features: list[str]) -> dict:
    """Full evaluation of one disease: seed-42 detail plus AUC spread over several seeds."""
    data, removed = complete_cases(frame, features)
    y = data["positive"].astype(int)

    proba = out_of_fold_probabilities(data, features, SEED)
    aucs = [roc_auc_score(y, out_of_fold_probabilities(data, features, s)) for s in EVAL_SEEDS]

    return {
        "rows": int(len(data)),
        "rows_removed_incomplete": removed,
        "patients": int(data["patient_id"].nunique()),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "auc_seed42": float(roc_auc_score(y, proba)),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs, ddof=1)),
        "at_0.5": confusion_summary(y, proba, 0.5),
        "at_sens_95": specificity_at_sensitivity(y, proba, 0.95),
        "at_sens_99": specificity_at_sensitivity(y, proba, 0.99),
        "_y": y.to_numpy(),
        "_proba": proba,
    }
