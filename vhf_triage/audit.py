"""Leakage audit: why a pooled three-class model looks perfect and why that is wrong.

The three raw sources measure different things (see ``DATA.md``). When they are stacked into
one table, *which values are missing* identifies the source and therefore the disease. This
module reproduces the pooled table of the original course project and measures how much of
its accuracy comes from missingness and from repeated Ebola samples instead of clinical signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from vhf_triage.config import N_SPLITS, SEED

POOLED_FEATURES = ["age", "sex", "fever", "vomiting", "headache", "platelets", "wbc", "ast", "alt", "na", "k"]
SYMPTOM_FEATURES = ["age", "sex", "fever", "vomiting", "headache"]
DISEASE_LABELS = {"dengue": 0, "malaria": 1, "ebola": 2}


def pooled_positives(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack the positive cases of all sources, as the original three-class model did.

    Columns a source does not measure stay NaN. Row order: Dengue, Malaria, Ebola.
    """
    parts = []
    for key, label in DISEASE_LABELS.items():
        df = frames[key]
        df = df[df["positive"] == 1].copy()
        for column in POOLED_FEATURES:
            if column not in df.columns:
                df[column] = np.nan
        df["disease_label"] = label
        parts.append(df[["patient_id", *POOLED_FEATURES, "disease_label"]])
    return pd.concat(parts, ignore_index=True)


def _model(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(n_estimators=100, random_state=seed)


def _score(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _holdout(X: pd.DataFrame, pooled: pd.DataFrame, seed: int):
    y = pooled["disease_label"].astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)


def missingness_only(pooled: pd.DataFrame, seed: int = SEED) -> dict[str, float]:
    """Train only on 'is this value missing?' (0/1). No measured value is used at all."""
    indicators = pooled[POOLED_FEATURES].isna().astype(int)
    X_train, X_test, y_train, y_test = _holdout(indicators, pooled, seed)
    model = _model(seed).fit(X_train, y_train)
    return _score(y_test, model.predict(X_test))


def pooled_all_features(pooled: pd.DataFrame, seed: int = SEED) -> dict[str, float]:
    """Original 'model 1': all pooled features, one random 80/20 split."""
    X_train, X_test, y_train, y_test = _holdout(pooled[POOLED_FEATURES], pooled, seed)
    model = _model(seed).fit(X_train, y_train)
    return _score(y_test, model.predict(X_test))


def pooled_symptoms_only(pooled: pd.DataFrame, seed: int = SEED) -> dict[str, float]:
    """Original 'stress test': symptoms only. Malaria has no symptoms (all NaN), so it is trivial."""
    X_train, X_test, y_train, y_test = _holdout(pooled[SYMPTOM_FEATURES], pooled, seed)
    model = _model(seed).fit(X_train, y_train)
    return _score(y_test, model.predict(X_test))


def dengue_vs_ebola_symptoms(pooled: pd.DataFrame, patient_wise: bool, seed: int = SEED) -> dict[str, float]:
    """Honest symptom comparison: only the two sources that really measured symptoms.

    ``patient_wise=False`` splits by row (repeated Ebola samples leak across folds),
    ``patient_wise=True`` keeps all rows of one patient in the same fold.
    """
    subset = pooled[pooled["disease_label"].isin([0, 2])].reset_index(drop=True)
    X = subset[SYMPTOM_FEATURES]
    y = (subset["disease_label"] == 2).astype(int)
    if patient_wise:
        folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        splits = folds.split(X, y, groups=subset["patient_id"])
    else:
        splits = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(X, y)

    y_pred = np.zeros(len(y), dtype=int)
    for train_idx, test_idx in splits:
        model = _model(seed).fit(X.iloc[train_idx], y.iloc[train_idx])
        y_pred[test_idx] = model.predict(X.iloc[test_idx])
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "f1_ebola": float(f1_score(y, y_pred)),
    }


def ebola_overlap_in_random_split(pooled: pd.DataFrame, seed: int = SEED) -> dict[str, int]:
    """How many Ebola test rows have an identical row or the same patient in the training set?"""
    X = pooled[POOLED_FEATURES]
    X_train, X_test, y_train, y_test = _holdout(X, pooled, seed)
    ebola_test = X_test[y_test == 2]
    ebola_train = X_train[y_train == 2]

    def keys(frame: pd.DataFrame) -> pd.Series:
        return frame.fillna(-9).round(3).astype(str).agg("|".join, axis=1)

    identical = int(keys(ebola_test).isin(set(keys(ebola_train))).sum())
    patients_train = set(pooled.loc[ebola_train.index, "patient_id"])
    same_patient = int(pooled.loc[ebola_test.index, "patient_id"].isin(patients_train).sum())
    return {
        "ebola_test_rows": int(len(ebola_test)),
        "identical_row_in_train": identical,
        "same_patient_in_train": same_patient,
    }
