"""Evaluation rules: complete cases, patient-wise folds, honest thresholds."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from vhf_triage import evaluation

FEATURES = ["a", "b", "c"]


def test_complete_cases_removes_rows_with_missing_values_and_counts_them():
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, np.nan], "positive": [1, 0, 1]})
    kept, removed = evaluation.complete_cases(frame, ["a", "b"])
    assert removed == 2
    assert len(kept) == 1
    assert kept["a"].iloc[0] == 1.0


def test_confusion_summary_known_counts():
    result = evaluation.confusion_summary([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], threshold=0.5)
    assert (result["tp"], result["fn"], result["fp"], result["tn"]) == (1, 1, 1, 1)
    assert result["sensitivity"] == 0.5
    assert result["specificity"] == 0.5


def test_threshold_reaches_the_target_sensitivity():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    proba = np.clip(0.3 * y + rng.uniform(0, 0.7, 500), 0, 1)
    for target in (0.9, 0.95, 0.99):
        threshold = evaluation.threshold_for_sensitivity(y, proba, target)
        sensitivity = ((proba >= threshold) & (y == 1)).sum() / (y == 1).sum()
        assert sensitivity >= target


def test_out_of_fold_is_patient_wise(synthetic):
    """Each patient has several rows with a patient-specific constant and a random label.

    A row-wise split could memorise the constant (AUC near 1). Patient-wise folds cannot, because
    the test patients are never in training, so the AUC stays near chance.
    """
    rng = np.random.default_rng(3)
    n_patients, rows = 100, 8
    patient_value = rng.normal(size=n_patients)
    label = rng.integers(0, 2, n_patients)
    frame = pd.DataFrame(
        {
            "patient_id": np.repeat([f"p{i}" for i in range(n_patients)], rows),
            "a": np.repeat(patient_value, rows),
            "positive": np.repeat(label, rows),
        }
    )
    proba = evaluation.out_of_fold_probabilities(frame, ["a"])
    assert roc_auc_score(frame["positive"], proba) < 0.7


def test_out_of_fold_finds_a_real_signal(synthetic):
    frame = synthetic(FEATURES, n=400, separation=2.0)
    proba = evaluation.out_of_fold_probabilities(frame, FEATURES)
    assert roc_auc_score(frame["positive"], proba) > 0.95


def test_nested_exclusion_on_separable_data(synthetic):
    frame = synthetic(FEATURES, n=600, separation=4.0)
    result = evaluation.nested_exclusion_evaluation(frame, FEATURES)
    assert result["sensitivity"] >= 0.95
    assert result["specificity"] > 0.5


def test_nested_exclusion_cannot_exclude_noise(synthetic):
    """No signal: a 99 % sensitivity threshold leaves almost no negative excluded."""
    frame = synthetic(FEATURES, n=600, separation=0.0)
    result = evaluation.nested_exclusion_evaluation(frame, FEATURES)
    assert result["specificity"] < 0.5


def test_nested_exclusion_counts_are_consistent(synthetic):
    frame = synthetic(FEATURES, n=300, separation=1.0)
    result = evaluation.nested_exclusion_evaluation(frame, FEATURES)
    positives = int(frame["positive"].sum())
    assert result["sensitivity"] == pytest.approx(1 - result["overlooked_cases"] / positives)
    assert len(result["fold_thresholds"]) == 5


def test_evaluate_disease_reports_removed_rows(synthetic):
    frame = synthetic(FEATURES, n=200, separation=2.0)
    frame.loc[:9, "a"] = np.nan
    result = evaluation.evaluate_disease(frame, FEATURES)
    assert result["rows_removed_incomplete"] == 10
    assert result["rows"] == 190
