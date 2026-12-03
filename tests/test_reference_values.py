"""Checks against known reference values on the real data (numbers cited in the README).

Counts and rounding shares are exact. Model-based numbers allow a tolerance because small
differences between XGBoost versions are expected.
"""

import pytest
from sklearn.metrics import roc_auc_score

from vhf_triage import audit, evaluation
from vhf_triage.config import TEST_FEATURES


def _auc_seed42(frame, key):
    data, _ = evaluation.complete_cases(frame, TEST_FEATURES[key])
    proba = evaluation.out_of_fold_probabilities(data, TEST_FEATURES[key])
    return roc_auc_score(data["positive"], proba)


def test_dengue_platelets_are_almost_never_rounded(frames):
    platelets = frames["dengue"]["platelets"].dropna()
    assert len(platelets) == 1018
    assert (platelets % 1000 == 0).mean() == pytest.approx(0.00098, abs=0.0002)


def test_malaria_platelets_are_often_rounded(frames):
    platelets = frames["malaria"]["platelets"].dropna()
    assert len(platelets) == 2190
    assert (platelets % 1000 == 0).mean() == pytest.approx(0.4146, abs=0.002)


@pytest.mark.parametrize("column", ["platelets", "wbc"])
def test_single_dengue_measurement_separates_almost_perfectly(frames, column):
    """The data-quality warning for the Dengue file (README, DATA.md): AUC 0.99 from one value."""
    sub = frames["dengue"][[column, "positive"]].dropna()
    auc = roc_auc_score(sub["positive"], sub[column])
    assert max(auc, 1 - auc) == pytest.approx(0.99, abs=0.005)


def test_malaria_has_no_such_single_measurement(frames):
    sub = frames["malaria"][["platelets", "positive"]].dropna()
    auc = roc_auc_score(sub["positive"], sub["platelets"])
    assert max(auc, 1 - auc) < 0.8


def test_dengue_cross_validated_auc(frames):
    assert _auc_seed42(frames["dengue"], "dengue") == pytest.approx(0.99, abs=0.01)


def test_malaria_cross_validated_auc(frames):
    assert _auc_seed42(frames["malaria"], "malaria") == pytest.approx(0.81, abs=0.02)


def test_ebola_cross_validated_auc(ebola_labs):
    assert _auc_seed42(ebola_labs, "ebola") == pytest.approx(0.92, abs=0.04)


def test_pooled_model_is_perfect_without_any_measured_value(frames):
    """The core finding: the missing-value pattern alone identifies the disease."""
    pooled = audit.pooled_positives(frames)
    assert len(pooled) == 1833
    assert audit.missingness_only(pooled)["accuracy"] >= 0.99


def test_pooled_all_features_reproduces_the_original_hundred_percent(frames):
    pooled = audit.pooled_positives(frames)
    assert audit.pooled_all_features(pooled)["accuracy"] >= 0.99


def test_symptoms_alone_do_not_separate_dengue_from_ebola_patient_wise(frames):
    pooled = audit.pooled_positives(frames)
    row_wise = audit.dengue_vs_ebola_symptoms(pooled, patient_wise=False)["balanced_accuracy"]
    patient_wise = audit.dengue_vs_ebola_symptoms(pooled, patient_wise=True)["balanced_accuracy"]
    assert patient_wise < 0.65
    assert row_wise > patient_wise


def test_random_split_shares_ebola_patients_between_train_and_test(frames):
    overlap = audit.ebola_overlap_in_random_split(audit.pooled_positives(frames))
    assert overlap["same_patient_in_train"] >= overlap["ebola_test_rows"] // 2
