"""Triage rule: three states, never a guess; a test that fails the criteria never excludes."""

import pytest

from vhf_triage.config import EXCLUSION_CRITERIA, TEST_FEATURES, UNVERIFIED_SOURCES
from vhf_triage.triage import (
    EXCLUDED,
    NOT_ASSESSABLE,
    NOT_EXCLUDED,
    DiseaseTest,
    TriageEngine,
    load_qualification,
    meets_criteria,
)

GOOD = {"sensitivity": 0.995, "specificity": 0.8}


def test_criteria_pass_when_all_are_met():
    ok, failed = meets_criteria(GOOD, positive_patients=EXCLUSION_CRITERIA["min_positive_patients"])
    assert ok and failed == []


@pytest.mark.parametrize(
    ("nested", "positives", "expected_fragment"),
    [
        ({"sensitivity": 0.98, "specificity": 0.8}, 500, "sensitivity"),
        ({"sensitivity": 0.995, "specificity": 0.3}, 500, "specificity"),
        (GOOD, 299, "positive patients"),
    ],
)
def test_each_criterion_alone_can_fail(nested, positives, expected_fragment):
    ok, failed = meets_criteria(nested, positives)
    assert not ok
    assert any(expected_fragment in message for message in failed)


def _dengue_test(synthetic, qualified):
    # Separation 4 in every feature: positives around +4, negatives around 0.
    frame = synthetic(TEST_FEATURES["dengue"], n=400, separation=4.0)
    return DiseaseTest("dengue", frame, qualified=qualified, reason="test reason")


def _measurements(value):
    return dict.fromkeys(TEST_FEATURES["dengue"], value)


def test_missing_measurement_is_not_assessable_and_never_imputed(synthetic):
    test = _dengue_test(synthetic, qualified=True)
    values = _measurements(0.0)
    values["platelets"] = None
    result = test.assess(values)
    assert result.status == NOT_ASSESSABLE
    assert result.probability is None
    assert "platelets" in result.reason


def test_nan_counts_as_missing(synthetic):
    test = _dengue_test(synthetic, qualified=True)
    values = _measurements(0.0)
    values["wbc"] = float("nan")
    assert test.assess(values).status == NOT_ASSESSABLE


def test_unspecified_measurements_are_not_assessable(synthetic):
    test = _dengue_test(synthetic, qualified=True)
    assert test.assess({}).status == NOT_ASSESSABLE


def test_qualified_test_excludes_a_clear_negative(synthetic):
    test = _dengue_test(synthetic, qualified=True)
    assert test.assess(_measurements(-1.0)).status == EXCLUDED


def test_qualified_test_does_not_exclude_a_clear_positive(synthetic):
    test = _dengue_test(synthetic, qualified=True)
    assert test.assess(_measurements(5.0)).status == NOT_EXCLUDED


def test_unqualified_test_never_excludes(synthetic):
    """Even a textbook negative stays 'not excluded' when the test fails the criteria."""
    test = _dengue_test(synthetic, qualified=False)
    result = test.assess(_measurements(-1.0))
    assert result.status == NOT_EXCLUDED
    assert "cannot exclude" in result.reason
    assert result.probability is not None


def test_engine_reports_every_disease(synthetic):
    frames = {key: synthetic(features, n=300, separation=3.0) for key, features in TEST_FEATURES.items()}
    qualification = {key: {"qualified": False, "reason": "not qualified"} for key in TEST_FEATURES}
    engine = TriageEngine(frames, qualification)
    results = engine.assess({})
    assert set(results) == set(TEST_FEATURES)
    assert all(r.status == NOT_ASSESSABLE for r in results.values())


def test_published_qualification_respects_the_rules():
    """The committed result file must agree with the criteria in config.py."""
    qualification = load_qualification()
    assert set(qualification) == set(TEST_FEATURES)
    for key, entry in qualification.items():
        if entry["positive_patients"] < EXCLUSION_CRITERIA["min_positive_patients"]:
            assert not entry["qualified"], f"{key} qualified with too few positive patients"
        if key in UNVERIFIED_SOURCES:
            assert not entry["qualified"], f"{key} is an unverified source and must not exclude"
            assert entry["reason"] == UNVERIFIED_SOURCES[key]
