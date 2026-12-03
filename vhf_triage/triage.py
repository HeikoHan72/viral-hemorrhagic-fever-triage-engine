"""Triage rule: for each disease one of three states, never a guess.

States per disease:
* ``excluded``      - the disease test is qualified (see ``EXCLUSION_CRITERIA``) AND the predicted
                      probability is below the decision threshold;
* ``not excluded``  - the test could not rule the disease out (probability above the threshold, or
                      the test does not meet the exclusion criteria, so it never excludes);
* ``not assessable`` - at least one measurement the test needs is missing. Nothing is imputed.

The result is a statement about exclusion, not a diagnosis.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd
import xgboost as xgb

from vhf_triage import evaluation
from vhf_triage.config import (
    EXCLUSION_CRITERIA,
    MODEL_PARAMS,
    RESULTS,
    SEED,
    SOURCES,
    TEST_FEATURES,
    THRESHOLD_TARGET_SENSITIVITY,
)

EXCLUDED = "excluded"
NOT_EXCLUDED = "not excluded"
NOT_ASSESSABLE = "not assessable"

CRITERIA_FILE = RESULTS / "04_exclusion_criteria.json"


def meets_criteria(nested: Mapping[str, float], positive_patients: int) -> tuple[bool, list[str]]:
    """Check one disease against ``EXCLUSION_CRITERIA``. Returns (qualified, list of failed criteria)."""
    failed = []
    if nested["sensitivity"] < EXCLUSION_CRITERIA["min_sensitivity"]:
        failed.append(f"sensitivity {nested['sensitivity']:.3f} < {EXCLUSION_CRITERIA['min_sensitivity']}")
    if nested["specificity"] < EXCLUSION_CRITERIA["min_specificity"]:
        failed.append(f"specificity {nested['specificity']:.3f} < {EXCLUSION_CRITERIA['min_specificity']}")
    if positive_patients < EXCLUSION_CRITERIA["min_positive_patients"]:
        failed.append(
            f"positive patients {positive_patients} < {EXCLUSION_CRITERIA['min_positive_patients']}"
        )
    return (not failed), failed


@dataclass(frozen=True)
class Assessment:
    """Result for one disease."""

    disease: str
    status: str
    probability: float | None
    reason: str


class DiseaseTest:
    """One trained per-disease test with its decision threshold and exclusion qualification."""

    def __init__(
        self,
        key: str,
        frame: pd.DataFrame,
        qualified: bool,
        reason: str,
        threshold_target: float = THRESHOLD_TARGET_SENSITIVITY,
    ):
        self.key = key
        self.threshold_target = threshold_target
        self.features = TEST_FEATURES[key]
        self.qualified = qualified
        self.qualification_reason = reason
        data = frame[frame[self.features].notna().all(axis=1)].reset_index(drop=True)
        y = data["positive"].astype(int)
        proba = evaluation.out_of_fold_probabilities(data, self.features, SEED)
        self.threshold = evaluation.threshold_for_sensitivity(y, proba, threshold_target)
        self.model = xgb.XGBClassifier(random_state=SEED, **MODEL_PARAMS)
        self.model.fit(data[self.features], y)

    def assess(self, measurements: Mapping[str, float | None]) -> Assessment:
        name = SOURCES[self.key].display_name
        values = {f: measurements.get(f) for f in self.features}
        missing = [f for f, v in values.items() if v is None or (isinstance(v, float) and math.isnan(v))]
        if missing:
            return Assessment(name, NOT_ASSESSABLE, None, "missing: " + ", ".join(missing))
        proba = float(self.model.predict_proba(pd.DataFrame([values])[self.features])[:, 1][0])
        if not self.qualified:
            return Assessment(name, NOT_EXCLUDED, proba, "test cannot exclude: " + self.qualification_reason)
        if proba < self.threshold:
            return Assessment(
                name,
                EXCLUDED,
                proba,
                f"probability below the {self.threshold_target:.1%} sensitivity threshold",
            )
        return Assessment(name, NOT_EXCLUDED, proba, "probability at or above the threshold")


class TriageEngine:
    """The three per-disease tests together."""

    def __init__(self, frames: Mapping[str, pd.DataFrame], qualification: Mapping[str, dict]):
        self.tests = {
            key: DiseaseTest(
                key,
                frames[key],
                qualification[key]["qualified"],
                qualification[key]["reason"],
                qualification[key].get("threshold_target", THRESHOLD_TARGET_SENSITIVITY),
            )
            for key in TEST_FEATURES
        }

    def assess(self, measurements: Mapping[str, float | None]) -> dict[str, Assessment]:
        """Assess every disease from the measurements given (harmonised names, sex: male=1, female=0)."""
        return {key: test.assess(measurements) for key, test in self.tests.items()}


def load_qualification() -> dict[str, dict]:
    """Qualification per disease as written by ``scripts/04_triage_regel.py``."""
    if not CRITERIA_FILE.exists():
        raise FileNotFoundError(f"{CRITERIA_FILE} not found - run scripts/04_triage_regel.py first")
    return json.loads(CRITERIA_FILE.read_text(encoding="utf-8"))["diseases"]
