"""Loading rules: no guessing, no imputation, known sizes of the real sources."""

import hashlib

import numpy as np
import pandas as pd

from vhf_triage.config import BURKINA_FILE, PLAUSIBLE_RANGE, TEST_FEATURES
from vhf_triage.data import apply_plausibility, load_burkina_malaria, load_ebola_labs, to_binary


def test_to_binary_maps_known_values_and_never_guesses():
    result = to_binary(pd.Series(["Yes", "no", "Male", "F", "maybe", None]))
    assert result.iloc[:4].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert result.iloc[4:].isna().all()


def test_dengue_and_malaria_sizes(frames):
    assert len(frames["dengue"]) == 1018
    assert int(frames["dengue"]["positive"].sum()) == 697
    assert len(frames["malaria"]) == 2190
    assert int(frames["malaria"]["positive"].sum()) == 1068


def test_negatives_are_kept(frames):
    """A per-disease exclusion test needs negatives; they must not be dropped at load time."""
    for key in ("dengue", "malaria"):
        assert (frames[key]["positive"] == 0).sum() > 300


def test_each_row_is_one_patient_in_dengue_and_malaria(frames):
    for key in ("dengue", "malaria"):
        assert frames[key]["patient_id"].is_unique


def test_pooled_class_sizes_of_the_original_project(frames):
    """1,833 patients = 697 Dengue + 1,068 Malaria + 68 Ebola (positive rows of the symptom file)."""
    ebola_positive = int(frames["ebola"]["positive"].sum())
    total = 697 + 1068 + ebola_positive
    assert ebola_positive == 68
    assert total == 1833


def test_plausibility_turns_entry_errors_into_missing_not_into_guesses():
    assert "k" in PLAUSIBLE_RANGE
    frame = pd.DataFrame({"k": [4.1, 109.0, np.nan], "na": [140.0, 141.0, 139.0]})
    cleaned, n_bad = apply_plausibility(frame)
    assert n_bad == 1
    assert cleaned["k"].iloc[0] == 4.1
    assert np.isnan(cleaned["k"].iloc[1])
    assert cleaned["na"].tolist() == [140.0, 141.0, 139.0]
    assert frame["k"].iloc[1] == 109.0  # the input is not modified


def test_ebola_lab_cohort_after_complete_cases(ebola_labs):
    complete = ebola_labs.dropna(subset=TEST_FEATURES["ebola"])
    per_patient = complete.groupby("patient_id")["positive"].max()
    assert len(complete) == 104
    assert len(per_patient) == 78
    assert int(per_patient.sum()) == 48
    assert int((per_patient == 0).sum()) == 30


def test_ebola_first_sample_only_is_one_row_per_patient():
    first = load_ebola_labs(first_sample_only=True)
    assert first["patient_id"].is_unique


def test_ebola_conflicting_patients_are_only_kept_on_request(ebola_labs):
    with_conflicts = load_ebola_labs(keep_conflicts=True)
    assert with_conflicts["patient_id"].nunique() > ebola_labs["patient_id"].nunique()


def test_burkina_file_is_the_documented_one():
    """DATA.md documents this md5 of the Dryad/Zenodo file."""
    digest = hashlib.md5(BURKINA_FILE.read_bytes()).hexdigest()  # noqa: S324 - integrity check only
    assert digest == "9931072261f3666527db8421cbaca9f9"


def test_burkina_labels():
    microscopy = load_burkina_malaria("microscopy")
    assert len(microscopy) == 914
    assert int(microscopy["positive"].sum()) == 244
    pcr = load_burkina_malaria("pcr")
    assert len(pcr) == 906
    assert int(pcr["positive"].sum()) == 400
