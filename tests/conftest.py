"""Shared fixtures: real data (loaded once) and a small synthetic generator."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vhf_triage.data import load_all, load_ebola_labs  # noqa: E402


@pytest.fixture(scope="session")
def frames():
    """The three raw sources, harmonised (Dengue, Malaria, Ebola symptom file)."""
    return load_all()


@pytest.fixture(scope="session")
def ebola_labs():
    """Ebola laboratory table (Kenema), as used by the Ebola test."""
    return load_ebola_labs()


def make_frame(features, n=300, separation=3.0, seed=0, rows_per_patient=1):
    """Synthetic data: every feature is shifted by ``separation`` for positives (0 = pure noise)."""
    rng = np.random.default_rng(seed)
    n_patients = n // rows_per_patient
    label = rng.integers(0, 2, n_patients)
    patient = np.repeat(np.arange(n_patients), rows_per_patient)
    y = np.repeat(label, rows_per_patient)
    data = {"patient_id": [f"p{i}" for i in patient], "positive": y}
    for feature in features:
        data[feature] = rng.normal(size=len(y)) + separation * y
    return pd.DataFrame(data)


@pytest.fixture
def synthetic():
    return make_frame
