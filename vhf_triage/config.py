"""Central configuration: paths, random seed and the description of each data source.

Design rule of this project: every disease is tested on its own, using only the
measurements that were actually taken in its own data source. Missing values are
never imputed and never used as a feature (see the leakage audit).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"

# --- Reproducibility ---------------------------------------------------------
SEED = 42
N_SPLITS = 5


@dataclass(frozen=True)
class DiseaseSource:
    """Describes one raw data source and how its columns map to harmonised names."""

    key: str
    display_name: str
    raw_file: str
    result_column: str
    positive_value: str  # compared case-insensitively after stripping
    columns: dict[str, str] = field(default_factory=dict)  # harmonised name -> raw column
    patient_id_column: str | None = None  # set if one patient has several rows

    @property
    def path(self) -> Path:
        return DATA_RAW / self.raw_file


DENGUE = DiseaseSource(
    key="dengue",
    display_name="Dengue",
    raw_file="dengue_data.csv",
    result_column="Outcome",
    positive_value="positive",
    columns={
        "age": "Age",
        "sex": "Gender",
        "fever": "Fever",
        "vomiting": "Vomiting",
        "headache": "Headache",
        "platelets": "Platelet Count",
        "wbc": "WBC",
    },
)

MALARIA = DiseaseSource(
    key="malaria",
    display_name="Malaria",
    raw_file="malaria_data.csv",
    result_column="Result",
    positive_value="positive",
    columns={
        "age": "Age",
        "sex": "Sex",
        "hemoglobin": "Hemoglobin(Hb%)",
        "wbc": "Total WBC count(/cumm)",
        "neutrophils": "Neutrophils",
        "lymphocytes": "Lymphocytes",
        "eosinophils": "Total Cir.Eosinophils",
        "hematocrit": "HTC/PCV(%)",
        "mch": "MCH(pg)",
        "mchc": "MCHC(g/dl)",
        "rdw": "RDW-CV(%)",
        "platelets": "Platelet Count",
    },
)

EBOLA = DiseaseSource(
    key="ebola",
    display_name="Ebola",
    raw_file="ebola_data.csv",
    result_column="EbolaResult",
    positive_value="positive",
    columns={
        "age": "Age",
        "sex": "Sex",
        "fever": "Fever_cn",
        "vomiting": "Vomit_cn",
        "headache": "Headache_cn",
        "ast": "AST",
        "alt": "ALT",
        "na": "Na",
        "k": "K",
    },
    patient_id_column="GID",
)

SOURCES: dict[str, DiseaseSource] = {s.key: s for s in (DENGUE, MALARIA, EBOLA)}

# --- Ebola laboratory cohort (Kenema release, see DATA.md) ---------------------
# The 112-row symptom file above only contains Ebola-positive patients, so it cannot serve as
# an exclusion test. The release also holds Ebola-negative patients with Piccolo laboratory
# values; the Ebola test is built from those files instead.
EBOLA_KENEMA_DIR = DATA_RAW / "ebola_kenema"
EBOLA_DEMOGRAPHICS = EBOLA_KENEMA_DIR / "DemographicsFromSim_schieffelin.csv"
EBOLA_PCR = EBOLA_KENEMA_DIR / "MasterDataListandEBOVResults.csv"
EBOLA_LAB = EBOLA_KENEMA_DIR / "FinalPiccoloData_schieffelin-FinalSummary1.csv"

# Values outside these limits are treated as entry errors and become NaN ("not assessable"),
# never corrected by guessing. Limits are far outside human physiology / the analyser range.
PLAUSIBLE_RANGE: dict[str, tuple[float, float]] = {
    "na": (100.0, 175.0),  # mmol/L; analyser range 110-170
    "k": (1.0, 12.0),  # mmol/L; analyser range 1.5-8.5
}

# --- Per-disease test: which measurements decide the test --------------------
# Fixed in advance from the measurement each disease is assessed by (blood count for
# Dengue and Malaria, liver values and electrolytes for Ebola). Not tuned on results.
TEST_FEATURES: dict[str, list[str]] = {
    "dengue": ["age", "sex", "platelets", "wbc"],
    "malaria": [
        "age",
        "sex",
        "hemoglobin",
        "wbc",
        "neutrophils",
        "lymphocytes",
        "eosinophils",
        "hematocrit",
        "mch",
        "mchc",
        "rdw",
        "platelets",
    ],
    # liver panel (post hoc, see EBOLA_PRESPECIFIED_FEATURES): AST, ALT, alkaline phosphatase,
    # total bilirubin, albumin, total protein
    "ebola": ["age", "sex", "ast", "alt", "alkphos", "tbili", "alb", "tp"],
}

# Ebola feature set fixed BEFORE the first evaluation (AST, ALT, sodium, potassium). Kept as the
# pre-specified result. The liver panel above was adopted after four candidate sets had been
# compared, so it is reported as a post hoc choice (see README).
EBOLA_PRESPECIFIED_FEATURES: list[str] = ["age", "sex", "ast", "alt", "na", "k"]

# Categorical colours per disease, validated for colour-vision deficiency (light surface).
DISEASE_COLORS: dict[str, str] = {"dengue": "#3b6ea5", "malaria": "#c08a2b", "ebola": "#7a6bb0"}

# Model and evaluation settings (fixed, not tuned)
MODEL_PARAMS = {"n_estimators": 100, "max_depth": 3}
EVAL_SEEDS = (42, 43, 44, 45, 46)

# --- Exclusion criteria (fixed before the evaluation, see scripts/04_triage_regel.py) ---------
# A disease may only be reported as "excluded" if its test meets ALL of these, measured with a
# nested patient-wise cross-validation (the decision threshold is chosen without seeing the test
# patients). Otherwise the test never excludes: the result is "not excluded".
EXCLUSION_CRITERIA = {
    "min_sensitivity": 0.99,  # at most 1 in 100 true cases may be overlooked
    "min_specificity": 0.50,  # otherwise the test excludes too few patients to be useful
    "min_positive_patients": 300,  # fewer cases cannot support a 99 % claim (0 misses need 299)
}
THRESHOLD_TARGET_SENSITIVITY = 0.99
# Data sources that could not be verified as real clinical data (see DATA.md, "Dengue data quality").
# A test built on such a source NEVER excludes, however good its cross-validated numbers are:
# a statistic computed on unverifiable data cannot support an exclusion claim.
UNVERIFIED_SOURCES: dict[str, str] = {
    "dengue": (
        "data source could not be verified as real clinical data (non-rounded counts, near-perfect "
        "separation by single measurements, no documented reference test)"
    ),
}
# Safety margin for the decision threshold. Chosen AFTER the 99 % result was known (Dengue missed the
# criterion narrowly because the threshold estimate is noisy), hence reported as post hoc.
POST_HOC_THRESHOLD_TARGET = 0.995

# --- Second, independent malaria cohort (Burkina Faso, see DATA.md) --------------------------
# Used as its OWN test, not as validation of the Bangladesh model: the populations differ strongly
# (children, anaemia) and the units in the data legend do not match the values.
BURKINA_FILE = DATA_RAW / "IMS_DRYAD-2.xlsx"
BURKINA_FEATURES = [
    "age_group",
    "hemoglobin",
    "wbc",
    "platelets",
    "neutrophils",
    "lymphocytes",
    "eosinophils",
]
