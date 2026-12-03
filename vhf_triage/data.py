"""Loading and harmonising the three raw data sources.

Rules (clinical safety):
* no imputation, no smoothing: a value that was not measured stays NaN;
* the test result is kept as its own column (``positive``), negatives are NOT discarded,
  because a per-disease exclusion test needs both positive and negative cases.
"""

from __future__ import annotations

import pandas as pd

from vhf_triage.config import (
    BURKINA_FILE,
    EBOLA_DEMOGRAPHICS,
    EBOLA_LAB,
    EBOLA_PCR,
    PLAUSIBLE_RANGE,
    SOURCES,
    DiseaseSource,
)

_BINARY_MAP = {
    "yes": 1.0,
    "no": 0.0,
    "true": 1.0,
    "false": 0.0,
    "1": 1.0,
    "0": 0.0,
    "1.0": 1.0,
    "0.0": 0.0,
    "male": 1.0,
    "m": 1.0,
    "female": 0.0,
    "f": 0.0,
}

BINARY_COLUMNS = ("sex", "fever", "vomiting", "headache")


def to_binary(series: pd.Series) -> pd.Series:
    """Map text/boolean values to 1.0 / 0.0; anything unknown becomes NaN (never guessed)."""
    return series.astype(str).str.lower().str.strip().map(_BINARY_MAP)


def load_source(source: DiseaseSource) -> pd.DataFrame:
    """Return one source with harmonised column names.

    Columns: ``patient_id``, the harmonised feature columns of the source, and ``positive``
    (1 = test positive, 0 = test negative). Rows keep their original order.
    """
    raw = pd.read_csv(source.path)
    out = pd.DataFrame(index=raw.index)

    if source.patient_id_column:
        out["patient_id"] = raw[source.patient_id_column].astype(str)
    else:
        out["patient_id"] = [f"{source.key}-{i}" for i in raw.index]

    for name, raw_column in source.columns.items():
        if name in BINARY_COLUMNS:
            out[name] = to_binary(raw[raw_column])
        else:
            out[name] = pd.to_numeric(raw[raw_column], errors="coerce")

    result = raw[source.result_column].astype(str).str.lower().str.strip()
    out["positive"] = (result == source.positive_value).astype(int)
    return out


def load_all() -> dict[str, pd.DataFrame]:
    """Load every configured source, keyed by disease key."""
    return {key: load_source(source) for key, source in SOURCES.items()}


def apply_plausibility(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Set values outside ``PLAUSIBLE_RANGE`` to NaN (entry errors). Returns (frame, count).

    The value is not corrected: a row with such a value becomes "not assessable".
    """
    out = frame.copy()
    n_bad = 0
    for column, (low, high) in PLAUSIBLE_RANGE.items():
        if column in out:
            bad = out[column].notna() & ~out[column].between(low, high)
            n_bad += int(bad.sum())
            out.loc[bad, column] = float("nan")
    return out, n_bad


def build_ebola_lab_table() -> pd.DataFrame:
    """All laboratory samples of the Kenema release with label information, nothing dropped.

    Columns: ``patient_id``, ``series``, ``date``, age, sex, na, k, alt, ast, alkphos, tbili, alb, tp,
    ``positive`` (patient status ``Ebola_dem``), ``has_label`` (patient found in the demographics file) and
    ``label_conflict`` (status contradicts the PCR samples of that patient: status positive but
    no positive sample, or status negative but at least one positive sample).
    """
    dem = pd.read_csv(EBOLA_DEMOGRAPHICS).set_index("GID")
    pcr = pd.read_csv(EBOLA_PCR)
    lab = pd.read_csv(EBOLA_LAB)

    sample_pos = pcr["EbolaResult"].map({"Positive": 1.0, "Negative": 0.0})
    any_positive_sample = sample_pos.groupby(pcr["GID"]).max()

    status = dem["Ebola_dem"].str.lower().str.strip()
    has_sample = status.index.map(any_positive_sample.notna()).to_numpy()
    pcr_positive = status.index.map(any_positive_sample).to_numpy() == 1.0
    positive_without_pcr = (status == "positive") & ~pcr_positive
    negative_with_pcr = (status == "negative") & pcr_positive
    conflict = has_sample & (positive_without_pcr | negative_with_pcr)
    patient_conflict = pd.Series(conflict, index=dem.index)

    out = pd.DataFrame(index=lab.index)
    out["patient_id"] = lab["GID"].astype(str)
    out["series"] = lab["Series_pic"]
    out["date"] = lab["DateCollected"]
    out["age"] = pd.to_numeric(lab["GID"].map(dem["Age"]), errors="coerce")
    out["sex"] = to_binary(lab["GID"].map(dem["Sex"]))
    lab_columns = {
        "na": "Na",
        "k": "K",
        "alt": "ALT",
        "ast": "AST",
        "alkphos": "AlkPhos",
        "tbili": "Tbili",
        "alb": "Alb",
        "tp": "TP",
    }
    for name, raw_column in lab_columns.items():
        out[name] = pd.to_numeric(lab[raw_column], errors="coerce")
    out["has_label"] = lab["GID"].isin(dem.index)
    out["positive"] = (lab["GID"].map(status) == "positive").astype(int)
    out["label_conflict"] = lab["GID"].map(patient_conflict).fillna(False).astype(bool)
    return out


def load_ebola_labs(keep_conflicts: bool = False, first_sample_only: bool = False) -> pd.DataFrame:
    """Ebola test table: laboratory samples with a patient label.

    * patients without a label (not in the demographics file) are dropped;
    * patients whose label contradicts their PCR samples are dropped unless ``keep_conflicts``;
    * implausible values become NaN (see ``apply_plausibility``);
    * ``first_sample_only`` keeps the earliest sample per patient (one row per patient).
    """
    table = build_ebola_lab_table()
    table = table[table["has_label"]]
    if not keep_conflicts:
        table = table[~table["label_conflict"]]
    table, _ = apply_plausibility(table)
    table = table.sort_values(["patient_id", "date", "series"], kind="stable")
    if first_sample_only:
        table = table.drop_duplicates("patient_id", keep="first")
    return table.drop(columns=["has_label", "label_conflict", "series", "date"]).reset_index(drop=True)


def load_burkina_malaria(reference: str = "microscopy") -> pd.DataFrame:
    """Burkina Faso febrile-illness cohort (Dryad/Zenodo, CC0) with a malaria label.

    ``reference``:
    * ``"microscopy"`` - positive if the thick smear showed parasites (primary label);
    * ``"pcr"``        - positive if the malaria PCR found parasites; rows without PCR result are dropped.

    One row is one enrolled patient. Values keep the units of the file (not converted): the test
    is trained and evaluated inside this cohort only. The sex column is not used because its coding
    in the file (1/2) contradicts the legend (0/1).
    """
    raw = pd.read_excel(BURKINA_FILE, sheet_name="Data")
    out = pd.DataFrame(index=raw.index)
    out["patient_id"] = [f"burkina-{i}" for i in raw.index]
    out["age_group"] = pd.to_numeric(raw["Age_category"], errors="coerce")
    out["hemoglobin"] = pd.to_numeric(raw["HGB"], errors="coerce")
    out["wbc"] = pd.to_numeric(raw["WBC"], errors="coerce")
    out["platelets"] = pd.to_numeric(raw["PLT"], errors="coerce")
    out["neutrophils"] = pd.to_numeric(raw["NEUT_P"], errors="coerce")
    out["lymphocytes"] = pd.to_numeric(raw["LYMP_P"], errors="coerce")
    out["eosinophils"] = pd.to_numeric(raw["EOSI_A"], errors="coerce")
    if reference == "microscopy":
        out["positive"] = (raw["malaria_thick_smear"] == 1).astype(int)
        return out
    if reference == "pcr":
        parasites = pd.to_numeric(raw["Parasites_uL_PCR"], errors="coerce")
        out["positive"] = (parasites > 0).astype(int)
        return out[parasites.notna()].reset_index(drop=True)
    raise ValueError("reference must be 'microscopy' or 'pcr'")
