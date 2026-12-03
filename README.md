# Viral Hemorrhagic Fever Triage Engine

![Viral Hemorrhagic Fever Triage Engine](docs/Stimmungsbild_Ebola.png)

[![CI](https://github.com/HeikoHan72/viral-hemorrhagic-fever-triage-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/HeikoHan72/viral-hemorrhagic-fever-triage-engine/actions/workflows/ci.yml)

Triage support for viral hemorrhagic fever (Dengue, Malaria, Ebola) from routine clinical and
laboratory values - and an audit of why the original course project reached 100 % accuracy.

This repository has two parts:

* **Part A - original project (`pipeline/`)**: the course project rebuilt step by step with its
  original code, plots, dashboard and documentation. Its headline numbers (100 % / 97 %) are
  reproduced exactly.
* **Part B - corrected analysis (`vhf_triage/`, `scripts/`)**: shows where those numbers come from,
  tests every disease separately, and states what the available public data can and cannot support.

## Conclusion

The original goal - reliably **excluding** a disease from routine values - is **not reachable with
the public data available for this project**.

* The 100 % of the original three-class model is **source leakage**, not clinical signal. The three
  data sources measure different things, so *which values are missing* identifies the disease
  (Malaria has no symptoms, Ebola has no blood count, only Ebola has liver values).
* Tested honestly - positive against negative inside one source, patient-wise cross-validation, no
  imputation - none of the three diseases meets the exclusion criteria fixed in advance.
* The Dengue file shows signs of not being real clinical data and is therefore **not allowed to
  exclude** at all.

What remains useful is the method: a pipeline that reports what the data supports, marks missing
input as "not assessable" instead of guessing, and does not smooth results.

## Results (Part B)

All numbers are produced by the scripts in `scripts/` and stored in `results/`.

### 1. Leakage audit (`scripts/02_leakage_audit.py`)

Pooled table of the original project: positive cases of all three sources, 1,833 patients,
XGBoost, one random 80/20 split.

| Model | Accuracy | Balanced accuracy |
|---|---|---|
| Only "is this value missing?" (no measured value used) | 1.00 | 1.00 |
| All features (original model 1) | 1.00 | 1.00 |
| Symptoms only (original stress test) | 0.97 | 0.87 |

Dengue vs Ebola on symptoms alone, the only two sources that measured symptoms:

| Split | Balanced accuracy |
|---|---|
| Random by row | 0.82 |
| Patient-wise | 0.52 (chance level) |

In the random split, 11 of the 14 Ebola test rows come from a patient who is also in the training
set, and 7 have an identical row there. Ebola patients contribute several samples.

### 2. Per-disease tests (`scripts/03_einzeltests.py`, `scripts/05_malaria_burkina.py`)

Positive against negative inside one source. Complete cases only (a missing required value means
"not assessable"), patient-wise 5-fold cross-validation, XGBoost (`n_estimators=100`,
`max_depth=3`), five seeds (42-46).

| Test | Patients (pos / neg) | AUC (mean of 5 seeds) |
|---|---|---|
| Dengue, Bangladesh (source not verified, see below) | 1,018 (697 / 321) | 0.990 +/- 0.001 |
| Malaria, Bangladesh | 2,190 (1,068 / 1,122) | 0.811 +/- 0.004 |
| Ebola, Kenema, liver panel (**post hoc** feature set) | 78 (48 / 30) | 0.932 +/- 0.011 |
| Ebola, Kenema, feature set fixed before evaluation | 76 | 0.853 +/- 0.018 |
| Malaria, Burkina Faso, microscopy label | 912 (243 / 669) | 0.774 +/- 0.003 |
| Malaria, Burkina Faso, PCR label | 904 (399 / 505) | 0.682 +/- 0.010 |

The Burkina Faso cohort is an independent malaria test, **not** a validation of the Bangladesh
model: age structure, units and available features differ (see `DATA.md`).

### 3. Exclusion criteria (`scripts/04_triage_regel.py`)

A test may report "excluded" only if it meets all criteria, fixed before the evaluation and checked
on nested out-of-fold thresholds in the worst of five seeds:

* sensitivity >= 0.99 (at most 1 in 100 positives is excluded),
* specificity >= 0.50 (it must exclude at least half of the negatives to be of any use),
* at least 300 positive patients.

| Disease | Worst sensitivity | Worst specificity | Positive patients | Result |
|---|---|---|---|---|
| Dengue | 0.984 | 0.978 | 697 | fails sensitivity; additionally barred (unverified source) |
| Malaria | 0.988 | 0.323 | 1,068 | fails sensitivity and specificity |
| Ebola | 0.959 | 0.200 | 48 | fails all three |

For Dengue, a threshold on a 99.5 % sensitivity target (chosen after seeing the results, therefore
reported as post hoc) would pass numerically (sensitivity 0.994, specificity 0.710). It is not used,
for the reason below.

### 4. Why Dengue is not allowed to exclude (`scripts/06_dengue_datenqualitaet.py`)

| Measurement | Dengue file | Malaria file |
|---|---|---|
| Platelet counts that are multiples of 1,000 | 0.1 % (n = 1,018) | 41.5 % (n = 2,190) |
| Strongest single feature (AUC) | white cell count 0.993, platelets 0.991 | platelets 0.728 |

Laboratory counts are usually rounded, and a single blood value rarely separates an infection from
other febrile illness almost perfectly. This does not prove the file is synthetic, but together with
the missing documentation of the reference test it does not support an exclusion claim. The Dengue
AUC of 0.99 is a statement about this file, not about patients. Details in `DATA.md`.

## Part A - original project (`pipeline/`)

The three original scripts, the original plots and the dashboard, with file paths adapted. The one
exception is the risk block at the start of script 03, described below:

| Script | Purpose |
|---|---|
| `pipeline/01_data_preparation.py` | Merges the raw sources into `triage_master_training.csv` (1,833 patients) |
| `pipeline/02_EDA - Modeling.py` | Exploratory plots and the three-class XGBoost model (the 100 % / 97 %) |
| `pipeline/03_Interactive_Dashboard_and_Risk_Analysis.py` | Risk rule and interactive Dash dashboard |

Risk rule (Block 0 of script 03): for Dengue and Malaria, platelets <= 140,000 are "Potential Risk
(Gray Area)", otherwise "Low Signal / Borderline"; for Ebola, AST > 200 is "Precise Diagnosis",
AST >= 40 "Potential Risk", otherwise "Low Signal". Missing values give "Insufficient Data".
The original code for this step was not available. The block was **newly written and reconstructed
from the original output file** `triage_master_with_risk.csv`, and it reproduces all 1,833 labels of
that file. The lower AST limit is not determined by those labels (the original file only shows
"Low Signal" up to AST 39 and "Potential Risk" from AST 93); 40 was chosen. This rule is a
heuristic and is not validated here.

The original documentation is kept as `docs/Dokumentation - VHF Triage Engine.pdf`. It describes
the original model **with its leaky numbers**; read it together with the audit above. The dashboard
is reproduced unchanged and contains some hard-coded text values.

## Quick start

```bash
git clone https://github.com/HeikoHan72/viral-hemorrhagic-fever-triage-engine.git
cd viral-hemorrhagic-fever-triage-engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Part B (each script prints its steps; script 01 writes to `data/processed/`, scripts 02-06 write to
`results/`):

```bash
python scripts/01_daten_laden_und_pruefen.py
python scripts/02_leakage_audit.py
python scripts/03_einzeltests.py
python scripts/04_triage_regel.py
python scripts/05_malaria_burkina.py
python scripts/06_dengue_datenqualitaet.py
```

Part A:

```bash
python pipeline/01_data_preparation.py
python "pipeline/02_EDA - Modeling.py"
python pipeline/03_Interactive_Dashboard_and_Risk_Analysis.py   # starts a local Dash server
```

The scripts are written as step-by-step cells (`# %%`) with German comments and can be run cell by
cell in Spyder or VS Code.

## Repository layout

```
vhf_triage/    package: config, data loading, audit, evaluation, triage rule
scripts/       Part B, step by step (01-06)
pipeline/      Part A, original project (scripts, plots, generated tables)
results/       numbers (JSON) and figures produced by scripts/
data/raw/      raw data, unchanged
docs/          original project documentation (PDF), project image
DATA.md        sources, licenses, data quality, known limitations
```

## Data and citations

Sources, licenses and known problems of each file are in [`DATA.md`](DATA.md). In short:

| Disease | Source | License |
|---|---|---|
| Dengue | Mendeley Data, DOI 10.17632/673swz9tb4.1 | CC BY 4.0 |
| Malaria (Bangladesh) | Mendeley Data, DOI 10.17632/t8n3z7s89h.4 | CC BY 4.0 |
| Ebola | Kenema Government Hospital, Sierra Leone 2014 (mirador/ebola-data 1.4, Zenodo DOI 10.5281/zenodo.14565); Schieffelin et al., N Engl J Med 2014, doi:10.1056/NEJMoa1411680 | Public Domain |
| Malaria (Burkina Faso) | Dryad / Zenodo 4541793; Post et al., PLoS Negl Trop Dis 2021, doi:10.1371/journal.pntd.0009187 | CC0 |

## Limitations

* The public data do not allow a reliable exclusion test for any of the three diseases. The
  criteria require at least 300 positive patients per disease; Ebola has 48.
* Ebola feature set: the liver panel was chosen after comparing four candidate sets, so its AUC is
  optimistic. The set fixed beforehand reaches 0.853.
* Ebola groups differ by site and age (42 of 48 positives come from one district), which can
  confound the laboratory differences.
* Dengue and Malaria (Bangladesh) each come from a single source. For Dengue the file only states
  an outcome; the reference test is not documented.
* The results are statements about these files, not about patients. Nothing here is a diagnostic
  tool or medical advice.

## License

MIT, see [`LICENSE`](LICENSE). The data keep their own licenses (see above).
