# Data sources

All raw files are stored unchanged in `data/raw/`. Derived files are written to
`data/processed/` by the scripts and are not versioned.

| Disease | File | Origin | Records | License |
|---|---|---|---|---|
| Dengue | `dengue_data.csv` | Life Aid General Hospital and Diagnostic LTD, Munshiganj, Bangladesh | 1,018 (697 positive, 321 negative) | CC BY 4.0 |
| Malaria | `malaria_data.csv` | Health centres in Bangladesh (Daffodil International University) | 2,190 in this file (1,068 positive, 1,122 negative) | CC BY 4.0 |
| Ebola (laboratory test) | `ebola_kenema/` (3 files) | Kenema Government Hospital, Sierra Leone, 2014 | 141 patients with laboratory samples, 78 usable for the test (48 positive, 30 negative) | Zenodo: Other (Public Domain) |
| Malaria (second cohort) | `IMS_DRYAD-2.xlsx` | Nanoro, Burkina Faso (Clinical Research Unit of Nanoro) | 914 febrile patients, 244 microscopy-positive | CC0 |
| Ebola (symptoms, audit only) | `ebola_data.csv` | same release, derived file | 112 rows from 31 patients, all with patient status Ebola-positive (per-sample PCR: 68 positive, 44 negative) | as above |

## Dengue

Structured clinical and hematological dataset for early dengue diagnosis in Bangladesh.
Mendeley Data, version 1, published 2025-09-01. DOI: 10.17632/673swz9tb4.1
https://data.mendeley.com/datasets/673swz9tb4/1
Authors as listed on the dataset page: Nure Alam Siddiki Rachin, Ibrahim Kholilullah.

### Data quality: why Dengue is not allowed to exclude

The Dengue file is **not verified as real clinical data**, and the Dengue test is therefore barred
from ever reporting "excluded" (`UNVERIFIED_SOURCES` in `config.py`). Two simple, reproducible
measurements (`scripts/06_dengue_datenqualitaet.py`, results in `results/06_dengue_data_quality.json`)
set it apart from the Malaria file of this project:

| Measurement | Dengue file | Malaria file |
|---|---|---|
| Platelet counts that are multiples of 1000 | 0.1 % (n = 1,018) | 41.5 % (n = 2,190) |
| Strongest single feature (AUC, positive vs negative) | white cell count 0.993, platelets 0.991 | platelets 0.728 |

In clinical practice a single blood value rarely separates an infection from other febrile illness
almost perfectly, and counts reported by laboratories are often rounded. Neither point proves that
the data were generated, but together with the missing documentation of the reference test (the file
only states "Outcome") they do not allow an exclusion claim to rest on this file.

A second Dengue dataset (Mendeley Data, `zdtc3n6xv2`, version 4) was examined as a possible
confirmation. It showed the same kind of irregularities (for example two files with identical
demographics and outcome per row but different laboratory values) and is **not** used. Its license
was not confirmed, and it is not part of this repository.

The cross-validated Dengue numbers (AUC 0.99) are still reported, but only as a statement about this
file, not about patients.

## Malaria

Malaria-associated clinical data from Bangladesh: a multivariate dataset for epidemiological and
clinical research. Mendeley Data, version 4, published 2025-08-19. DOI: 10.17632/t8n3z7s89h.4
https://data.mendeley.com/datasets/t8n3z7s89h/4
Authors: Morsalin Sarker Siam, Tanjina Rima, Md Rashedul Islam, Shahoriar Syeid, Mirajul Momin.
Note: the dataset page states 2,191 records, the local file has 2,190 data rows. One row has the
result written as `Positive` (capitalised); the loader normalises case.

## Ebola

Ebola virus disease patient data collected in 2014 (mirador/ebola-data, release 1.4), based on the
Kenema Government Hospital data of the Sierra Leone Ebola outbreak.
https://github.com/mirador/ebola-data/releases/tag/1.4 - Zenodo DOI 10.5281/zenodo.14565, license
listed as "Other (Public Domain)". The clinical data belong to the Kenema study published as
Schieffelin J.S. et al., "Clinical illness and outcomes in patients with Ebola in Sierra Leone",
N Engl J Med 2014;371:2092-2100, doi:10.1056/NEJMoa1411680 (the file names refer to Schieffelin; the
paper reports 106 patients with diagnosed Ebola virus disease, the demographics file lists 106
positive). The release's own citation request was not available for checking; the paper above is
cited in `CITATION.cff`.

Three files of the release's `sources/csv/` folder are used (`data/raw/ebola_kenema/`):

| File | Content | Use |
|---|---|---|
| `DemographicsFromSim_schieffelin.csv` | 157 patients: age, sex, district, status `Ebola_dem` (106 positive, 51 negative) | label, age, sex |
| `FinalPiccoloData_schieffelin-FinalSummary1.csv` | 182 laboratory samples from 141 patients (Na, K, ALT, AST, ...) | features |
| `MasterDataListandEBOVResults.csv` | PCR result per sample (297 samples, 221 patients) | check of the label |

### Why not `ebola_data.csv`

That file (112 rows, 31 patients) is a derived table of Ebola-positive patients with admission
symptoms. It contains **no** Ebola-negative patient (the patient status `Ebola_dem` is positive in
all 112 rows; only the per-sample PCR column has 44 negative rows, and the pooled table of the
original project used the 68 PCR-positive rows), so it cannot serve as an exclusion test. Symptoms
exist in the release only for Ebola-positive patients (46 admission records, 2 of them PCR-negative
at admission), therefore the Ebola test uses laboratory values. The symptom file is only used in the
leakage audit (`scripts/02_leakage_audit.py`).

### Rules for the Ebola test (fixed before the evaluation)

* Label: patient status `Ebola_dem`. Patients not listed in the demographics file have no label and
  are not used (47 of 182 samples).
* Patients whose status contradicts their PCR samples are excluded from the main analysis: status
  positive without any positive sample, or status negative with a positive sample (16 patients,
  24 samples). They are included in robustness check A.
* Feature sets: the set fixed before the first evaluation was AST, ALT, sodium, potassium plus age
  and sex (76 patients, AUC 0.853). The liver panel (AST, ALT, alkaline phosphatase, total
  bilirubin, albumin, total protein, plus age and sex) was adopted afterwards, after four candidate
  sets had been compared (liver panel AUC 0.932; all lab values 0.903; AST alone 0.749). It is
  therefore a **post hoc** choice; both results are reported and the pre-specified one is kept.
* A sample with a missing required value (age, sex and the feature set) is "not assessable" and not used.
* Values outside plausible limits (`PLAUSIBLE_RANGE` in `config.py`) are treated as entry errors and
  become missing; one potassium value (109 mmol/L) is affected. Nothing is corrected by guessing.
* Values at the analyser limits (ALT/AST 2000.01, albumin 9.99 and 65.01, total protein 19.99,
  alkaline phosphatase 0.49) are censored and kept as they are.

### Known limitations of this cohort

* Small: 78 patients (48 positive, 30 negative) with the liver panel; positive patients contribute
  several samples.
* Site and age differ between groups: 42 of 48 positive patients come from Kailahun, but only 11 of
  28 negative patients (the others from Bo, Kenema, Kono and further districts). Negative patients
  are slightly younger (median age 30 against 35 years). Site and age are not model inputs (age is), but they can confound the laboratory differences.
* Whether a patient was PCR-negative early in the disease (false negative) cannot be told from the data.

## Malaria, second cohort (Burkina Faso)

Differentiating causes of febrile illness in Burkina Faso: data from an accuracy study comparing
gold standard culture techniques with a haemocytometry based algorithm (IMS), procalcitonin (PCT)
and C-reactive protein (CRP). Dryad / Zenodo record 4541793, version 1, published 2021-02-15,
license CC0 1.0. https://zenodo.org/records/4541793
Study: Post A. et al., "Infection Manager System (IMS) as a new hemocytometry-based bacteremia
detection tool: A diagnostic accuracy study in a malaria-endemic area of Burkina Faso",
PLoS Negl Trop Dis 2021;15(3):e0009187, doi:10.1371/journal.pntd.0009187
(registration NCT02669823). File `IMS_DRYAD-2.xlsx`, md5 `9931072261f3666527db8421cbaca9f9`,
sheets `Data` (914 patients, 129 columns) and `Legend`. The file is a subset of the study data.

Use in this project: an independent malaria test (`scripts/05_malaria_burkina.py`), **not** a
validation of the Bangladesh model:

* the populations differ strongly (435 of 914 patients under 5 years, median haemoglobin 9.8 g/dl
  against 14.6 in the Bangladesh file);
* the legend states "cells/L" for the cell counts, but the values do not match that unit (white cell
  median 1075, platelets 248.5); no unit conversion is attempted, the test is trained and evaluated
  inside this cohort only;
* the sex column is coded 1/2 in the data and 0/1 in the legend, therefore it is not used;
* only age group (under 5 / 5 and older) is available, no age in years;
* haematocrit, MCH, MCHC and RDW are not in the file, so the feature set is smaller than in the
  Bangladesh test (`BURKINA_FEATURES` in `config.py`).

Labels: primary = thick smear microscopy (244 positive); check = malaria PCR (400 of 906 positive,
including low parasite densities). Negatives are febrile patients with other causes (viral and
bacterial respiratory infections, sepsis, unknown and others), as the exclusion test requires.

## Why the data cannot be pooled naively

Every source measures different things:

| Measurement | Dengue | Malaria | Ebola |
|---|---|---|---|
| Symptoms (fever, vomiting, headache) | yes | no | yes |
| Blood count (platelets, WBC) | yes | yes (plus 10 more columns) | no |
| Liver values (AST, ALT), electrolytes | no | no | yes |

A model trained on the pooled table can reach 100 % by recognising which values are missing,
i.e. the data source, without learning anything clinical. `scripts/02_leakage_audit.py`
demonstrates this. For that reason each disease is tested separately, positive against
negative within its own source.
