#!/usr/bin/env python3
"""
Skript 04: Triage-Regel - ausgeschlossen / nicht ausgeschlossen / nicht beurteilbar
-----------------------------------------------------------------------------------
Ablauf: Zelle für Zelle ausführen (VS Code: "Run Cell"; Spyder: Strg+Enter).

Was ist die Regel?
  Pro Krankheit gibt es genau einen von drei Zuständen:
    ausgeschlossen    - der Test erfüllt die Ausschluss-Kriterien UND die Wahrscheinlichkeit
                        liegt unter der Entscheidungsschwelle (99 % Sensitivität),
    nicht ausgeschlossen - sonst (auch wenn der Test die Kriterien verfehlt: er schließt dann nie aus),
    nicht beurteilbar - ein Messwert, den der Test braucht, fehlt (es wird nichts aufgefüllt).

Die Kriterien stehen in vhf_triage/config.py (EXCLUSION_CRITERIA) und wurden VOR der Auswertung
festgelegt: Sensitivität >= 99 %, Spezifität >= 50 %, mindestens 300 positive Patienten
(Clopper-Pearson: ohne einen einzigen übersehenen Fall braucht man 299).

Ehrliche Auswertung: Die Schwelle wird in einer verschachtelten Kreuzvalidierung nur aus den
Trainingspatienten bestimmt. Der Test-Patient bestimmt seine eigene Schwelle also nie mit.
Maßgeblich ist der schlechteste Wert über 5 Seeds (nicht der Mittelwert).

Zusätzliche Bedingung: Eine Datenquelle, die sich nicht als echte klinische Daten belegen lässt
(vhf_triage/config.py, UNVERIFIED_SOURCES), darf nie ausschließen. Das gilt für Dengue: Die
Kreuzvalidierungs-Zahlen bleiben in den Ergebnissen stehen, ohne Ausschluss-Berechtigung.

Nachträgliche Analyse (offen gekennzeichnet): Dengue verfehlte das 99-%-Kriterium knapp, weil die
geschätzte Schwelle schwankt. Eine Sicherheitsmarge (Schwelle für 99,5 % Sensitivität) wurde
ERST NACH Ansicht dieses Ergebnisses gewählt. Der vorab festgelegte Lauf bleibt im Ergebnis stehen;
ein nachträglich bestandener Test ist in den Ergebnissen mit Basis "post_hoc" markiert.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vhf_triage import evaluation, triage  # noqa: E402
from vhf_triage.config import (  # noqa: E402
    EVAL_SEEDS,
    EXCLUSION_CRITERIA,
    POST_HOC_THRESHOLD_TARGET,
    RESULTS,
    SOURCES,
    TEST_FEATURES,
    THRESHOLD_TARGET_SENSITIVITY,
    UNVERIFIED_SOURCES,
)
from vhf_triage.data import load_all, load_ebola_labs  # noqa: E402

# %% BLOCK 1: Daten laden (Ebola: Labortabelle wie in Skript 03)
# =============================================================================
frames = load_all()
frames["ebola"] = load_ebola_labs()
print("Kriterien für 'ausgeschlossen':", EXCLUSION_CRITERIA)

# %% BLOCK 2: Verschachtelte Auswertung je Krankheit, Seed und Schwellenziel
# =============================================================================
# Zwei Läufe:
#   vorab festgelegt : Schwelle für 99,0 % Sensitivität (THRESHOLD_TARGET_SENSITIVITY)
#   nachträglich     : Schwelle mit Sicherheitsmarge 99,5 % (POST_HOC_THRESHOLD_TARGET). Diese Marge
#                      wurde erst gewählt, nachdem der 99-%-Lauf Dengue knapp verfehlt hatte.
# Dauert einige Minuten: je Lauf, Krankheit und Seed 5 äußere Folds x (5 innere + 1) Modelle.
targets = {"pre_specified": THRESHOLD_TARGET_SENSITIVITY, "post_hoc": POST_HOC_THRESHOLD_TARGET}
nested = {name: {} for name in targets}
for name, target in targets.items():
    for key in TEST_FEATURES:
        nested[name][key] = [
            evaluation.nested_exclusion_evaluation(frames[key], TEST_FEATURES[key], seed, target)
            for seed in EVAL_SEEDS
        ]
        print(f"{name:13s} {SOURCES[key].display_name:8s} fertig")

# %% BLOCK 3: Entscheidung - erfüllt der Test die Kriterien?
# =============================================================================
# Regel: Besteht der vorab festgelegte Lauf, gilt er. Besteht er nicht, aber der nachträgliche
# Lauf mit Sicherheitsmarge besteht, darf der Test ausschließen, ist aber als "post hoc" markiert.


def pruefen(runs: list[dict], positive_patients: int) -> dict:
    worst = {
        "sensitivity": min(r["sensitivity"] for r in runs),
        "specificity": min(r["specificity"] for r in runs),
    }
    qualified, failed = triage.meets_criteria(worst, positive_patients)
    return {
        "qualified": qualified,
        "failed": failed,
        "worst_sensitivity": worst["sensitivity"],
        "worst_specificity": worst["specificity"],
        "mean_sensitivity": sum(r["sensitivity"] for r in runs) / len(runs),
        "overlooked_cases_per_seed": [r["overlooked_cases"] for r in runs],
        "per_seed": runs,
    }


diseases = {}
rows = []
for key in TEST_FEATURES:
    data, _ = evaluation.complete_cases(frames[key], TEST_FEATURES[key])
    positive_patients = int(data.loc[data["positive"] == 1, "patient_id"].nunique())
    pre = pruefen(nested["pre_specified"][key], positive_patients)
    post = pruefen(nested["post_hoc"][key], positive_patients)
    if key in UNVERIFIED_SOURCES:
        # Unverifiable Datenquelle: die Zahlen bleiben sichtbar, der Test darf aber nie ausschließen.
        basis, target, qualified = "none", targets["pre_specified"], False
        reason = UNVERIFIED_SOURCES[key]
    elif pre["qualified"]:
        basis, target, qualified, reason = "pre_specified", targets["pre_specified"], True, "criteria met"
    elif post["qualified"]:
        basis, target, qualified = "post_hoc", targets["post_hoc"], True
        reason = f"criteria met only with the post hoc {targets['post_hoc']:.1%} margin"
    else:
        basis, target, qualified = "none", targets["pre_specified"], False
        reason = "; ".join(pre["failed"])
    diseases[key] = {
        "qualified": qualified,
        "basis": basis,
        "threshold_target": target,
        "reason": reason,
        "positive_patients": positive_patients,
        "pre_specified": pre,
        "post_hoc": post,
    }
    for name, r in (("vorab 99,0 %", pre), ("nachträglich 99,5 %", post)):
        rows.append(
            {
                "Krankheit": SOURCES[key].display_name,
                "Lauf": name,
                "pos. Patienten": positive_patients,
                "Sens. (schlechtester Seed)": round(r["worst_sensitivity"], 3),
                "Spez. (schlechtester Seed)": round(r["worst_specificity"], 3),
                "übersehen je Seed": r["overlooked_cases_per_seed"],
                "Kriterien erfüllt": "ja" if r["qualified"] else "nein",
            }
        )
print(pd.DataFrame(rows).to_string(index=False))
print()
for key, d in diseases.items():
    print(
        f"{SOURCES[key].display_name:8s} darf ausschließen: {'ja' if d['qualified'] else 'nein':4s} "
        f"Basis: {d['basis']:13s} {d['reason']}"
    )

# %% BLOCK 4: Handbau - Schwelle und Ausschluss von Hand nachrechnen
# =============================================================================
# Eine Schwelle "99 % Sensitivität" ist die höchste Schwelle, bei der mindestens 99 % der
# echten Fälle noch als "nicht ausgeschlossen" gelten. Hier mit reinen Zahlen nachgerechnet.
dengue = frames["dengue"]
data, _ = evaluation.complete_cases(dengue, TEST_FEATURES["dengue"])
oof = evaluation.out_of_fold_probabilities(data, TEST_FEATURES["dengue"])
y = data["positive"].to_numpy()
schwelle = evaluation.threshold_for_sensitivity(y, oof, THRESHOLD_TARGET_SENSITIVITY)
n_pos = int((y == 1).sum())
gefunden = int(((oof >= schwelle) & (y == 1)).sum())
print(f"Dengue Schwelle {schwelle:.4f}: {gefunden} von {n_pos} Fällen nicht ausgeschlossen")
assert gefunden / n_pos >= THRESHOLD_TARGET_SENSITIVITY
# Jede etwas höhere Schwelle würde mehr als 1 % der Fälle ausschließen:
höher = oof[(y == 1)][oof[(y == 1)] > schwelle].min()
assert ((oof[y == 1] >= höher).sum() / n_pos) < THRESHOLD_TARGET_SENSITIVITY or höher == schwelle
print("Handbau stimmt: Schwelle ist die höchste mit >= 99 % Sensitivität.")

# %% BLOCK 5: Demonstration mit echten Zeilen (Trainingsdaten, KEIN Test!)
# =============================================================================
# Zeigt die drei Zustände: Ein Blutbild-Patient hat keine Leberwerte (Ebola: nicht beurteilbar),
# ein Labor-Patient hat kein Blutbild (Dengue und Malaria: nicht beurteilbar).
engine = triage.TriageEngine(frames, diseases)


def zeile_als_messwerte(frame: pd.DataFrame, position: int) -> dict:
    row = frame.iloc[position].drop(["patient_id", "positive"])
    return {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}


beispiele = {
    "Malaria-Zeile, positiv (Blutbild)": zeile_als_messwerte(
        frames["malaria"][frames["malaria"]["positive"] == 1], 0
    ),
    "Malaria-Zeile, negativ (Blutbild)": zeile_als_messwerte(
        frames["malaria"][frames["malaria"]["positive"] == 0], 0
    ),
    "Ebola-Probe, positiv (Labor)": zeile_als_messwerte(frames["ebola"][frames["ebola"]["positive"] == 1], 0),
    "Ebola-Probe, negativ (Labor)": zeile_als_messwerte(frames["ebola"][frames["ebola"]["positive"] == 0], 0),
}
for name, werte in beispiele.items():
    print(f"\n{name}")
    for a in engine.assess(werte).values():
        wahrsch = "-" if a.probability is None else f"{a.probability:.3f}"
        print(f"  {a.disease:8s} {a.status:15s} p={wahrsch:6s} {a.reason}")

# %% BLOCK 6: Ergebnisse speichern
# =============================================================================
payload = {
    "criteria": EXCLUSION_CRITERIA,
    "threshold_target_sensitivity": THRESHOLD_TARGET_SENSITIVITY,
    "post_hoc_threshold_target": POST_HOC_THRESHOLD_TARGET,
    "seeds": list(EVAL_SEEDS),
    "diseases": diseases,
}
RESULTS.mkdir(parents=True, exist_ok=True)
triage.CRITERIA_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Gespeichert: {triage.CRITERIA_FILE}")
