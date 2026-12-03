#!/usr/bin/env python3
"""
Skript 03: Ein Test pro Krankheit (positiv gegen negativ innerhalb der eigenen Quelle)
----------------------------------------------------------------------------------------
Ablauf: Zelle für Zelle ausführen (VS Code: "Run Cell"; Spyder: Strg+Enter).

Ebola-Besonderheit: Die 112-Zeilen-Datei (Skript 01) enthält nur Ebola-POSITIVE Patienten und
taugt daher nicht für einen Ausschlusstest. Der Ebola-Test nutzt stattdessen die Laborwerte
aus dem Kenema-Release: Ebola-positive und Ebola-negative Patienten.
  - vorab festgelegter Merkmalssatz: AST, ALT, Na, K (EBOLA_PRESPECIFIED_FEATURES),
  - Leberpanel (AST, ALT, AlkPhos, Bilirubin, Albumin, Eiweiß): NACHTRÄGLICH übernommen, nachdem
    vier Kandidatensätze verglichen waren. Das ist in der Ergebnistabelle so gekennzeichnet.

Idee: Statt EIN Modell, das "raten" muss, welche der drei Krankheiten vorliegt, gibt es
DREI getrennte Tests. Jeder Test nutzt nur die Werte, die in SEINER Quelle wirklich gemessen
wurden (Dengue/Malaria: Blutbild, Ebola: Leberwerte und Elektrolyte). Fehlende Werte sind
nie ein Merkmal: Zeilen mit fehlendem Pflichtwert sind "nicht beurteilbar" und fliegen raus.

Ehrlich ausgewertet wird so:
  - patientenweise Kreuzvalidierung (alle Zeilen eines Patienten bleiben zusammen),
  - jede Vorhersage kommt von einem Modell, das diesen Patienten nie gesehen hat,
  - Sensitivität zuerst: für einen AUSSCHLUSS zählt, wie wenige echte Fälle übersehen werden.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vhf_triage import evaluation  # noqa: E402
from vhf_triage.config import (  # noqa: E402
    DISEASE_COLORS,
    EBOLA_PRESPECIFIED_FEATURES,
    FIGURES,
    RESULTS,
    SOURCES,
    TEST_FEATURES,
)
from vhf_triage.data import build_ebola_lab_table, load_all, load_ebola_labs  # noqa: E402

# %% BLOCK 1: Daten und Merkmale je Krankheit
# =============================================================================
frames = load_all()
frames["ebola"] = load_ebola_labs()  # Labortabelle statt Symptomdatei (siehe oben)
for key, features in TEST_FEATURES.items():
    print(f"{SOURCES[key].display_name:8s} nutzt: {features}")

# %% BLOCK 2: Auswertung je Krankheit (patientenweise Kreuzvalidierung)
# =============================================================================
# Dauert einige Sekunden: je Krankheit 5 Seeds x 5 Folds.
results = {key: evaluation.evaluate_disease(frames[key], TEST_FEATURES[key]) for key in TEST_FEATURES}
ebola_prespecified = evaluation.evaluate_disease(frames["ebola"], EBOLA_PRESPECIFIED_FEATURES)

# %% BLOCK 3: Ergebnistabelle
# =============================================================================
rows = []
for key, r in results.items():
    rows.append(
        {
            "Krankheit": SOURCES[key].display_name,
            "Zeilen": r["rows"],
            "Patienten": r["patients"],
            "positiv": r["positives"],
            "negativ": r["negatives"],
            "AUC (Mittel +- SD, 5 Seeds)": f"{r['auc_mean']:.3f} +- {r['auc_std']:.3f}",
            "Sensitivität @0.5": round(r["at_0.5"]["sensitivity"], 3),
            "Spezifität @0.5": round(r["at_0.5"]["specificity"], 3),
            "übersehen (FN)": r["at_0.5"]["fn"],
            "Spez. bei 95 % Sens.": round(r["at_sens_95"]["specificity"], 3),
            "Spez. bei 99 % Sens.": round(r["at_sens_99"]["specificity"], 3),
        }
    )
r = ebola_prespecified
rows.append(
    {
        "Krankheit": "Ebola (vorab: AST,ALT,Na,K)",
        "Zeilen": r["rows"],
        "Patienten": r["patients"],
        "positiv": r["positives"],
        "negativ": r["negatives"],
        "AUC (Mittel +- SD, 5 Seeds)": f"{r['auc_mean']:.3f} +- {r['auc_std']:.3f}",
        "Sensitivität @0.5": round(r["at_0.5"]["sensitivity"], 3),
        "Spezifität @0.5": round(r["at_0.5"]["specificity"], 3),
        "übersehen (FN)": r["at_0.5"]["fn"],
        "Spez. bei 95 % Sens.": round(r["at_sens_95"]["specificity"], 3),
        "Spez. bei 99 % Sens.": round(r["at_sens_99"]["specificity"], 3),
    }
)
rows[2]["Krankheit"] = "Ebola (Leberpanel, nachträglich)"
table = pd.DataFrame(rows)
print(table.T.to_string(header=False))
print(
    "\nHinweis Ebola: wenige Patienten, mehrere Proben je positivem Patienten (Zeilen zählen mehr "
    "als Patienten). Siehe Block 3b für die Robustheitsprüfungen."
)

# %% BLOCK 3b: Ebola - Kohorte und Robustheitsprüfungen
# =============================================================================
# Vorab festgelegt (nicht nach dem Ergebnis gewählt):
#   Hauptanalyse : Label = Patientenstatus (Ebola_dem); Patienten, deren Status den PCR-Proben
#                  widerspricht, sind ausgeschlossen.
#   Prüfung A    : Widerspruchs-Patienten mit aufnehmen.
#   Prüfung B    : nur die erste Probe je Patient (eine Zeile pro Patient).
table_all = build_ebola_lab_table()
labelled = table_all[table_all["has_label"]]
print("Kohorte Ebola-Labor:")
print(f"  Laborproben gesamt:               {len(table_all)} ({table_all['patient_id'].nunique()} Patienten)")
print(f"  ohne Patientenstatus (kein Label): {(~table_all['has_label']).sum()} Proben")
n_conflict = labelled.loc[labelled["label_conflict"], "patient_id"].nunique()
print(
    f"  Status widerspricht PCR:          {n_conflict} Patienten "
    f"({labelled['label_conflict'].sum()} Proben) - in der Hauptanalyse ausgeschlossen"
)
ebola_checks = {
    "main": results["ebola"],
    "A_with_conflicts": evaluation.evaluate_disease(
        load_ebola_labs(keep_conflicts=True), TEST_FEATURES["ebola"]
    ),
    "B_first_sample_only": evaluation.evaluate_disease(
        load_ebola_labs(first_sample_only=True), TEST_FEATURES["ebola"]
    ),
}
for name, r in ebola_checks.items():
    print(
        f"  {name:20s} Patienten {r['patients']:3d} (pos {r['positives']}, neg {r['negatives']} Zeilen) | "
        f"AUC {r['auc_mean']:.3f} +- {r['auc_std']:.3f} | Sens@0.5 {r['at_0.5']['sensitivity']:.3f} "
        f"| Spez@0.5 {r['at_0.5']['specificity']:.3f} | Spez@99%Sens {r['at_sens_99']['specificity']:.3f}"
    )

# %% BLOCK 4: Handbau - Sensitivität und Spezifität von Hand nachrechnen (Dengue)
# =============================================================================
r = results["dengue"]
y, p = r["_y"], r["_proba"]
pred = (p >= 0.5).astype(int)
sens_hand = ((pred == 1) & (y == 1)).sum() / (y == 1).sum()
spec_hand = ((pred == 0) & (y == 0)).sum() / (y == 0).sum()
assert np.isclose(sens_hand, r["at_0.5"]["sensitivity"])
assert np.isclose(spec_hand, r["at_0.5"]["specificity"])
print(
    f"Dengue von Hand: Sensitivität {sens_hand:.3f}, Spezifität {spec_hand:.3f} - stimmt mit Paketfunktion."
)

# Plausibilitätsprüfung Ebola: Die AST-Einzelwerte allein sollten ähnlich trennen wie das Modell.
from sklearn.metrics import roc_auc_score  # noqa: E402

ebola_complete = load_ebola_labs().dropna(subset=EBOLA_PRESPECIFIED_FEATURES)
auc_ast = roc_auc_score(ebola_complete["positive"], ebola_complete["ast"])
print(f"Ebola: AUC nur mit AST = {auc_ast:.3f}, Modell (vorab) = {ebola_prespecified['auc_mean']:.3f}")
assert abs(auc_ast - ebola_prespecified["auc_mean"]) < 0.05

# %% BLOCK 5: ROC-Kurven aller drei Tests
# =============================================================================
fig, ax = plt.subplots(figsize=(6.4, 6.0))
ax.plot([0, 1], [0, 1], color="#c9d0d6", linewidth=1, linestyle="--")
label_pos = {"dengue": (0.05, 0.58), "malaria": (0.42, 0.70), "ebola": (0.58, 0.86)}
for key, r in results.items():
    fpr, tpr, _ = roc_curve(r["_y"], r["_proba"])
    color = DISEASE_COLORS[key]
    name = SOURCES[key].display_name
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC {r['auc_mean']:.2f})")
    ax.text(*label_pos[key], name, color=color, fontsize=10, fontweight="bold")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("Sensitivity")
ax.set_title("One test per disease: positive vs negative", loc="left", fontsize=12)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.01)
ax.grid(True, color="#e3e7eb")
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="lower right", frameon=False)
fig.text(
    0.01,
    0.01,
    "Patient-wise 5-fold CV, out-of-fold predictions, seed 42. Ebola: liver panel (post hoc).",
    fontsize=8,
    color="#5b6773",
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / "03_single_disease_tests.png", dpi=150)
plt.show()

# %% BLOCK 6: Ergebnisse speichern
# =============================================================================
saved = {k: {a: b for a, b in r.items() if not a.startswith("_")} for k, r in results.items()}
saved["ebola_prespecified_features"] = {a: b for a, b in ebola_prespecified.items() if not a.startswith("_")}
saved["ebola_checks"] = {
    name: {a: b for a, b in r.items() if not a.startswith("_")} for name, r in ebola_checks.items()
}
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "03_single_disease_tests.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
print(f"Gespeichert: {RESULTS / '03_single_disease_tests.json'}")
