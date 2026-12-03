#!/usr/bin/env python3
"""
Skript 05: Zweite, unabhängige Malaria-Kohorte (Burkina Faso) - lässt sich Malaria per Blutbild ausschließen?
------------------------------------------------------------------------------------------------------------
Ablauf: Zelle für Zelle ausführen (VS Code: "Run Cell"; Spyder: Strg+Enter).

Warum dieser Datensatz?
  Bangladesch (Skript 03): Malaria per Blutbild, AUC 0,81, kein sicherer Ausschluss.
  Frage: Ist das eine Eigenschaft der Daten aus Bangladesch oder gilt es allgemein?
  Die Burkina-Kohorte (914 Fieberpatienten, CC0, Mikroskopie + PCR + Schnelltests) hat echte
  Negative mit anderen Fieberursachen (Sepsis, Atemwegsinfekte, ...) und ist unabhängig erhoben.

Wichtig: Das ist KEINE Validierung des Bangladesch-Modells. Population (viele Kinder, Blutarmut)
und Einheiten unterscheiden sich; die Einheitenangaben der Legende passen nicht zu den Werten.
Darum wird der Test innerhalb der Burkina-Kohorte trainiert und ausgewertet (patientenweise
Kreuzvalidierung, keine Umrechnung der Einheiten nötig).

Vorab festgelegt: Hauptlabel = Mikroskopie (dicker Tropfen). Prüfung = PCR-Label.
Merkmale = BURKINA_FEATURES (config.py). Das Geschlecht fehlt: seine Kodierung in der Datei (1/2)
widerspricht der Legende (0/1).
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vhf_triage import evaluation, triage  # noqa: E402
from vhf_triage.config import BURKINA_FEATURES, EVAL_SEEDS, EXCLUSION_CRITERIA, RESULTS  # noqa: E402
from vhf_triage.data import load_burkina_malaria  # noqa: E402

# %% BLOCK 1: Kohorte laden und mit der Rohdatei von Hand nachzählen
# =============================================================================
micro = load_burkina_malaria("microscopy")
pcr = load_burkina_malaria("pcr")

raw = pd.read_excel(ROOT / "data" / "raw" / "IMS_DRYAD-2.xlsx", sheet_name="Data")
assert len(micro) == len(raw) == 914
assert int(micro["positive"].sum()) == int((raw["malaria_thick_smear"] == 1).sum()) == 244
print(f"Patienten: {len(micro)}; Mikroskopie positiv: {int(micro['positive'].sum())}")
print(f"PCR-Ergebnis vorhanden bei {len(pcr)} Patienten, PCR positiv: {int(pcr['positive'].sum())}")

# %% BLOCK 2: Passt die Kohorte zu den Anforderungen? (Auszug aus Anforderungen_Datensaetze_VHF.md)
# =============================================================================
fehlend = micro[BURKINA_FEATURES].isna().sum()
print("Fehlende Merkmalswerte:", fehlend[fehlend > 0].to_dict())
vollstaendig, entfernt = evaluation.complete_cases(micro, BURKINA_FEATURES)
print(f"Vollständige Fälle: {len(vollstaendig)} (nicht beurteilbar: {entfernt})")
print("Diagnosegruppen der Mikroskopie-Negativen (Beispiele für echte Fieber-Negative):")
print(raw.loc[raw["malaria_thick_smear"] == 0, "Diagnosis"].value_counts().head(6).to_string())
print(f"Positive Patienten: {int(vollstaendig['positive'].sum())} (Mindestanforderung: 300)")

# %% BLOCK 3: Test je Label, Kreuzvalidierung patientenweise
# =============================================================================
ergebnisse = {}
for name, frame in {"microscopy": micro, "pcr": pcr}.items():
    r = evaluation.evaluate_disease(frame, BURKINA_FEATURES)
    nested = [evaluation.nested_exclusion_evaluation(frame, BURKINA_FEATURES, s) for s in EVAL_SEEDS]
    r["nested_per_seed"] = nested
    ergebnisse[name] = r
    print(
        f"\nLabel {name}: {r['patients']} Patienten ({r['positives']} pos, {r['negatives']} neg)\n"
        f"  AUC {r['auc_mean']:.3f} +- {r['auc_std']:.3f}\n"
        f"  Spezifität bei 95 % Sens. {r['at_sens_95']['specificity']:.3f}, "
        f"bei 99 % Sens. {r['at_sens_99']['specificity']:.3f}\n"
        f"  verschachtelt (schlechtester Seed): Sens. {min(n['sensitivity'] for n in nested):.3f}, "
        f"Spez. {min(n['specificity'] for n in nested):.3f}"
    )

# %% BLOCK 4: Gegenüberstellung mit Bangladesch (Skript 03)
# =============================================================================
bangladesch = json.loads((RESULTS / "03_single_disease_tests.json").read_text(encoding="utf-8"))["malaria"]
tabelle = pd.DataFrame(
    {
        "Bangladesch (Skript 03)": [
            bangladesch["patients"],
            round(bangladesch["auc_mean"], 3),
            round(bangladesch["at_sens_99"]["specificity"], 3),
        ],
        "Burkina, Mikroskopie": [
            ergebnisse["microscopy"]["patients"],
            round(ergebnisse["microscopy"]["auc_mean"], 3),
            round(ergebnisse["microscopy"]["at_sens_99"]["specificity"], 3),
        ],
        "Burkina, PCR": [
            ergebnisse["pcr"]["patients"],
            round(ergebnisse["pcr"]["auc_mean"], 3),
            round(ergebnisse["pcr"]["at_sens_99"]["specificity"], 3),
        ],
    },
    index=["Patienten", "AUC (5 Seeds)", "Spez. bei 99 % Sens."],
)
print(tabelle.to_string())

# %% BLOCK 5: Darf Malaria per Blutbild ausschließen? (Kriterien aus config.py)
# =============================================================================
fazit = {}
for name, r in ergebnisse.items():
    worst = {
        "sensitivity": min(n["sensitivity"] for n in r["nested_per_seed"]),
        "specificity": min(n["specificity"] for n in r["nested_per_seed"]),
    }
    qualified, failed = triage.meets_criteria(worst, r["positives"])
    fazit[name] = {"qualified": qualified, "failed": failed, **worst}
    print(f"{name:11s} darf ausschließen: {'ja' if qualified else 'nein'}  ({'; '.join(failed) or 'ok'})")
print("Kriterien:", EXCLUSION_CRITERIA)

# %% BLOCK 6: Ergebnisse speichern
# =============================================================================
saved = {k: {a: b for a, b in r.items() if not a.startswith("_")} for k, r in ergebnisse.items()}
payload = {"features": BURKINA_FEATURES, "results": saved, "criteria_check": fazit}
ziel = RESULTS / "05_malaria_burkina.json"
ziel.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
print(f"Gespeichert: {ziel}")
