#!/usr/bin/env python3
"""
Skript 06: Datenqualität der Dengue-Quelle (Fingerabdrücke)
-----------------------------------------------------------
Ablauf: Zelle für Zelle ausführen (VS Code: "Run Cell"; Spyder: Strg+Enter).

Warum dieses Skript?
  Die Dengue-Datei fiel durch Auffälligkeiten auf, die bei echten klinischen Daten selten sind.
  Dieses Skript macht zwei einfache, nachprüfbare Messungen und stellt die Malaria-Datei daneben:

  1. Rundung: Echte Zellzahlen aus Analysegeräten und Laborberichten sind oft auf volle Tausender
     gerundet. Anteil der Thrombozytenzahlen, die Vielfache von 1000 sind.
  2. Trennschärfe einzelner Messwerte: AUC jedes einzelnen Merkmals für positiv gegen negativ.
     Bei echten Blutbildern trennt ein einzelner Wert eine Infektion selten fast perfekt.

Das Ergebnis beweist nicht, dass Daten erzeugt wurden. Es begründet, warum die Dengue-Quelle in
vhf_triage/config.py unter UNVERIFIED_SOURCES steht und nie ausschließen darf.
"""

import json
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vhf_triage.config import RESULTS, SOURCES  # noqa: E402
from vhf_triage.data import load_all  # noqa: E402

# %% BLOCK 1: Daten laden (Dengue und Malaria, wie in den Einzeltests)
# =============================================================================
frames = load_all()
for key in ("dengue", "malaria"):
    f = frames[key]
    print(f"{SOURCES[key].display_name:8s} {len(f)} Zeilen, {int(f['positive'].sum())} positiv")

# %% BLOCK 2: Rundung der Thrombozytenzahlen
# =============================================================================
rounding = {}
for key in ("dengue", "malaria"):
    plt = frames[key]["platelets"].dropna()
    share = float((plt % 1000 == 0).mean())
    rounding[key] = {"n": int(len(plt)), "share_multiple_of_1000": share}
    print(f"{SOURCES[key].display_name:8s} Thrombozyten: {share:.1%} sind Vielfache von 1000 (n={len(plt)})")

# %% BLOCK 3: Trennschärfe einzelner Merkmale (AUC, positiv gegen negativ)
# =============================================================================
# Angegeben wird max(AUC, 1 - AUC): 0,5 = keine Trennung, 1,0 = perfekte Trennung.
single_auc = {}
for key in ("dengue", "malaria"):
    f = frames[key]
    values = {}
    for col in f.columns:
        if col in ("positive", "patient_id"):
            continue
        sub = f[[col, "positive"]].dropna()
        if sub["positive"].nunique() < 2 or sub[col].nunique() < 2:
            continue
        auc = roc_auc_score(sub["positive"], sub[col])
        values[col] = float(max(auc, 1 - auc))
    single_auc[key] = dict(sorted(values.items(), key=lambda kv: -kv[1]))
    top = ", ".join(f"{k} {v:.3f}" for k, v in list(single_auc[key].items())[:4])
    print(f"{SOURCES[key].display_name:8s} stärkste Einzelmerkmale: {top}")

# %% BLOCK 4: Ergebnisse speichern
# =============================================================================
payload = {"rounding": rounding, "single_feature_auc": single_auc}
RESULTS.mkdir(parents=True, exist_ok=True)
out = RESULTS / "06_dengue_data_quality.json"
out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Gespeichert: {out}")
