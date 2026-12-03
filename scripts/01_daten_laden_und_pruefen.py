#!/usr/bin/env python3
"""
Skript 01: Rohdaten laden, harmonisieren und prüfen
---------------------------------------------------
Ablauf: Zelle für Zelle ausführen (VS Code: "Run Cell" über der Zelle oder Umschalt+Enter;
Spyder: Strg+Enter). Alternativ das ganze Skript im Terminal: python scripts/01_daten_laden_und_pruefen.py

Was passiert hier?
  1. Die drei Rohdateien (Dengue, Malaria, Ebola) werden geladen.
  2. Spaltennamen werden vereinheitlicht (siehe vhf_triage/config.py).
  3. Wir prüfen: Wie viele positive/negative Fälle gibt es? Gibt es Mehrfachproben?
  4. Handbau gegen Paketfunktion: Dengue wird einmal von Hand gebaut und mit
     vhf_triage.data.load_source verglichen.

Wichtig: Es wird NICHTS aufgefüllt oder geglättet. Fehlende Werte bleiben NaN.
"""

import sys
from pathlib import Path

import pandas as pd

# Das Paket liegt im Projektordner, auch ohne "pip install -e ." lauffähig
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vhf_triage.config import DENGUE, SOURCES  # noqa: E402
from vhf_triage.data import (  # noqa: E402
    build_ebola_lab_table,
    load_all,
    load_ebola_labs,
    load_source,
    to_binary,
)

# %% BLOCK 1: Alle drei Quellen laden
# =============================================================================
frames = load_all()

for key, df in frames.items():
    print(f"{SOURCES[key].display_name:8s}: {len(df):5d} Zeilen, Spalten: {list(df.columns)}")

# %% BLOCK 2: Positive und negative Fälle je Quelle
# =============================================================================
# Ein Ausschluss-Test braucht beides: positive UND negative Fälle derselben Quelle.
rows = []
for key, df in frames.items():
    rows.append(
        {
            "Krankheit": SOURCES[key].display_name,
            "Zeilen": len(df),
            "positiv": int(df["positive"].sum()),
            "negativ": int((df["positive"] == 0).sum()),
            "Patienten (eindeutig)": df["patient_id"].nunique(),
        }
    )
overview = pd.DataFrame(rows)
print(overview.to_string(index=False))

# %% BLOCK 3: Fehlende Werte je Quelle (nur zeigen, nie auffüllen)
# =============================================================================
for key, df in frames.items():
    missing = df.drop(columns=["patient_id", "positive"]).isna().mean().round(3)
    print(f"\n{SOURCES[key].display_name}: Anteil fehlender Werte je Spalte")
    print(missing[missing > 0].to_string() if (missing > 0).any() else "  keine fehlenden Werte")

# %% BLOCK 4: Mehrfachproben (Ebola)
# =============================================================================
# Bei Ebola gehören mehrere Zeilen zu demselben Patienten (GID). Für eine ehrliche
# Auswertung muss ein Patient komplett im Training ODER komplett im Test liegen.
ebola = frames["ebola"]
per_patient = ebola.groupby("patient_id")["positive"].agg(["size", "min", "max"])
print(f"Ebola: {len(ebola)} Zeilen von {len(per_patient)} Patienten")
print(f"  Patienten mit mehreren Zeilen:            {(per_patient['size'] > 1).sum()}")
both = ((per_patient["min"] == 0) & (per_patient["max"] == 1)).sum()
print(f"  Patienten mit positiven UND negativen Proben: {both}")
print(f"  komplett identische Zeilen (Duplikate):   {ebola.drop(columns='patient_id').duplicated().sum()}")

# %% BLOCK 5: Handbau Dengue gegen Paketfunktion
# =============================================================================
raw = pd.read_csv(DENGUE.path)
hand = pd.DataFrame(
    {
        "age": pd.to_numeric(raw["Age"], errors="coerce"),
        "sex": to_binary(raw["Gender"]),
        "fever": to_binary(raw["Fever"]),
        "vomiting": to_binary(raw["Vomiting"]),
        "headache": to_binary(raw["Headache"]),
        "platelets": pd.to_numeric(raw["Platelet Count"], errors="coerce"),
        "wbc": pd.to_numeric(raw["WBC"], errors="coerce"),
        "positive": (raw["Outcome"].str.lower().str.strip() == "positive").astype(int),
    }
)
paket = load_source(DENGUE).drop(columns="patient_id")
pd.testing.assert_frame_equal(hand[paket.columns], paket)
print("Handbau und Paketfunktion liefern identische Dengue-Daten.")

# %% BLOCK 5b: Ebola-Laborkohorte (Kenema-Release)
# =============================================================================
# Die Symptomdatei oben enthält nur Ebola-POSITIVE Patienten. Für einen Ausschlusstest braucht
# man auch negative Patienten: sie liegen mit Laborwerten im Release (Demografie + Piccolo).
tabelle = build_ebola_lab_table()
mit_label = tabelle[tabelle["has_label"]]
print(f"Laborproben gesamt: {len(tabelle)} von {tabelle['patient_id'].nunique()} Patienten")
print(f"  ohne Patientenstatus (nicht in Demografie): {(~tabelle['has_label']).sum()} Proben")
print("  mit Status, nach Status und PCR-Widerspruch:")
print(mit_label.groupby(["positive", "label_conflict"])["patient_id"].agg(["size", "nunique"]).to_string())

# Handbau: Patienten-IDs der Testtabelle = Patienten mit Status ohne Widerspruch
erwartet = set(mit_label.loc[~mit_label["label_conflict"], "patient_id"])
assert set(load_ebola_labs()["patient_id"]) == erwartet
print("Testtabelle enthält genau die Patienten mit Status und ohne PCR-Widerspruch.")

# %% BLOCK 6: Abgeleitete Daten speichern (werden bei jedem Lauf neu erzeugt)
# =============================================================================
out_dir = ROOT / "data" / "processed"
out_dir.mkdir(parents=True, exist_ok=True)
for key, df in frames.items():
    df.to_csv(out_dir / f"{key}_harmonised.csv", index=False)
print(f"Gespeichert in {out_dir}")
