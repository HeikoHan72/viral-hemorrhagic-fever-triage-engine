#!/usr/bin/env python3
"""
Skript 02: Leakage-Audit - warum das gepoolte Drei-Klassen-Modell 100 % erreicht
---------------------------------------------------------------------------------
Ablauf: Zelle für Zelle ausführen (VS Code: "Run Cell"; Spyder: Strg+Enter).

Die Frage: Das ursprüngliche Modell (alle drei Krankheiten in einer Tabelle) erreicht 100 %.
Lernt es Medizin - oder erkennt es nur, aus welcher Datenquelle ein Patient stammt?

Jede Quelle misst etwas anderes:
    Dengue : Symptome + Blutbild      (keine Leberwerte)
    Malaria: nur Blutbild             (keine Symptome, keine Leberwerte)
    Ebola  : Symptome + Leberwerte    (kein Blutbild)
Wer welche Werte NICHT hat, verrät also die Krankheit. Das messen wir hier.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vhf_triage import audit  # noqa: E402
from vhf_triage.config import FIGURES, RESULTS, SOURCES  # noqa: E402
from vhf_triage.data import load_all  # noqa: E402

# %% BLOCK 1: Gepoolte Tabelle wie im Originalprojekt nachbauen
# =============================================================================
# Nur positive Fälle, drei Quellen untereinander gestapelt. Was eine Quelle nicht misst, bleibt NaN.
frames = load_all()
pooled = audit.pooled_positives(frames)

print(f"Gepoolte Tabelle: {len(pooled)} Patienten (Dengue/Malaria/Ebola)")
print(pooled["disease_label"].map({0: "Dengue", 1: "Malaria", 2: "Ebola"}).value_counts().to_string())

# %% BLOCK 2: Wer misst was? Anteil fehlender Werte je Krankheit
# =============================================================================
missing = pooled[audit.POOLED_FEATURES].isna().groupby(pooled["disease_label"]).mean().round(2)
missing.index = [SOURCES[k].display_name for k in ("dengue", "malaria", "ebola")]
print(missing.T.to_string())
# 1.0 = Spalte komplett leer. Jede Krankheit hat ein eigenes Muster aus leeren Spalten.

# %% BLOCK 3: Das Originalmodell ("Full Features")
# =============================================================================
full = audit.pooled_all_features(pooled)
print(f"Alle Merkmale, gepoolt:  Accuracy {full['accuracy']:.3f}")

# %% BLOCK 4: Beweis - nur Fehlwert-Muster, KEIN einziger Messwert
# =============================================================================
# Wir ersetzen jeden Wert durch 0/1 (fehlt / fehlt nicht). Medizinisch steckt darin nichts.
only_missing = audit.missingness_only(pooled)
print(f"Nur Fehlwert-Muster:     Accuracy {only_missing['accuracy']:.3f}")
# Ergebnis 1.0: das Modell erkennt die Datenquelle, nicht die Krankheit.

# %% BLOCK 5: Der "klinische Stresstest" (nur Symptome)
# =============================================================================
symptoms = audit.pooled_symptoms_only(pooled)
print(f"Nur Symptome, gepoolt:   Accuracy {symptoms['accuracy']:.3f}")
# Malaria hat keine Symptome (alles NaN) - diese Klasse ist durch die Lücke geschenkt.
# Der ehrliche Vergleich: nur Dengue gegen Ebola, denn nur dort wurden Symptome gemessen.

# %% BLOCK 6: Ehrlicher Symptomvergleich Dengue gegen Ebola
# =============================================================================
by_row = audit.dengue_vs_ebola_symptoms(pooled, patient_wise=False)
by_patient = audit.dengue_vs_ebola_symptoms(pooled, patient_wise=True)
print(f"Dengue gegen Ebola, Zeilen-Split:     balanced accuracy {by_row['balanced_accuracy']:.3f}")
print(f"Dengue gegen Ebola, patientenweise:   balanced accuracy {by_patient['balanced_accuracy']:.3f}")

# %% BLOCK 7: Ebola-Mehrfachproben im Zufallssplit
# =============================================================================
overlap = audit.ebola_overlap_in_random_split(pooled)
print(
    f"Ebola-Testzeilen: {overlap['ebola_test_rows']}, davon identisch im Training: "
    f"{overlap['identical_row_in_train']}, gleicher Patient im Training: {overlap['same_patient_in_train']}"
)

# %% BLOCK 8: Abbildung und Ergebnisdatei
# =============================================================================
bars = [
    ("Missingness pattern only\n(no measured value)", only_missing["balanced_accuracy"], False),
    ("Pooled, all features\n(original model)", full["balanced_accuracy"], False),
    ("Pooled, symptoms only\n(original stress test)", symptoms["balanced_accuracy"], False),
    ("Dengue vs Ebola, symptoms\nrow-wise split", by_row["balanced_accuracy"], True),
    ("Dengue vs Ebola, symptoms\npatient-wise split", by_patient["balanced_accuracy"], True),
]
INFLATED, HONEST, INK, GRID = "#9aa5b1", "#1f3a5f", "#1d2733", "#e3e7eb"

fig, ax = plt.subplots(figsize=(9, 4.8))
labels = [b[0] for b in bars][::-1]
values = [b[1] for b in bars][::-1]
colors = [HONEST if b[2] else INFLATED for b in bars][::-1]
ax.barh(labels, values, color=colors, height=0.55)
for y, v in enumerate(values):
    ax.text(v + 0.01, y, f"{v:.2f}", va="center", color=INK, fontsize=10)
ax.set_xlim(0, 1.12)
ax.set_xlabel("Balanced accuracy (random 80/20 split or 5-fold CV, seed 42)", color=INK)
ax.set_title("Leakage audit: what the pooled model really learns", loc="left", color=INK, fontsize=12)
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0, labelcolor=INK)
fig.text(
    0.01,
    0.01,
    "Grey: inflated by data source / missing values. Blue: comparison on measured symptoms only.",
    fontsize=8,
    color="#5b6773",
)
fig.tight_layout(rect=(0, 0.04, 1, 1))

FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / "02_leakage_audit.png", dpi=150)
plt.show()

summary = {
    "pooled_rows": int(len(pooled)),
    "missingness_only": only_missing,
    "pooled_all_features": full,
    "pooled_symptoms_only": symptoms,
    "dengue_vs_ebola_rowwise": by_row,
    "dengue_vs_ebola_patientwise": by_patient,
    "ebola_overlap_random_split": overlap,
}
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "02_leakage_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Gespeichert: {FIGURES / '02_leakage_audit.png'} und {RESULTS / '02_leakage_audit.json'}")
