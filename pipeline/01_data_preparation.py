#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thesis AI Engineer - Modul Machine Learning
Projekt: Triage-Klassifikationsmodell (Dengue, Malaria, Ebola)
------------------------------------------------------------
Skript 01: Datenbereinigung & Erstellung des Master-Datensatzes
Beschreibung: Dieses Skript lädt die drei krankheitsspezifischen Rohdatensätze,
              harmonisiert die Features und führt eine klinische Sicherheits-
              prüfung durch (Vierte Liste für unzureichende Daten).
"""

import pandas as pd
import numpy as np
import os

#%%
# BLOCK 1: PFAD-MANAGEMENT & KONFIGURATION
# =============================================================================
# Das Skript liegt im Ordner pipeline/, die Rohdaten liegen in ../data/raw/.
# Die erzeugten Master-Dateien werden im Skript-Ordner abgelegt.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, '..', 'data', 'raw')

# Definition der Ziel-Struktur (Das "Gesetz" für alle Datensätze)
UNIFORM_COLS = [
    'age', 'sex', 'fever', 'vomiting', 'headache',
    'platelets', 'wbc', 'ast', 'alt', 'na', 'k', 'disease_label'
]

# Dateinamen der Rohdaten
FILE_DENGUE = 'dengue_data.csv'
FILE_MALARIA = 'malaria_data.csv'
FILE_EBOLA = 'ebola_data.csv'


#%%
# BLOCK 2: HILFSFUNKTIONEN FÜR DIE DATEN-NORMIERUNG
# =============================================================================
def get_raw_path(filename):
    """Erzeugt den absoluten Pfad zur Rohdatei in data/raw/."""
    return os.path.join(RAW_DIR, filename)

def get_full_path(filename):
    """Erzeugt den absoluten Pfad zur Datei im Skript-Ordner."""
    return os.path.join(BASE_DIR, filename)

def create_empty_uniform_df():
    """Erstellt einen leeren DataFrame mit der genormten Spaltenstruktur."""
    return pd.DataFrame(columns=UNIFORM_COLS)

def to_binary(series):
    """Zwingt diverse Textformate rigoros in 1.0 (Ja) oder 0.0 (Nein)."""
    mapping = {
        'yes': 1.0, 'no': 0.0,
        'true': 1.0, 'false': 0.0,
        '1': 1.0, '0': 0.0,
        '1.0': 1.0, '0.0': 0.0,
        'male': 1.0, 'm': 1.0,
        'female': 0.0, 'f': 0.0,
        'positive': 1.0, 'negative': 0.0
    }
    return series.astype(str).str.lower().str.strip().map(mapping)

#%%
# BLOCK 3: DENGUE DATEN - VERARBEITUNG
# =============================================================================
print("Verarbeite Dengue-Daten...")
raw_dengue = pd.read_csv(get_raw_path(FILE_DENGUE))
df_dengue = create_empty_uniform_df()

df_dengue['age'] = pd.to_numeric(raw_dengue['Age'], errors='coerce')
df_dengue['sex'] = to_binary(raw_dengue['Gender'])
df_dengue['fever'] = to_binary(raw_dengue['Fever'])
df_dengue['vomiting'] = to_binary(raw_dengue['Vomiting'])
df_dengue['headache'] = to_binary(raw_dengue['Headache'])
df_dengue['platelets'] = pd.to_numeric(raw_dengue['Platelet Count'], errors='coerce')
df_dengue['wbc'] = pd.to_numeric(raw_dengue['WBC'], errors='coerce')

# Wir nehmen für das Training nur bestätigte Dengue-Fälle
mask_pos = raw_dengue['Outcome'].str.lower().str.strip() == 'positive'
df_dengue = df_dengue[mask_pos].copy()
df_dengue['disease_label'] = 0.0  # Label 0: Dengue


#%%
# BLOCK 4: MALARIA DATEN - VERARBEITUNG
# =============================================================================
print("Verarbeite Malaria-Daten...")
raw_malaria = pd.read_csv(get_raw_path(FILE_MALARIA))

# Nur positive Fälle behalten
raw_malaria = raw_malaria[raw_malaria['Result'].str.lower().str.strip() == 'positive'].copy()

df_malaria = create_empty_uniform_df()
df_malaria['age'] = pd.to_numeric(raw_malaria['Age'], errors='coerce')
df_malaria['sex'] = to_binary(raw_malaria['Sex'])
df_malaria['platelets'] = pd.to_numeric(raw_malaria['Platelet Count'], errors='coerce')
df_malaria['wbc'] = pd.to_numeric(raw_malaria['Total WBC count(/cumm)'], errors='coerce')
df_malaria['disease_label'] = 1.0  # Label 1: Malaria

#%%

# BLOCK 5: EBOLA DATEN - VERARBEITUNG
# =============================================================================
print("Verarbeite Ebola-Daten...")
raw_ebola = pd.read_csv(get_raw_path(FILE_EBOLA))
df_ebola = create_empty_uniform_df()

df_ebola['age'] = pd.to_numeric(raw_ebola['Age'], errors='coerce')
df_ebola['sex'] = to_binary(raw_ebola['Sex'])
df_ebola['fever'] = to_binary(raw_ebola['Fever_cn'])
df_ebola['vomiting'] = to_binary(raw_ebola['Vomit_cn'])
df_ebola['headache'] = to_binary(raw_ebola['Headache_cn'])
df_ebola['ast'] = pd.to_numeric(raw_ebola['AST'], errors='coerce')
df_ebola['alt'] = pd.to_numeric(raw_ebola['ALT'], errors='coerce')
df_ebola['na'] = pd.to_numeric(raw_ebola['Na'], errors='coerce')
df_ebola['k'] = pd.to_numeric(raw_ebola['K'], errors='coerce')

# Nur positive PCR-Ergebnisse
mask_pos_e = raw_ebola['EbolaResult'].str.lower().str.strip() == 'positive'
df_ebola = df_ebola[mask_pos_e].copy()
df_ebola['disease_label'] = 2.0  # Label 2: Ebola

#%%

# BLOCK 6: HARMONISIERUNG & SAFETY GATE (DIE VIERTE LISTE)
# =============================================================================
print("\nFühre klinischen Safety-Check durch...")
# Alle Daten zusammenführen
df_combined = pd.concat([df_dengue, df_malaria, df_ebola], ignore_index=True)
df_combined = df_combined.astype(float)

# Kriterium: Ein Patient ist NUR DANN diagnostizierbar, wenn er
# ENTWEDER Blutbildwerte (platelets/wbc) ODER Leberwerte (ast/alt) hat.
mask_insufficient = (
    (df_combined['platelets'].isna() & df_combined['wbc'].isna()) &
    (df_combined['ast'].isna() & df_combined['alt'].isna())
)

# Aufteilung in Trainingsdaten und Nachuntersuchungs-Liste
df_training = df_combined[~mask_insufficient].copy()
df_reexamine = df_combined[mask_insufficient].copy()

# Label für die vierte Gruppe setzen (3.0 = Insufficient Data)
df_reexamine['disease_label'] = 3.0

#%%
# BLOCK 7: EXPORT DER MASTER-DATEIEN
# =============================================================================
training_file = get_full_path('triage_master_training.csv')
reexamine_file = get_full_path('patients_to_reexamine.csv')

df_training.to_csv(training_file, index=False)
df_reexamine.to_csv(reexamine_file, index=False)

print("-" * 50)
print("ERGEBNIS DES DATEN-AUDITS:")
print(f"-> Trainings-Matrix erstellt: {df_training.shape[0]} Patienten.")
print(f"-> Nachuntersuchungs-Liste:   {df_reexamine.shape[0]} Patienten.")
print("-" * 50)
print("Klassenverteilung im Training:")
print(df_training['disease_label'].value_counts().rename(index={0.0:'Dengue', 1.0:'Malaria', 2.0:'Ebola'}))
print("-" * 50)
