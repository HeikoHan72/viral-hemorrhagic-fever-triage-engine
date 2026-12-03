#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thesis AI Engineer - Modul Machine Learning
Projekt: Triage-Klassifikationsmodell (Dengue, Malaria, Ebola)
------------------------------------------------------------
Skript 02: EDA, Leakage-Analyse & Klinischer Stresstest
Beschreibung: Dieses Skript führt die explorative Analyse durch und vergleicht
              ein Full-Feature-Modell mit einem rein symptom-basierten Modell.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import xgboost as xgb

# =============================================================================
#%% BLOCK 1: DATEN LADEN & VORBEREITUNG
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(BASE_DIR, 'triage_master_training.csv')

# Die Plots werden zusätzlich als PNG im Ordner Plots/Plots - Skript 2 abgelegt
PLOT_DIR = os.path.join(BASE_DIR, 'Plots', 'Plots - Skript 2')
os.makedirs(PLOT_DIR, exist_ok=True)

df = pd.read_csv(FILE_PATH)

print(f"Datensatz erfolgreich geladen. Patientenanzahl: {len(df)}")
print("-" * 30)
print("Klassenverteilung (0:Dengue, 1:Malaria, 2:Ebola):")
print(df['disease_label'].value_counts().sort_index())

# =============================================================================
#%% BLOCK 2: EDA - VISUALISIERUNG DER KLINISCHEN UNTERSCHIEDE
# =============================================================================
# Grafik 1: Thrombozyten-Vergleich
plt.figure(figsize=(10, 6))
sns.boxplot(x='disease_label', y='platelets', data=df)
plt.title('Vergleich der Thrombozyten (Platelets) nach Krankheit')
plt.xticks([0, 1, 2], ['Dengue', 'Malaria', 'Ebola (NaN)'])
plt.savefig(os.path.join(PLOT_DIR, 'Plot 1 - Thrombozyten.png'), dpi=127, bbox_inches='tight')
plt.show()

# Grafik 2: Leberwerte (AST) Vergleich
plt.figure(figsize=(10, 6))
sns.boxplot(x='disease_label', y='ast', data=df)
plt.title('Vergleich der Leberwerte (AST) nach Krankheit')
plt.xticks([0, 1, 2], ['Dengue (NaN)', 'Malaria (NaN)', 'Ebola'])
plt.savefig(os.path.join(PLOT_DIR, 'Plot 2 - Leberwerte.png'), dpi=127, bbox_inches='tight')
plt.show()

# =============================================================================
#%% BLOCK 3: MODELL 1 - FULL FEATURE MODEL (Baseline mit 100%)
# =============================================================================
# Hier lernt XGBoost auch die "Lücken" in den Laborwerten
X1 = df.drop(columns=['disease_label'])
y1 = df['disease_label']

X_train1, X_test1, y_train1, y_test1 = train_test_split(
    X1, y1, test_size=0.2, random_state=42, stratify=y1
)

# Training Modell 1
model_full = xgb.XGBClassifier(n_estimators=100, random_state=42)
model_full.fit(X_train1, y_train1)

print("\n" + "="*50)
print("ERGEBNIS MODELL 1: FULL FEATURES (Inkl. Labor-Struktur)")
print("="*50)
print(classification_report(y_test1, model_full.predict(X_test1),
                            target_names=['Dengue', 'Malaria', 'Ebola']))

# =============================================================================
#%% BLOCK 4: MODELL 2 - KLINISCHER STRESSTEST (Nur Symptome)
# =============================================================================
# Wir lassen alle "verräterischen" Laborwerte weg und nutzen nur Symptome
clinical_features = ['age', 'sex', 'fever', 'vomiting', 'headache']
X2 = df[clinical_features]
y2 = df['disease_label']

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)

# Training Modell 2
model_clinical = xgb.XGBClassifier(n_estimators=100, random_state=42)
model_clinical.fit(X_train2, y_train2)

print("\n" + "="*50)
print("ERGEBNIS MODELL 2: NUR KLINISCHE SYMPTOME (Stresstest)")
print("="*50)
y_pred2 = model_clinical.predict(X_test2)
print(classification_report(y_test2, y_pred2,
                            target_names=['Dengue', 'Malaria', 'Ebola']))

# =============================================================================
#%% BLOCK 5: FEATURE IMPORTANCE VERGLEICH (Für Dokumentation)
# =============================================================================
plt.figure(figsize=(10, 8))
xgb.plot_importance(model_clinical, importance_type='weight')
plt.title('Welches Symptom ist am wichtigsten für die Diagnose?')
plt.savefig(os.path.join(PLOT_DIR, 'Plot 3 - Sympthome.png'), dpi=132, bbox_inches='tight')
plt.show()

# =============================================================================
#%% BLOCK 6: CONFUSION MATRIX (STRESSTEST)
# =============================================================================
cm2 = confusion_matrix(y_test2, y_pred2)
plt.figure(figsize=(10, 8))
sns.heatmap(cm2, annot=True, fmt='d', cmap='Reds',
            xticklabels=['Dengue', 'Malaria', 'Ebola'],
            yticklabels=['Dengue', 'Malaria', 'Ebola'])
plt.title('Confusion Matrix: Klinischer Stresstest (Nur Symptome)')
plt.ylabel('Tatsächlich')
plt.xlabel('Vorhergesagt')
plt.savefig(os.path.join(PLOT_DIR, 'Plot 4 - Stresstest.png'), dpi=113, bbox_inches='tight')
plt.show()
