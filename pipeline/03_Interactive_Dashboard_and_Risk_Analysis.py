#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thesis AI Engineer - Finale Präsentation (Virologen-Perspektive)
Projekt: VHF Triage Engine (Virological Decision Support Dashboard)
"""

import pandas as pd
import numpy as np
import os
import plotly.express as px
from dash import Dash, dcc, html
import webbrowser
from threading import Timer

# =============================================================================
#%% BLOCK 0: RISIKO-ANALYSE (erzeugt triage_master_with_risk.csv)
# =============================================================================
# Dieser Block ist neu geschrieben: Das ursprüngliche Skript, das die Spalte
# "risk_assessment" erzeugt hat, lag nicht mehr vor. Die Regeln wurden aus der
# alten Ausgabedatei triage_master_with_risk.csv rekonstruiert und treffen dort
# alle 1833 Zeilen exakt.
#
# Regeln:
#   Dengue und Malaria (Blutbild):
#       Thrombozyten <= 140000      -> Potential Risk (Gray Area)
#       Thrombozyten  > 140000      -> Low Signal / Borderline
#   Ebola (Leberwerte, AST in U/L):
#       AST  > 200                  -> Precise Diagnosis
#       AST >= AST_BORDERLINE       -> Potential Risk (Gray Area)
#       AST  < AST_BORDERLINE       -> Low Signal / Borderline
#
# ACHTUNG: Die untere AST-Grenze ist aus den Daten nicht eindeutig ablesbar.
# Die alten Daten sagen nur: Low Signal bis AST 39, Potential Risk ab AST 93.
# Gewählt ist 40 U/L (übliche obere Referenzgrenze). Jeder Wert von 40 bis 93
# erzeugt dieselbe Tabelle.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_FILE = os.path.join(BASE_DIR, 'triage_master_training.csv')
RISK_FILE = os.path.join(BASE_DIR, 'triage_master_with_risk.csv')

DISEASE_NAMES = {0.0: 'Dengue', 1.0: 'Malaria', 2.0: 'Ebola'}
PLATELET_LIMIT = 140000
AST_PRECISE = 200
AST_BORDERLINE = 40

PRECISE = 'Precise Diagnosis'
POTENTIAL = 'Potential Risk (Gray Area)'
LOW_SIGNAL = 'Low Signal / Borderline'
INSUFFICIENT = 'Insufficient Data'


def assess_risk(row):
    """Ordnet einen Patienten anhand des krankheitstypischen Laborwerts ein."""
    if row['disease_name'] == 'Ebola':
        if pd.isna(row['ast']):
            return INSUFFICIENT
        if row['ast'] > AST_PRECISE:
            return PRECISE
        return POTENTIAL if row['ast'] >= AST_BORDERLINE else LOW_SIGNAL
    if pd.isna(row['platelets']):
        return INSUFFICIENT
    return POTENTIAL if row['platelets'] <= PLATELET_LIMIT else LOW_SIGNAL


if os.path.exists(TRAINING_FILE):
    df_risk = pd.read_csv(TRAINING_FILE)
    df_risk['disease_name'] = df_risk['disease_label'].map(DISEASE_NAMES)
    df_risk['risk_assessment'] = df_risk.apply(assess_risk, axis=1)
    df_risk.to_csv(RISK_FILE, index=False)
    print("Risiko-Analyse abgeschlossen:")
    print(pd.crosstab(df_risk['disease_name'], df_risk['risk_assessment']))
else:
    print(f"FEHLER: {TRAINING_FILE} nicht gefunden. Bitte Skript 01 vorher ausführen!")

# =============================================================================
#%% BLOCK 1: PFAD-MANAGEMENT & DATEN-BASIS
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(BASE_DIR, 'triage_master_with_risk.csv')

if not os.path.exists(FILE_PATH):
    print(f"FEHLER: {FILE_PATH} nicht gefunden. Bitte Skript 03 vorher ausführen!")
else:
    df = pd.read_csv(FILE_PATH)

total_patients = len(df)
precise_count = df[df['risk_assessment'] == 'Precise Diagnosis'].shape[0]
potential_count = df[df['risk_assessment'] == 'Potential Risk (Gray Area)'].shape[0]
low_signal_count = df[df['risk_assessment'] == 'Low Signal / Borderline'].shape[0]

geo_summary = df.groupby(['disease_name']).size().reset_index(name='Anzahl')
geo_summary['Prozent'] = (geo_summary['Anzahl'] / total_patients * 100).round(2)
coords = {
    'Ebola': {'Lat': 7.88, 'Lon': -11.18, 'Region': 'Sierra Leone'},
    'Dengue': {'Lat': 23.81, 'Lon': 90.41, 'Region': 'Bangladesch'},
    'Malaria': {'Lat': 0.02, 'Lon': 37.90, 'Region': 'Ostafrika'}
}
geo_summary['Lat'] = geo_summary['disease_name'].apply(lambda x: coords[x]['Lat'])
geo_summary['Lon'] = geo_summary['disease_name'].apply(lambda x: coords[x]['Lon'])
geo_summary['Region'] = geo_summary['disease_name'].apply(lambda x: coords[x]['Region'])


#%% BLOCK 2: VISUALISIERUNGS-LOGIK (Plots erstellen & MAXIMIEREN)
# =============================================================================

# 1. Weltkarte
fig_map = px.scatter_geo(
    geo_summary, lat='Lat', lon='Lon', size='Anzahl', color='disease_name',
    hover_name='Region', text=geo_summary['Prozent'].astype(str) + '%',
    projection='natural earth', title='Geografische Krankheitsherde',
    color_discrete_map={'Ebola':'red', 'Dengue':'orange', 'Malaria':'green'}
)
fig_map.update_geos(showland=True, landcolor="#e0e0e0", showocean=True, oceancolor="#f0f4f8", showcountries=True, countrycolor="#ffffff")
fig_map.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0))
fig_map.update_traces(textposition='top center')

# 2. Sunburst (Korrektur: Gruppierung vorab, um 100% zu gewährleisten)
sun_data = df.groupby(['disease_name', 'risk_assessment']).size().reset_index(name='fallzahlen')
fig_sun = px.sunburst(
    sun_data, path=['disease_name', 'risk_assessment'], values='fallzahlen',
    color='disease_name', title='Diagnostische Sicherheit pro Erreger',
    color_discrete_map={'Ebola':'red', 'Dengue':'orange', 'Malaria':'green'}
)
fig_sun.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0))
fig_sun.update_traces(textinfo="label+percent parent")

# 3. Boxplot
fig_box = px.box(
    df, x='disease_name', y='platelets', color='disease_name',
    title='Statistische Evidenz: Thrombozyten-Verteilung',
    color_discrete_map={'Ebola':'red', 'Dengue':'orange', 'Malaria':'green'}, points="all"
)
fig_box.update_layout(height=350, margin=dict(l=0, r=0, t=40, b=0))

# =============================================================================
#%% BLOCK 3: DASHBOARD WEB-LAYOUT (Schlank, Kompakt & 3 Spalten unten)
# =============================================================================
app = Dash(__name__)

app.layout = html.Div(style={'fontFamily': 'Segoe UI, sans-serif', 'backgroundColor': '#e5e7e9', 'padding': '15px'}, children=[

    # KOMPAKTE HEADER-LEISTE
    html.Div([
        # Linke Seite: Titel
        html.Div([
            html.H2("VHF Triage Engine", style={'margin': '0', 'color': '#1a5276', 'fontSize': '22px'}),
            html.Div("Virological Decision Support Dashboard", style={'fontSize': '14px', 'color': '#7f8c8d'})
        ], style={'width': '30%', 'padding': '10px'}),

        # Rechte Seite: Kompakte KPI-Badges
        html.Div([
            html.Div([html.Strong(f"{total_patients} "), "Patienten Gesamt"], style={'backgroundColor': '#f2f3f4', 'padding': '10px 15px', 'borderRadius': '5px', 'marginRight': '10px', 'fontSize': '16px'}),
            html.Div([html.Strong(f"{precise_count} "), "Eindeutige Diagnosen"], style={'backgroundColor': '#eafaf1', 'color': '#1e8449', 'padding': '10px 15px', 'borderRadius': '5px', 'marginRight': '10px', 'fontSize': '16px'}),
            html.Div([html.Strong(f"{potential_count} "), "Potentielle Risiko Patienten"], style={'backgroundColor': '#fef5e7', 'color': '#d35400', 'padding': '10px 15px', 'borderRadius': '5px', 'fontSize': '16px'}),
        ], style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'flex-end', 'width': '70%'})
    ], style={'display': 'flex', 'backgroundColor': 'white', 'borderRadius': '10px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)', 'marginBottom': '15px', 'padding': '5px 15px'}),

    # HAUPT-VISUALISIERUNG (Karte & Sunburst)
    html.Div([
        html.Div([dcc.Graph(figure=fig_map)], style={'width': '58%', 'backgroundColor': 'white', 'padding': '5px', 'borderRadius': '10px'}),
        html.Div([dcc.Graph(figure=fig_sun)], style={'width': '40%', 'backgroundColor': 'white', 'padding': '5px', 'borderRadius': '10px'})
    ], style={'display': 'flex', 'justifyContent': 'space-between', 'marginBottom': '15px'}),

    # UNTERE SEKTION (Drei Spalten: Graph, Virologie, Parasitologie)
    html.Div([
        # Spalte 1: Boxplot
        html.Div([dcc.Graph(figure=fig_box)], style={'width': '52%', 'backgroundColor': 'white', 'padding': '5px', 'borderRadius': '10px'}),

        # Spalte 2: Virologische Ableitung
        html.Div([
            html.H4("Virologische Ableitung:", style={'marginTop': '0', 'color': '#c0392b'}),
            html.Hr(),
            html.P([html.Strong("Dengue-Bias: "), "Hohe Korrelation mit Thrombozytopenie (<100k)."], style={'fontSize': '14px'}),
            html.P([html.Strong("Ebola-Indikator: "), "AST-Werte >200 U/L sind primäre Diskriminatoren."], style={'fontSize': '14px'}),
            html.P([html.Strong("Triage-Status: "), "68.2% der aktuellen Fälle erfordern erweiterte Diagnostik."], style={'fontSize': '14px'})
        ], style={'width': '22%', 'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '10px'}),

        # Spalte 3: Parasitäre Ableitung & System Status
        html.Div([
            html.H4("Parasitäre Ableitung:", style={'marginTop': '0', 'color': '#27ae60'}),
            html.Hr(),
            html.P([html.Strong("Malaria-Abgrenzung: "), "Fehlende AST/Thrombozyten-Extreme deuten auf Plasmodium-Infektion hin."], style={'fontSize': '14px'}),
            html.P([html.Strong("Ausschluss-Triage: "), "Fokus auf typische Wechselfieber-Zyklen empfohlen."], style={'fontSize': '14px'}),
            html.Div("SYSTEM STATUS: STABIL", style={'color': 'white', 'backgroundColor': '#27ae60', 'padding': '8px', 'textAlign': 'center', 'borderRadius': '5px', 'marginTop': '15px', 'fontWeight': 'bold'})
        ], style={'width': '22%', 'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '10px'})

    ], style={'display': 'flex', 'justifyContent': 'space-between'})
])

# =============================================================================
#%% BLOCK 4: SERVER START & AUTO-OPEN BROWSER
# =============================================================================
def open_browser():
    """Öffnet den Standard-Browser automatisch nach einer kurzen Verzögerung."""
    webbrowser.open("http://127.0.0.1:8050")

if __name__ == '__main__':
    print("\n" + "="*50)
    print("DASHBOARD WIRD GESTARTET...")
    print("Dein Browser sollte sich in Kürze automatisch öffnen.")
    print("="*50)

    # Startet den Timer, der den Browser nach 1 Sekunde öffnet
    Timer(1, open_browser).start()

    # App starten
    app.run(debug=True, use_reloader=False)
