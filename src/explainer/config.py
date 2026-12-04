"""Paramètres de l'agent explicatif, réunis en un seul endroit.

Chaque seuil est expliqué : c'est ici qu'il faut venir pour les modifier.
"""

from __future__ import annotations

from pathlib import Path

# Racine du projet (le dossier qui contient data/, models/, src/...)
ROOT = Path(__file__).resolve().parents[2]

# --- Fichiers lus par l'agent ------------------------------------------------
PREPARED_CSV = ROOT / "data" / "stock_AAPL_prepared.csv"         # séances AAPL + indicateurs
MARKET_CONTEXT_CSV = ROOT / "data" / "market_context_real.csv"   # MSFT, NVDA, SPY, QQQ, VIX
EARNINGS_CSV = ROOT / "data" / "aapl_earnings_real.csv"          # dates de résultats (Yahoo Finance)
EVENTS_CSV = ROOT / "data" / "events_calendar.csv"               # événements datés et sourcés (à compléter)
PREDICTIONS_CSV = ROOT / "models" / "predictions_history.csv"    # prédictions datées (rendement et volatilité)
VAR_CSV = ROOT / "models" / "monte_carlo_var_backtest.csv"       # VaR prévues (Monte Carlo, v4)
SUMMARY_JSON = ROOT / "models" / "modeling_summary.json"         # liste des variables, découpage
QUALITY_JSON = ROOT / "data" / "data_quality_report.json"        # seuil Q90 de volatilité
RISK_MODEL_PKL = ROOT / "models" / "ridge_volatility.pkl"        # modèle de risque Ridge_Vol
RULES_TOML = ROOT / "config" / "explanation_rules.toml"          # règles de l'agent
OUTPUT_JSON = ROOT / "models" / "explanations.json"              # résultats de l'agent

TICKER = "AAPL"
PEERS = ("MSFT", "NVDA")   # entreprises reliées à Apple par CO_MOVES_WITH dans le graphe

# --- Étape 1 : détection -------------------------------------------------------
# Une séance est « anormale » si son rendement est inférieur ou égal à -3 %
# (c'est le seuil de la requête Cypher R3 imposée par le cahier des charges)
DROP_THRESHOLD = -0.03
# ... ou si la perte dépasse la VaR à 95 % prévue la veille par le modèle Monte Carlo (v4).
VAR_COLUMN = "Ridge_MC_Student_VaR95"

# --- Étape 3 : attribution ------------------------------------------------------
# Le bêta (sensibilité d'Apple au marché) est estimé sur la période d'entraînement
# uniquement, pour rester cohérent avec la règle « on ajuste sur le train seulement ».
TRAIN_END_DATE = "2025-02-11"
# Nom de la prédiction de volatilité dans predictions_history.csv
VOL_PREDICTION_COLUMN = "Vol_Ridge_Vol"
# Nombre de variables SHAP affichées
SHAP_TOP_N = 3

# --- Étape 4 : niveau de confiance ---------------------------------------------
# Confiance « élevée » si au moins un événement sourcé est cité, ou si une règle
# de marché explique au moins la moitié de la baisse.
HIGH_CONFIDENCE_MARKET_SHARE = 0.5
