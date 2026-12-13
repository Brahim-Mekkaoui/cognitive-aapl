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
EVENTS_CSV = ROOT / "data" / "events_calendar.csv"               # événements datés et sourcés
PREDICTIONS_CSV = ROOT / "models" / "predictions_history.csv"    # prédictions datées (rendement et volatilité)
VAR_CSV = ROOT / "models" / "monte_carlo_var_backtest.csv"       # VaR prévues (Monte Carlo)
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
# ... ou si la perte dépasse la VaR à 95 % prévue la veille par le modèle Monte Carlo.
VAR_COLUMN = "Ridge_MC_Student_VaR95"

# --- Étape 3 : attribution ------------------------------------------------------
# Le bêta (sensibilité d'Apple au marché) est estimé sur la période d'entraînement
# uniquement, pour rester cohérent avec la règle « on ajuste sur le train seulement ».
# La date de fin d'entraînement est lue dans models/modeling_summary.json (écrit par src.modeling) :
# elle reste juste si les données sont rafraîchies et les modèles réentraînés.
_TRAIN_END_DATE_PAR_DEFAUT = "2025-02-11"  # valeur de repli si le résumé de modélisation est absent


def lire_date_fin_entrainement(summary_json: Path = SUMMARY_JSON) -> str:
    """Date de la dernière séance d'entraînement (AAAA-MM-JJ), lue dans le résumé de modélisation."""
    import json

    try:
        return str(json.loads(summary_json.read_text(encoding="utf-8"))["splits"]["train"]["end_date"])
    except (OSError, KeyError, TypeError, ValueError):
        return _TRAIN_END_DATE_PAR_DEFAUT


TRAIN_END_DATE = lire_date_fin_entrainement()
# Nom de la prédiction de volatilité dans predictions_history.csv
VOL_PREDICTION_COLUMN = "Vol_Ridge_Vol"
# Nombre de variables SHAP affichées
SHAP_TOP_N = 3

# --- Étape 4 : niveau de preuve -----------------------------------------------
# Le niveau de preuve dit quel type d'élément soutient l'explication ; l'agent ne valide pas ses causes
# contre une source externe.
#   forte        : un événement daté et sourcé est cité (et, pour un événement de marché, le marché a baissé aussi) ;
#   moyenne      : pas d'événement, mais la décomposition statistique bêta × S&P 500 attribue au marché au moins
#                  MARKET_SHARE_FOR_MEDIUM_EVIDENCE de la baisse (décomposition mécanique, pas une cause) ;
#   faible       : des règles se déclenchent, sans événement ni dominante marché ;
#   insuffisante : aucune règle ne se déclenche, l'agent dit qu'il ne sait pas.
MARKET_SHARE_FOR_MEDIUM_EVIDENCE = 0.5
EVIDENCE_LEVELS = ("forte", "moyenne", "faible", "insuffisante")

# Détection : la VaR Monte Carlo n'existe que sur les ~450 séances de validation + test.
# Avant cette période, seule la règle « rendement <= -3 % » peut déclencher une détection.
