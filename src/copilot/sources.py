"""Fichiers de résultats lus par le copilot.

Seuls ces fichiers alimentent les réponses : si un chiffre n'y est pas, le copilot
répond qu'il n'est pas disponible dans les résultats du projet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class JsonSource:
    key: str                     # nom court utilisé par les outils (ex. "modelisation")
    candidates: tuple[str, ...]  # chemins possibles, relatifs à la racine (le premier trouvé gagne)
    description: str


JSON_SOURCES: tuple[JsonSource, ...] = (
    JsonSource("modelisation", ("models/modeling_summary.json",),
               "Benchmark des modèles : métriques train/validation/test (rmse, mae, r2, directional_accuracy), "
               "tests de Diebold-Mariano, IC bootstrap, walk-forward, volatilité (HAR, GARCH, Ridge_Vol...), "
               "classification de direction, multi-horizon, évaluation économique, SHAP, permutation importance, "
               "coefficients, hyperparamètres, découpage des données, surapprentissage."),
    JsonSource("monte_carlo", ("models/monte_carlo.json",),
               "Risque Monte Carlo : backtest VaR/ES 95 % et 99 % (Kupiec, Christoffersen, Acerbi-Székely), "
               "trajectoires de prix sur 10 séances, block bootstrap, intervalles de prédiction, stress tests."),
    JsonSource("exogenes", ("models/exogenous_comparison.json",),
               "Apport des variables exogènes (VIX, S&P 500, résultats trimestriels) en walk-forward."),
    JsonSource("eda", ("data/eda_report.json",),
               "Analyse exploratoire : autocorrélations, Ljung-Box, Jarque-Bera, ADF, VaR/CVaR historiques, "
               "skewness, kurtosis, rendement moyen et annualisé, outliers."),
    JsonSource("qualite", ("data/data_quality_report.json",),
               "Audit qualité OHLCV : lignes brutes/préparées, valeurs manquantes, doublons, quantiles de volatilité."),
    JsonSource("jeu_de_donnees", ("data/dataset_metadata.json",),
               "Provenance du jeu de données AAPL : source, période, devise, nombre de lignes, empreinte SHA-256."),
    JsonSource("contexte_marche", ("data/market_context_metadata.json",),
               "Métadonnées du contexte marché (SPY, QQQ, ^VIX, MSFT, NVDA) et du calendrier des résultats."),
    JsonSource("ontologie", ("ontology/ontology_validation_report.json",),
               "Validation de l'ontologie OWL 2 : SHACL, nombre de triplets, vérifications axiomatiques."),
    JsonSource("artefacts", ("models/model_artifacts_metadata.json",),
               "Versions des bibliothèques et empreintes des modèles sérialisés."),
)

# Fichiers tabulaires
PREPARED_CSV = "data/stock_AAPL_prepared.csv"
PREDICTIONS_CSV = "models/predictions_history.csv"
VAR_BACKTEST_CSV = "models/monte_carlo_var_backtest.csv"
EXPLANATIONS_JSON = "models/explanations.json"
EVENTS_CSV = "data/events_calendar.csv"
DOCS_GLOB = ("docs/*.md",)


def resolve(root: Path, candidates: tuple[str, ...] | str) -> Path | None:
    if isinstance(candidates, str):
        candidates = (candidates,)
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    return None


@lru_cache(maxsize=64)
def _load_json_cached(path: str, mtime: float) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_json(path: Path) -> object:
    return _load_json_cached(str(path), path.stat().st_mtime)


def rel(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()
