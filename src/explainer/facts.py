"""Les « faits » : les données sur lesquelles l'agent raisonne.

Un fait = un nom, une valeur et l'endroit d'où vient la valeur (sa source).
Les règles (config/explanation_rules.toml) ne parlent QUE de ces noms : pour
qu'une règle puisse utiliser une nouvelle donnée, il faut d'abord l'ajouter ici
(dans FAITS) puis la calculer dans evidence.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Fact:
    """Une donnée observée, avec sa provenance (pour la traçabilité)."""

    nom: str
    valeur: Any
    source: str  # ex. "Cypher Q_SEANCE (TradingSession.return)" ou "CSV stock_AAPL_prepared.csv"

    @property
    def disponible(self) -> bool:
        return self.valeur is not None


@dataclass
class FactSpec:
    """Description d'un fait : libellé, format d'affichage et signification."""

    libelle: str
    format: str  # "pct" (pourcentage), "pct_signe", "nombre", "points", "fois", "entier", "liste"
    description: str
    moment: str = "jour J"  # "jour J" (même séance) ou "veille" (connu avant la séance)


# Catalogue de tous les faits utilisables dans les règles.
FAITS: dict[str, FactSpec] = {
    "rendement": FactSpec("Rendement d'Apple", "pct_signe", "Variation du cours de clôture d'Apple ce jour-là."),
    "rendement_marche": FactSpec("Rendement du S&P 500", "pct_signe", "Variation de l'indice S&P 500 (via l'ETF SPY) le même jour."),
    "variation_vix": FactSpec("Variation du VIX", "pct_signe", "Variation en % de l'indice de volatilité VIX (« indice de la peur »)."),
    "niveau_vix": FactSpec("Niveau du VIX", "points", "Niveau du VIX à la clôture, en points (20 = normal, plus de 30 = stress)."),
    "rendement_pairs": FactSpec("Rendement moyen des pairs", "pct_signe", "Moyenne des rendements de Microsoft et NVIDIA (relation CO_MOVES_WITH)."),
    "volume_relatif": FactSpec("Volume relatif", "fois", "Volume du jour divisé par sa moyenne sur 20 séances."),
    "rsi_veille": FactSpec("RSI de la veille", "nombre", "RSI 14 jours (Relative Strength Index) à la clôture de la veille.", "veille"),
    "volatilite_veille": FactSpec("Volatilité 20 j de la veille", "pct", "Écart-type des rendements sur 20 séances, mesuré la veille.", "veille"),
    "ecart_tendance_veille": FactSpec("Écart à la SMA 20 de la veille", "pct_signe", "Écart entre le cours et sa moyenne mobile 20 jours, la veille.", "veille"),
    "serie_baisses_avant": FactSpec("Baisses consécutives avant", "entier", "Nombre de séances de baisse d'affilée juste avant la chute.", "veille"),
    "categories_evenements": FactSpec("Catégories d'événements", "liste", "Catégories des événements datés qui touchent cette séance."),
    "part_marche": FactSpec("Part due au marché", "pct_signe", "Bêta × rendement du S&P 500 : ce que le marché « explique » de la variation."),
    "part_specifique": FactSpec("Part propre à Apple", "pct_signe", "Rendement d'Apple moins la part due au marché."),
    "var95_prevue": FactSpec("VaR 95 % prévue", "pct", "Perte maximale attendue 19 jours sur 20, prévue la veille (Monte Carlo, v4).", "veille"),
    "vol_prevue": FactSpec("Amplitude prévue", "pct", "Amplitude |rendement| prévue la veille par le modèle de risque Ridge_Vol.", "veille"),
}


def formater(nom: str, valeur: Any) -> str:
    """Met une valeur en forme pour une phrase en français (virgule décimale)."""
    if valeur is None:
        return "n.d."
    fmt = FAITS[nom].format if nom in FAITS else "nombre"

    def fr(x: float, decimals: int) -> str:
        return f"{x:.{decimals}f}".replace(".", ",")

    if fmt == "pct":
        return f"{fr(100 * valeur, 1)} %"
    if fmt == "pct_signe":
        return f"{'+' if valeur >= 0 else ''}{fr(100 * valeur, 1)} %"
    if fmt == "points":
        return fr(valeur, 1)
    if fmt == "fois":
        return fr(valeur, 1)
    if fmt == "entier":
        return str(int(valeur))
    if fmt == "liste":
        return ", ".join(valeur) if valeur else "aucune"
    return fr(float(valeur), 1)


@dataclass
class Evidence:
    """Tout ce que l'étape 2 a collecté pour une séance."""

    date: str
    faits: dict[str, Fact] = field(default_factory=dict)
    evenements: list[dict] = field(default_factory=list)  # événements datés et sourcés
    requetes: list[dict] = field(default_factory=list)    # requêtes exécutées (nom, code, paramètres)
    backend: str = "csv"                                  # "neo4j" ou "csv"
    beta: float | None = None                             # bêta utilisé pour part_marche

    def valeur(self, nom: str) -> Any:
        fait = self.faits.get(nom)
        return None if fait is None else fait.valeur

    def ajouter(self, nom: str, valeur: Any, source: str) -> None:
        if valeur is not None and not isinstance(valeur, (list, str)):
            try:
                valeur = float(valeur)
                if valeur != valeur:  # NaN -> indisponible
                    valeur = None
            except (TypeError, ValueError):
                pass
        self.faits[nom] = Fact(nom, valeur, source)
