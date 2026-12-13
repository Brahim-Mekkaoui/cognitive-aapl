"""Étape 2 : COLLECTER les faits qui peuvent expliquer une chute.

Deux façons d'obtenir EXACTEMENT les mêmes faits :
  * collecter_neo4j : interroge le knowledge graph avec des requêtes Cypher (voie principale,
    c'est elle qu'on montre au jury) ;
  * collecter_csv   : lit les fichiers CSV (voie de secours quand Neo4j n'est pas lancé,
    utilisée aussi par les tests).
Un test (tests/test_explainer.py) vérifie que les deux voies donnent les mêmes valeurs.

Chaque fait garde sa source : nom de la requête Cypher et propriété du graphe,
ou nom du fichier et colonne. C'est ce qui rend le raisonnement traçable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from src.explainer import config
from src.explainer.events import charger_evenements
from src.explainer.facts import Evidence

# ---------------------------------------------------------------------------
# Requêtes Cypher utilisées par l'agent (aussi listées dans
# knowledge_graph/explanation_queries.cypher pour Neo4j Browser).
# ---------------------------------------------------------------------------
Q_SEANCE = """
// Q_SEANCE : la séance, la séance de la veille (NEXT_SESSION) et le régime de volatilité
MATCH (c:Company {ticker: $ticker})-[:HAS_SESSION]->(s:TradingSession {date: $date})
OPTIONAL MATCH (veille:TradingSession)-[:NEXT_SESSION]->(s)
OPTIONAL MATCH (s)-[:IN_REGIME]->(r:MarketRegime)
RETURN s.return AS rendement, s.spxReturn AS rendement_marche, s.vixChange AS variation_vix,
       s.vixLevel AS niveau_vix, s.relativeVolume AS volume_relatif_log,
       s.var95Predicted AS var95_prevue, s.volPredicted AS vol_prevue,
       veille.RSI AS rsi_veille, veille.volatility AS volatilite_veille,
       veille.closeSma20Ratio AS ecart_tendance_veille, r.name AS regime,
       c.betaMarket AS beta
""".strip()

Q_PAIRS = """
// Q_PAIRS : rendement le même jour des entreprises reliées par CO_MOVES_WITH
MATCH (c:Company {ticker: $ticker})-[:CO_MOVES_WITH]->(pair:Company)-[:HAS_SESSION]->(ps:TradingSession {date: $date})
RETURN pair.ticker AS ticker, ps.return AS rendement
ORDER BY ticker
""".strip()

Q_SERIE = """
// Q_SERIE : longueur de la série de baisses juste avant la séance (chemin NEXT_SESSION de longueur variable)
MATCH (s:TradingSession {sessionId: $sessionId})
OPTIONAL MATCH p = (debut:TradingSession)-[:NEXT_SESSION*1..15]->(s)
WHERE all(n IN nodes(p)[0..-1] WHERE n.return < 0)
RETURN coalesce(max(length(p)), 0) AS serie_baisses_avant
""".strip()

Q_EVENEMENTS = """
// Q_EVENEMENTS : événements datés et sourcés reliés à la séance par AFFECTS
MATCH (e:Event)-[:AFFECTS]->(s:TradingSession {sessionId: $sessionId})
RETURN e.eventId AS eventId, e.date AS date, e.moment AS moment, e.category AS categorie,
       e.title AS titre, e.source AS source, e.url AS url
ORDER BY e.date
""".strip()


@dataclass
class DonneesLocales:
    """Charge une fois les fichiers du projet (utilisé par les deux voies)."""

    @cached_property
    def seances(self) -> pd.DataFrame:
        df = pd.read_csv(config.PREPARED_CSV)
        df["Date"] = df["Date"].astype(str)
        return df.sort_values("Date").reset_index(drop=True)

    @cached_property
    def dates(self) -> list[str]:
        return self.seances["Date"].tolist()

    @cached_property
    def contexte(self) -> pd.DataFrame:
        if not config.MARKET_CONTEXT_CSV.exists():
            return pd.DataFrame(columns=["Date", "Ticker", "Return"])
        ctx = pd.read_csv(config.MARKET_CONTEXT_CSV)
        ctx["Date"] = ctx["Date"].astype(str)
        return ctx

    @cached_property
    def var(self) -> pd.DataFrame | None:
        return pd.read_csv(config.VAR_CSV) if config.VAR_CSV.exists() else None

    @cached_property
    def predictions(self) -> pd.DataFrame | None:
        return pd.read_csv(config.PREDICTIONS_CSV) if config.PREDICTIONS_CSV.exists() else None

    @cached_property
    def evenements(self) -> pd.DataFrame:
        return charger_evenements(self.dates)

    @cached_property
    def seuil_q90(self) -> float:
        if config.QUALITY_JSON.exists():
            return float(json.loads(config.QUALITY_JSON.read_text(encoding="utf-8"))["volatility_q90"])
        return float(self.seances["Volatility_20"].quantile(0.9))

    @cached_property
    def beta(self) -> float:
        """Bêta d'Apple : pente de la régression Return = alpha + bêta × SPX_Return, sur le TRAIN seulement."""
        train = self.seances[self.seances["Date"] <= config.TRAIN_END_DATE].dropna(subset=["Return", "SPX_Return"])
        x, y = train["SPX_Return"].to_numpy(), train["Return"].to_numpy()
        return float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))

    def var_prevue(self, date: str) -> float | None:
        if self.var is None:
            return None
        rows = self.var[self.var["Target_Date"].astype(str) == date]
        return None if rows.empty else float(rows.iloc[0][config.VAR_COLUMN])

    def vol_prevue(self, date: str) -> float | None:
        p = self.predictions
        if p is None or config.VOL_PREDICTION_COLUMN not in p.columns:
            return None
        rows = p[p["Target_Date"].astype(str) == date]
        return None if rows.empty else float(rows.iloc[0][config.VOL_PREDICTION_COLUMN])


def _serie_baisses(returns: list[float]) -> int:
    """Nombre de rendements négatifs consécutifs à la fin de la liste."""
    n = 0
    for r in reversed(returns):
        if r < 0:
            n += 1
        else:
            break
    return n


def _completer_parts(ev: Evidence, beta: float, source_beta: str) -> None:
    """Décomposition marché / spécifique (modèle de marché à un facteur)."""
    ev.beta = beta
    r, m = ev.valeur("rendement"), ev.valeur("rendement_marche")
    if r is None or m is None:
        ev.ajouter("part_marche", None, "indisponible")
        ev.ajouter("part_specifique", None, "indisponible")
        return
    part_m = beta * m
    ev.ajouter("part_marche", part_m, f"calcul : bêta ({beta:.2f}, {source_beta}) × rendement_marche")
    ev.ajouter("part_specifique", r - part_m, "calcul : rendement − part_marche")


def collecter_csv(date: str, d: DonneesLocales) -> Evidence:
    """Voie hors ligne : mêmes faits que collecter_neo4j, lus dans les CSV."""
    ev = Evidence(date=date, backend="csv")
    s = d.seances
    idx = s.index[s["Date"] == date]
    if len(idx) == 0:
        raise ValueError(f"Aucune séance AAPL le {date}")
    i = int(idx[0])
    row, veille = s.iloc[i], (s.iloc[i - 1] if i > 0 else None)
    src = "CSV stock_AAPL_prepared.csv"

    ev.ajouter("rendement", row["Return"], f"{src}, colonne Return")
    ev.ajouter("rendement_marche", row["SPX_Return"], f"{src}, colonne SPX_Return")
    ev.ajouter("variation_vix", row["VIX_Change"], f"{src}, colonne VIX_Change")
    ev.ajouter("niveau_vix", 100 * row["VIX_Level"], f"{src}, colonne VIX_Level × 100")
    ev.ajouter("volume_relatif", float(np.exp(row["Relative_Volume"])), f"{src}, exp(Relative_Volume)")
    ev.ajouter("rsi_veille", None if veille is None else veille["RSI_14"], f"{src}, RSI_14 de la séance précédente")
    ev.ajouter("volatilite_veille", None if veille is None else veille["Volatility_20"], f"{src}, Volatility_20 de la séance précédente")
    ev.ajouter("ecart_tendance_veille", None if veille is None else veille["Close_SMA20_Ratio"], f"{src}, Close_SMA20_Ratio de la séance précédente")
    ev.ajouter("serie_baisses_avant", _serie_baisses(s["Return"].iloc[:i].tolist()), f"{src}, rendements négatifs consécutifs avant la séance")

    pairs = d.contexte[(d.contexte["Date"] == date) & (d.contexte["Ticker"].isin(config.PEERS))]
    ev.ajouter(
        "rendement_pairs",
        float(pairs["Return"].mean()) if len(pairs) else None,
        "CSV market_context_real.csv, moyenne de Return pour " + "/".join(config.PEERS),
    )
    ev.ajouter("var95_prevue", d.var_prevue(date), f"CSV monte_carlo_var_backtest.csv, colonne {config.VAR_COLUMN}")
    ev.ajouter("vol_prevue", d.vol_prevue(date), f"CSV predictions_history.csv, colonne {config.VOL_PREDICTION_COLUMN}")

    evs = d.evenements[d.evenements["seance_impact"] == date]
    ev.evenements = evs[["eventId", "date", "moment", "categorie", "titre", "source", "url"]].to_dict("records")
    ev.ajouter("categories_evenements", sorted({e["categorie"] for e in ev.evenements}), "CSV events_calendar.csv + aapl_earnings_real.csv (séance d'impact)")
    _completer_parts(ev, d.beta, "estimé sur le train")
    return ev


def collecter_neo4j(date: str, driver, database: str, d: DonneesLocales | None = None) -> Evidence:
    """Voie principale : les faits sont lus dans le knowledge graph par 4 requêtes Cypher."""
    ev = Evidence(date=date, backend="neo4j")
    params = {"ticker": config.TICKER, "date": date, "sessionId": f"{config.TICKER}_{date}"}

    def run(nom: str, cypher: str) -> list[dict]:
        ev.requetes.append({"nom": nom, "cypher": cypher, "parametres": params})
        with driver.session(database=database) as session:  # lecture seule : le site est public
            return session.execute_read(lambda tx: tx.run(cypher, parameters=params).data())

    rows = run("Q_SEANCE", Q_SEANCE)
    if not rows:
        raise ValueError(f"Aucune séance AAPL le {date} dans le graphe")
    r = rows[0]
    src = "Cypher Q_SEANCE"
    ev.ajouter("rendement", r["rendement"], f"{src}, TradingSession.return")
    ev.ajouter("rendement_marche", r["rendement_marche"], f"{src}, TradingSession.spxReturn")
    ev.ajouter("variation_vix", r["variation_vix"], f"{src}, TradingSession.vixChange")
    ev.ajouter("niveau_vix", None if r["niveau_vix"] is None else 100 * r["niveau_vix"], f"{src}, TradingSession.vixLevel × 100")
    ev.ajouter("volume_relatif", None if r["volume_relatif_log"] is None else float(np.exp(r["volume_relatif_log"])), f"{src}, exp(TradingSession.relativeVolume)")
    ev.ajouter("rsi_veille", r["rsi_veille"], f"{src}, veille.RSI (veille = séance reliée par NEXT_SESSION)")
    ev.ajouter("volatilite_veille", r["volatilite_veille"], f"{src}, veille.volatility")
    ev.ajouter("ecart_tendance_veille", r["ecart_tendance_veille"], f"{src}, veille.closeSma20Ratio")
    ev.ajouter("var95_prevue", r["var95_prevue"], f"{src}, TradingSession.var95Predicted")
    ev.ajouter("vol_prevue", r["vol_prevue"], f"{src}, TradingSession.volPredicted")

    pairs = run("Q_PAIRS", Q_PAIRS)
    vals = [p["rendement"] for p in pairs if p["rendement"] is not None]
    ev.ajouter("rendement_pairs", float(np.mean(vals)) if vals else None, "Cypher Q_PAIRS, moyenne des pairs CO_MOVES_WITH (" + "/".join(p["ticker"] for p in pairs) + ")")

    serie = run("Q_SERIE", Q_SERIE)
    ev.ajouter("serie_baisses_avant", serie[0]["serie_baisses_avant"] if serie else 0, "Cypher Q_SERIE, chemin NEXT_SESSION*")

    ev.evenements = run("Q_EVENEMENTS", Q_EVENEMENTS)
    ev.ajouter("categories_evenements", sorted({e["categorie"] for e in ev.evenements}), "Cypher Q_EVENEMENTS, (Event)-[:AFFECTS]->(TradingSession)")

    beta = r["beta"]
    if beta is None:
        beta = (d or DonneesLocales()).beta
        source_beta = "estimé sur le train (CSV)"
    else:
        source_beta = "Company.betaMarket dans le graphe"
    _completer_parts(ev, float(beta), source_beta)
    return ev
