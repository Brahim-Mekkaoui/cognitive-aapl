"""Service d'interrogation Neo4j partagé entre les tests, Cypher et le tableau de bord."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from neo4j import Driver
from neo4j.exceptions import DriverError, Neo4jError, ServiceUnavailable

from knowledge_graph.import_graph import open_neo4j

# Le tableau de bord est public : seules des requêtes en lecture sont autorisées.
_WRITE_CLAUSES = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH|ALTER|GRANT|DENY|REVOKE)\b"
    r"|\bCALL\s+(dbms|db\.create|apoc\.(create|merge|refactor|periodic|load|cypher\.run(?!Read)))",
    re.IGNORECASE,
)


class ReadOnlyQueryError(ValueError):
    pass


def ensure_read_only(cypher: str) -> None:
    """Refuse toute requête qui pourrait modifier le graphe (garde-fou en plus de la transaction en lecture)."""
    sans_chaines = re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", "''", cypher)
    sans_commentaires = re.sub(r"//[^\n]*", "", sans_chaines)
    match = _WRITE_CLAUSES.search(sans_commentaires)
    if match:
        raise ReadOnlyQueryError(f"Requête refusée : clause d'écriture « {match.group(0)} » interdite (graphe en lecture seule).")


def _load_volatility_q90(default: float = 0.0229) -> float:
    report_path = Path(__file__).resolve().parent.parent / "data" / "data_quality_report.json"
    if report_path.exists():
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            return round(float(data.get("volatility_q90", default)), 6)
        except Exception:
            pass
    return default


VOLATILITY_Q90_THRESHOLD = _load_volatility_q90()


@dataclass(frozen=True)
class NamedCypherQuery:
    """Requête Cypher documentée exécutable depuis le dashboard."""

    key: str
    title: str
    objective: str
    cypher: str


PREDEFINED_QUERIES: list[NamedCypherQuery] = [
    NamedCypherQuery(
        key="q1_top_volatility",
        title="R1 — Top 10 séances les plus volatiles (AAPL)",
        objective="Identifier les dix séances d'Apple Inc. (AAPL) présentant les niveaux de volatilité les plus élevés.",
        cypher="""
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
RETURN s.date AS date,
       round(s.volatility, 6) AS volatility,
       round(s.return * 100, 2) AS returnPct
ORDER BY s.volatility DESC
LIMIT 10
""".strip(),
    ),
    NamedCypherQuery(
        key="q2_rsi_overbought",
        title="R2 — Séances AAPL en surachat (RSI > 70)",
        objective="Identifier les séances AAPL dont le RSI de Wilder est supérieur à 70.",
        cypher="""
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
WHERE s.RSI > 70
RETURN s.date AS date,
       round(s.close, 2) AS close,
       round(s.RSI, 2) AS RSI
ORDER BY s.date DESC
""".strip(),
    ),
    NamedCypherQuery(
        key="q3_severe_drops",
        title="R3 — Chutes quotidiennes AAPL < -3 %",
        objective="Identifier les séances AAPL présentant un rendement quotidien inférieur à -3 %.",
        cypher="""
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
WHERE s.return < -0.03
RETURN s.date AS date,
       round(s.close, 2) AS close,
       round(s.return * 100, 2) AS returnPct,
       s.volume AS volume
ORDER BY s.return ASC
""".strip(),
    ),
    NamedCypherQuery(
        key="q4_stress_sessions",
        title=f"R4 — Stress de marché (volatilité >= Q90={VOLATILITY_Q90_THRESHOLD:.4f} & rendement < 0)",
        objective="Combiner propriétés de TradingSession (seuil Q90 issu de l'EDA), MarketRegime et relation HAS_SESSION.",
        cypher=f"""
MATCH (c:Company {{ticker: 'AAPL'}})-[:HAS_SESSION]->(s:TradingSession)-[:IN_REGIME]->(r:MarketRegime)
WHERE s.volatility >= {VOLATILITY_Q90_THRESHOLD} AND s.return < 0
RETURN c.ticker AS ticker,
       r.name AS regime,
       s.date AS date,
       round(s.volatility, 6) AS volatility,
       round(s.return * 100, 2) AS returnPct,
       round(s.RSI, 2) AS RSI
ORDER BY s.volatility DESC, s.return ASC
LIMIT 25
""".strip(),
    ),
    NamedCypherQuery(
        key="q5_predictions_models",
        title="R5 — Séances, prédictions et modèles générateurs",
        objective="Parcourir Company -> TradingSession -> Prediction -> PredictionModel.",
        cypher="""
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
      -[:HAS_PREDICTION]->(p:Prediction)-[:GENERATED_BY]->(m:PredictionModel)
RETURN c.ticker AS ticker,
       s.date AS sessionDate,
       p.targetDate AS targetDate,
       p.split AS split,
       m.name AS modelName,
       round(p.predictedReturn * 100, 4) AS predictedReturnPct,
       round(p.actualReturn * 100, 4) AS actualNextReturnPct,
       round(abs(p.predictedReturn - p.actualReturn) * 100, 4) AS absErrorPct
ORDER BY s.date DESC, m.name ASC
LIMIT 30
""".strip(),
    ),
    NamedCypherQuery(
        key="q6_graph_streak_next_session",
        title="R6 — Séquences de 3 baisses + volatilité croissante (NEXT_SESSION)",
        objective=(
            "Motif temporel multi-sauts hétérogène (Company -> Sector, NEXT_SESSION*, Prediction, PredictionModel) ; "
            "plus direct et extensible à longueur variable qu'une série d'auto-jointures ou de LAG() SQL."
        ),
        cypher="""
MATCH (c:Company {ticker: 'AAPL'})-[:BELONGS_TO]->(sec:Sector),
      (c)-[:HAS_SESSION]->(s1:TradingSession)-[:NEXT_SESSION]->(s2:TradingSession)
      -[:NEXT_SESSION]->(s3:TradingSession)-[:NEXT_SESSION]->(s4:TradingSession),
      (s3)-[:HAS_PREDICTION]->(p:Prediction)-[:GENERATED_BY]->(m:PredictionModel)
WHERE s1.return < 0 AND s2.return < 0 AND s3.return < 0
  AND s3.volatility > s1.volatility
  AND m.isSelected = true
RETURN c.ticker AS ticker,
       sec.name AS sector,
       s1.date AS streakStart,
       s3.date AS streakEnd,
       s4.date AS nextSessionDate,
       round(s3.volatility, 5) AS volatilityEnd,
       m.name AS selectedModel,
       round(p.predictedReturn * 100, 4) AS predictedNextPct,
       round(s4.return * 100, 4) AS actualNextPct
ORDER BY s3.date DESC
LIMIT 15
""".strip(),
    ),
    NamedCypherQuery(
        key="q7_multi_company_event_contagion",
        title="R7 (Extension) — Contagion pairs (MSFT/NVDA) lors des événements AAPL",
        objective="Démontrer la valeur d'un graphe multi-actifs en reliant événements AAPL (|Z|>3), régimes et co-mouvements MSFT/NVDA.",
        cypher="""
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(sa:TradingSession)-[:TRIGGERED_BY]->(ev:MarketEvent),
      (sa)-[:IN_REGIME]->(reg:MarketRegime),
      (c)-[:CO_MOVES_WITH]->(peer:Company)-[:HAS_SESSION]->(sp:TradingSession {date: sa.date})
RETURN ev.date AS date,
       ev.category AS eventCategory,
       reg.name AS regime,
       round(sa.return * 100, 2) AS aaplReturnPct,
       peer.ticker AS peerTicker,
       round(sp.return * 100, 2) AS peerReturnPct,
       ev.vixClose AS vixClose
ORDER BY abs(sa.return) DESC, ev.date DESC, peer.ticker ASC
LIMIT 30
""".strip(),
    ),
]


def try_connect_neo4j() -> tuple[Driver | None, str | None, str]:
    """Tente de se connecter à Neo4j via .env ; retourne (driver, error_msg, database)."""
    try:
        driver, database = open_neo4j()
        return driver, None, database
    except (EnvironmentError, ServiceUnavailable, Neo4jError, DriverError, OSError, ValueError) as exc:
        return None, str(exc), "neo4j"


def run_cypher_query(driver: Driver, database: str, cypher: str, params: dict | None = None) -> list[dict]:
    """Exécute une requête Cypher paramétrée, dans une transaction en lecture seule.

    Une requête d'écriture est refusée deux fois : par le contrôle des clauses, puis par Neo4j,
    qui rejette toute écriture dans une transaction ouverte en lecture.
    """
    ensure_read_only(cypher)
    with driver.session(database=database) as session:
        return session.execute_read(lambda tx: tx.run(cypher, parameters=params or {}).data())


def count_company_sessions(driver: Driver, database: str, ticker: str = "AAPL") -> int:
    """Nombre de séances de l'entreprise dans le graphe (0 : base connectée mais pas encore peuplée)."""
    rows = run_cypher_query(
        driver, database,
        "MATCH (:Company {ticker: $ticker})-[:HAS_SESSION]->(s:TradingSession) RETURN count(s) AS n",
        {"ticker": ticker},
    )
    return int(rows[0]["n"]) if rows else 0


def fetch_graph_overview(driver: Driver, database: str) -> dict[str, list[dict]]:
    """Retourne les statistiques de nœuds et de relations du graphe Neo4j."""
    nodes = run_cypher_query(
        driver,
        database,
        "MATCH (n) RETURN labels(n)[0] AS Label, count(n) AS Nombre ORDER BY Nombre DESC",
    )
    rels = run_cypher_query(
        driver,
        database,
        "MATCH ()-[r]->() RETURN type(r) AS Relation, count(r) AS Nombre ORDER BY Nombre DESC",
    )
    return {"nodes": nodes, "relationships": rels}
