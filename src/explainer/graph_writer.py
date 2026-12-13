"""Écriture dans Neo4j de ce dont l'agent a besoin, et de ses explications.

    enrichir_graphe(driver, db)          -> appelé par knowledge_graph/import_graph.py
        * ajoute aux séances AAPL le contexte de marché (spxReturn, vixLevel, vixChange)
          et les prévisions de risque (var95Predicted, volPredicted) ;
        * ajoute le bêta d'Apple (Company.betaMarket) ;
        * crée les nœuds Event (événements datés et sourcés) reliés par AFFECTS à leur séance d'impact ;
        * crée les nœuds ExplanationRule (copie des règles du fichier TOML).
    ecrire_explications(driver, db, liste) -> nœuds Explanation reliés par
        EXPLAINS (séance), CITES (événements), USES_RULE (règles), BASED_ON (prédiction de la veille).

Tout est écrit avec MERGE sur des identifiants stables : relancer ne crée pas de doublon.
"""

from __future__ import annotations

import json

import pandas as pd

from src.explainer import config
from src.explainer.evidence import DonneesLocales
from src.explainer.rules import charger_regles

CONTRAINTES = [
    "CREATE CONSTRAINT explanation_event_id_unique IF NOT EXISTS FOR (e:Event) REQUIRE e.eventId IS UNIQUE",
    "CREATE CONSTRAINT rule_id_unique IF NOT EXISTS FOR (r:ExplanationRule) REQUIRE r.ruleId IS UNIQUE",
    "CREATE CONSTRAINT explanation_id_unique IF NOT EXISTS FOR (x:Explanation) REQUIRE x.explanationId IS UNIQUE",
]


def _nan_to_none(x):
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else x


def enrichir_graphe(driver, database: str = "neo4j") -> dict[str, int]:
    d = DonneesLocales()
    s = d.seances
    var_map = {} if d.var is None else dict(zip(d.var["Target_Date"].astype(str), d.var[config.VAR_COLUMN]))
    vol_map = {}
    if d.predictions is not None and config.VOL_PREDICTION_COLUMN in d.predictions.columns:
        vol_map = dict(zip(d.predictions["Target_Date"].astype(str), d.predictions[config.VOL_PREDICTION_COLUMN]))
    lignes = [
        {
            "sessionId": f"{config.TICKER}_{row.Date}",
            "spxReturn": _nan_to_none(float(row.SPX_Return)),
            "vixLevel": _nan_to_none(float(row.VIX_Level)),
            "vixChange": _nan_to_none(float(row.VIX_Change)),
            "var95Predicted": _nan_to_none(var_map.get(row.Date)),
            "volPredicted": _nan_to_none(vol_map.get(row.Date)),
        }
        for row in s.itertuples()
    ]
    ev = d.evenements.dropna(subset=["seance_impact"])
    evenements = [
        {
            "eventId": r.eventId,
            "date": r.date,
            "moment": r.moment,
            "category": r.categorie,
            "title": r.titre,
            "description": r.description,
            "source": r.source,
            "url": r.url,
            "sessionId": f"{config.TICKER}_{r.seance_impact}",
        }
        for r in ev.itertuples()
    ]
    regles = [
        {
            "ruleId": r.id,
            "name": r.nom,
            "family": r.famille,
            "priority": r.priorite,
            "condition": r.condition_texte(),
            "template": r.phrase,
            "justification": r.justification,
        }
        for r in charger_regles()
    ]

    with driver.session(database=database) as session:
        for c in CONTRAINTES:
            session.run(c)
        session.run(
            """
            UNWIND $rows AS row
            MATCH (t:TradingSession {sessionId: row.sessionId})
            SET t.spxReturn = row.spxReturn, t.vixLevel = row.vixLevel, t.vixChange = row.vixChange,
                t.var95Predicted = row.var95Predicted, t.volPredicted = row.volPredicted
            """,
            rows=lignes,
        )
        session.run("MATCH (c:Company {ticker: $t}) SET c.betaMarket = $beta, c.betaPeriod = $p",
                    t=config.TICKER, beta=d.beta, p=f"train <= {config.TRAIN_END_DATE}")
        session.run(
            """
            UNWIND $rows AS row
            MERGE (e:Event {eventId: row.eventId})
            SET e.date = row.date, e.moment = row.moment, e.category = row.category, e.title = row.title,
                e.description = row.description, e.source = row.source, e.url = row.url
            WITH e, row
            MATCH (t:TradingSession {sessionId: row.sessionId})
            MERGE (e)-[:AFFECTS]->(t)
            """,
            rows=evenements,
        )
        session.run(
            """
            UNWIND $rows AS row
            MERGE (r:ExplanationRule {ruleId: row.ruleId})
            SET r.name = row.name, r.family = row.family, r.priority = row.priority,
                r.condition = row.condition, r.template = row.template, r.justification = row.justification
            """,
            rows=regles,
        )
    return {"seances_enrichies": len(lignes), "evenements": len(evenements), "regles": len(regles)}


def ecrire_explications(driver, database: str, explications: list) -> int:
    rows = []
    for e in explications:
        rows.append(
            {
                "explanationId": f"EXPL_{config.TICKER}_{e.date}",
                "sessionId": f"{config.TICKER}_{e.date}",
                "date": e.date,
                "text": e.texte,
                "evidenceLevel": e.niveau_preuve,
                "marketShare": e.poids_marche,
                "specificShare": e.poids_specifique,
                "beta": e.beta,
                "shapFeatures": [c["variable"] for c in e.shap],
                "shapValues": [c["shap"] for c in e.shap],
                "ruleIds": [c["id"] for c in e.causes + e.aggravants],
                "eventIds": [ev["eventId"] for ev in e.evenements],
                "generatedAt": e.genere_le,
                "trace": json.dumps(e.trace, ensure_ascii=False, default=str),
            }
        )
    with driver.session(database=database) as session:
        session.run(
            """
            UNWIND $rows AS row
            MATCH (t:TradingSession {sessionId: row.sessionId})
            MERGE (x:Explanation {explanationId: row.explanationId})
            SET x.date = row.date, x.text = row.text, x.evidenceLevel = row.evidenceLevel,
                x.marketShare = row.marketShare, x.specificShare = row.specificShare, x.beta = row.beta,
                x.shapFeatures = row.shapFeatures, x.shapValues = row.shapValues,
                x.generatedAt = row.generatedAt, x.trace = row.trace
            REMOVE x.confidence
            MERGE (x)-[:EXPLAINS]->(t)
            WITH x, row, t
            OPTIONAL MATCH (veille:TradingSession)-[:NEXT_SESSION]->(t)
            OPTIONAL MATCH (veille)-[:HAS_PREDICTION]->(p:Prediction)-[:GENERATED_BY]->(:PredictionModel {isSelected: true})
            FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END | MERGE (x)-[:BASED_ON]->(p))
            WITH x, row
            UNWIND (CASE WHEN size(row.ruleIds) = 0 THEN [null] ELSE row.ruleIds END) AS rid
            OPTIONAL MATCH (r:ExplanationRule {ruleId: rid})
            FOREACH (_ IN CASE WHEN r IS NULL THEN [] ELSE [1] END | MERGE (x)-[:USES_RULE]->(r))
            WITH DISTINCT x, row
            UNWIND (CASE WHEN size(row.eventIds) = 0 THEN [null] ELSE row.eventIds END) AS eid
            OPTIONAL MATCH (e:Event {eventId: eid})
            FOREACH (_ IN CASE WHEN e IS NULL THEN [] ELSE [1] END | MERGE (x)-[:CITES]->(e))
            """,
            rows=rows,
        )
    return len(rows)
