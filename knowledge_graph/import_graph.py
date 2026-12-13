"""Couche 5 : Importation transactionnelle, idempotente et multi-entités du graphe Neo4j."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values, load_dotenv
from neo4j import Driver, GraphDatabase

from src.copilot.settings import get_setting
from src.data_acquisition import DEFAULT_COMPANY_NAME, DEFAULT_MARKET, DEFAULT_SECTOR, DEFAULT_TICKER

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CORE_MODEL_EXPORT_ORDER = [
    "Zero_Baseline",
    "Historical_Mean",
    "AR1_Benchmark",
    "Linear_Regression",
    "Ridge",
    "Lasso",
    "ElasticNet",
    "Random_Forest",
    "LightGBM",
]


@dataclass(frozen=True)
class Neo4jConfig:
    """Configuration de connexion lue dans les secrets Streamlit (en ligne) ou le fichier .env (en local).

    Accepte aussi les noms du fichier d'identifiants téléchargé depuis Neo4j Aura (NEO4J_USERNAME).
    Si NEO4J_DATABASE est vide, la base par défaut du serveur est utilisée (voir resolve_database).
    """

    uri: str
    user: str
    password: str
    database: str

    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        load_dotenv()
        uri = get_setting("NEO4J_URI", "bolt://localhost:7687")
        user = get_setting("NEO4J_USER") or get_setting("NEO4J_USERNAME", "neo4j")
        password = get_setting("NEO4J_PASSWORD")
        database = get_setting("NEO4J_DATABASE")
        if not password:
            raise EnvironmentError(
                "NEO4J_PASSWORD est manquant. Définissez vos variables dans un fichier .env "
                "(voir .env.example) ou dans les secrets Streamlit, sans jamais inscrire de mot de passe "
                "en clair dans le code."
            )
        return cls(uri=uri, user=user, password=password, database=database)


CONSTRAINTS_CYPHER = [
    "CREATE CONSTRAINT company_ticker_unique IF NOT EXISTS FOR (c:Company) REQUIRE c.ticker IS UNIQUE",
    "CREATE CONSTRAINT sector_name_unique IF NOT EXISTS FOR (s:Sector) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT market_name_unique IF NOT EXISTS FOR (m:Market) REQUIRE m.name IS UNIQUE",
    "CREATE CONSTRAINT session_id_unique IF NOT EXISTS FOR (t:TradingSession) REQUIRE t.sessionId IS UNIQUE",
    "CREATE CONSTRAINT model_name_unique IF NOT EXISTS FOR (pm:PredictionModel) REQUIRE pm.name IS UNIQUE",
    "CREATE CONSTRAINT prediction_id_unique IF NOT EXISTS FOR (p:Prediction) REQUIRE p.predictionId IS UNIQUE",
    "CREATE CONSTRAINT benchmark_ticker_unique IF NOT EXISTS FOR (b:BenchmarkIndex) REQUIRE b.ticker IS UNIQUE",
    "CREATE CONSTRAINT regime_name_unique IF NOT EXISTS FOR (r:MarketRegime) REQUIRE r.name IS UNIQUE",
    "CREATE CONSTRAINT event_id_unique IF NOT EXISTS FOR (e:MarketEvent) REQUIRE e.eventId IS UNIQUE",
]


def get_driver(config: Neo4jConfig) -> Driver:
    """Crée et vérifie la connectivité d'un driver Neo4j."""
    driver = GraphDatabase.driver(config.uri, auth=(config.user, config.password))
    driver.verify_connectivity()
    return driver


def resolve_database(driver: Driver, database: str | None) -> str:
    """Nom de la base à utiliser : celui configuré, sinon la base par défaut du serveur.

    Sur Neo4j Aura, la base ne s'appelle pas toujours « neo4j » (parfois l'identifiant de l'instance).
    """
    if database:
        return database
    try:
        with driver.session() as session:
            record = session.run("CALL db.info() YIELD name RETURN name").single()
            return record["name"] if record else "neo4j"
    except Exception:  # serveur ancien ou droits restreints
        return "neo4j"


def open_neo4j() -> tuple[Driver, str]:
    """Connexion vérifiée et nom de la base, à partir de la configuration."""
    config = Neo4jConfig.from_env()
    driver = get_driver(config)
    return driver, resolve_database(driver, config.database)


def _chunked(records: list[dict], size: int = 500):
    for i in range(0, len(records), size):
        yield records[i : i + size]


def _safe_float(val, default: float = 0.0) -> float:
    return default if pd.isna(val) else float(val)


def build_session_records(
    df_sessions: pd.DataFrame,
    ticker: str = DEFAULT_TICKER,
    volatility_q90: float = 0.023,
) -> list[dict]:
    """Prépare les enregistrements TradingSession (compatible propriétés Section 9.2 + extension)."""
    records = []
    for _, row in df_sessions.iterrows():
        vol = _safe_float(row.get("Volatility_20"), 0.0)
        records.append(
            {
                "ticker": ticker,
                "sessionId": f"{ticker}_{row['Date']}",
                "date": str(row["Date"]),
                "open": _safe_float(row.get("Open")),
                "high": _safe_float(row.get("High")),
                "low": _safe_float(row.get("Low")),
                "close": _safe_float(row.get("Close")),
                "volume": int(row["Volume"]) if not pd.isna(row.get("Volume")) else 0,
                "return": _safe_float(row.get("Return")),
                "sma7": _safe_float(row.get("SMA_7", row.get("Close"))),
                "sma20": _safe_float(row.get("SMA_20", row.get("Close"))),
                "RSI": _safe_float(row.get("RSI_14"), 50.0),
                "volatility": vol,
                "highLowRange": _safe_float(row.get("High_Low_Range"), 0.0),
                "closeSma20Ratio": _safe_float(row.get("Close_SMA20_Ratio"), 0.0),
                "garmanKlassVol": _safe_float(row.get("GarmanKlass_Vol"), vol),
                "relativeVolume": _safe_float(row.get("Relative_Volume"), 0.0),
                "regimeName": "HighVolRegime" if vol >= volatility_q90 else "NormalVolRegime",
            }
        )
    return records


def build_model_records(summary: dict, df_preds: pd.DataFrame | None = None) -> list[dict]:
    """Prépare les nœuds PredictionModel avec métriques Train/Val/Test et statut de sélection.

    Un modèle appris dont la prévision est constante (ex. Lasso qui élimine toutes les variables) est marqué
    `isDegenerate = true` : il reste dans le graphe pour la traçabilité, mais n'est pas un concurrent distinct.
    """
    from src.modeling import detect_constant_models

    selected_name = summary.get("selected_model_statistical") or summary.get("selected_model_on_validation", "Historical_Mean")
    degenerate = dict(summary.get("degenerate_models") or {})
    if df_preds is not None:
        cols = [m for m in CORE_MODEL_EXPORT_ORDER if m in df_preds.columns]
        degenerate.update(detect_constant_models(df_preds[cols]))
    rows = []
    for model_name, m_metrics in summary.get("metrics", {}).items():
        if model_name not in CORE_MODEL_EXPORT_ORDER:
            continue
        val_m = m_metrics["validation"]
        test_m = m_metrics["test"]
        rows.append(
            {
                "name": model_name,
                "evaluationMetric": (
                    f"Val RMSE={val_m['rmse']:.6f}, Val R2={val_m['r2']:.4f} | "
                    f"Test RMSE={test_m['rmse']:.6f}, Test R2={test_m['r2']:.4f}"
                ),
                "valMae": float(val_m["mae"]),
                "valRmse": float(val_m["rmse"]),
                "valR2": float(val_m["r2"]),
                "testMae": float(test_m["mae"]),
                "testRmse": float(test_m["rmse"]),
                "testR2": float(test_m["r2"]),
                "testDirectionalAccuracy": float(test_m.get("directional_accuracy", 0.0)),
                "isSelected": bool(model_name == selected_name),
                "isDegenerate": model_name in degenerate,
                "degenerateNote": degenerate.get(model_name, ""),
            }
        )
    return rows


def build_prediction_records(df_preds: pd.DataFrame, ticker: str = DEFAULT_TICKER) -> list[dict]:
    """Prépare les nœuds Prediction pour chaque modèle présent dans predictions_history.csv."""
    available_models = [m for m in CORE_MODEL_EXPORT_ORDER if m in df_preds.columns]
    pred_rows = []
    for _, row in df_preds.iterrows():
        pred_date = str(row["Date"])
        target_date = str(row["Target_Date"])
        session_id = f"{ticker}_{pred_date}"
        abs_ret = float(row["Actual_Abs_Return"]) if "Actual_Abs_Return" in df_preds.columns else abs(float(row["Actual_Next_Return"]))
        for model_name in available_models:
            pred_rows.append(
                {
                    "predictionId": f"{ticker}_{pred_date}_{model_name}",
                    "sessionId": session_id,
                    "modelName": model_name,
                    "predictedReturn": float(row[model_name]),
                    "actualReturn": float(row["Actual_Next_Return"]),
                    "actualAbsReturn": abs_ret,
                    "predictionDate": pred_date,
                    "targetDate": target_date,
                    "split": str(row["Split"]),
                }
            )
    return pred_rows


def _tx_run_query(tx, query: str, **params) -> None:
    tx.run(query, **params)


def import_knowledge_graph(
    prepared_csv: Path = PROJECT_ROOT / "data/stock_AAPL_prepared.csv",
    predictions_csv: Path = PROJECT_ROOT / "models/predictions_history.csv",
    summary_json: Path = PROJECT_ROOT / "models/modeling_summary.json",
    quality_json: Path = PROJECT_ROOT / "data/data_quality_report.json",
    eda_json: Path = PROJECT_ROOT / "data/eda_report.json",
    market_context_csv: Path = PROJECT_ROOT / "data/market_context_real.csv",
    ticker: str = DEFAULT_TICKER,
    company_name: str = DEFAULT_COMPANY_NAME,
    sector_name: str = DEFAULT_SECTOR,
    market_name: str = DEFAULT_MARKET,
) -> dict[str, int]:
    """Peuple Neo4j de manière transactionnelle, reproductible et idempotente (contraintes + MERGE)."""
    df_sessions = pd.read_csv(prepared_csv).sort_values("Date").reset_index(drop=True)
    df_preds = pd.read_csv(predictions_csv)
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    vol_q90 = (
        float(json.loads(quality_json.read_text(encoding="utf-8")).get("volatility_q90", 0.023))
        if quality_json.exists()
        else float(df_sessions["Volatility_20"].quantile(0.90))
    )

    session_records = build_session_records(df_sessions, ticker=ticker, volatility_q90=vol_q90)
    model_records = build_model_records(summary, df_preds)
    pred_records = build_prediction_records(df_preds, ticker=ticker)

    driver, database = open_neo4j()
    try:
        with driver.session(database=database) as session:
            # 1. Contraintes d'unicité (DDL hors transaction d'écriture de données)
            for stmt in CONSTRAINTS_CYPHER:
                session.run(stmt)

            # 2. Référentiel : Company, Sector, Market, Regimes, Benchmarks, Pairs sectoriels
            session.execute_write(
                _tx_run_query,
                """
                MERGE (s:Sector {name: $sector_name})
                MERGE (m:Market {name: $market_name})
                MERGE (c:Company {ticker: $ticker})
                SET c.name = $company_name
                MERGE (c)-[:BELONGS_TO]->(s)
                MERGE (c)-[:LISTED_ON]->(m)
                MERGE (rh:MarketRegime {name: 'HighVolRegime'})
                SET rh.description = 'Volatilité 20j >= 90e percentile', rh.threshold = $vol_q90
                MERGE (rn:MarketRegime {name: 'NormalVolRegime'})
                SET rn.description = 'Volatilité 20j < 90e percentile', rn.threshold = $vol_q90
                WITH c, s, m
                UNWIND [
                    {ticker: 'MSFT', name: 'Microsoft Corporation'},
                    {ticker: 'NVDA', name: 'NVIDIA Corporation'}
                ] AS peer
                MERGE (p:Company {ticker: peer.ticker})
                SET p.name = peer.name
                MERGE (p)-[:BELONGS_TO]->(s)
                MERGE (p)-[:LISTED_ON]->(m)
                MERGE (c)-[:CO_MOVES_WITH]->(p)
                MERGE (p)-[:CO_MOVES_WITH]->(c)
                WITH c
                UNWIND [
                    {ticker: 'SPY', name: 'SPDR S&P 500 ETF Trust', market: 'NYSE Arca'},
                    {ticker: 'QQQ', name: 'Invesco QQQ Trust (NASDAQ-100)', market: 'NASDAQ'},
                    {ticker: '^VIX', name: 'CBOE Volatility Index', market: 'CBOE'}
                ] AS idx
                MERGE (b:BenchmarkIndex {ticker: idx.ticker})
                SET b.name = idx.name, b.market = idx.market
                MERGE (c)-[:BENCHMARKED_AGAINST]->(b)
                """,
                ticker=ticker,
                company_name=company_name,
                sector_name=sector_name,
                market_name=market_name,
                vol_q90=vol_q90,
            )

            # 3. Séances AAPL + régime de volatilité (par transactions gérées)
            for batch in _chunked(session_records, size=400):
                session.execute_write(
                    _tx_run_query,
                    """
                    MATCH (c:Company {ticker: $ticker})
                    UNWIND $rows AS row
                    MERGE (t:TradingSession {sessionId: row.sessionId})
                    SET t.ticker = row.ticker,
                        t.date = row.date,
                        t.open = row.open,
                        t.high = row.high,
                        t.low = row.low,
                        t.close = row.close,
                        t.volume = row.volume,
                        t.return = row.return,
                        t.sma7 = row.sma7,
                        t.sma20 = row.sma20,
                        t.RSI = row.RSI,
                        t.volatility = row.volatility,
                        t.highLowRange = row.highLowRange,
                        t.closeSma20Ratio = row.closeSma20Ratio,
                        t.garmanKlassVol = row.garmanKlassVol,
                        t.relativeVolume = row.relativeVolume
                    MERGE (c)-[:HAS_SESSION]->(t)
                    WITH t, row
                    MATCH (r:MarketRegime {name: row.regimeName})
                    MERGE (t)-[:IN_REGIME]->(r)
                    """,
                    ticker=ticker,
                    rows=batch,
                )

            # 4. Séances pairs MSFT & NVDA (sur les mêmes dates pour permettre la comparaison multi-actifs)
            if market_context_csv.exists():
                ctx = pd.read_csv(market_context_csv)
                valid_dates = set(df_sessions["Date"].astype(str))
                for peer_sym in ("MSFT", "NVDA"):
                    sub = ctx[(ctx["Ticker"] == peer_sym) & (ctx["Date"].isin(valid_dates))].dropna(subset=["Return", "Volatility_20"])
                    peer_records = build_session_records(sub, ticker=peer_sym, volatility_q90=vol_q90)
                    for batch in _chunked(peer_records, size=400):
                        session.execute_write(
                            _tx_run_query,
                            """
                            MATCH (c:Company {ticker: $peer})
                            UNWIND $rows AS row
                            MERGE (t:TradingSession {sessionId: row.sessionId})
                            SET t.ticker = row.ticker,
                                t.date = row.date,
                                t.open = row.open,
                                t.high = row.high,
                                t.low = row.low,
                                t.close = row.close,
                                t.volume = row.volume,
                                t.return = row.return,
                                t.volatility = row.volatility
                            MERGE (c)-[:HAS_SESSION]->(t)
                            """,
                            peer=peer_sym,
                            rows=batch,
                        )

            # 5. Chaîne temporelle NEXT_SESSION (AAPL)
            next_pairs = [
                {
                    "prevId": f"{ticker}_{df_sessions.loc[i, 'Date']}",
                    "nextId": f"{ticker}_{df_sessions.loc[i + 1, 'Date']}",
                }
                for i in range(len(df_sessions) - 1)
            ]
            for batch in _chunked(next_pairs, size=500):
                session.execute_write(
                    _tx_run_query,
                    """
                    UNWIND $pairs AS pair
                    MATCH (t1:TradingSession {sessionId: pair.prevId})
                    MATCH (t2:TradingSession {sessionId: pair.nextId})
                    MERGE (t1)-[:NEXT_SESSION]->(t2)
                    """,
                    pairs=batch,
                )

            # 6. Événements de marché vérifiés (outliers |Z|>3 <-> résultats / chocs macro)
            if eda_json.exists():
                eda_data = json.loads(eda_json.read_text(encoding="utf-8"))
                event_rows = [
                    {
                        "eventId": f"EVENT_{ticker}_{ev['date']}",
                        "sessionId": f"{ticker}_{ev['date']}",
                        "date": ev["date"],
                        "category": ev["category"],
                        "returnPct": float(ev["return_pct"]),
                        "zScore": float(ev["z_score"]),
                        "spyReturnPct": ev.get("spy_return_pct"),
                        "vixClose": ev.get("vix_close"),
                        "surprisePct": ev.get("earnings_surprise_pct"),
                    }
                    for ev in eda_data.get("verified_outliers", [])
                ]
                if event_rows:
                    session.execute_write(
                        _tx_run_query,
                        """
                        UNWIND $events AS ev
                        MERGE (e:MarketEvent {eventId: ev.eventId})
                        SET e.date = ev.date,
                            e.category = ev.category,
                            e.returnPct = ev.returnPct,
                            e.zScore = ev.zScore,
                            e.spyReturnPct = ev.spyReturnPct,
                            e.vixClose = ev.vixClose,
                            e.surprisePct = ev.surprisePct
                        WITH e, ev
                        MATCH (t:TradingSession {sessionId: ev.sessionId})
                        MERGE (t)-[:TRIGGERED_BY]->(e)
                        """,
                        events=event_rows,
                    )

            # 7. Modèles prédictifs et Prédictions (transactions explicites)
            session.execute_write(
                _tx_run_query,
                """
                UNWIND $models AS m
                MERGE (pm:PredictionModel {name: m.name})
                SET pm.evaluationMetric = m.evaluationMetric,
                    pm.valMae = m.valMae,
                    pm.valRmse = m.valRmse,
                    pm.valR2 = m.valR2,
                    pm.testMae = m.testMae,
                    pm.testRmse = m.testRmse,
                    pm.testR2 = m.testR2,
                    pm.testDirectionalAccuracy = m.testDirectionalAccuracy,
                    pm.isSelected = m.isSelected,
                    pm.isDegenerate = m.isDegenerate,
                    pm.degenerateNote = m.degenerateNote
                """,
                models=model_records,
            )

            for batch in _chunked(pred_records, size=500):
                session.execute_write(
                    _tx_run_query,
                    """
                    UNWIND $preds AS row
                    MATCH (t:TradingSession {sessionId: row.sessionId})
                    MATCH (pm:PredictionModel {name: row.modelName})
                    MERGE (p:Prediction {predictionId: row.predictionId})
                    SET p.predictedReturn = row.predictedReturn,
                        p.actualReturn = row.actualReturn,
                        p.actualAbsReturn = row.actualAbsReturn,
                        p.predictionDate = row.predictionDate,
                        p.targetDate = row.targetDate,
                        p.split = row.split
                    MERGE (t)-[:HAS_PREDICTION]->(p)
                    MERGE (p)-[:GENERATED_BY]->(pm)
                    """,
                    preds=batch,
                )

            counts = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS total"
            ).data()
            return {row["label"]: int(row["total"]) for row in counts}
    finally:
        driver.close()


def import_explainer_layer() -> dict[str, int]:
    """Couche de l'agent explicatif (contexte de marché, Event, ExplanationRule).

    Le code est dans src/explainer/graph_writer.py pour rester séparé de l'import de base.
    """
    from src.explainer.graph_writer import enrichir_graphe

    driver, database = open_neo4j()
    try:
        return enrichir_graphe(driver, database)
    finally:
        driver.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Peuple Neo4j (local ou Aura) avec le graphe du projet. Import idempotent : relançable sans doublon.")
    parser.add_argument("--env-file", type=Path, default=None,
                        help="Fichier d'identifiants (par exemple celui téléchargé depuis Neo4j Aura). "
                             "Par défaut : le fichier .env du projet.")
    cli = parser.parse_args()
    if cli.env_file is not None:
        if not cli.env_file.exists():
            parser.error(f"Fichier introuvable : {cli.env_file}")
        values = {k: (v or "").strip() for k, v in dotenv_values(cli.env_file).items()}
        # Le fichier prime sur le .env local, y compris pour les clés absentes (valeur vide = défaut).
        os.environ["NEO4J_URI"] = values.get("NEO4J_URI", "")
        os.environ["NEO4J_USER"] = values.get("NEO4J_USER") or values.get("NEO4J_USERNAME", "neo4j")
        os.environ["NEO4J_PASSWORD"] = values.get("NEO4J_PASSWORD", "")
        os.environ["NEO4J_DATABASE"] = values.get("NEO4J_DATABASE", "")
        print(f"Identifiants lus dans {cli.env_file} : {os.getenv('NEO4J_URI')}")
    summary_counts = import_knowledge_graph()
    print("Importation transactionnelle Neo4j terminée :", summary_counts)
    print("Couche agent explicatif :", import_explainer_layer())
