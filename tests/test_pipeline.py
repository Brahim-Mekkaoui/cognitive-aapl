"""Tests complets d'intégrité : données, causalité, métriques ML, OWL/SHACL, import Neo4j."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPARED_CSV = PROJECT_ROOT / "data" / "stock_AAPL_prepared.csv"
ONTOLOGY_OWL = PROJECT_ROOT / "ontology" / "financial_ontology.owl"
SHACL_TTL = PROJECT_ROOT / "ontology" / "financial_shapes.ttl"
SUMMARY_JSON = PROJECT_ROOT / "models" / "modeling_summary.json"


@pytest.fixture(scope="module")
def df_prepared():
    return pd.read_csv(PREPARED_CSV, parse_dates=["Date"])


def test_audit_rejects_ohlc_violation():
    from src.data_preparation import audit_and_clean_raw

    bad = pd.DataFrame({
        "Date": ["2024-01-02"], "Open": [100], "High": [90],
        "Low": [95], "Close": [97], "Volume": [1000],
    })
    with pytest.raises(ValueError, match="ohlc"):
        audit_and_clean_raw(bad)


def test_indicators_are_strictly_causal():
    """Perturber la dernière ligne ne doit modifier AUCUN indicateur passé."""
    from src.data_preparation import add_financial_indicators

    raw = pd.read_csv(PROJECT_ROOT / "data" / "stock_AAPL_1500.csv")
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values("Date").reset_index(drop=True)

    original = add_financial_indicators(raw.copy())
    perturbed = raw.copy()
    perturbed.loc[perturbed.index[-1], "Close"] *= 1.5
    perturbed.loc[perturbed.index[-1], "High"] *= 1.5
    perturbed = add_financial_indicators(perturbed)

    checked_cols = [
        "Return", "SMA_7", "SMA_20", "RSI_14", "Volatility_20",
        "Close_SMA20_Ratio", "SMA7_SMA20_Ratio", "GarmanKlass_Vol",
        "Realized_Vol_5d", "Relative_Volume", "MACD_Signal", "BB_Width",
    ]
    for col in checked_cols:
        orig_vals = original[col].iloc[:-1].dropna()
        pert_vals = perturbed[col].iloc[:-1].dropna()
        np.testing.assert_allclose(orig_vals.values, pert_vals.values, rtol=1e-12, err_msg=f"Fuite du futur dans {col}")


def test_wilder_rsi_bounds(df_prepared):
    rsi = df_prepared["RSI_14"].dropna()
    assert rsi.min() >= 0.0
    assert rsi.max() <= 100.0


def test_chronological_split_no_overlap_and_exact_target_shift(df_prepared):
    from src.modeling import TARGET_ABS_COLUMN, TARGET_COLUMN, build_supervised_dataset, chronological_split

    df_sup = build_supervised_dataset(df_prepared)
    train, val, test = chronological_split(df_sup)

    assert pd.to_datetime(train["Date"]).max() < pd.to_datetime(val["Date"]).min()
    assert pd.to_datetime(val["Date"]).max() < pd.to_datetime(test["Date"]).min()
    assert TARGET_COLUMN in df_sup.columns
    assert TARGET_ABS_COLUMN in df_sup.columns
    # Vérifier exactitude du shift(-1) sur la première ligne
    assert np.isclose(df_sup.loc[0, TARGET_COLUMN], df_prepared.loc[1, "Return"])


def test_advanced_features_complete_and_finite(df_prepared):
    from src.data_preparation import ALL_FEATURE_COLUMNS

    for col in ALL_FEATURE_COLUMNS:
        assert col in df_prepared.columns, f"Feature manquante : {col}"
        assert df_prepared[col].isna().sum() == 0, f"NaN dans {col}"
        assert np.isfinite(df_prepared[col].to_numpy(dtype=float)).all(), f"Infini dans {col}"


def test_compute_metrics_diebold_mariano_and_bootstrap():
    """Tests unitaires sur les métriques, Diebold-Mariano, bootstrap et backtest économique."""
    from src.modeling import (
        _evaluate_economic_strategy,
        block_bootstrap_rmse_ci,
        compute_metrics,
        diebold_mariano_test,
    )

    rng = np.random.RandomState(0)
    y = rng.normal(0.0, 0.015, size=200)
    exact = compute_metrics(y, y)
    assert np.isclose(exact.rmse, 0.0)
    assert np.isclose(exact.r2, 1.0)

    # Zero prediction doit renvoyer directional_accuracy = 0.0
    z_m = compute_metrics(y, np.zeros_like(y))
    assert z_m.directional_accuracy == 0.0
    assert np.isclose(z_m.r2_oos_vs_zero, 0.0)

    # Diebold-Mariano : modèle identique -> DM=0, p=1 ; modèle bien meilleur -> p < 0.01
    dm_eq, p_eq = diebold_mariano_test(y, y * 0.5, y * 0.5)
    assert dm_eq == 0.0 and np.isclose(p_eq, 1.0)
    dm_better, p_better = diebold_mariano_test(y, y * 0.9, rng.normal(0, 0.05, size=200))
    assert dm_better < 0 and p_better < 0.01

    ci = block_bootstrap_rmse_ci(y, y * 0.5, baseline_pred=np.zeros_like(y), n_bootstrap=200, block_size=10)
    assert ci["ci_lower_95"] <= ci["rmse_mean"] <= ci["ci_upper_95"]

    eco = _evaluate_economic_strategy(y, np.ones_like(y), cost_bps_list=(0.0, 10.0))
    assert eco["cost_10bps"]["annualized_return_pct"] <= eco["cost_0bps"]["annualized_return_pct"]


def test_owl_ontology_shacl_and_axioms():
    """Vérifie schéma OWL 2, propriétés alignées Neo4j, cohérence axiomatique et conformité SHACL."""
    from pyshacl import validate as shacl_validate
    from rdflib import Graph, OWL, RDF

    from src.ontology_builder import FIN, _validate_logical_axioms

    g = Graph()
    g.parse(str(ONTOLOGY_OWL), format="xml")

    required_classes = [FIN.Company, FIN.Sector, FIN.Market, FIN.TradingSession, FIN.Prediction, FIN.PredictionModel]
    for cls in required_classes:
        assert (cls, RDF.type, OWL.Class) in g, f"Classe manquante : {cls}"

    # Propriétés d'alignement OWL <-> Neo4j anciennement manquantes
    for dp in ["sessionId", "rsi14", "volatility20", "highLowRange", "predictionId", "actualReturn", "split", "isSelected"]:
        assert (FIN[dp], RDF.type, OWL.DatatypeProperty) in g, f"DatatypeProperty manquante : {dp}"

    axiom_res = _validate_logical_axioms(g)
    assert axiom_res["axioms_consistent"] is True, f"Incohérence axiomes OWL : {axiom_res}"

    sg = Graph()
    sg.parse(str(SHACL_TTL), format="turtle")
    conforms, _, report_text = shacl_validate(g, shacl_graph=sg, ont_graph=g, inference="rdfs")
    assert conforms is True, f"Échec validation SHACL :\n{report_text}"


def test_neo4j_import_builders_and_transactions(monkeypatch, df_prepared):
    """Teste Neo4jConfig sans secret en dur, builders de records et usage explicite d'execute_write."""
    from knowledge_graph.import_graph import (
        Neo4jConfig,
        build_model_records,
        build_prediction_records,
        build_session_records,
        import_knowledge_graph,
    )

    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    with patch("knowledge_graph.import_graph.load_dotenv"):
        with pytest.raises(EnvironmentError, match="NEO4J_PASSWORD"):
            Neo4jConfig.from_env()

    recs = build_session_records(df_prepared.head(3), ticker="AAPL", volatility_q90=0.022)
    assert len(recs) == 3
    assert recs[0]["sessionId"].startswith("AAPL_")
    assert recs[0]["regimeName"] in ("HighVolRegime", "NormalVolRegime")

    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    m_recs = build_model_records(summary)
    assert any(m["name"] == "Historical_Mean" for m in m_recs)
    assert sum(1 for m in m_recs if m["isSelected"]) == 1

    preds_df = pd.read_csv(PROJECT_ROOT / "models" / "predictions_history.csv").head(3)
    p_recs = build_prediction_records(preds_df)
    assert len(p_recs) >= 3
    assert {"predictionId", "predictedReturn", "actualReturn", "split"}.issubset(p_recs[0].keys())

    # Test mocké de l'import transactionnel complet (execute_write)
    mock_session = MagicMock()
    mock_session.run.return_value.data.return_value = [{"label": "TradingSession", "total": 1500}]
    mock_driver = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    monkeypatch.setenv("NEO4J_PASSWORD", "dummy_test_only")
    with patch("knowledge_graph.import_graph.get_driver", return_value=mock_driver):
        counts = import_knowledge_graph(
            prepared_csv=PREPARED_CSV,
            predictions_csv=PROJECT_ROOT / "models" / "predictions_history.csv",
            summary_json=SUMMARY_JSON,
            quality_json=PROJECT_ROOT / "data" / "data_quality_report.json",
            eda_json=PROJECT_ROOT / "data" / "eda_report.json",
            market_context_csv=PROJECT_ROOT / "data" / "market_context_real.csv",
        )
    assert counts["TradingSession"] == 1500
    assert mock_session.execute_write.call_count >= 5


def test_modeling_summary_has_advanced_fields():
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    required_keys = [
        "selected_model_on_validation",
        "selected_model_statistical",
        "validation_dm_vs_baseline",
        "base_7_ablation_metrics",
        "diebold_mariano_tests",
        "bootstrap_confidence_intervals",
        "walk_forward_results",
        "volatility_prediction",
        "volatility_diebold_mariano",
        "direction_classification",
        "multi_horizon_results",
        "exogenous_context_extension",
        "economic_evaluation_test",
        "shap_values_rf",
        "shap_values_volatility_rf",
        "permutation_importance_volatility_rf",
        "overfitting_analysis",
        "artifacts_metadata",
    ]
    for key in required_keys:
        assert key in summary, f"Champ avancé manquant : {key}"


def test_exogenous_features_have_no_future_leak(tmp_path):
    """v3 : modifier le contexte de marché du dernier jour ne doit changer aucune ligne antérieure."""
    import shutil
    from pathlib import Path

    import pandas as pd

    from src.data_preparation import (
        EXOGENOUS_FEATURE_COLUMNS,
        add_exogenous_features,
        add_financial_indicators,
        audit_and_clean_raw,
    )

    data_dir = Path("data")
    raw, _ = audit_and_clean_raw(pd.read_csv(data_dir / "stock_AAPL_1500.csv"))
    base = add_financial_indicators(raw)
    original = add_exogenous_features(base, data_dir)

    for name in ["market_context_real.csv", "aapl_earnings_real.csv"]:
        shutil.copy(data_dir / name, tmp_path / name)
    ctx = pd.read_csv(tmp_path / "market_context_real.csv")
    last_day = str(pd.to_datetime(base["Date"]).iloc[-1].date())
    mask = ctx["Date"] == last_day
    ctx.loc[mask, "Close"] = ctx.loc[mask, "Close"] * 1.5
    ctx.to_csv(tmp_path / "market_context_real.csv", index=False)
    perturbed = add_exogenous_features(base, tmp_path)

    for col in EXOGENOUS_FEATURE_COLUMNS:
        pd.testing.assert_series_equal(
            original[col].iloc[:-1].reset_index(drop=True),
            perturbed[col].iloc[:-1].reset_index(drop=True),
            check_names=False,
        )


def test_earnings_flag_marks_session_before_reaction():
    """Earnings_Next_Session = 1 le jour de la publication (après clôture) : la réaction a lieu en t+1."""
    import pandas as pd

    df = pd.read_csv("data/stock_AAPL_prepared.csv")
    flagged = set(df.loc[df["Earnings_Next_Session"] == 1, "Date"])
    assert "2026-07-30" in flagged  # publication du 30/07/2026 après clôture, chute de -7,35 % le 31/07
    assert (df.loc[df["Earnings_Next_Session"] == 1, "Days_To_Earnings"] == 0).all()
