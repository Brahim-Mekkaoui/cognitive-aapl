"""Tests des contrôles de robustesse et des garde-fous de reproductibilité."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modeling import detect_constant_models
from src.robustness_checks import (
    annualized_return_definitions,
    minimum_detectable_r2,
    power_for_r2,
    vol_managed_vs_buy_and_hold,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDS_CSV = PROJECT_ROOT / "models" / "predictions_history.csv"
SUMMARY_JSON = PROJECT_ROOT / "models" / "modeling_summary.json"


def test_detect_constant_models_ignore_les_baselines():
    preds = pd.DataFrame(
        {
            "Zero_Baseline": np.zeros(50),
            "Historical_Mean": np.full(50, 0.0008),
            "Lasso": np.full(50, 0.0008),
            "Ridge": np.linspace(-0.01, 0.01, 50),
        }
    )
    out = detect_constant_models(preds)
    assert set(out) == {"Lasso"}


def test_cagr_et_surestimation_de_la_moyenne_composee():
    close = pd.Series([100.0, 110.0, 99.0, 120.0, 108.0, 130.0])
    dates = pd.Series(pd.date_range("2020-01-01", periods=6, freq="73D"))
    d = annualized_return_definitions(close, dates)
    annees = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    assert d["cagr_compose"] == pytest.approx((130.0 / 100.0) ** (1 / annees) - 1)
    # (1 + moyenne)^252 − 1 est toujours au-dessus de moyenne × 252 : ce n'est pas un rendement réalisé
    assert d["moyenne_composee_(1+m)^252-1"] > d["moyenne_arithmetique_x252"]


@pytest.mark.skipif(not (PROJECT_ROOT / "data" / "eda_report.json").exists(), reason="rapport EDA absent")
def test_rendement_annualise_du_rapport_est_le_taux_compose():
    eda = json.loads((PROJECT_ROOT / "data" / "eda_report.json").read_text(encoding="utf-8"))
    prepared = pd.read_csv(PROJECT_ROOT / "data" / "stock_AAPL_prepared.csv")
    ret = prepared["Return"].dropna()
    cagr = (1 + ret).prod() ** (252 / len(ret)) - 1
    assert eda["annualized_return"] == pytest.approx(cagr, rel=1e-4)  # CSV arrondi à 6 décimales
    assert eda["annualized_return"] < eda["annualized_return_arithmetic"]


def test_puissance_statistique_coherente():
    mde = minimum_detectable_r2(225)
    assert 0.02 < mde < 0.05
    assert power_for_r2(mde, 225) == pytest.approx(0.80, abs=0.01)
    assert power_for_r2(0.005, 225) < 0.25


@pytest.mark.skipif(not PREDS_CSV.exists(), reason="artefacts de modélisation absents")
def test_modeles_degeneres_reels_et_graphe():
    from knowledge_graph.import_graph import build_model_records

    preds = pd.read_csv(PREDS_CSV)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    recs = {r["name"]: r for r in build_model_records(summary, preds)}
    for name in ("Lasso", "ElasticNet", "LightGBM"):
        assert recs[name]["isDegenerate"] and recs[name]["degenerateNote"]
    for name in ("Zero_Baseline", "Historical_Mean", "Ridge", "Random_Forest"):
        assert not recs[name]["isDegenerate"]


@pytest.mark.skipif(not PREDS_CSV.exists(), reason="artefacts de modélisation absents")
def test_strategie_vol_geree_reproduit_le_backtest_et_reste_non_significative():
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    ref = summary["economic_evaluation_test"]
    res = vol_managed_vs_buy_and_hold(pd.read_csv(PREDS_CSV))
    assert res["sharpe_vol_geree"] == pytest.approx(ref["Vol_Managed_RidgeVol"]["cost_10bps"]["sharpe"], abs=1e-3)
    assert res["sharpe_achat_simple"] == pytest.approx(ref["Buy_and_Hold_AAPL"]["cost_10bps"]["sharpe"], abs=1e-3)
    # Sharpe équivalent : l'écart n'est pas significatif
    assert res["test_ecart_sharpe"]["p_value_bilaterale"] > 0.05


@pytest.mark.skipif(not SUMMARY_JSON.exists(), reason="artefacts de modélisation absents")
def test_date_fin_entrainement_lue_dans_le_resume():
    from src.explainer import config

    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert config.TRAIN_END_DATE == summary["splits"]["train"]["end_date"]


def test_requirements_figes_et_pytest_present():
    lignes = [
        l.strip()
        for l in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.startswith("#")
    ]
    assert all("==" in l for l in lignes), "toutes les dépendances doivent être figées (==)"
    assert any(l.startswith("pytest==") for l in lignes)


def test_python_docker_aligne_sur_les_modeles():
    meta_path = PROJECT_ROOT / "models" / "model_artifacts_metadata.json"
    if not meta_path.exists():
        pytest.skip("métadonnées des modèles absentes")
    py = json.loads(meta_path.read_text(encoding="utf-8"))["python_version"]
    major_minor = ".".join(py.split(".")[:2])
    docker = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(rf"FROM python:{re.escape(major_minor)}", docker)


def test_docker_compose_sans_mot_de_passe_par_defaut():
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "change_me" not in compose
    assert "NEO4J_PASSWORD:?" in compose
    assert '"127.0.0.1:7687:7687"' in compose
