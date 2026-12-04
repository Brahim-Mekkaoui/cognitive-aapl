"""Tests de la couche Monte Carlo (v4) : simulation, backtests de VaR, block bootstrap, absence de fuite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src import monte_carlo as mc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MC_JSON = PROJECT_ROOT / "models" / "monte_carlo_v4.json"


def test_monte_carlo_var_es_converge_to_closed_form():
    """Avec 400 000 tirages normaux, la VaR/ES 99 % simulée doit coller à la formule fermée."""
    rng = np.random.default_rng(0)
    sigma = 0.02
    sims = mc.simulate_returns(0.0, sigma, "normal", 5.0, 400_000, rng)
    var, es = mc.var_es_from_sims(sims, 0.01)
    z = stats.norm.ppf(0.99)
    assert abs(var - sigma * z) / (sigma * z) < 0.01
    assert abs(es - sigma * stats.norm.pdf(z) / 0.01) / (sigma * stats.norm.pdf(z) / 0.01) < 0.015


def test_student_tails_are_heavier_than_normal():
    rng = np.random.default_rng(1)
    v_n, _ = mc.var_es_from_sims(mc.simulate_returns(0, 1, "normal", 4, 200_000, rng), 0.01)
    v_t, _ = mc.var_es_from_sims(mc.simulate_returns(0, np.sqrt(2 / 4), "student", 4, 200_000, rng), 0.01)
    assert v_t > v_n  # à variance égale, la Student(4) a une VaR 99 % plus grande


def test_kupiec_and_christoffersen_behave():
    rng = np.random.default_rng(2)
    good = rng.random(2000) < 0.01
    assert mc.kupiec_pof(good, 0.01)["p_value"] > 0.01
    bad = rng.random(2000) < 0.05
    assert mc.kupiec_pof(bad, 0.01)["p_value"] < 1e-6
    clustered = np.zeros(500, dtype=bool)
    clustered[100:110] = True
    assert mc.christoffersen_independence(clustered)["p_value"] < 0.01


def test_block_bootstrap_detects_real_gain_and_not_noise():
    rng = np.random.default_rng(3)
    y = np.abs(rng.standard_normal(600))
    same = mc.block_bootstrap_test(y, y + rng.normal(0, 0.3, 600), y + rng.normal(0, 0.3, 600), n_boot=2000)
    better = mc.block_bootstrap_test(y, y + rng.normal(0, 0.1, 600), y + rng.normal(0, 0.5, 600), n_boot=2000)
    assert same["p_value_bilaterale"] > 0.05
    assert better["p_value_unilaterale"] < 0.01
    lo, hi = better["ic95_r2_pct"]
    assert lo > 0 and hi > lo


def test_block_indices_keep_time_order_inside_blocks():
    idx = mc._block_indices(100, 10, np.random.default_rng(4), "circulaire")
    assert len(idx) == 100
    for k in range(0, 100, 10):
        blk = idx[k:k + 10]
        assert np.all(np.diff(blk) % 100 == 1)


def test_calibration_uses_only_training_window():
    """Modifier les rendements hors échantillon ne doit changer ni la prédiction ni la calibration du jour."""
    from src.modeling import TARGET_ABS_COLUMN, TARGET_COLUMN, build_supervised_dataset

    df = build_supervised_dataset(pd.read_csv(PROJECT_ROOT / "data" / "stock_AAPL_prepared.csv"))
    wf_a = mc.walk_forward_with_calibration(df)
    m = int(wf_a["refit_start"].iloc[-1])          # début du dernier bloc hors échantillon
    df_b = df.copy()
    df_b.loc[df_b.index[m:], [TARGET_COLUMN, TARGET_ABS_COLUMN]] *= 10   # on « truque » le futur
    wf_b = mc.walk_forward_with_calibration(df_b)
    for col in ["Ridge_v3", "Hist_Mean", "cal_s_norm", "cal_nu", "cal_s_t"]:
        np.testing.assert_allclose(wf_a[col].to_numpy(), wf_b[col].to_numpy())


def test_monte_carlo_artifact_is_complete():
    res = json.loads(MC_JSON.read_text(encoding="utf-8"))
    assert {"var_es_backtest", "block_bootstrap", "intervalles_prediction", "stress_tests"} <= set(res)
    ridge99 = res["var_es_backtest"]["VaR_99"]["Ridge_MC_Student"]
    assert ridge99["kupiec"]["p_value"] > 0.05  # la VaR 99 % Ridge + Student n'est pas rejetée
    cov90 = res["intervalles_prediction"]["bootstrap_residus_walk_forward"]["90pct"]["couverture_observee_pct"]
    assert 85.0 < cov90 < 95.0
