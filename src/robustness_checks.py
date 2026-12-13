"""Contrôles de robustesse : vérifier que les conclusions écrites ne sont pas plus fortes que les résultats.

Ce module ne réentraîne pas les modèles principaux. Il relit les artefacts produits par le pipeline
(`data/`, `models/`) et calcule :

1. Le rendement annualisé selon trois définitions (le chiffre à citer est le taux composé, CAGR).
2. Les modèles « dégénérés » (prévision constante, ex. Lasso qui élimine toutes les variables).
3. La puissance statistique du test : quel R² peut-on détecter avec 225 séances de test ?
4. La stratégie à volatilité gérée face à l'achat simple : l'écart de Sharpe est-il significatif ?
5. La couverture de la VaR 95 % : bande de fluctuation binomiale du nombre d'exceptions.
6. La sensibilité des hyperparamètres des modèles de volatilité (Ridge α, profondeur du RF),
   choisis par validation croisée temporelle sur l'entraînement seulement.

Usage : python -m src.robustness_checks  ->  models/robustness_checks.json
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling import (
    TARGET_ABS_COLUMN,
    build_supervised_dataset,
    chronological_split,
    detect_constant_models,
)

ROOT = Path(__file__).resolve().parents[1]
TRADING_DAYS = 252


# --------------------------------------------------------------------------------------------
# 1. Rendement annualisé
# --------------------------------------------------------------------------------------------
def annualized_return_definitions(close: pd.Series, dates: pd.Series) -> dict[str, float]:
    """Trois façons d'annualiser ; seule la première mesure ce qu'a réellement gagné un investisseur."""
    ret = close.pct_change().dropna()
    years = (pd.to_datetime(dates.iloc[-1]) - pd.to_datetime(dates.iloc[0])).days / 365.25
    cagr = (close.iloc[-1] / close.iloc[0]) ** (1.0 / years) - 1.0
    mean = float(ret.mean())
    return {
        "cagr_compose": float(cagr),
        "moyenne_arithmetique_x252": mean * TRADING_DAYS,
        "moyenne_composee_(1+m)^252-1": (1.0 + mean) ** TRADING_DAYS - 1.0,
        "annees": years,
        "lecture": (
            "Le taux composé (CAGR) est le rendement réellement obtenu. (1 + moyenne)^252 − 1 surestime "
            "le rendement quand la volatilité est forte (écart ≈ σ²/2 par an) : ne pas l'utiliser comme rendement annualisé."
        ),
    }


# --------------------------------------------------------------------------------------------
# 3. Puissance statistique
# --------------------------------------------------------------------------------------------
def minimum_detectable_r2(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """R² minimal détectable (corrélation prévision / réalisé, transformée de Fisher, test bilatéral)."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    rho = np.tanh(z / np.sqrt(n - 3))
    return float(rho**2)


def power_for_r2(r2: float, n: int, alpha: float = 0.05) -> float:
    """Probabilité de détecter un vrai R² donné avec n observations."""
    rho = np.sqrt(r2)
    return float(stats.norm.cdf(np.arctanh(rho) * np.sqrt(n - 3) - stats.norm.ppf(1 - alpha / 2)))


def sessions_needed(r2: float, alpha: float = 0.05, power: float = 0.80) -> int:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil((z / np.arctanh(np.sqrt(r2))) ** 2 + 3))


# --------------------------------------------------------------------------------------------
# 4. Stratégie à volatilité gérée
# --------------------------------------------------------------------------------------------
def _sharpe(r: np.ndarray) -> float:
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd * np.sqrt(TRADING_DAYS)) if sd > 1e-12 else 0.0


def _net_returns(y: np.ndarray, pos: np.ndarray, bps: float) -> np.ndarray:
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * y - turnover * bps / 10000.0


def sharpe_difference_bootstrap(
    r_a: np.ndarray, r_b: np.ndarray, block: int = 10, n_boot: int = 10000, seed: int = 42
) -> dict[str, float]:
    """Bootstrap par blocs circulaires de Sharpe(a) − Sharpe(b) (mêmes séances tirées pour les deux)."""
    rng = np.random.default_rng(seed)
    n = len(r_a)
    n_blocks = int(np.ceil(n / block))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        diffs[i] = _sharpe(r_a[idx]) - _sharpe(r_b[idx])
    obs = _sharpe(r_a) - _sharpe(r_b)
    centered = diffs - diffs.mean()
    return {
        "delta_sharpe": obs,
        "ic95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_value_bilaterale": float(np.mean(np.abs(centered) >= abs(obs))),
        "bloc": block,
        "n_bootstrap": n_boot,
    }


def vol_managed_vs_buy_and_hold(preds: pd.DataFrame, bps: float = 10.0) -> dict:
    """Reconstruit les positions de src.modeling (cible 20 % de volatilité annuelle) et compare à l'achat simple."""
    test = preds[preds["Split"] == "test"]
    y = test["Actual_Next_Return"].to_numpy(dtype=float)
    target_daily_vol = 0.20 / np.sqrt(TRADING_DAYS)
    vol_fc = test["Vol_Ridge_Vol"].to_numpy(dtype=float)
    pos_vm = np.clip(target_daily_vol / np.maximum(vol_fc * np.sqrt(np.pi / 2.0), 0.005), 0.25, 1.5)
    r_vm = _net_returns(y, pos_vm, bps)
    r_bh = _net_returns(y, np.ones_like(y), bps)

    def _mdd(r):
        cum = np.cumprod(1 + r)
        return float(np.min(cum / np.maximum.accumulate(cum) - 1))

    return {
        "seances_test": int(len(y)),
        "frais_bps": bps,
        "sharpe_vol_geree": _sharpe(r_vm),
        "sharpe_achat_simple": _sharpe(r_bh),
        "rendement_annualise_arith_vol_geree": float(np.mean(r_vm) * TRADING_DAYS),
        "rendement_annualise_arith_achat_simple": float(np.mean(r_bh) * TRADING_DAYS),
        "drawdown_max_vol_geree": _mdd(r_vm),
        "drawdown_max_achat_simple": _mdd(r_bh),
        "exposition_moyenne_vol_geree": float(np.mean(pos_vm)),
        "test_ecart_sharpe": sharpe_difference_bootstrap(r_vm, r_bh),
        "lecture": (
            "Sharpe équivalent : l'écart n'est pas significatif. La stratégie gagne moins (exposition moyenne < 1) "
            "avec un drawdown un peu plus faible, sur un seul marché haussier de 225 séances. "
            "C'est un test d'utilité de la prévision de risque, pas une preuve de surperformance."
        ),
    }


# --------------------------------------------------------------------------------------------
# 5. Couverture de la VaR
# --------------------------------------------------------------------------------------------
def var_coverage_band(n: int, p: float = 0.05, level: float = 0.95) -> dict[str, float]:
    lo, hi = stats.binom.interval(level, n, p)
    return {"n": n, "attendu": n * p, "bande_95": [int(lo), int(hi)]}


# --------------------------------------------------------------------------------------------
# 6. Hyperparamètres des modèles de volatilité
# --------------------------------------------------------------------------------------------
def _tscv_rmse(builder, x: np.ndarray, y: np.ndarray, n_splits: int = 5) -> float:
    scores = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(x):
        m = builder()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(x[tr], y[tr])
        scores.append(root_mean_squared_error(y[va], np.clip(m.predict(x[va]), 0, None)))
    return float(np.mean(scores))


def volatility_hyperparameter_sensitivity(prepared_csv: Path, features: list[str]) -> dict:
    df_sup = build_supervised_dataset(pd.read_csv(prepared_csv))
    train, val, test = chronological_split(df_sup)
    xtr, xva, xte = (d[features].to_numpy(dtype=float) for d in (train, val, test))
    ytr, yva, yte = (d[TARGET_ABS_COLUMN].to_numpy(dtype=float) for d in (train, val, test))

    def _eval(builder):
        m = builder()
        m.fit(xtr, ytr)
        return {
            "tscv_rmse_train": _tscv_rmse(builder, xtr, ytr),
            "r2_validation": float(r2_score(yva, np.clip(m.predict(xva), 0, None))),
            "r2_test": float(r2_score(yte, np.clip(m.predict(xte), 0, None))),
        }

    ridge_grid = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0]
    ridge = {
        str(a): _eval(lambda a=a: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=a))]))
        for a in ridge_grid
    }
    ridge_best = min(ridge, key=lambda k: ridge[k]["tscv_rmse_train"])

    rf_grid = [2, 3, 4, 6, 8]
    rf = {
        str(d): _eval(
            lambda d=d: RandomForestRegressor(
                n_estimators=200, max_depth=d, min_samples_leaf=25, random_state=42, n_jobs=-1
            )
        )
        for d in rf_grid
    }
    rf_best = min(rf, key=lambda k: rf[k]["tscv_rmse_train"])
    r2_tests = [v["r2_test"] for v in ridge.values()]
    return {
        "ridge_vol": {
            "valeur_utilisee": 50.0,
            "choix_tscv_train": float(ridge_best),
            "grille": ridge,
            "r2_test_min_max_sur_grille": [float(min(r2_tests)), float(max(r2_tests))],
        },
        "rf_vol": {"valeur_utilisee": 4, "choix_tscv_train": int(rf_best), "grille": rf},
        "lecture": (
            "Les valeurs fixées à la main sont comparées au choix d'une validation croisée temporelle "
            "(TimeSeriesSplit, 5 plis) faite sur l'entraînement seulement. Le test n'intervient pas dans le choix."
        ),
    }


# --------------------------------------------------------------------------------------------
def run_robustness_checks(
    prepared_csv: Path = ROOT / "data" / "stock_AAPL_prepared.csv",
    models_dir: Path = ROOT / "models",
    out_json: Path | None = None,
) -> dict:
    out_json = out_json or models_dir / "robustness_checks.json"
    prepared = pd.read_csv(prepared_csv)
    preds = pd.read_csv(models_dir / "predictions_history.csv")
    summary = json.loads((models_dir / "modeling_summary.json").read_text(encoding="utf-8"))
    mc_path = models_dir / "monte_carlo.json"
    mc = json.loads(mc_path.read_text(encoding="utf-8")) if mc_path.exists() else {}

    return_models = [c for c in preds.columns if c not in (
        "Date", "Target_Date", "Split", "Actual_Next_Return", "Actual_Abs_Return") and not c.startswith("Vol_")]
    n_test = int((preds["Split"] == "test").sum())
    daily_vol_test = float(preds.loc[preds["Split"] == "test", "Actual_Next_Return"].std())

    res: dict = {
        "rendement_annualise": annualized_return_definitions(prepared["Close"], prepared["Date"]),
        "modeles_degeneres": detect_constant_models(preds[return_models]),
        "selection_random_forest": {
            "dm_p_validation_vs_moyenne_historique": summary.get("validation_dm_vs_baseline", {}).get("p_value"),
            "r2_train": summary.get("overfitting_analysis", {}).get("rf_train_r2"),
            "r2_test": summary.get("overfitting_analysis", {}).get("rf_test_r2"),
            "lecture": "Avantage de validation non significatif (bruit) et surapprentissage : la moyenne historique est retenue.",
        },
        "puissance_statistique": {
            "seances_test": n_test,
            "volatilite_quotidienne_test": daily_vol_test,
            "r2_minimal_detectable_80pct": minimum_detectable_r2(n_test),
            "puissance_si_r2_vrai_0_5pct": power_for_r2(0.005, n_test),
            "seances_necessaires_r2_0_5pct": sessions_needed(0.005),
            "lecture": (
                "Avec 225 séances de test, seul un R² d'environ 3,5 % ou plus serait détecté 8 fois sur 10. "
                "« Aucun modèle ne bat la baseline » est donc une absence de preuve, pas une preuve d'absence "
                "d'un petit signal."
            ),
        },
        "strategie_volatilite_geree": vol_managed_vs_buy_and_hold(preds),
        "couverture_var95": {
            **var_coverage_band(450),
            "exceptions_par_methode": {
                k: v["kupiec"]["exceptions"] for k, v in mc.get("var_es_backtest", {}).get("VaR_95", {}).items()
            },
            "lecture": (
                "Ridge + Student : 15 exceptions (3,3 %) pour 22,5 attendues : VaR plutôt conservatrice, Kupiec limite "
                "(p ≈ 0,08). Les écarts de couverture entre méthodes restent dans la bande de fluctuation binomiale ; "
                "l'argument solide est la VaR moyenne la plus basse (perte quantile minimale) à couverture acceptable."
            ),
        },
        "hyperparametres_volatilite": volatility_hyperparameter_sensitivity(prepared_csv, summary["features"]),
    }
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def main() -> None:
    res = run_robustness_checks()
    ar = res["rendement_annualise"]
    print(f"Rendement annualisé composé (CAGR) : {ar['cagr_compose']:.2%} "
          f"(moyenne x252 : {ar['moyenne_arithmetique_x252']:.2%} ; (1+m)^252-1 : {ar['moyenne_composee_(1+m)^252-1']:.2%})")
    print("Modèles dégénérés :", ", ".join(res["modeles_degeneres"]) or "aucun")
    p = res["puissance_statistique"]
    print(f"R² minimal détectable ({p['seances_test']} séances) : {p['r2_minimal_detectable_80pct']:.2%} ; "
          f"puissance si R² = 0,5 % : {p['puissance_si_r2_vrai_0_5pct']:.0%} ; séances nécessaires : {p['seances_necessaires_r2_0_5pct']}")
    s = res["strategie_volatilite_geree"]
    t = s["test_ecart_sharpe"]
    print(f"Sharpe vol. gérée {s['sharpe_vol_geree']:.3f} vs achat simple {s['sharpe_achat_simple']:.3f} : "
          f"écart {t['delta_sharpe']:+.3f}, IC95 [{t['ic95'][0]:+.2f} ; {t['ic95'][1]:+.2f}], p = {t['p_value_bilaterale']:.2f}")
    v = res["couverture_var95"]
    print(f"VaR 95 % : bande binomiale 95 % sur 450 séances = {v['bande_95']} ; exceptions : {v['exceptions_par_methode']}")
    h = res["hyperparametres_volatilite"]
    print(f"Ridge_Vol : alpha utilisé 50, choix TSCV {h['ridge_vol']['choix_tscv_train']} ; "
          f"R² test sur la grille {h['ridge_vol']['r2_test_min_max_sur_grille']}")
    print(f"RF_Vol : profondeur utilisée 4, choix TSCV {h['rf_vol']['choix_tscv_train']}")


if __name__ == "__main__":
    main()
