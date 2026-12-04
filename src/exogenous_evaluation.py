"""Version 3 : évaluation honnête de l'apport des variables exogènes (VIX, S&P 500, calendrier des résultats).

Compare, en walk-forward expansif (réentraînement toutes les 21 séances sur ~450 séances hors échantillon) :
  - jeu v2 (18 variables internes à AAPL)  vs  jeu v3 (v2 + 5 variables exogènes)
  - sur les deux cibles : rendement de t+1 (modèles obligatoires) et volatilité |rendement de t+1|
  - avec une ablation par groupe (VIX seul, S&P 500 seul, résultats seuls) pour la volatilité.

Usage : python -m src.exogenous_evaluation   ->  models/exogenous_comparison_v3.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_preparation import EXOGENOUS_FEATURE_COLUMNS, STATIONARY_FEATURE_COLUMNS
from src.modeling import (
    TARGET_ABS_COLUMN,
    TARGET_COLUMN,
    build_supervised_dataset,
    diebold_mariano_test,
    walk_forward_expanding,
)

V3_FEATURES = list(STATIONARY_FEATURE_COLUMNS)
V2_FEATURES = [c for c in V3_FEATURES if c not in EXOGENOUS_FEATURE_COLUMNS]
GROUPS = {
    "VIX": ["VIX_Level", "VIX_Change"],
    "SP500": ["SPX_Return"],
    "Earnings": ["Days_To_Earnings", "Earnings_Next_Session"],
}


def _factories() -> dict:
    return {
        "Linear_Regression": lambda: Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Ridge": lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))]),
        "Random_Forest": lambda: RandomForestRegressor(
            n_estimators=300, max_depth=4, min_samples_leaf=25, random_state=42, n_jobs=-1
        ),
    }


def _wf(df: pd.DataFrame, features: list[str], target: str, factory) -> dict:
    return walk_forward_expanding(df, features, target, factory, min_train_pct=0.70, step_size=21)


def _summary(y: np.ndarray, pred: np.ndarray, bench: np.ndarray) -> dict:
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    sse_b = float(np.sum((y - bench) ** 2))
    return {
        "rmse": rmse,
        "mae": float(np.mean(np.abs(y - pred))),
        "r2_oos_vs_hist_mean_pct": float((1.0 - np.sum((y - pred) ** 2) / sse_b) * 100.0),
    }


def run(prepared_csv: Path = Path("data/stock_AAPL_prepared.csv"), out_json: Path = Path("models/exogenous_comparison_v3.json")) -> dict:
    df = build_supervised_dataset(pd.read_csv(prepared_csv))
    results: dict = {"protocol": "Walk-forward expansif, départ à 70 % des données, réentraînement toutes les 21 séances",
                     "v2_features": V2_FEATURES, "v3_added_features": [c for c in V3_FEATURES if c not in V2_FEATURES]}

    for target_name, target, models in [
        ("return_t+1", TARGET_COLUMN, ["Linear_Regression", "Random_Forest"]),
        ("volatility_abs_return_t+1", TARGET_ABS_COLUMN, ["Ridge", "Random_Forest"]),
    ]:
        block: dict = {}
        for m in models:
            fac = _factories()[m]
            r2 = _wf(df, V2_FEATURES, target, fac)
            r3 = _wf(df, V3_FEATURES, target, fac)
            y = np.asarray(r2["actuals"])
            hist = np.asarray([np.mean(df[target].to_numpy()[: int(len(df) * 0.70) + i]) for i in range(len(y))])
            p2, p3 = np.asarray(r2["predictions"]), np.asarray(r3["predictions"])
            dm_stat, dm_p = diebold_mariano_test(y, p3, p2, h=1)
            block[m] = {
                "n_oos": int(len(y)),
                "v2": _summary(y, p2, hist),
                "v3": _summary(y, p3, hist),
                "dm_v3_vs_v2": {"stat": float(dm_stat), "p_value": float(dm_p),
                                 "lecture": "stat < 0 : v3 meilleur ; p < 0,05 : différence significative"},
            }
            if target == TARGET_ABS_COLUMN:
                dates = pd.Series(r2["dates"])
                is_earn = dates.map(df.set_index("Date")["Earnings_Next_Session"]).to_numpy() == 1
                block[m]["earnings_reaction_days"] = {
                    "n": int(is_earn.sum()),
                    "mae_v2": float(np.mean(np.abs(y[is_earn] - p2[is_earn]))) if is_earn.any() else None,
                    "mae_v3": float(np.mean(np.abs(y[is_earn] - p3[is_earn]))) if is_earn.any() else None,
                }
        if target == TARGET_ABS_COLUMN:
            abl = {}
            fac = _factories()["Ridge"]
            base = _wf(df, V2_FEATURES, target, fac)
            y = np.asarray(base["actuals"])
            hist = np.asarray([np.mean(df[target].to_numpy()[: int(len(df) * 0.70) + i]) for i in range(len(y))])
            for g, cols in GROUPS.items():
                rg = _wf(df, V2_FEATURES + cols, target, fac)
                pg = np.asarray(rg["predictions"])
                _, p = diebold_mariano_test(y, pg, np.asarray(base["predictions"]), h=1)
                abl[f"v2+{g}"] = {**_summary(y, pg, hist), "dm_p_vs_v2": float(p)}
            block["Ridge_group_ablation"] = abl
        results[target_name] = block

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=2, ensure_ascii=False))
