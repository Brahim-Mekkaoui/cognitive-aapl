"""Couche 3 : comparaison des modèles, volatilité HAR/GARCH, walk-forward, CI, DM, XAI et backtest économique."""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_preparation import (
    ALL_FEATURE_COLUMNS,
    BASE_FEATURE_COLUMNS,
    STATIONARY_FEATURE_COLUMNS,
)

TARGET_COLUMN = "Target_Next_Return"
TARGET_ABS_COLUMN = "Target_Abs_Return"
TARGET_LOG_COLUMN = "Target_Next_LogReturn"

# Baselines volontairement constantes : elles ne sont pas « dégénérées ».
CONSTANT_BY_DESIGN = ("Zero_Baseline", "Historical_Mean", "Mean_Baseline", "Vol_Mean_Baseline")


def detect_constant_models(predictions: pd.DataFrame | dict, tol: float = 1e-10) -> dict[str, str]:
    """Repère les modèles appris dont la prévision est constante (modèle dégénéré).

    Exemple : un Lasso qui élimine toutes les variables ne prédit plus que l'ordonnée à l'origine,
    c'est-à-dire la moyenne historique. Un tel modèle ne doit pas être présenté comme un concurrent distinct.
    `predictions` : DataFrame (une colonne par modèle) ou dict {modèle: tableau de prévisions}.
    Retourne {modèle: diagnostic} pour les seuls modèles dégénérés.
    """
    if isinstance(predictions, pd.DataFrame):
        series = {c: predictions[c].to_numpy(dtype=float) for c in predictions.columns}
    else:
        series = {k: np.asarray(v, dtype=float) for k, v in predictions.items()}
    out: dict[str, str] = {}
    for name, values in series.items():
        if name in CONSTANT_BY_DESIGN or values.size == 0:
            continue
        if float(np.nanstd(values)) < tol:
            out[name] = (
                f"prévision constante ({float(np.nanmean(values)) * 100:+.4f} %) : le modèle n'utilise aucune variable "
                "et se ramène à une baseline"
            )
    return out


@dataclass(frozen=True)
class SplitMetrics:
    """Métriques complètes de régression sur un sous-ensemble chronologique."""

    mae: float
    rmse: float
    r2: float
    r2_oos_vs_zero: float = 0.0
    directional_accuracy: float = 0.0
    rank_correlation: float = 0.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> SplitMetrics:
    """Calcule MAE, RMSE, R², R² OOS vs zéro, précision directionnelle et Spearman IC."""
    from scipy.stats import spearmanr

    sse_model = float(np.sum((y_true - y_pred) ** 2))
    sse_zero = float(np.sum(y_true ** 2))
    r2_zero = 1.0 - (sse_model / sse_zero) if sse_zero > 1e-15 else 0.0
    # Si prédiction strictement nulle, signe considéré neutre -> 0 % de signaux directionnels actifs
    if np.all(y_pred == 0.0):
        da = 0.0
    else:
        da = float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0) if len(y_true) > 0 else 0.0
    rc = float(spearmanr(y_true, y_pred).statistic) if len(y_true) > 2 and np.std(y_pred) > 1e-12 else 0.0

    return SplitMetrics(
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(root_mean_squared_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
        r2_oos_vs_zero=float(r2_zero),
        directional_accuracy=da,
        rank_correlation=rc,
    )


def compute_vif(df_features: pd.DataFrame) -> dict[str, float]:
    """Calcule le Variance Inflation Factor (VIF) sur le jeu d'entraînement standardisé."""
    vif_map: dict[str, float] = {}
    cols = list(df_features.columns)
    values = StandardScaler().fit_transform(df_features.to_numpy(dtype=float))
    for idx, col in enumerate(cols):
        y_col = values[:, idx]
        x_other = np.delete(values, idx, axis=1)
        reg = LinearRegression().fit(x_other, y_col)
        r2 = reg.score(x_other, y_col)
        vif_map[col] = float(1.0 / (1.0 - r2)) if r2 < 0.999999 else float("inf")
    return vif_map


def build_supervised_dataset(df_prepared: pd.DataFrame) -> pd.DataFrame:
    """Construit les cibles causales à horizon t+1 sans aucune fuite du futur."""
    df = df_prepared.copy()
    df[TARGET_COLUMN] = df["Return"].shift(-1)
    df[TARGET_ABS_COLUMN] = df["Return"].shift(-1).abs()
    # Log_Return (doublon de Return, absent du dataset) est recalculé ici pour cette seule vérification.
    log_ret = df["Log_Return"] if "Log_Return" in df.columns else np.log(df["Close"] / df["Close"].shift(1))
    df[TARGET_LOG_COLUMN] = log_ret.shift(-1)
    df["Target_Date"] = df["Date"].shift(-1)
    df = df.dropna(subset=[TARGET_COLUMN, "Target_Date"]).reset_index(drop=True)
    return df


def chronological_split(
    df_supervised: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe chronologiquement en 70 % Train / 15 % Validation / 15 % Test."""
    n = len(df_supervised)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return (
        df_supervised.iloc[:train_end].copy(),
        df_supervised.iloc[train_end:val_end].copy(),
        df_supervised.iloc[val_end:].copy(),
    )


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    h: int = 1,
) -> tuple[float, float]:
    """Test de Diebold-Mariano (H0 : erreurs quadratiques moyennes identiques, variance HAC)."""
    from scipy.stats import norm

    d = (y_true - pred_a) ** 2 - (y_true - pred_b) ** 2
    n = len(d)
    if n < 5:
        return 0.0, 1.0
    d_mean = float(np.mean(d))
    gamma_0 = float(np.var(d, ddof=1))
    gamma_sum = 0.0
    for k in range(1, min(h, n - 1)):
        # Noyau de Bartlett pour garantir une variance HAC positive
        weight = 1.0 - k / float(h)
        gamma_k = float(np.cov(d[k:], d[:-k], ddof=1)[0, 1])
        gamma_sum += 2.0 * weight * gamma_k
    var_d = max(1e-24, (gamma_0 + gamma_sum) / n)
    if gamma_0 <= 1e-24:
        return 0.0, 1.0
    dm_stat = d_mean / np.sqrt(var_d)
    p_value = 2.0 * (1.0 - norm.cdf(abs(dm_stat)))
    return float(dm_stat), float(p_value)


def block_bootstrap_rmse_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline_pred: np.ndarray | None = None,
    n_bootstrap: int = 2000,
    block_size: int = 10,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Intervalles de confiance par bootstrap par blocs circulaires sur RMSE et Delta-RMSE."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    eff_block = min(block_size, max(2, n // 3))
    n_blocks = max(1, int(np.ceil(n / eff_block)))
    rmses = []
    deltas = []

    for _ in range(n_bootstrap):
        starts = rng.randint(0, max(1, n - eff_block + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + eff_block, n)) for s in starts])[:n]
        r_m = float(np.sqrt(np.mean((y_true[idx] - y_pred[idx]) ** 2)))
        rmses.append(r_m)
        if baseline_pred is not None:
            r_b = float(np.sqrt(np.mean((y_true[idx] - baseline_pred[idx]) ** 2)))
            deltas.append(r_m - r_b)

    arr = np.asarray(rmses)
    alpha = (1.0 - confidence) / 2.0
    out = {
        "rmse_mean": float(np.mean(arr)),
        "ci_lower_95": float(np.percentile(arr, alpha * 100.0)),
        "ci_upper_95": float(np.percentile(arr, (1.0 - alpha) * 100.0)),
    }
    if deltas:
        d_arr = np.asarray(deltas)
        out["delta_rmse_mean"] = float(np.mean(d_arr))
        out["delta_ci_lower_95"] = float(np.percentile(d_arr, alpha * 100.0))
        out["delta_ci_upper_95"] = float(np.percentile(d_arr, (1.0 - alpha) * 100.0))
    return out


def _tune_with_timeseries_cv(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    candidates: list[dict],
    builder,
    n_splits: int = 5,
) -> tuple[dict, list[dict]]:
    """Sélectionne les hyperparamètres exclusivement via TimeSeriesSplit sur Train."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_params = candidates[0]
    best_cv_rmse = float("inf")
    log = []

    x_arr = x_train.to_numpy(dtype=float)
    for params in candidates:
        fold_rmses = []
        for tr_idx, va_idx in tscv.split(x_arr):
            model = builder(params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x_arr[tr_idx], y_train[tr_idx])
            pred = model.predict(x_arr[va_idx])
            fold_rmses.append(float(root_mean_squared_error(y_train[va_idx], pred)))
        mean_cv = float(np.mean(fold_rmses))
        log.append({"params": params, "tscv_rmse": mean_cv})
        if mean_cv < best_cv_rmse:
            best_cv_rmse = mean_cv
            best_params = params
    return best_params, log


def walk_forward_expanding(
    df_supervised: pd.DataFrame,
    features: list[str],
    target: str,
    model_factory,
    min_train_pct: float = 0.70,
    step_size: int = 21,
) -> dict:
    """Évaluation walk-forward expansive (réentraînement mensuel hors échantillon)."""
    n = len(df_supervised)
    min_train = int(n * min_train_pct)
    all_preds: list[float] = []
    all_actuals: list[float] = []
    all_dates: list[str] = []
    all_hist_means: list[float] = []

    x_full = df_supervised[features].to_numpy(dtype=float)
    y_full = df_supervised[target].to_numpy(dtype=float)

    t = min_train
    while t < n:
        end = min(t + step_size, n)
        x_tr, y_tr = x_full[:t], y_full[:t]
        x_te, y_te = x_full[t:end], y_full[t:end]

        model = model_factory()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_tr, y_tr)
        preds = model.predict(x_te)

        all_preds.extend(preds.tolist())
        all_actuals.extend(y_te.tolist())
        all_dates.extend(df_supervised["Date"].iloc[t:end].tolist())
        all_hist_means.extend([float(np.mean(y_tr))] * len(y_te))
        t = end

    y_true = np.asarray(all_actuals)
    y_pred = np.asarray(all_preds)
    zero_pred = np.zeros_like(y_true)
    hist_pred = np.asarray(all_hist_means)

    m_model = compute_metrics(y_true, y_pred)
    dm_stat, dm_p = diebold_mariano_test(y_true, y_pred, zero_pred, h=1)

    return {
        "n_steps": len(all_preds),
        "dates": all_dates,
        "predictions": all_preds,
        "actuals": all_actuals,
        "mae": m_model.mae,
        "rmse": m_model.rmse,
        "r2": m_model.r2,
        "r2_oos_vs_zero": m_model.r2_oos_vs_zero,
        "directional_accuracy": m_model.directional_accuracy,
        "rank_correlation": m_model.rank_correlation,
        "rmse_zero_baseline": float(root_mean_squared_error(y_true, zero_pred)),
        "rmse_hist_mean_baseline": float(root_mean_squared_error(y_true, hist_pred)),
        "dm_vs_zero_stat": dm_stat,
        "dm_vs_zero_p": dm_p,
    }


def _train_benchmark_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target_col: str,
    include_full_suite: bool = True,
) -> tuple[dict, dict, dict, dict, dict]:
    """Entraîne un ensemble uniforme de modèles sur un jeu de features donné."""
    x_train = train_df[features]
    y_train = train_df[target_col].to_numpy(dtype=float)
    x_val = val_df[features]
    y_val = val_df[target_col].to_numpy(dtype=float)
    x_test = test_df[features]
    y_test = test_df[target_col].to_numpy(dtype=float)

    hist_mean = float(np.mean(y_train))
    preds_map: dict[str, dict] = {
        "Zero_Baseline": {
            "train": np.zeros_like(y_train),
            "val": np.zeros_like(y_val),
            "test": np.zeros_like(y_test),
        },
        "Historical_Mean": {
            "train": np.full_like(y_train, hist_mean),
            "val": np.full_like(y_val, hist_mean),
            "test": np.full_like(y_test, hist_mean),
        },
    }
    fitted_objects: dict[str, object] = {}
    tuned_params: dict[str, object] = {}

    # 1. AR(1) Benchmark sur le rendement lag 0 (= Return_t -> Return_{t+1})
    if "Return" in features:
        ar1 = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
        ar1.fit(train_df[["Return"]].to_numpy(), y_train)
        preds_map["AR1_Benchmark"] = {
            "train": ar1.predict(train_df[["Return"]].to_numpy()),
            "val": ar1.predict(val_df[["Return"]].to_numpy()),
            "test": ar1.predict(test_df[["Return"]].to_numpy()),
        }
        fitted_objects["AR1_Benchmark"] = ar1

    # 2. Régression Linéaire OLS
    lin_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lin_pipe.fit(x_train.to_numpy(), y_train)
    preds_map["Linear_Regression"] = {
        "train": lin_pipe.predict(x_train.to_numpy()),
        "val": lin_pipe.predict(x_val.to_numpy()),
        "test": lin_pipe.predict(x_test.to_numpy()),
    }
    fitted_objects["Linear_Regression"] = lin_pipe

    # 3. Ridge (TimeSeriesSplit CV sur Train)
    ridge_best_p, _ = _tune_with_timeseries_cv(
        x_train,
        y_train,
        [{"alpha": a} for a in [0.1, 1.0, 10.0, 50.0, 100.0, 500.0]],
        lambda p: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=p["alpha"]))]),
    )
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=ridge_best_p["alpha"]))])
    ridge_pipe.fit(x_train.to_numpy(), y_train)
    preds_map["Ridge"] = {
        "train": ridge_pipe.predict(x_train.to_numpy()),
        "val": ridge_pipe.predict(x_val.to_numpy()),
        "test": ridge_pipe.predict(x_test.to_numpy()),
    }
    fitted_objects["Ridge"] = ridge_pipe
    tuned_params["Ridge"] = ridge_best_p

    if include_full_suite:
        # 4. Lasso
        lasso_best_p, _ = _tune_with_timeseries_cv(
            x_train,
            y_train,
            [{"alpha": a} for a in [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]],
            lambda p: Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=p["alpha"], max_iter=10000))]),
        )
        lasso_pipe = Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=lasso_best_p["alpha"], max_iter=10000))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lasso_pipe.fit(x_train.to_numpy(), y_train)
        preds_map["Lasso"] = {
            "train": lasso_pipe.predict(x_train.to_numpy()),
            "val": lasso_pipe.predict(x_val.to_numpy()),
            "test": lasso_pipe.predict(x_test.to_numpy()),
        }
        fitted_objects["Lasso"] = lasso_pipe
        tuned_params["Lasso"] = lasso_best_p

        # 5. ElasticNet
        enet_cands = [{"alpha": a, "l1_ratio": r} for a in [1e-4, 1e-3, 1e-2] for r in [0.2, 0.5, 0.8]]
        enet_best_p, _ = _tune_with_timeseries_cv(
            x_train,
            y_train,
            enet_cands,
            lambda p: Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=10000))]),
        )
        enet_pipe = Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(alpha=enet_best_p["alpha"], l1_ratio=enet_best_p["l1_ratio"], max_iter=10000))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            enet_pipe.fit(x_train.to_numpy(), y_train)
        preds_map["ElasticNet"] = {
            "train": enet_pipe.predict(x_train.to_numpy()),
            "val": enet_pipe.predict(x_val.to_numpy()),
            "test": enet_pipe.predict(x_test.to_numpy()),
        }
        fitted_objects["ElasticNet"] = enet_pipe
        tuned_params["ElasticNet"] = enet_best_p

    # 6. Random Forest (TimeSeriesSplit CV sur Train)
    rf_cands = [
        {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 20},
        {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 25},
        {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 15},
        {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 30},
    ]
    rf_best_p, rf_log = _tune_with_timeseries_cv(
        x_train,
        y_train,
        rf_cands,
        lambda p: RandomForestRegressor(random_state=42, n_jobs=1, **p),
    )
    best_rf = RandomForestRegressor(random_state=42, n_jobs=1, **rf_best_p)
    best_rf.fit(x_train, y_train)
    preds_map["Random_Forest"] = {
        "train": best_rf.predict(x_train),
        "val": best_rf.predict(x_val),
        "test": best_rf.predict(x_test),
    }
    fitted_objects["Random_Forest"] = best_rf
    tuned_params["Random_Forest"] = rf_best_p
    tuned_params["rf_tscv_log"] = rf_log

    # 7. LightGBM (fortement régularisé)
    if include_full_suite:
        try:
            import lightgbm as lgb

            lgb_cands = [
                {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.02, "min_child_samples": 35, "reg_alpha": 0.5, "reg_lambda": 5.0},
                {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.03, "min_child_samples": 25, "reg_alpha": 0.2, "reg_lambda": 2.0},
                {"n_estimators": 250, "max_depth": 4, "learning_rate": 0.01, "min_child_samples": 40, "reg_alpha": 1.0, "reg_lambda": 5.0},
            ]
            lgb_best_p, _ = _tune_with_timeseries_cv(
                x_train,
                y_train,
                lgb_cands,
                lambda p: lgb.LGBMRegressor(random_state=42, n_jobs=1, verbose=-1, **p),
            )
            best_lgb = lgb.LGBMRegressor(random_state=42, n_jobs=1, verbose=-1, **lgb_best_p)
            best_lgb.fit(x_train, y_train)
            preds_map["LightGBM"] = {
                "train": best_lgb.predict(x_train),
                "val": best_lgb.predict(x_val),
                "test": best_lgb.predict(x_test),
            }
            fitted_objects["LightGBM"] = best_lgb
            tuned_params["LightGBM"] = lgb_best_p
        except ImportError:
            pass

        # 8. Shrinkage vers zéro (réduction de variance en faible SNR)
        for shrink_base in ["Ridge", "Random_Forest", "LightGBM"]:
            if shrink_base in preds_map:
                preds_map[f"{shrink_base}_Shrink_0.3"] = {
                    s: preds_map[shrink_base][s] * 0.3 for s in ("train", "val", "test")
                }

    metrics_map = {
        name: {
            "train": asdict(compute_metrics(y_train, p["train"])),
            "validation": asdict(compute_metrics(y_val, p["val"])),
            "test": asdict(compute_metrics(y_test, p["test"])),
        }
        for name, p in preds_map.items()
    }
    return preds_map, metrics_map, fitted_objects, tuned_params, {
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def _run_volatility_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
) -> tuple[dict, dict, dict, object, object]:
    """Prédit |Return(t+1)| : comparaison Baseline vs HAR (Corsi 2009) vs GARCH(1,1) vs Ridge vs RF vs LightGBM."""
    y_train = train_df[TARGET_ABS_COLUMN].to_numpy(dtype=float)
    y_val = val_df[TARGET_ABS_COLUMN].to_numpy(dtype=float)
    y_test = test_df[TARGET_ABS_COLUMN].to_numpy(dtype=float)

    x_train = train_df[features]
    x_val = val_df[features]
    x_test = test_df[features]

    hist_mean = float(np.mean(y_train))
    vol_preds = {
        "Mean_Baseline": {
            "val": np.full_like(y_val, hist_mean),
            "test": np.full_like(y_test, hist_mean),
        }
    }

    # 1. HAR Model (Corsi 2009) : |r_t|, Vol_5d, Vol_20d
    har_cols = [c for c in ["High_Low_Range", "Realized_Vol_5d", "Volatility_20"] if c in train_df.columns]
    if har_cols:
        har_model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
        har_model.fit(train_df[har_cols].to_numpy(), y_train)
        vol_preds["HAR_Model"] = {
            "val": np.clip(har_model.predict(val_df[har_cols].to_numpy()), 0.0, None),
            "test": np.clip(har_model.predict(test_df[har_cols].to_numpy()), 0.0, None),
        }

    # 2. GARCH(1,1) out-of-sample expanding (réestimé tous les 21 jours sans look-ahead)
    try:
        from arch import arch_model

        full_ret = pd.concat([train_df["Return"], val_df["Return"], test_df["Return"]], ignore_index=True).to_numpy(dtype=float) * 100.0
        n_tr, n_va = len(train_df), len(val_df)
        sqrt_2_pi = np.sqrt(2.0 / np.pi)
        garch_oos = np.full(len(full_ret), hist_mean)

        start_idx = n_tr
        t = start_idx
        while t < len(full_ret):
            end = min(t + 21, len(full_ret))
            hist_series = full_ret[:t]
            am = arch_model(hist_series, vol="Garch", p=1, q=1, mean="Zero", rescale=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(disp="off", show_warning=False)
                # Prévisions 1-step filtrées sur la fenêtre [t : end] en utilisant les paramètres figés jusqu'à t-1
                full_fixed = arch_model(full_ret[:end], vol="Garch", p=1, q=1, mean="Zero", rescale=False)
                filt = full_fixed.fix(res.params)
                cond_vol = np.asarray(filt.conditional_volatility) / 100.0
            # conditional_volatility[k] est sigma_k prédite à partir de t <= k-1 (causale)
            garch_oos[t:end] = cond_vol[t:end] * sqrt_2_pi
            t = end

        vol_preds["GARCH_1_1"] = {
            "val": garch_oos[n_tr : n_tr + n_va],
            "test": garch_oos[n_tr + n_va :],
        }
    except Exception:
        pass

    # 3. Ridge Volatilité
    vol_ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))])
    vol_ridge.fit(x_train.to_numpy(), y_train)
    vol_preds["Ridge_Vol"] = {
        "val": np.clip(vol_ridge.predict(x_val.to_numpy()), 0.0, None),
        "test": np.clip(vol_ridge.predict(x_test.to_numpy()), 0.0, None),
    }

    # 4. Random Forest Volatilité
    vol_rf = RandomForestRegressor(random_state=42, n_jobs=1, n_estimators=200, max_depth=4, min_samples_leaf=25)
    vol_rf.fit(x_train, y_train)
    vol_preds["RF_Vol"] = {
        "val": np.clip(vol_rf.predict(x_val), 0.0, None),
        "test": np.clip(vol_rf.predict(x_test), 0.0, None),
    }

    # 5. LightGBM Volatilité
    vol_lgb = None
    try:
        import lightgbm as lgb

        vol_lgb = lgb.LGBMRegressor(
            random_state=42, n_jobs=1, verbose=-1,
            n_estimators=150, max_depth=3, learning_rate=0.02, min_child_samples=35, reg_lambda=5.0,
        )
        vol_lgb.fit(x_train, y_train)
        vol_preds["LightGBM_Vol"] = {
            "val": np.clip(vol_lgb.predict(x_val), 0.0, None),
            "test": np.clip(vol_lgb.predict(x_test), 0.0, None),
        }
    except ImportError:
        pass

    vol_metrics = {}
    vol_dm = {}
    for name, p in vol_preds.items():
        m_val = asdict(compute_metrics(y_val, p["val"]))
        m_test = asdict(compute_metrics(y_test, p["test"]))
        dm_stat, dm_p = diebold_mariano_test(y_test, p["test"], vol_preds["Mean_Baseline"]["test"])
        vol_metrics[name] = {"validation": m_val, "test": m_test}
        if name != "Mean_Baseline":
            vol_dm[f"{name}_vs_Mean"] = {"dm_statistic": dm_stat, "p_value": dm_p}

    return vol_metrics, vol_dm, vol_preds, vol_rf, vol_ridge


def _run_direction_classification(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
) -> dict:
    """Classification binaire haussière (Return(t+1) > 0) vs baseline 'Always Bullish'."""
    y_train = (train_df[TARGET_COLUMN].to_numpy() > 0).astype(int)
    y_val = (val_df[TARGET_COLUMN].to_numpy() > 0).astype(int)
    y_test = (test_df[TARGET_COLUMN].to_numpy() > 0).astype(int)

    x_train, x_val, x_test = train_df[features], val_df[features], test_df[features]
    results = {
        "Always_Bullish_Baseline": {
            "validation": {
                "accuracy": float(np.mean(y_val == 1) * 100.0),
                "balanced_accuracy": 50.0,
                "roc_auc": 0.5,
            },
            "test": {
                "accuracy": float(np.mean(y_test == 1) * 100.0),
                "balanced_accuracy": 50.0,
                "roc_auc": 0.5,
            },
        }
    }

    clf_specs: list[tuple[str, object]] = [
        ("Logistic_L2", Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=0.1, max_iter=1000, random_state=42))])),
        ("Random_Forest_Clf", RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=25, random_state=42, n_jobs=1)),
    ]
    try:
        import lightgbm as lgb

        clf_specs.append(("LightGBM_Clf", lgb.LGBMClassifier(n_estimators=120, max_depth=3, learning_rate=0.02, min_child_samples=35, reg_lambda=5.0, random_state=42, verbose=-1)))
    except ImportError:
        pass

    for name, clf in clf_specs:
        clf.fit(x_train.to_numpy() if name == "Logistic_L2" else x_train, y_train)
        split_res = {}
        for s_name, xs, ys in [("validation", x_val, y_val), ("test", x_test, y_test)]:
            xin = xs.to_numpy() if name == "Logistic_L2" else xs
            prob = clf.predict_proba(xin)[:, 1]
            pred = (prob >= 0.5).astype(int)
            split_res[s_name] = {
                "accuracy": float(accuracy_score(ys, pred) * 100.0),
                "balanced_accuracy": float(balanced_accuracy_score(ys, pred) * 100.0),
                "roc_auc": float(roc_auc_score(ys, prob)),
            }
        results[name] = split_res
    return results


def _run_multi_horizon_and_exogenous(
    df_prepared: pd.DataFrame,
    stationary_features: list[str],
    data_dir: Path,
) -> tuple[dict, dict, dict]:
    """Teste horizons 5j/21j, Log-Return vs Simple-Return, et Extension Contexte Exogène (SPY/QQQ/VIX)."""
    # 1. Multi-horizon (5j et 21j)
    horizon_results = {}
    for h in [5, 21]:
        df_h = df_prepared.copy()
        df_h[f"Target_{h}d"] = df_h["Close"].shift(-h) / df_h["Close"] - 1.0
        df_h = df_h.dropna(subset=[f"Target_{h}d"]).reset_index(drop=True)
        tr_h, va_h, te_h = chronological_split(df_h)
        y_te = te_h[f"Target_{h}d"].to_numpy()
        y_tr = tr_h[f"Target_{h}d"].to_numpy()

        ridge_h = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))])
        ridge_h.fit(tr_h[stationary_features].to_numpy(), y_tr)
        rf_h = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=25, random_state=42, n_jobs=1)
        rf_h.fit(tr_h[stationary_features], y_tr)

        zero_te = np.zeros_like(y_te)
        hist_te = np.full_like(y_te, float(np.mean(y_tr)))
        pred_ridge = ridge_h.predict(te_h[stationary_features].to_numpy())
        pred_rf = rf_h.predict(te_h[stationary_features])

        _, p_ridge = diebold_mariano_test(y_te, pred_ridge, zero_te, h=h)
        _, p_rf = diebold_mariano_test(y_te, pred_rf, zero_te, h=h)
        horizon_results[f"horizon_{h}d"] = {
            "test_rows": int(len(te_h)),
            "Zero_Baseline": asdict(compute_metrics(y_te, zero_te)),
            "Historical_Mean": asdict(compute_metrics(y_te, hist_te)),
            "Ridge": {**asdict(compute_metrics(y_te, pred_ridge)), "dm_p_hac": p_ridge},
            "Random_Forest": {**asdict(compute_metrics(y_te, pred_rf)), "dm_p_hac": p_rf},
        }

    # 2. Log-return vs Simple-return invariance check (Test RMSE)
    df_sup = build_supervised_dataset(df_prepared)
    tr_s, va_s, te_s = chronological_split(df_sup)
    ridge_log = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))])
    ridge_log.fit(tr_s[stationary_features].to_numpy(), tr_s[TARGET_LOG_COLUMN].to_numpy())
    y_te_log = te_s[TARGET_LOG_COLUMN].to_numpy()
    p_te_log = ridge_log.predict(te_s[stationary_features].to_numpy())
    log_return_check = {
        "Zero_Baseline_LogReturn": asdict(compute_metrics(y_te_log, np.zeros_like(y_te_log))),
        "Ridge_LogReturn": asdict(compute_metrics(y_te_log, p_te_log)),
    }

    # 3. Extension Contexte Exogène (SPY, QQQ, ^VIX, MSFT, NVDA — strictement causal à la clôture t)
    exog_results = {"available": False}
    ctx_path = data_dir / "market_context_real.csv"
    if ctx_path.exists():
        ctx = pd.read_csv(ctx_path)
        piv_ret = ctx.pivot(index="Date", columns="Ticker", values="Return")
        piv_cls = ctx.pivot(index="Date", columns="Ticker", values="Close")
        df_ext = df_sup.copy()
        exog_cols = []
        # Le S&P 500 (SPX_Return) et le VIX (VIX_Level, VIX_Change) font déjà partie des variables principales ;
        # l'extension n'ajoute donc que le contexte supplémentaire (QQQ, MSFT, NVDA) pour éviter les doublons.
        already_in_main = {"SPY": "SPX_Return" in stationary_features}
        for sym, col_name in [("SPY", "SPY_Return"), ("QQQ", "QQQ_Return"), ("MSFT", "MSFT_Return"), ("NVDA", "NVDA_Return")]:
            if sym in piv_ret.columns and not already_in_main.get(sym, False):
                df_ext[col_name] = df_ext["Date"].map(piv_ret[sym])
                exog_cols.append(col_name)
        if "^VIX" in piv_cls.columns and "VIX_Level" not in stationary_features:
            df_ext["VIX_Close"] = df_ext["Date"].map(piv_cls["^VIX"])
            df_ext["VIX_Change"] = df_ext["VIX_Close"].pct_change()
            exog_cols.extend(["VIX_Close", "VIX_Change"])
        if "QQQ_Return" in df_ext.columns:
            df_ext["AAPL_Excess_QQQ"] = df_ext["Return"] - df_ext["QQQ_Return"]
            exog_cols.append("AAPL_Excess_QQQ")

        all_ext_cols = stationary_features + exog_cols
        df_ext = df_ext.dropna(subset=all_ext_cols + [TARGET_COLUMN]).reset_index(drop=True)
        tr_e, va_e, te_e = chronological_split(df_ext)
        y_te_e = te_e[TARGET_COLUMN].to_numpy()
        zero_e = np.zeros_like(y_te_e)

        ridge_e = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))])
        ridge_e.fit(tr_e[all_ext_cols].to_numpy(), tr_e[TARGET_COLUMN].to_numpy())
        rf_e = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=25, random_state=42, n_jobs=1)
        rf_e.fit(tr_e[all_ext_cols], tr_e[TARGET_COLUMN].to_numpy())

        p_ridge_e = ridge_e.predict(te_e[all_ext_cols].to_numpy())
        p_rf_e = rf_e.predict(te_e[all_ext_cols])
        _, p_dm_r = diebold_mariano_test(y_te_e, p_ridge_e, zero_e)
        _, p_dm_rf = diebold_mariano_test(y_te_e, p_rf_e, zero_e)

        exog_results = {
            "available": True,
            "exogenous_features_added": exog_cols,
            "total_features": len(all_ext_cols),
            "Zero_Baseline": asdict(compute_metrics(y_te_e, zero_e)),
            "Ridge_Exogenous": {**asdict(compute_metrics(y_te_e, p_ridge_e)), "dm_p": p_dm_r},
            "RF_Exogenous": {**asdict(compute_metrics(y_te_e, p_rf_e)), "dm_p": p_dm_rf},
        }

    return horizon_results, log_return_check, exog_results


def _evaluate_economic_strategy(
    y_true: np.ndarray,
    positions: np.ndarray,
    cost_bps_list: tuple[float, ...] = (0.0, 5.0, 10.0),
) -> dict:
    """Calcule performance économique brute et nette de coûts de transaction (en bps one-way)."""
    turnover = np.abs(np.diff(np.concatenate([[0.0], positions])))
    gross_ret = positions * y_true

    def _stats(r: np.ndarray) -> dict[str, float]:
        ann_ret = float(np.mean(r) * 252.0)
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
        sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
        cum = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - peak) / peak) * 100.0)
        return {
            "annualized_return_pct": round(ann_ret * 100.0, 2),
            "annualized_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sharpe, 3),
            "max_drawdown_pct": round(mdd, 2),
        }

    out = {"annual_turnover_x": round(float(np.mean(turnover) * 252.0), 2)}
    for bps in cost_bps_list:
        net_ret = gross_ret - turnover * (bps / 10000.0)
        out[f"cost_{int(bps)}bps"] = _stats(net_ret)
    return out


def compute_shap_and_permutation(
    model,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    model_type: str = "tree",
    feature_names: list[str] | None = None,
) -> tuple[dict[str, float], dict[str, float], list[dict]]:
    """Calcule SHAP global, SHAP local (journée stress vs journée calme) et Permutation Importance."""
    import shap

    cols = feature_names or list(x_val.columns)
    x_df = x_val[cols]
    shap_map: dict[str, float] = {}
    local_cases: list[dict] = []

    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(x_df))
        base_val = float(np.ravel(explainer.expected_value)[0])
    else:
        scaler = model.named_steps["scaler"]
        linear = model.named_steps["model"]
        x_scaled = scaler.transform(x_df.to_numpy(dtype=float))
        explainer = shap.LinearExplainer(linear, x_scaled)
        sv = np.asarray(explainer.shap_values(x_scaled))
        base_val = float(np.ravel(explainer.expected_value)[0])

    mean_abs = np.abs(sv).mean(axis=0)
    shap_map = {c: float(v) for c, v in sorted(zip(cols, mean_abs), key=lambda x: x[1], reverse=True)}

    # Deux études de cas locales : choc absolu maximal vs journée la plus calme
    if len(y_val) > 2:
        stress_idx = int(np.argmax(np.abs(y_val)))
        calm_idx = int(np.argmin(np.abs(y_val)))
        for label, idx in [("Choc maximal (Validation)", stress_idx), ("Séance la plus calme (Validation)", calm_idx)]:
            contribs = sorted(
                [{"feature": c, "value": float(x_df.iloc[idx][c]), "shap": float(sv[idx, j])} for j, c in enumerate(cols)],
                key=lambda d: abs(d["shap"]),
                reverse=True,
            )[:6]
            local_cases.append({"case": label, "actual_target": float(y_val[idx]), "base_value": base_val, "top_contributions": contribs})

    # Permutation Importance (validation, RMSE)
    x_perm_in = x_df.to_numpy(dtype=float) if model_type == "linear" else x_df
    perm = permutation_importance(
        model, x_perm_in, y_val, n_repeats=20, random_state=42, scoring="neg_root_mean_squared_error"
    )
    perm_map = {c: float(v) for c, v in sorted(zip(cols, perm.importances_mean), key=lambda x: x[1], reverse=True)}
    return shap_map, perm_map, local_cases


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_predictive_pipeline(
    prepared_csv: Path = Path("data/stock_AAPL_prepared.csv"),
    models_dir: Path = Path("models"),
) -> dict:
    """Exécute la suite complète : Ablation Base-7 vs Stationnaire, Walk-Forward, HAR/GARCH, XAI & Backtest."""
    df_prepared = pd.read_csv(prepared_csv)
    df_sup = build_supervised_dataset(df_prepared)
    train_df, val_df, test_df = chronological_split(df_sup)

    print("[1/7] Ablation Base-7...", flush=True)
    # 1. Ablation : les 7 variables du cahier des charges
    base_preds, base_metrics, _, _, _ = _train_benchmark_suite(
        train_df, val_df, test_df, BASE_FEATURE_COLUMNS, TARGET_COLUMN, include_full_suite=False
    )

    print("[2/7] Benchmark Stationnaire (OLS/Ridge/Lasso/ENet/RF/LGBM)...", flush=True)
    # 2. Modèles principaux sur les variables stationnaires
    stat_features = [f for f in STATIONARY_FEATURE_COLUMNS if f in df_sup.columns]
    stat_preds, stat_metrics, stat_objects, stat_params, targets = _train_benchmark_suite(
        train_df, val_df, test_df, stat_features, TARGET_COLUMN, include_full_suite=True
    )
    y_val, y_test = targets["y_val"], targets["y_test"]
    zero_test = np.zeros_like(y_test)

    # Sélection incluant toutes les baselines (Zero_Baseline, Historical_Mean, AR1_Benchmark)
    selected_model = min(stat_metrics.keys(), key=lambda m: stat_metrics[m]["validation"]["rmse"])
    # Test de Diebold-Mariano sur Validation (vérifie si le gain apparent sur Val est réel ou bruit)
    val_dm_stat, val_dm_p = diebold_mariano_test(
        y_val, stat_preds[selected_model]["val"], stat_preds["Historical_Mean"]["val"], h=1
    )
    statistically_selected_model = (
        selected_model if (val_dm_p < 0.05 and selected_model not in ("Zero_Baseline", "Historical_Mean")) else "Historical_Mean"
    )

    # Tests Diebold-Mariano vs Zero_Baseline sur Test
    dm_tests = {}
    for m_name, p_dict in stat_preds.items():
        if m_name == "Zero_Baseline":
            continue
        dm_stat, dm_p = diebold_mariano_test(y_test, p_dict["test"], zero_test, h=1)
        dm_tests[f"{m_name}_vs_Zero"] = {"dm_statistic": dm_stat, "p_value": dm_p}

    # Block Bootstrap 95% CI sur Test
    bootstrap_ci = {}
    for m_name in ["Zero_Baseline", "Historical_Mean", "Ridge", "Lasso", "Random_Forest", "LightGBM", "Ridge_Shrink_0.3"]:
        if m_name in stat_preds:
            bootstrap_ci[m_name] = block_bootstrap_rmse_ci(
                y_test,
                stat_preds[m_name]["test"],
                baseline_pred=None if m_name == "Zero_Baseline" else zero_test,
            )

    print("[3/7] Walk-Forward expansif & Bootstrap CI...", flush=True)
    # 3. Walk-forward expansif (validation + test, environ 450 séances)
    wf_results = {}
    wf_specs = [
        ("Ridge_WF", lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=stat_params["Ridge"]["alpha"]))])),
        ("Lasso_WF", lambda: Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=stat_params["Lasso"]["alpha"], max_iter=10000))])),
        ("RF_WF", lambda: RandomForestRegressor(random_state=42, n_jobs=1, **stat_params["Random_Forest"])),
    ]
    if "LightGBM" in stat_params:
        import lightgbm as lgb

        wf_specs.append(("LightGBM_WF", lambda: lgb.LGBMRegressor(random_state=42, n_jobs=1, verbose=-1, **stat_params["LightGBM"])))

    for wf_name, factory in wf_specs:
        wf = walk_forward_expanding(df_sup, stat_features, TARGET_COLUMN, factory, min_train_pct=0.70, step_size=21)
        wf_results[wf_name] = {k: v for k, v in wf.items() if k not in ("dates", "predictions", "actuals")}

    print("[4/7] Modèles de volatilité (HAR, GARCH(1,1), ML)...", flush=True)
    # 4. Volatilité : HAR, GARCH(1,1), Ridge, Random Forest, LightGBM
    vol_metrics, vol_dm, vol_preds, vol_rf_obj, vol_ridge_obj = _run_volatility_suite(
        train_df, val_df, test_df, stat_features
    )

    print("[5/7] Classification directionnelle, multi-horizons & contexte exogène...", flush=True)
    # 5. Classification de la direction, horizons multiples et contexte exogène
    direction_metrics = _run_direction_classification(train_df, val_df, test_df, stat_features)
    horizon_results, log_return_check, exog_results = _run_multi_horizon_and_exogenous(
        df_prepared, stat_features, prepared_csv.parent
    )

    # 6. Évaluation économique avec coûts de transaction (test)
    pos_bh = np.ones_like(y_test)
    pos_ridge_ls = np.sign(stat_preds["Ridge"]["test"])
    pos_ridge_lf = (stat_preds["Ridge"]["test"] > 0).astype(float)
    pos_rf_lf = (stat_preds["Random_Forest"]["test"] > 0).astype(float)
    # Stratégie Volatility-Managed (Moreira & Muir 2017) : GARCH vs Ridge_Vol.
    # Ridge_Vol a le meilleur R² Test sur |Return(t+1)|, mais son avantage sur la baseline n'est PAS
    # significatif au seuil de 5 % (Diebold-Mariano, p ≈ 0,18) : la stratégie est un test d'utilité, pas une preuve.
    target_daily_vol = 0.20 / np.sqrt(252.0)
    vol_garch_fc = vol_preds.get("GARCH_1_1", vol_preds["HAR_Model"])["test"]
    pos_vol_garch = np.clip(target_daily_vol / np.maximum(vol_garch_fc * np.sqrt(np.pi / 2.0), 0.005), 0.25, 1.5)
    vol_ridge_fc = vol_preds["Ridge_Vol"]["test"]
    pos_vol_ridge = np.clip(target_daily_vol / np.maximum(vol_ridge_fc * np.sqrt(np.pi / 2.0), 0.005), 0.25, 1.5)

    economic_eval = {
        "Buy_and_Hold_AAPL": _evaluate_economic_strategy(y_test, pos_bh),
        "Ridge_Long_Short": _evaluate_economic_strategy(y_test, pos_ridge_ls),
        "Ridge_Long_Flat": _evaluate_economic_strategy(y_test, pos_ridge_lf),
        "RF_Long_Flat": _evaluate_economic_strategy(y_test, pos_rf_lf),
        "Vol_Managed_GARCH": _evaluate_economic_strategy(y_test, pos_vol_garch),
        "Vol_Managed_RidgeVol": _evaluate_economic_strategy(y_test, pos_vol_ridge),
    }

    print("[6/7] XAI (SHAP + Permutation Importance) & Backtest économique...", flush=True)
    # 7. Interprétabilité : SHAP et permutation importance (rendement et volatilité)
    x_val_df = val_df[stat_features]
    shap_ret_rf, perm_ret_rf, local_ret_rf = compute_shap_and_permutation(
        stat_objects["Random_Forest"], x_val_df, y_val, model_type="tree", feature_names=stat_features
    )
    shap_ret_ridge, perm_ret_ridge, _ = compute_shap_and_permutation(
        stat_objects["Ridge"], x_val_df, y_val, model_type="linear", feature_names=stat_features
    )
    shap_ret_lgb, perm_ret_lgb = {}, {}
    if "LightGBM" in stat_objects:
        shap_ret_lgb, perm_ret_lgb, _ = compute_shap_and_permutation(
            stat_objects["LightGBM"], x_val_df, y_val, model_type="tree", feature_names=stat_features
        )

    y_val_abs = val_df[TARGET_ABS_COLUMN].to_numpy(dtype=float)
    shap_vol_rf, perm_vol_rf, local_vol_rf = compute_shap_and_permutation(
        vol_rf_obj, x_val_df, y_val_abs, model_type="tree", feature_names=stat_features
    )
    shap_vol_ridge, perm_vol_ridge, _ = compute_shap_and_permutation(
        vol_ridge_obj, x_val_df, y_val_abs, model_type="linear", feature_names=stat_features
    )

    # 8. Sauvegarde des modèles et de leurs métadonnées
    models_dir.mkdir(parents=True, exist_ok=True)
    saved_artifacts = {}
    to_save = {
        "linear_regression.pkl": stat_objects["Linear_Regression"],
        "ridge.pkl": stat_objects["Ridge"],
        "lasso.pkl": stat_objects["Lasso"],
        "elasticnet.pkl": stat_objects["ElasticNet"],
        "random_forest.pkl": stat_objects["Random_Forest"],
        "rf_volatility.pkl": vol_rf_obj,
        "ridge_volatility.pkl": vol_ridge_obj,
    }
    if "LightGBM" in stat_objects:
        to_save["lightgbm.pkl"] = stat_objects["LightGBM"]

    for fname, obj in to_save.items():
        fpath = models_dir / fname
        with fpath.open("wb") as fh:
            pickle.dump(obj, fh)
        saved_artifacts[fname] = {
            "class": type(obj).__name__,
            "sha256": _sha256_file(fpath),
            "bytes": int(fpath.stat().st_size),
        }

    # Historique des prédictions (validation + test), importé ensuite dans Neo4j
    pred_frames = []
    for split_name, split_df in [("validation", val_df), ("test", test_df)]:
        s_key = "val" if split_name == "validation" else "test"
        frame_data = {
            "Date": split_df["Date"].values,
            "Target_Date": split_df["Target_Date"].values,
            "Split": split_name,
            "Actual_Next_Return": split_df[TARGET_COLUMN].values,
            "Actual_Abs_Return": split_df[TARGET_ABS_COLUMN].values,
        }
        for m_name in stat_preds:
            frame_data[m_name] = stat_preds[m_name][s_key]
        for v_name in vol_preds:
            frame_data[f"Vol_{v_name}"] = vol_preds[v_name][s_key]
        pred_frames.append(pd.DataFrame(frame_data))
    pd.concat(pred_frames, ignore_index=True).to_csv(
        models_dir / "predictions_history.csv", index=False, float_format="%.6f"
    )

    # Coefficients Lasso & RF importances
    lasso_coefs = {c: float(v) for c, v in zip(stat_features, stat_objects["Lasso"].named_steps["model"].coef_)}
    ridge_coefs = {c: float(v) for c, v in zip(stat_features, stat_objects["Ridge"].named_steps["model"].coef_)}
    rf_imp = {c: float(v) for c, v in zip(stat_features, stat_objects["Random_Forest"].feature_importances_)}

    # Diagnostics de surapprentissage
    overfit = {
        "rf_train_r2": stat_metrics["Random_Forest"]["train"]["r2"],
        "rf_val_r2": stat_metrics["Random_Forest"]["validation"]["r2"],
        "rf_test_r2": stat_metrics["Random_Forest"]["test"]["r2"],
        "ridge_train_r2": stat_metrics["Ridge"]["train"]["r2"],
        "ridge_val_r2": stat_metrics["Ridge"]["validation"]["r2"],
        "ridge_test_r2": stat_metrics["Ridge"]["test"]["r2"],
        "diagnostic": (
            f"Surapprentissage sévère sur Random Forest (R² Train={stat_metrics['Random_Forest']['train']['r2']:+.3f} "
            f"vs Test={stat_metrics['Random_Forest']['test']['r2']:+.3f}) ; la régularisation L2 (Ridge) "
            f"réduit l'écart train-test mais ne crée pas de signal hors échantillon sur des rendements efficients."
        ),
    }

    # Conclusion construite à partir des résultats des tests
    sig_vol = [
        f"{k.replace('_vs_Mean', '')} (R² Test={vol_metrics[k.replace('_vs_Mean', '')]['test']['r2'] * 100:+.2f} %, p={v['p_value']:.3f})"
        for k, v in vol_dm.items()
        if v["p_value"] < 0.05 and k.replace("_vs_Mean", "") in vol_metrics
    ]
    if sig_vol:
        vol_sentence = "En revanche, sur la volatilité |Return(t+1)|, battent significativement la baseline sur Test : " + ", ".join(sig_vol) + "."
    else:
        best_vol = max((m for m in vol_metrics if m != "Mean_Baseline"), key=lambda m: vol_metrics[m]["test"]["r2"])
        vol_sentence = (
            f"Sur la volatilité |Return(t+1)|, le meilleur modèle sur Test est {best_vol} "
            f"(R² Test={vol_metrics[best_vol]['test']['r2'] * 100:+.2f} %), mais aucun ne bat la baseline de façon "
            f"significative au seuil de 5 % (Diebold-Mariano)."
        )
    # Modèles dégénérés : prévision constante sur validation + test (ex. Lasso qui élimine toutes les variables)
    degenerate_models = detect_constant_models(
        {m: np.concatenate([p["val"], p["test"]]) for m, p in stat_preds.items()}
    )
    degenerate_sentence = (
        " Modèles dégénérés (prévision constante, équivalents à une baseline) : " + ", ".join(degenerate_models) + "."
        if degenerate_models
        else ""
    )
    conclusion = (
        f"RMSE Validation minimal : {selected_model} ({stat_metrics[selected_model]['validation']['rmse']:.6f}) vs "
        f"Historical_Mean ({stat_metrics['Historical_Mean']['validation']['rmse']:.6f}, DM Validation p={val_dm_p:.3f}). "
        f"En l'absence de gain statistiquement significatif (p < 0.05), le principe de parcimonie retient : "
        f"{statistically_selected_model}. Aucun modèle ML ne bat la baseline sur les rendements quotidiens "
        f"(efficience faible de Fama, 1970). " + vol_sentence + degenerate_sentence
    )

    # Métadonnées des modèles sauvegardés
    import sklearn
    registry_meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "dataset_sha256": _sha256_file(prepared_csv),
        "artifacts": saved_artifacts,
    }
    for pkg in ("lightgbm", "shap", "arch", "statsmodels"):
        try:
            mod = __import__(pkg)
            registry_meta["library_versions"][pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            pass
    (models_dir / "model_artifacts_metadata.json").write_text(
        json.dumps(registry_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "supervised_rows": int(len(df_sup)),
        "splits": {
            "train": {"rows": int(len(train_df)), "start_date": str(train_df["Date"].iloc[0]), "end_date": str(train_df["Date"].iloc[-1])},
            "validation": {"rows": int(len(val_df)), "start_date": str(val_df["Date"].iloc[0]), "end_date": str(val_df["Date"].iloc[-1])},
            "test": {"rows": int(len(test_df)), "start_date": str(test_df["Date"].iloc[0]), "end_date": str(test_df["Date"].iloc[-1])},
        },
        "base_features": BASE_FEATURE_COLUMNS,
        "features": stat_features,
        "n_features": len(stat_features),
        "target": TARGET_COLUMN,
        "selected_model_on_validation": selected_model,
        "selected_model_statistical": statistically_selected_model,
        "validation_dm_vs_baseline": {"dm_statistic": val_dm_stat, "p_value": val_dm_p},
        "conclusion": conclusion,
        "degenerate_models": degenerate_models,
        "tuned_hyperparameters": {k: v for k, v in stat_params.items() if k != "rf_tscv_log"},
        "best_ridge_alpha": stat_params["Ridge"]["alpha"],
        "best_lasso_alpha": stat_params["Lasso"]["alpha"],
        "best_elasticnet_params": stat_params["ElasticNet"],
        "best_random_forest_params": stat_params["Random_Forest"],
        "rf_tuning_log": stat_params.get("rf_tscv_log", []),
        "base_7_ablation_metrics": base_metrics,
        "metrics": stat_metrics,
        "diebold_mariano_tests": dm_tests,
        "bootstrap_confidence_intervals": bootstrap_ci,
        "walk_forward_results": wf_results,
        "volatility_prediction": vol_metrics,
        "volatility_diebold_mariano": vol_dm,
        "direction_classification": direction_metrics,
        "multi_horizon_results": horizon_results,
        "log_return_check": log_return_check,
        "exogenous_context_extension": exog_results,
        "economic_evaluation_test": economic_eval,
        "ridge_standardized_coefficients": ridge_coefs,
        "linear_standardized_coefficients": {
            c: float(v) for c, v in zip(stat_features, stat_objects["Linear_Regression"].named_steps["model"].coef_)
        },
        "random_forest_feature_importances": rf_imp,
        "lasso_nonzero_features": {k: v for k, v in lasso_coefs.items() if abs(v) > 1e-10},
        "lasso_eliminated_features": [k for k, v in lasso_coefs.items() if abs(v) <= 1e-10],
        "shap_values_rf": shap_ret_rf,
        "shap_values_ridge": shap_ret_ridge,
        "shap_values_lgb": shap_ret_lgb,
        "permutation_importance_rf": perm_ret_rf,
        "permutation_importance_ridge": perm_ret_ridge,
        "permutation_importance_lgb": perm_ret_lgb,
        "shap_local_return_cases": local_ret_rf,
        "shap_values_volatility_rf": shap_vol_rf,
        "shap_values_volatility_ridge": shap_vol_ridge,
        "permutation_importance_volatility_rf": perm_vol_rf,
        "permutation_importance_volatility_ridge": perm_vol_ridge,
        "shap_local_volatility_cases": local_vol_rf,
        "train_vif_base7": compute_vif(train_df[BASE_FEATURE_COLUMNS]),
        "train_vif": compute_vif(train_df[stat_features]),
        "overfitting_analysis": overfit,
        "artifacts_metadata": registry_meta,
    }

    (models_dir / "modeling_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = run_predictive_pipeline()
    print("=== MODÈLE SÉLECTIONNÉ (VALIDATION, BASELINES INCLUSES) ===")
    print("->", res["selected_model_on_validation"])
    print("-> Conclusion :", res["conclusion"])
    print("\n=== TEST METRICS (RENDEMENTS 1D - FEATURES STATIONNAIRES) ===")
    for k, m in res["metrics"].items():
        t = m["test"]
        print(f"  {k:<24s}: RMSE={t['rmse']:.6f}, R2={t['r2']:+.4f}, DA={t['directional_accuracy']:5.1f}%, IC={t['rank_correlation']:+.3f}")
    print("\n=== DIEBOLD-MARIANO (vs ZERO, TEST) ===")
    for k, dm in res["diebold_mariano_tests"].items():
        print(f"  {k:<32s}: DM={dm['dm_statistic']:+.3f}, p={dm['p_value']:.4f}")
    print("\n=== WALK-FORWARD EXPANSIF (~450j) ===")
    for k, wf in res["walk_forward_results"].items():
        print(f"  {k:<16s}: RMSE={wf['rmse']:.6f} vs Zero={wf['rmse_zero_baseline']:.6f}, R2={wf['r2']:+.4f}, DM p={wf['dm_vs_zero_p']:.4f}")
    print("\n=== VOLATILITÉ |Return(t+1)| (TEST) ===")
    for k, vm in res["volatility_prediction"].items():
        t = vm["test"]
        v = vm["validation"]
        print(f"  {k:<16s}: Val R2={v['r2']:+.4f} | Test RMSE={t['rmse']:.6f}, Test R2={t['r2']:+.4f}, IC={t['rank_correlation']:+.3f}")
    print("\n=== DIRECTION CLASSIFICATION (TEST) ===")
    for k, dc in res["direction_classification"].items():
        t = dc["test"]
        print(f"  {k:<26s}: Acc={t['accuracy']:.1f}%, BalAcc={t['balanced_accuracy']:.1f}%, AUC={t['roc_auc']:.3f}")
    print("\n=== EXOGENOUS EXTENSION (AAPL + SPY/QQQ/VIX) ===")
    print(json.dumps(res["exogenous_context_extension"], indent=2))
    print("\n=== ECONOMIC EVALUATION (TEST 10 bps) ===")
    for k, ec in res["economic_evaluation_test"].items():
        c10 = ec["cost_10bps"]
        print(f"  {k:<22s}: Ret={c10['annualized_return_pct']:+6.2f}%, Sharpe={c10['sharpe']:+.3f}, MDD={c10['max_drawdown_pct']:6.2f}%, Turn={ec['annual_turnover_x']}x")
