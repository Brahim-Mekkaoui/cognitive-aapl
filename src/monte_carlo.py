"""Méthodes de Monte Carlo appliquées au risque d'Apple (AAPL).

Quatre briques, toutes calculées hors échantillon (walk-forward expansif, réentraînement toutes les
21 séances, départ à 70 % des données : les mêmes 450 séances que l'évaluation des variables exogènes) :

1. VaR / ES par simulation de Monte Carlo à partir de la volatilité prédite par Ridge_Vol
   (loi normale et loi de Student), avec backtest réglementaire (Kupiec, Christoffersen, Acerbi-Székely)
   et projection de trajectoires de prix sur 10 séances.
2. Block bootstrap (circulaire et stationnaire) de l'écart de perte Ridge_Vol vs baseline :
   p-value robuste à l'autocorrélation et intervalle de confiance du gain de R².
3. Intervalles de prédiction par bootstrap des résidus (multiplicatifs) + incertitude des paramètres.
4. Stress tests : scénarios hypothétiques (VIX à 40, krach, résultats) et historique (8 avril 2025).

Aucune information future n'est utilisée : la calibration (échelle, degrés de liberté) est estimée
à chaque réentraînement sur la seule fenêtre d'entraînement.

Usage : python -m src.monte_carlo  ->  models/monte_carlo.json, models/monte_carlo_var_backtest.csv,
        docs/figures/*.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_preparation import EXOGENOUS_FEATURE_COLUMNS, STATIONARY_FEATURE_COLUMNS
from src.modeling import TARGET_ABS_COLUMN, TARGET_COLUMN, build_supervised_dataset

FEATURES_EXO = list(STATIONARY_FEATURE_COLUMNS)
FEATURES_BASE = [c for c in FEATURES_EXO if c not in EXOGENOUS_FEATURE_COLUMNS]

MIN_TRAIN_PCT = 0.70
STEP = 21
N_SIM = 20_000          # tirages Monte Carlo par séance
VOL_FLOOR = 0.003       # plancher de |rendement| prédit (0,3 %) pour éviter une volatilité nulle
SEED = 42


# ---------------------------------------------------------------------------
# Outils génériques
# ---------------------------------------------------------------------------
def ridge_factory() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))])


def fit_calibration(returns: np.ndarray, pred_abs: np.ndarray) -> dict:
    """Calibre la loi des rendements standardisés z = r / |r|_prédit sur la fenêtre d'entraînement.

    - normale : z ~ N(0, s_N²) avec s_N = sqrt(moyenne(z²))
    - Student : z ~ s_t · T_ν (ν et s_t estimés par maximum de vraisemblance, centre fixé à 0)
    """
    z = returns / np.maximum(pred_abs, VOL_FLOOR)
    s_norm = float(np.sqrt(np.mean(z ** 2)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nu, _, s_t = stats.t.fit(z, floc=0.0)
    nu = float(np.clip(nu, 2.5, 100.0))
    return {"mu": float(np.mean(returns)), "s_norm": s_norm, "nu": nu, "s_t": float(s_t)}


def simulate_returns(mu: float, scale: float, dist: str, nu: float, n_sim: int, rng: np.random.Generator) -> np.ndarray:
    """Tire n_sim rendements r = μ + échelle · ε, ε ~ N(0,1) ou T_ν."""
    eps = rng.standard_normal(n_sim) if dist == "normal" else rng.standard_t(nu, n_sim)
    return mu + scale * eps


def var_es_from_sims(sims: np.ndarray, alpha: float) -> tuple[float, float]:
    """VaR et ES (en perte positive) au niveau de queue alpha (ex. 0,01 pour 99 %)."""
    q = float(np.quantile(sims, alpha))
    tail = sims[sims <= q]
    return -q, -float(np.mean(tail))


def kupiec_pof(hits: np.ndarray, alpha: float) -> dict:
    """Test de couverture inconditionnelle de Kupiec (1995) : H0 taux d'exception = alpha."""
    n, x = len(hits), int(np.sum(hits))
    pi = x / n
    ll0 = (n - x) * np.log(1 - alpha) + x * np.log(alpha)
    ll1 = (n - x) * np.log(1 - pi) + x * np.log(pi) if 0 < x < n else 0.0
    lr = float(-2.0 * (ll0 - ll1))
    return {"exceptions": x, "expected": alpha * n, "rate": pi, "lr": lr, "p_value": float(1 - stats.chi2.cdf(lr, 1))}


def christoffersen_independence(hits: np.ndarray) -> dict:
    """Test d'indépendance de Christoffersen (1998) : les exceptions ne doivent pas se suivre."""
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(np.sum((a == 0) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    n10, n11 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 1) & (b == 1)))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def _ll(p, k0, k1):
        return (k0 * np.log(1 - p) if k0 and p < 1 else 0.0) + (k1 * np.log(p) if k1 and p > 0 else 0.0)

    lr = float(-2.0 * (_ll(pi, n00 + n10, n01 + n11) - _ll(pi0, n00, n01) - _ll(pi1, n10, n11)))
    lr = max(lr, 0.0)
    return {"n11_consecutive": n11, "lr": lr, "p_value": float(1 - stats.chi2.cdf(lr, 1))}


def acerbi_szekely_z2(returns: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> float:
    """Statistique Z2 d'Acerbi-Székely (2014) pour l'ES. Attendu 0 ; Z2 > 0 => ES sous-estimée.

    (convention : VaR et ES positives = pertes ; Z2 = Σ L_t·1{L_t > VaR_t} / (T·α·ES_t) − 1)
    """
    losses = -returns
    hits = losses > var
    return float(np.sum(losses * hits / es) / (len(returns) * alpha) - 1.0)


def pinball_loss(returns: np.ndarray, var: np.ndarray, alpha: float) -> float:
    """Perte quantile (tick loss) : critère de comparaison de deux séries de VaR (plus bas = meilleur)."""
    q = -var
    u = returns - q
    return float(np.mean((alpha - (u < 0)) * u))


# ---------------------------------------------------------------------------
# Walk-forward : prédictions hors échantillon + calibration causale
# ---------------------------------------------------------------------------
def walk_forward_with_calibration(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    t = int(n * MIN_TRAIN_PCT)
    x3, x2 = df[FEATURES_EXO].to_numpy(float), df[FEATURES_BASE].to_numpy(float)
    y_abs, y_ret = df[TARGET_ABS_COLUMN].to_numpy(float), df[TARGET_COLUMN].to_numpy(float)
    rows = []
    while t < n:
        end = min(t + STEP, n)
        m3, m2 = ridge_factory(), ridge_factory()
        m3.fit(x3[:t], y_abs[:t])
        m2.fit(x2[:t], y_abs[:t])
        in_sample = np.maximum(m3.predict(x3[:t]), VOL_FLOOR)
        calib = fit_calibration(y_ret[:t], in_sample)
        # baseline : volatilité constante = moyenne historique de |r| ; calibrée de la même façon
        base_level = float(np.mean(y_abs[:t]))
        calib_base = fit_calibration(y_ret[:t], np.full(t, base_level))
        p3 = np.maximum(m3.predict(x3[t:end]), VOL_FLOOR)
        p2 = np.maximum(m2.predict(x2[t:end]), VOL_FLOOR)
        for k, i in enumerate(range(t, end)):
            rows.append({
                "Date": df["Date"].iloc[i], "Target_Date": df["Target_Date"].iloc[i],
                "Actual_Return": y_ret[i], "Actual_Abs_Return": y_abs[i],
                "Ridge_Exo": p3[k], "Ridge_Base": p2[k], "Hist_Mean": base_level,
                "refit_start": t,
                **{f"cal_{k_}": v for k_, v in calib.items()},
                **{f"calbase_{k_}": v for k_, v in calib_base.items()},
            })
        t = end
    return pd.DataFrame(rows)


def garch_t_forecasts(df: pd.DataFrame) -> np.ndarray | None:
    """GARCH(1,1) à innovations de Student (référence de l'industrie), réestimé toutes les 21 séances."""
    try:
        from arch import arch_model
    except ImportError:
        return None
    r = df["Return"].to_numpy(float) * 100.0          # r_t ; prévision pour t+1 = sigma_{t+1}
    n = len(df)
    t = int(n * MIN_TRAIN_PCT)
    out = np.full(n, np.nan)
    params_q = np.full(n, np.nan)
    while t < n:
        end = min(t + STEP, n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(r[: t + 1], vol="Garch", p=1, q=1, mean="Zero", dist="t", rescale=False).fit(disp="off")
            # séries jusqu'à end (inclus) avec paramètres figés : sigma_{i+1} ne dépend que de r_{<= i}
            fixed = arch_model(r[: end + 1], vol="Garch", p=1, q=1, mean="Zero", dist="t", rescale=False).fix(res.params)
            f = fixed.forecast(horizon=1, start=t, reindex=False)
        out[t:end] = np.sqrt(f.variance.to_numpy()[: end - t, 0]) / 100.0
        params_q[t:end] = float(res.params["nu"])
        t = end
    return np.vstack([out, params_q])


# ---------------------------------------------------------------------------
# 1. VaR / ES Monte Carlo + backtest
# ---------------------------------------------------------------------------
def monte_carlo_var_backtest(wf: pd.DataFrame, garch: np.ndarray | None, levels=(0.05, 0.01)) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    r = wf["Actual_Return"].to_numpy()
    rec = {lvl: {} for lvl in levels}
    series: dict[str, np.ndarray] = {}
    models = {
        "Ridge_MC_Normal": ("Ridge_Exo", "cal_", "normal"),
        "Ridge_MC_Student": ("Ridge_Exo", "cal_", "student"),
        "VolConstante_MC_Normal": ("Hist_Mean", "calbase_", "normal"),
        "VolConstante_MC_Student": ("Hist_Mean", "calbase_", "student"),
    }
    for name, (col, pref, dist) in models.items():
        var = {lvl: np.empty(len(wf)) for lvl in levels}
        es = {lvl: np.empty(len(wf)) for lvl in levels}
        for i, row in enumerate(wf.itertuples(index=False)):
            row = row._asdict()
            scale = row[col] * (row[f"{pref}s_norm"] if dist == "normal" else row[f"{pref}s_t"])
            sims = simulate_returns(row[f"{pref}mu"], scale, dist, row[f"{pref}nu"], N_SIM, rng)
            for lvl in levels:
                var[lvl][i], es[lvl][i] = var_es_from_sims(sims, lvl)
        for lvl in levels:
            series[f"{name}_VaR{int((1 - lvl) * 100)}"] = var[lvl]
            series[f"{name}_ES{int((1 - lvl) * 100)}"] = es[lvl]

    # GARCH-t : VaR/ES analytiques (référence)
    if garch is not None:
        sig = garch[0][-len(wf):]
        nu = garch[1][-len(wf):]
        for lvl in levels:
            sd = np.sqrt((nu - 2) / nu)                       # T_ν standardisée à variance 1
            q = stats.t.ppf(lvl, nu) * sd
            es_std = sd * stats.t.pdf(stats.t.ppf(lvl, nu), nu) / lvl * (nu + stats.t.ppf(lvl, nu) ** 2) / (nu - 1)
            series[f"GARCH_t_VaR{int((1 - lvl) * 100)}"] = -q * sig
            series[f"GARCH_t_ES{int((1 - lvl) * 100)}"] = es_std * sig

    # Simulation historique (250 dernières séances) : la VaR « naïve » des banques
    full_r = wf["Actual_Return"].to_numpy()
    return_hist = HIST_RETURNS_CACHE["r"]
    offset = HIST_RETURNS_CACHE["offset"]
    for lvl in levels:
        v, e = np.empty(len(wf)), np.empty(len(wf))
        for i in range(len(wf)):
            window = return_hist[max(0, offset + i - 250): offset + i]
            v[i], e[i] = var_es_from_sims(window, lvl)
        series[f"SimHistorique_250j_VaR{int((1 - lvl) * 100)}"] = v
        series[f"SimHistorique_250j_ES{int((1 - lvl) * 100)}"] = e

    names = sorted({k.rsplit("_VaR", 1)[0] for k in series if "_VaR" in k})
    for lvl in levels:
        tag = int((1 - lvl) * 100)
        for name in names:
            var_s, es_s = series[f"{name}_VaR{tag}"], series[f"{name}_ES{tag}"]
            hits = (-full_r) > var_s
            rec[lvl][name] = {
                "var_moyenne_pct": float(np.mean(var_s) * 100),
                "es_moyenne_pct": float(np.mean(es_s) * 100),
                "kupiec": kupiec_pof(hits, lvl),
                "christoffersen": christoffersen_independence(hits),
                "acerbi_szekely_z2": acerbi_szekely_z2(full_r, var_s, es_s, lvl),
                "pinball_loss_x1e4": pinball_loss(full_r, var_s, lvl) * 1e4,
            }
    df_out = pd.DataFrame({"Date": wf["Date"], "Target_Date": wf["Target_Date"], "Actual_Return": full_r, **series})
    return {f"VaR_{int((1 - l) * 100)}": rec[l] for l in levels}, df_out


def z2_monte_carlo_pvalue(wf: pd.DataFrame, n_rep: int = 2000) -> dict:
    """p-value du test ES d'Acerbi-Székely par simulation : on regénère 2000 historiques sous H0 (modèle vrai)."""
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for name, col, pref in [("Ridge_MC_Student", "Ridge_Exo", "cal_"), ("VolConstante_MC_Student", "Hist_Mean", "calbase_")]:
        scale = wf[col].to_numpy() * wf[f"{pref}s_t"].to_numpy()
        nu = wf[f"{pref}nu"].to_numpy()
        mu = wf[f"{pref}mu"].to_numpy()
        for lvl in (0.05, 0.01):
            q = stats.t.ppf(lvl, nu)
            es_std = -stats.t.pdf(q, nu) / lvl * (nu + q ** 2) / (nu - 1)   # E[T | T<q] (négatif)
            var = -(mu + scale * q)
            es = -(mu + scale * es_std)
            z_obs = acerbi_szekely_z2(wf["Actual_Return"].to_numpy(), var, es, lvl)
            sims = mu + scale * rng.standard_t(nu, size=(n_rep, len(nu)))
            z_sim = np.array([acerbi_szekely_z2(s, var, es, lvl) for s in sims])
            out[f"{name}_ES{int((1 - lvl) * 100)}"] = {
                "z2_observe": z_obs,
                "p_value_unilaterale": float(np.mean(z_sim >= z_obs)),
                "lecture": "p < 0,05 : ES significativement sous-estimée",
            }
    return out


def simulate_price_paths(df: pd.DataFrame, wf: pd.DataFrame, horizon: int = 10, n_paths: int = 20_000) -> dict:
    """Trajectoires de prix sur `horizon` séances à partir de la dernière séance connue.

    La volatilité quotidienne revient vers sa moyenne de long terme :
        σ_{t+h} = σ̄ + φ^h · (σ_{t+1} − σ̄),  φ estimé par AR(1) sur la série des volatilités prédites.
    Innovations de Student (ν calibré) ; prix : P_{t+h} = P_t · Π (1 + r).
    """
    rng = np.random.default_rng(SEED + 2)
    x3 = df[FEATURES_EXO].to_numpy(float)
    model = ridge_factory().fit(x3, df[TARGET_ABS_COLUMN].to_numpy(float))
    pred_all = np.maximum(model.predict(x3), VOL_FLOOR)
    calib = fit_calibration(df[TARGET_COLUMN].to_numpy(float), pred_all)

    last_features = _last_feature_row(df)
    p_next = float(max(model.predict(last_features[FEATURES_EXO].to_numpy(float))[0], VOL_FLOOR))
    phi = float(np.corrcoef(pred_all[1:], pred_all[:-1])[0, 1])
    sig_bar = float(np.mean(pred_all))
    h = np.arange(horizon)
    pred_path = sig_bar + phi ** h * (p_next - sig_bar)
    scales = pred_path * calib["s_t"]
    eps = rng.standard_t(calib["nu"], size=(n_paths, horizon))
    rets = calib["mu"] + scales * eps
    p0 = float(last_features["Close"].iloc[0])
    paths = p0 * np.cumprod(1 + rets, axis=1)
    cum = paths[:, -1] / p0 - 1
    var99, es99 = var_es_from_sims(cum, 0.01)
    var95, es95 = var_es_from_sims(cum, 0.05)
    # règle de la racine du temps (comparaison)
    one_day = simulate_returns(calib["mu"], scales[0], "student", calib["nu"], n_paths, rng)
    var99_1d, _ = var_es_from_sims(one_day, 0.01)
    pct = np.percentile(paths, [1, 5, 25, 50, 75, 95, 99], axis=0)
    return {
        "date_depart": str(last_features["Date"].iloc[0]),
        "prix_depart": p0,
        "horizon_seances": horizon,
        "n_trajectoires": n_paths,
        "abs_return_predit_t+1_pct": p_next * 100,
        "sigma_t+1_pct": scales[0] * np.sqrt(calib["nu"] / (calib["nu"] - 2)) * 100,
        "phi_persistance": phi,
        "nu_student": calib["nu"],
        "var99_10j_pct": var99 * 100, "es99_10j_pct": es99 * 100,
        "var95_10j_pct": var95 * 100, "es95_10j_pct": es95 * 100,
        "var99_1j_x_racine10_pct": var99_1d * np.sqrt(horizon) * 100,
        "proba_baisse_10pct_sur_10j": float(np.mean(cum <= -0.10)),
        "percentiles_prix": {p: pct[i].tolist() for i, p in enumerate(["p1", "p5", "p25", "p50", "p75", "p95", "p99"])},
        "_paths_sample": paths[:200].tolist(),
    }


def _last_feature_row(df_sup: pd.DataFrame) -> pd.DataFrame:
    """Dernière séance du dataset préparé (sa cible t+1 n'est pas encore connue)."""
    return LAST_ROW_CACHE["row"]


# ---------------------------------------------------------------------------
# 2. Block bootstrap : significativité Ridge vs baseline
# ---------------------------------------------------------------------------
def _block_indices(n: int, block: int, rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "circulaire":
        n_blocks = int(np.ceil(n / block))
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
        return idx[:n]
    # stationnaire (Politis & Romano 1994) : longueurs de blocs géométriques de moyenne `block`
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < 1.0 / block
    starts = rng.integers(0, n, n)
    for i in range(1, n):
        idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n
    return idx


def block_bootstrap_loss_diff(loss_model: np.ndarray, loss_base: np.ndarray, block: int = 10,
                              n_boot: int = 10_000, kind: str = "circulaire", seed: int = SEED) -> dict:
    """Teste H0 : E[d_t] = 0 avec d_t = perte_modèle_t − perte_baseline_t (d < 0 : le modèle fait mieux).

    On rééchantillonne des blocs de `block` séances consécutives (l'ordre du temps est gardé à l'intérieur
    des blocs, donc l'autocorrélation et les grappes de volatilité aussi). p-value : on recentre les
    moyennes bootstrap sur 0 (distribution sous H0) et on compte les tirages au moins aussi extrêmes.
    Intervalle du gain relatif (R² hors échantillon) : bootstrap « de base » (pivot), cohérent avec la p-value.
    """
    rng = np.random.default_rng(seed)
    d = loss_model - loss_base
    n, d_bar = len(d), float(np.mean(d))
    boot_d = np.empty(n_boot)
    for b in range(n_boot):
        idx = _block_indices(n, block, rng, kind)
        boot_d[b] = d[idx].mean()
    centered = boot_d - d_bar
    base_mean = float(np.mean(loss_base))
    r2 = -d_bar / base_mean                                   # = 1 − Σ perte_modèle / Σ perte_baseline
    # intervalle « de base » sur la moyenne de d, traduit en R² : il contient 0 si et seulement si p bilatérale ≥ 5 %
    d_lo, d_hi = 2 * d_bar - np.percentile(boot_d, 97.5), 2 * d_bar - np.percentile(boot_d, 2.5)
    return {
        "bloc": block, "type": kind, "n_bootstrap": n_boot, "n": n,
        "delta_perte_moyen": d_bar,
        "r2_oos_vs_baseline_pct": r2 * 100,
        "ic95_r2_pct": [float(-d_hi / base_mean * 100), float(-d_lo / base_mean * 100)],
        "p_value_unilaterale": float(np.mean(centered <= d_bar)),
        # bilatérale « à queues égales » : cohérente avec l'intervalle de base ci-dessus
        "p_value_bilaterale": float(min(1.0, 2 * min(np.mean(centered <= d_bar), np.mean(centered >= d_bar)))),
    }


def block_bootstrap_test(y: np.ndarray, p_model: np.ndarray, p_base: np.ndarray, block: int = 10,
                         n_boot: int = 10_000, kind: str = "circulaire", seed: int = SEED) -> dict:
    """Block bootstrap sur l'écart d'erreur quadratique entre un modèle et une baseline."""
    return block_bootstrap_loss_diff((y - p_model) ** 2, (y - p_base) ** 2, block, n_boot, kind, seed)


def pinball_series(returns: np.ndarray, var: np.ndarray, alpha: float) -> np.ndarray:
    u = returns + var
    return (alpha - (u < 0)) * u


def var_bootstrap_comparison(var_df: pd.DataFrame) -> dict:
    """La VaR Ridge + Student est-elle significativement meilleure (perte quantile) que les références ?"""
    r = var_df["Actual_Return"].to_numpy()
    out = {}
    for lvl, tag in [(0.05, 95), (0.01, 99)]:
        lm = pinball_series(r, var_df[f"Ridge_MC_Student_VaR{tag}"].to_numpy(), lvl)
        for ref in ["VolConstante_MC_Student", "SimHistorique_250j", "GARCH_t"]:
            col = f"{ref}_VaR{tag}"
            if col in var_df:
                out[f"VaR{tag}_Ridge_Student_vs_{ref}"] = block_bootstrap_loss_diff(
                    lm, pinball_series(r, var_df[col].to_numpy(), lvl), block=10)
    return out


def run_bootstrap_suite(wf: pd.DataFrame, pred_hist: pd.DataFrame | None) -> dict:
    y = wf["Actual_Abs_Return"].to_numpy()
    comparisons = {
        "Ridge_Exo_vs_MoyenneHistorique": (wf["Ridge_Exo"].to_numpy(), wf["Hist_Mean"].to_numpy()),
        "Ridge_Base_vs_MoyenneHistorique": (wf["Ridge_Base"].to_numpy(), wf["Hist_Mean"].to_numpy()),
        "Ridge_Exo_vs_Ridge_Base": (wf["Ridge_Exo"].to_numpy(), wf["Ridge_Base"].to_numpy()),
    }
    out: dict = {"walk_forward_450_seances": {}}
    for name, (pm, pb) in comparisons.items():
        out["walk_forward_450_seances"][name] = [
            block_bootstrap_test(y, pm, pb, block=b, kind=k) for k in ("circulaire", "stationnaire") for b in (5, 10, 21)
        ]
    # robustesse : quelle part du gain vient de quelques journées extrêmes ?
    d = (y - wf["Ridge_Exo"].to_numpy()) ** 2 - (y - wf["Hist_Mean"].to_numpy()) ** 2
    order = np.argsort(d)
    keep = np.ones(len(d), dtype=bool)
    keep[order[:3]] = False
    out["concentration_du_gain"] = {
        "part_du_gain_due_aux_6_meilleures_seances_pct": float(d[order[:6]].sum() / d.sum() * 100),
        "seances": wf["Target_Date"].iloc[order[:6]].tolist(),
        "test_sans_les_3_seances_extremes": block_bootstrap_test(
            y[keep], wf["Ridge_Exo"].to_numpy()[keep], wf["Hist_Mean"].to_numpy()[keep], block=10),
    }
    if pred_hist is not None:
        test = pred_hist[pred_hist["Split"] == "test"]
        yt = test["Actual_Abs_Return"].to_numpy()
        out["test_225_seances"] = {
            "Ridge_Vol_vs_MoyenneHistorique": [block_bootstrap_test(yt, test["Vol_Ridge_Vol"].to_numpy(),
                                                                    test["Vol_Mean_Baseline"].to_numpy(), block=b)
                                               for b in (5, 10, 21)],
            "Ridge_Vol_vs_GARCH_1_1": [block_bootstrap_test(yt, test["Vol_Ridge_Vol"].to_numpy(),
                                                            test["Vol_GARCH_1_1"].to_numpy(), block=b)
                                       for b in (5, 10, 21)],
        }
    return out


# ---------------------------------------------------------------------------
# 3. Intervalles de prédiction par bootstrap
# ---------------------------------------------------------------------------
def residual_bootstrap_intervals(df: pd.DataFrame, levels=(0.80, 0.90)) -> dict:
    """Intervalle de |r_{t+1}| : p̂_t × quantiles des résidus multiplicatifs u = |r| / p̂ de l'entraînement.

    Résidus multiplicatifs (et non additifs) car l'erreur grandit avec le niveau de volatilité.
    Couverture évaluée hors échantillon en walk-forward.
    """
    n = len(df)
    x3 = df[FEATURES_EXO].to_numpy(float)
    y = df[TARGET_ABS_COLUMN].to_numpy(float)
    t = int(n * MIN_TRAIN_PCT)
    lo = {lv: [] for lv in levels}
    hi = {lv: [] for lv in levels}
    actual = []
    while t < n:
        end = min(t + STEP, n)
        m = ridge_factory().fit(x3[:t], y[:t])
        u = y[:t] / np.maximum(m.predict(x3[:t]), VOL_FLOOR)
        p = np.maximum(m.predict(x3[t:end]), VOL_FLOOR)
        for lv in levels:
            a = (1 - lv) / 2
            lo[lv].extend(p * np.quantile(u, a))
            hi[lv].extend(p * np.quantile(u, 1 - a))
        actual.extend(y[t:end])
        t = end
    actual = np.asarray(actual)
    res = {}
    for lv in levels:
        l_, h_ = np.asarray(lo[lv]), np.asarray(hi[lv])
        res[f"{int(lv * 100)}pct"] = {
            "couverture_observee_pct": float(np.mean((actual >= l_) & (actual <= h_)) * 100),
            "largeur_moyenne_pct": float(np.mean(h_ - l_) * 100),
        }
    return res


def parameter_uncertainty_next_day(df: pd.DataFrame, n_boot: int = 500, block: int = 21) -> dict:
    """Incertitude sur la volatilité attendue de demain : on réentraîne Ridge sur 500 échantillons
    rééchantillonnés par blocs de 21 séances et on prédit la même séance (la dernière connue)."""
    rng = np.random.default_rng(SEED + 3)
    x3 = df[FEATURES_EXO].to_numpy(float)
    y = df[TARGET_ABS_COLUMN].to_numpy(float)
    last = _last_feature_row(df)[FEATURES_EXO].to_numpy(float)
    preds = np.empty(n_boot)
    u_all = []
    for b in range(n_boot):
        idx = _block_indices(len(y), block, rng, "circulaire")
        m = ridge_factory().fit(x3[idx], y[idx])
        preds[b] = max(m.predict(last)[0], VOL_FLOOR)
        u_all.append(rng.choice(y[idx] / np.maximum(m.predict(x3[idx]), VOL_FLOOR), 20))
    full = ridge_factory().fit(x3, y)
    point = float(max(full.predict(last)[0], VOL_FLOOR))
    # intervalle de prédiction complet = incertitude paramètres × bruit (résidus multiplicatifs)
    u_all = np.concatenate(u_all)
    total = np.repeat(preds, 20) * u_all
    return {
        "date_base": str(_last_feature_row(df)["Date"].iloc[0]),
        "abs_return_attendu_pct": point * 100,
        "ic90_volatilite_attendue_pct": [float(np.percentile(preds, 5) * 100), float(np.percentile(preds, 95) * 100)],
        "intervalle_prediction_90_abs_return_pct": [float(np.percentile(total, 5) * 100), float(np.percentile(total, 95) * 100)],
        "n_bootstrap": n_boot,
    }


# ---------------------------------------------------------------------------
# 4. Stress tests
# ---------------------------------------------------------------------------
def stress_tests(df: pd.DataFrame, position_usd: float = 100_000.0) -> dict:
    rng = np.random.default_rng(SEED + 4)
    x3 = df[FEATURES_EXO].to_numpy(float)
    model = ridge_factory().fit(x3, df[TARGET_ABS_COLUMN].to_numpy(float))
    calib = fit_calibration(df[TARGET_COLUMN].to_numpy(float), np.maximum(model.predict(x3), VOL_FLOOR))
    base = _last_feature_row(df)[FEATURES_EXO].iloc[0].copy()
    vix0 = float(base["VIX_Level"])

    def shock(**kw):
        s = base.copy()
        for k, v in kw.items():
            s[k] = v
        return s

    crash_ret = -0.06
    scenarios = {
        "Base (dernière séance)": base,
        "VIX installé à 40 (sans saut du jour)": shock(VIX_Level=0.40, VIX_Change=0.0),
        "VIX bondit à 40 dans la journée": shock(VIX_Level=0.40, VIX_Change=np.log(0.40 / vix0)),
        "Résultats Apple publiés ce soir": shock(Earnings_Next_Session=1, Days_To_Earnings=0),
        "Krach de marché (S&P −4 %, AAPL −6 %, VIX 45)": shock(
            SPX_Return=-0.04, Return=crash_ret, Return_Squared=crash_ret ** 2, High_Low_Range=0.07,
            VIX_Level=0.45, VIX_Change=np.log(0.45 / vix0), Overnight_Gap=-0.03,
            GarmanKlass_Vol=0.045, Realized_Vol_5d=max(float(base["Realized_Vol_5d"]), 0.03)),
        "Krach + résultats ce soir": shock(
            SPX_Return=-0.04, Return=crash_ret, Return_Squared=crash_ret ** 2, High_Low_Range=0.07,
            VIX_Level=0.45, VIX_Change=np.log(0.45 / vix0), Overnight_Gap=-0.03,
            GarmanKlass_Vol=0.045, Realized_Vol_5d=max(float(base["Realized_Vol_5d"]), 0.03),
            Earnings_Next_Session=1, Days_To_Earnings=0),
    }
    # scénario historique : la séance de VIX maximal (droits de douane, avril 2025), toutes variables cohérentes
    i_max = int(df["VIX_Level"].idxmax())
    scenarios[f"Historique : {df['Date'].iloc[i_max]} (VIX {df['VIX_Level'].iloc[i_max] * 100:.0f})"] = df[FEATURES_EXO].iloc[i_max]

    out = {}
    for name, s in scenarios.items():
        p = float(max(model.predict(s.to_numpy(float).reshape(1, -1))[0], VOL_FLOOR))
        sims = simulate_returns(calib["mu"], p * calib["s_t"], "student", calib["nu"], 100_000, rng)
        v99, e99 = var_es_from_sims(sims, 0.01)
        v95, _ = var_es_from_sims(sims, 0.05)
        out[name] = {
            "abs_return_predit_pct": p * 100,
            "var95_pct": v95 * 100, "var99_pct": v99 * 100, "es99_pct": e99 * 100,
            "var99_usd": v99 * position_usd, "es99_usd": e99 * position_usd,
        }
    hist_name = list(scenarios)[-1]
    out[hist_name]["rendement_reel_lendemain_pct"] = float(df[TARGET_COLUMN].iloc[i_max] * 100)
    return {"position_usd": position_usd, "scenarios": out,
            "note": "Pas de variable de taux d'intérêt dans le dataset : un choc de taux ne peut pas être simulé directement."}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(var_df: pd.DataFrame, paths: dict, boot: dict, fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    files = []

    dates = pd.to_datetime(var_df["Target_Date"])
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(dates, var_df["Actual_Return"] * 100, color="#9aa5b1", width=1.0, label="Rendement réalisé")
    ax.plot(dates, -var_df["Ridge_MC_Student_VaR99"] * 100, color="#c0392b", lw=1.4, label="VaR 99 % Ridge + Student (MC)")
    ax.plot(dates, -var_df["VolConstante_MC_Student_VaR99"] * 100, color="#2c3e50", lw=1.2, ls="--", label="VaR 99 % volatilité constante")
    hits = -var_df["Actual_Return"] > var_df["Ridge_MC_Student_VaR99"]
    ax.scatter(dates[hits], var_df["Actual_Return"][hits] * 100, color="#c0392b", zorder=5, s=25, label="Exception (perte > VaR)")
    ax.set_ylabel("%")
    ax.set_title("AAPL : VaR 99 % à 1 jour, hors échantillon (450 séances)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    f = fig_dir / "mc_var_backtest.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    files.append(str(f))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    h = np.arange(0, paths["horizon_seances"] + 1)
    for p in paths["_paths_sample"][:80]:
        ax.plot(h, [paths["prix_depart"]] + p, color="#7f8c8d", alpha=0.15, lw=0.7)
    pc = paths["percentiles_prix"]
    for key, style in [("p1", ":"), ("p5", "--"), ("p50", "-"), ("p95", "--"), ("p99", ":")]:
        ax.plot(h, [paths["prix_depart"]] + pc[key], color="#c0392b", ls=style, lw=1.5, label=f"percentile {key[1:]}")
    ax.set_xlabel("Séances après le " + paths["date_depart"])
    ax.set_ylabel("Prix AAPL ($)")
    ax.set_title(f"Monte Carlo : {paths['n_trajectoires']:,} trajectoires sur {paths['horizon_seances']} séances (Student)".replace(",", " "))
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    f = fig_dir / "mc_trajectoires_prix.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    files.append(str(f))
    return files


HIST_RETURNS_CACHE: dict = {}
LAST_ROW_CACHE: dict = {}


def run(prepared_csv: Path = Path("data/stock_AAPL_prepared.csv"),
        predictions_csv: Path = Path("models/predictions_history.csv"),
        out_json: Path = Path("models/monte_carlo.json"),
        out_csv: Path = Path("models/monte_carlo_var_backtest.csv"),
        fig_dir: Path = Path("docs/figures")) -> dict:
    prepared = pd.read_csv(prepared_csv)
    df = build_supervised_dataset(prepared)
    LAST_ROW_CACHE["row"] = prepared.iloc[[-1]].reset_index(drop=True)
    # rendements réalisés de t+1 (pour la simulation historique, uniquement le passé)
    HIST_RETURNS_CACHE["r"] = df[TARGET_COLUMN].to_numpy(float)
    HIST_RETURNS_CACHE["offset"] = int(len(df) * MIN_TRAIN_PCT)

    wf = walk_forward_with_calibration(df)
    garch = garch_t_forecasts(df)
    var_res, var_df = monte_carlo_var_backtest(wf, garch)
    z2_p = z2_monte_carlo_pvalue(wf)
    paths = simulate_price_paths(df, wf)
    pred_hist = pd.read_csv(predictions_csv) if predictions_csv.exists() else None
    boot = run_bootstrap_suite(wf, pred_hist)
    boot["var_perte_quantile_450_seances"] = var_bootstrap_comparison(var_df)
    pi = residual_bootstrap_intervals(df)
    pu = parameter_uncertainty_next_day(df)
    st = stress_tests(df)
    figs = make_figures(var_df, paths, boot, fig_dir)

    calib_last = wf.iloc[-1]
    results = {
        "protocole": "Walk-forward expansif (départ 70 %, réentraînement toutes les 21 séances, 450 séances hors échantillon). "
                     f"{N_SIM} tirages Monte Carlo par séance.",
        "calibration_derniere_fenetre": {
            "s_normale": float(calib_last["cal_s_norm"]), "nu_student": float(calib_last["cal_nu"]),
            "s_student": float(calib_last["cal_s_t"]),
        },
        "var_es_backtest": var_res,
        "es_test_acerbi_szekely_monte_carlo": z2_p,
        "trajectoires_10_seances": {k: v for k, v in paths.items() if not k.startswith("_")},
        "block_bootstrap": boot,
        "intervalles_prediction": {"bootstrap_residus_walk_forward": pi, "prochaine_seance": pu},
        "stress_tests": st,
        "figures": figs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    var_df.to_csv(out_csv, index=False, float_format="%.6f")
    return results


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: v for k, v in res.items() if k != "block_bootstrap"}, indent=2, ensure_ascii=False))
    for name, lst in res["block_bootstrap"]["walk_forward_450_seances"].items():
        for r in lst:
            print(f"{name:35s} {r['type']:12s} bloc={r['bloc']:2d}  R²={r['r2_oos_vs_baseline_pct']:+.2f}%  "
                  f"IC95=[{r['ic95_r2_pct'][0]:+.2f}, {r['ic95_r2_pct'][1]:+.2f}]  p1={r['p_value_unilaterale']:.4f}  p2={r['p_value_bilaterale']:.4f}")
    for name, r in res["block_bootstrap"]["var_perte_quantile_450_seances"].items():
        print(f"{name:50s} gain={r['r2_oos_vs_baseline_pct']:+.2f}%  p1={r['p_value_unilaterale']:.4f}")
    for name, lst in res["block_bootstrap"].get("test_225_seances", {}).items():
        for r in lst:
            print(f"TEST {name:30s} bloc={r['bloc']:2d}  R²={r['r2_oos_vs_baseline_pct']:+.2f}%  p1={r['p_value_unilaterale']:.4f}  p2={r['p_value_bilaterale']:.4f}")
