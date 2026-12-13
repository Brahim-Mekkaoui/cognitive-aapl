"""Générateur des notebooks Jupyter exécutables (EDA approfondie, Feature Engineering, Benchmark & XAI)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def _md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def _code(source: str):
    return nbf.v4.new_code_cell(source.strip())


def create_notebook_01(output_path: Path = Path("notebooks/01_Data_Preparation.ipynb")) -> None:
    """Notebook 1 : Audit OHLCV, Feature Engineering avancé, EDA économétrique & vérification des outliers."""
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md("""
# Phases 1 et 2 : préparation, contrôle qualité, analyse exploratoire et variables (`AAPL`)

Ce notebook prépare et explore les cours réels d'Apple (`AAPL`, Yahoo Finance) :

1. **Audit d'intégrité OHLCV & reproductibilité** : types, valeurs manquantes, doublons, ordre chronologique, invariants $Low \\le \\min(Open, Close)$ et $\\max(Open, Close) \\le High$, empreinte SHA-256.
2. **Double jeu de variables (toutes strictement causales)** :
   - **7 variables obligatoires** du cahier des charges (`Return`, `SMA_7`, `SMA_20`, `RSI_14`, `Volatility_20`, `Volume`, `High_Low_Range`).
   - **14 variables avancées stationnaires** : ratios normalisés (`Close_SMA20_Ratio`, `SMA7_SMA20_Ratio`), gap overnight, estimateur de volatilité **Garman-Klass (1980)**, volatilité 5j (HAR), momentum 20j, retards $1, 2, 3, 5$, volume relatif logarithmique, rendement au carré, MACD & largeur de Bollinger normalisés.
   - **5 variables exogènes**, toutes connues à la clôture de $t$ : niveau et variation du **VIX** (`VIX_Level`, `VIX_Change`), rendement du **S&P 500** (`SPX_Return`, via l'ETF SPY), et calendrier des **résultats trimestriels** d'Apple (`Days_To_Earnings`, `Earnings_Next_Session`). Leur apport est mesuré dans `models/exogenous_comparison.json`.
   - **6 variables retirées** car redondantes ou sans apport mesuré : `Log_Return` (doublon de `Return`), `Intraday_Return` (colinéaire avec `Return` et `Overnight_Gap`), `Parkinson_Vol` (corrélation 0,988 avec Garman-Klass), `Vol_Ratio_5_20`, `Momentum_5d` et `DayOfWeek`.
3. **EDA économétrique approfondie** :
   - Tests de racine unitaire **Augmented Dickey-Fuller (ADF)** prouvant la non-stationnarité des prix vs stationnarité des ratios et rendements.
   - Fonctions d'autocorrélation (**ACF**) et tests de **Ljung-Box** sur $r_t$ vs $r_t^2$ et $|r_t|$ (*volatility clustering*).
   - Normalité (**Jarque-Bera**), queues épaisses, **VaR / CVaR 95 %** et effets jour de semaine.
4. **Vérification empirique des événements extrêmes ($|Z| > 3$)** : croisement exact avec le calendrier réel des résultats trimestriels `AAPL` et les chocs systémiques `SPY`/`QQQ`/`^VIX`.

> **Références :** Fama (1970, *Journal of Finance*), Wilder (1978), Parkinson (1980, *Journal of Business*), Garman & Klass (1980, *Journal of Business*).
"""),
        _code("""
import json
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as scipy_stats
from statsmodels.graphics.tsaplots import plot_acf

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preparation import (
    ALL_FEATURE_COLUMNS,
    BASE_FEATURE_COLUMNS,
    STATIONARY_FEATURE_COLUMNS,
    audit_and_clean_raw,
    prepare_dataset,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (12, 4.5)
plt.rcParams["figure.dpi"] = 110
"""),
        _md("## 1. Chargement et audit d'intégrité du jeu de données brut"),
        _code("""
raw_path = PROJECT_ROOT / "data" / "stock_AAPL_1500.csv"
meta_path = PROJECT_ROOT / "data" / "dataset_metadata.json"

df_raw = pd.read_csv(raw_path)
meta = json.loads(meta_path.read_text(encoding="utf-8"))

print(f"Source : {meta['source']} | Ticker : {meta['ticker']} | Devise : {meta['currency']}")
print(f"Ajustement : {meta['price_adjustment']}")
print(f"Empreinte SHA-256 brut : {meta['sha256']}")
print(f"Dimensions brutes : {df_raw.shape} | Période : {df_raw['Date'].min()} -> {df_raw['Date'].max()}")

df_clean, audit_stats = audit_and_clean_raw(df_raw)
print("\\nRapport d'audit OHLCV :", json.dumps(audit_stats, indent=2))
display(df_raw.head(5))
"""),
        _md("## 2. Préparation causale, suppression du warm-up et ingénierie des variables"),
        _code("""
df_prep, quality_report, eda_report = prepare_dataset(
    raw_csv=raw_path,
    prepared_csv=PROJECT_ROOT / "data" / "stock_AAPL_prepared.csv",
    report_json=PROJECT_ROOT / "data" / "data_quality_report.json",
    eda_json=PROJECT_ROOT / "data" / "eda_report.json",
)
df_prep["Date_dt"] = pd.to_datetime(df_prep["Date"])

print(f"Séances préparées : {len(df_prep)} ({quality_report.start_date} -> {quality_report.end_date})")
print(f"Warm-up supprimé (max 25 séances EMA26/SMA20, sans backfill) : {quality_report.warmup_rows_dropped}")
print(f"Features totales : {len(ALL_FEATURE_COLUMNS)} (base: {len(BASE_FEATURE_COLUMNS)}, modélisation stationnaire: {len(STATIONARY_FEATURE_COLUMNS)})")
assert df_prep[ALL_FEATURE_COLUMNS].isna().sum().sum() == 0
print("Audit NaN post-préparation : 0 valeur manquante.")
display(df_prep[["Close", "Volume", *BASE_FEATURE_COLUMNS[1:], "Close_SMA20_Ratio", "GarmanKlass_Vol", "Relative_Volume"]].describe().T.round(4))
"""),
        _md("## 3. Analyse exploratoire"),
        _md("### 3.1. Tests de stationnarité (Augmented Dickey-Fuller)"),
        _code("""
adf_df = pd.DataFrame.from_dict(eda_report.adf_tests, orient="index")
adf_df.index.name = "Variable"
adf_df["Diagnostic"] = adf_df["is_stationary_5pct"].map(
    lambda ok: "Stationnaire (rejet H0 à 5 %)" if ok else "NON-stationnaire (racine unitaire)"
)
display(adf_df.round(6))
print("Conclusion : Close et SMA_20 en dollars sont non-stationnaires (p > 0.95).")
print("Nos ratios Close_SMA20_Ratio et SMA7_SMA20_Ratio, ainsi que Relative_Volume, sont hautement stationnaires (p < 1e-8).")
"""),
        _md("### 3.2. Autocorrélation des rendements ($r_t$) vs Clustering de Volatilité ($r_t^2$, $|r_t|$) & Tests de Ljung-Box"),
        _code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
plot_acf(df_prep["Return"], lags=25, ax=axes[0], alpha=0.05, title="ACF Rendements r_t")
plot_acf(df_prep["Return"] ** 2, lags=25, ax=axes[1], alpha=0.05, title="ACF Rendements au carré r_t^2")
plot_acf(df_prep["Return"].abs(), lags=25, ax=axes[2], alpha=0.05, title="ACF Rendements absolus |r_t|")
plt.tight_layout()
plt.show()

lb_summary = pd.DataFrame({
    "Série": ["Return r_t (direction)", "Return² r_t² (variance)"],
    "ACF Lag-1": [eda_report.return_autocorr_lag1, eda_report.return_squared_autocorr_lag1],
    "ACF Lag-5": [eda_report.return_autocorr_lag5, eda_report.return_squared_autocorr_lag5],
    "Ljung-Box p (lag 5)": [eda_report.ljung_box_return_lag5_p, eda_report.ljung_box_ret_sq_lag5_p],
    "Ljung-Box p (lag 10)": [eda_report.ljung_box_return_lag10_p, eda_report.ljung_box_ret_sq_lag10_p],
    "Ljung-Box p (lag 20)": [eda_report.ljung_box_return_lag20_p, eda_report.ljung_box_ret_sq_lag20_p],
})
display(lb_summary)
print("Fait stylisé #1 confirmé : aucune autocorrélation linéaire sur r_t (Ljung-Box p > 0.39),")
print("mais dépendance massive sur r_t^2 (Ljung-Box p ~ 1e-30) : c'est la volatilité qui porte le signal prédictif.")
"""),
        _md("### 3.3. Distribution des rendements, queues épaisses (Jarque-Bera) et effet jour de semaine"),
        _code("""
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
ret_pct = df_prep["Return"] * 100.0
sns.histplot(ret_pct, bins=60, kde=True, stat="density", color="#0f4c81", ax=axes[0], label="Empirique")
xs = np.linspace(ret_pct.min(), ret_pct.max(), 200)
axes[0].plot(xs, scipy_stats.norm.pdf(xs, ret_pct.mean(), ret_pct.std()), "r--", lw=1.8, label="Normale")
axes[0].set_title("Distribution empirique vs Loi Normale")
axes[0].set_xlabel("Rendement (%)")
axes[0].legend()

scipy_stats.probplot(df_prep["Return"].values, dist="norm", plot=axes[1])
axes[1].set_title("QQ-Plot des rendements quotidiens")

dow_df = pd.DataFrame(eda_report.weekday_stats)
sns.barplot(data=dow_df, x="day_name", y="mean_return_pct", hue="day_name", palette="viridis", legend=False, ax=axes[2])
axes[2].axhline(0, color="black", lw=0.8)
axes[2].set_title("Rendement quotidien moyen par jour (%)")
axes[2].set_ylabel("Rendement moyen (%)")
axes[2].set_xlabel("")
plt.tight_layout()
plt.show()

print(f"Skewness : {eda_report.return_skewness:+.3f} | Excess Kurtosis : {eda_report.return_kurtosis:.2f} (queues épaisses)")
print(f"Jarque-Bera stat = {eda_report.return_jarque_bera_stat:.1f}, p = {eda_report.return_jarque_bera_p:.2e} -> Rejet strict de la normalité")
print(f"VaR 95% (1j) : {eda_report.var_95_daily*100:.2f}% | CVaR / Expected Shortfall 95% : {eda_report.cvar_95_daily*100:.2f}%")
print(f"Jours haussiers : {eda_report.pct_bullish_days:.1f}% | Rendement ann. : {eda_report.annualized_return*100:.2f}% | Vol ann. : {eda_report.annualized_volatility*100:.2f}% | Sharpe : {eda_report.sharpe_ratio_annualized:.2f} | MaxDD : {eda_report.max_drawdown_pct:.2f}%")
"""),
        _md("## 4. Vérification empirique des 17 événements extrêmes ($|Z| > 3$) contre les calendriers réels"),
        _code("""
outliers_tbl = pd.DataFrame(eda_report.verified_outliers)
print("Répartition empirique vérifiée :", eda_report.outlier_attribution_summary)
display(outliers_tbl.sort_values("return_pct"))
"""),
        _md("## 5. Visualisations techniques obligatoires (Cours, Volumes, SMA, RSI, Volatilités, Corrélations)"),
        _code("""
fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))

axes[0, 0].plot(df_prep["Date_dt"], df_prep["Close"], label="Close", color="#0f4c81", lw=1.3)
axes[0, 0].plot(df_prep["Date_dt"], df_prep["SMA_7"], label="SMA_7", color="#ff7f0e", lw=1.1)
axes[0, 0].plot(df_prep["Date_dt"], df_prep["SMA_20"], label="SMA_20", color="#d62728", lw=1.2)
axes[0, 0].set_title("Cours ajusté et moyennes mobiles (AAPL)")
axes[0, 0].legend()

axes[0, 1].bar(df_prep["Date_dt"], df_prep["Volume"] / 1e6, color="#64748b", alpha=0.65, width=2)
axes[0, 1].plot(df_prep["Date_dt"], df_prep["Volume"].rolling(20).mean() / 1e6, color="#dc2626", lw=1.4, label="MA20")
axes[0, 1].set_title("Volumes quotidiens (Millions)")
axes[0, 1].legend()

axes[1, 0].plot(df_prep["Date_dt"], df_prep["RSI_14"], color="#6366f1", lw=1.1)
axes[1, 0].axhline(70, color="#dc2626", ls="--", lw=1.0, label="Surachat (70)")
axes[1, 0].axhline(30, color="#16a34a", ls="--", lw=1.0, label="Survente (30)")
axes[1, 0].set_ylim(0, 100)
axes[1, 0].set_title("RSI de Wilder (14 séances)")
axes[1, 0].legend()

axes[1, 1].plot(df_prep["Date_dt"], df_prep["Volatility_20"] * 100, label="Std 20j (%)", color="#dc2626", lw=1.3)
axes[1, 1].plot(df_prep["Date_dt"], df_prep["GarmanKlass_Vol"] * 100, label="Garman-Klass 20j (%)", color="#7c3aed", lw=1.1)
axes[1, 1].axhline(quality_report.volatility_q90 * 100, color="black", ls=":", label=f"Q90 = {quality_report.volatility_q90*100:.2f}%")
axes[1, 1].set_title("Estimateurs de volatilité glissante (20j)")
axes[1, 1].legend(fontsize=9)

plt.tight_layout()
plt.show()
"""),
        _code("""
corr_cols = [
    "Close", "Return", "Close_SMA20_Ratio", "SMA7_SMA20_Ratio", "Overnight_Gap",
    "RSI_14", "Volatility_20", "GarmanKlass_Vol", "High_Low_Range",
    "Relative_Volume", "MACD_Signal", "BB_Width",
]
corr_mat = df_prep[corr_cols].corr()
fig, ax = plt.subplots(figsize=(11, 8.5))
mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax)
ax.set_title("Matrice de corrélation de Pearson — Indicateurs de base et stationnaires")
plt.tight_layout()
plt.show()
"""),
        _md("""
## 6. Réponses aux questions d'interprétation (Section 6.5)

1. **Dynamique structurelle :** `AAPL` évolue en tendance haussière sur la période (`2020-12` → `2026-11`, rendement annualisé observé et drawdown maximal vérifiés ci-dessus), mais le cours `Close` et `SMA_20` sont non-stationnaires (ADF $p > 0{,}97$).
2. **Clustering de volatilité :** confirmé statistiquement via Ljung-Box sur $r_t^2$ ($p \\approx 10^{-30}$) contre absence de structure linéaire sur $r_t$ ($p = 0{,}66$). Les 17 événements extrêmes $|Z| > 3$ sont empiriquement attribuables majoritairement aux chocs macro (`SPY`/`QQQ`/`VIX`, ex. avril 2025, 2022) et aux publications de résultats trimestriels `AAPL`.
3. **Comportement du RSI et des estimateurs :** `RSI_14` capture les excès directionnels (zones $>70$ et $<30$), tandis que `GarmanKlass_Vol` exploite l'amplitude intrajournalière OHLC plus finement que l'écart-type des clôtures seul.
4. **Limites du périmètre mono-actif :** l'analyse sur `AAPL` seul ne capte pas les facteurs de marché ni l'information extérieure ; ce point est testé dans le notebook 02 avec les données `SPY`/`QQQ`/`^VIX`/`MSFT`/`NVDA`.
"""),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, output_path)


def create_notebook_02(output_path: Path = Path("notebooks/02_Predictive_Modeling.ipynb")) -> None:
    """Notebook 2 : Benchmark complet, Ablation, Walk-Forward, HAR/GARCH, XAI & Backtest."""
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md("""
# Phase 3 : modèles de rendement et de volatilité, validation glissante, SHAP et évaluation économique (`AAPL`)

**Protocole :**
1. **Ablation contrôlée :** `Base-7` (variables obligatoires en dollars/volume brut) vs **variables stationnaires** (18 features sans non-stationnarité de prix) vs **extension exogène** (`SPY`, `QQQ`, `^VIX`, `MSFT`, `NVDA`).
2. **Baselines incluses dans la sélection :** `Zero_Baseline`, `Historical_Mean`, `AR1_Benchmark`, comparées à `Linear_Regression`, `Ridge`, `Lasso`, `ElasticNet`, `Random_Forest`, `LightGBM` + variantes avec rétrécissement (*shrinkage*) vers zéro.
3. **Validation :** réglage exclusif par `TimeSeriesSplit(5)` sur `Train`, évaluation sur `Validation` (15 %) et `Test` (15 %), **Walk-Forward expansif** (~450 séances), **Bootstrap par blocs (IC 95 %)** et **test de Diebold-Mariano**.
4. **Changement de cible (la partie prédictible) :** modélisation de la volatilité future $|r_{t+1}|$ avec **HAR (Corsi 2009)**, **GARCH(1,1)**, Ridge, Random Forest et LightGBM, plus classification directionnelle (`ROC-AUC`) et horizons 5j/21j.
5. **XAI & Backtest économique :** **SHAP** (`TreeExplainer` + `LinearExplainer`) et **Permutation Importance** sur les rendements et sur la volatilité, et simulation de portefeuille avec coûts de transaction (`0 / 5 / 10 bps`).

> **Références :** Fama (1970), Diebold & Mariano (1995), Corsi (2009, HAR-RV), Campbell & Thompson (2008), Welch & Goyal (2008), Lundberg & Lee (2017, SHAP), Moreira & Muir (2017, Volatility-Managed Portfolios).
"""),
        _code("""
import json
import os
from pathlib import Path
import sys
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import run_predictive_pipeline

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (12, 4.5)
plt.rcParams["figure.dpi"] = 110
"""),
        _md("## 1. Exécution du pipeline et sélection du modèle"),
        _code("""
summary_path = PROJECT_ROOT / "models" / "modeling_summary.json"
FORCE_RETRAIN = False  # Passer à True pour ré-entraîner l'ensemble des modèles depuis zéro

if FORCE_RETRAIN or not summary_path.exists():
    summary = run_predictive_pipeline(
        prepared_csv=PROJECT_ROOT / "data" / "stock_AAPL_prepared.csv",
        models_dir=PROJECT_ROOT / "models",
    )
else:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

pred_df = pd.read_csv(PROJECT_ROOT / "models" / "predictions_history.csv")
pred_df["Date_dt"] = pd.to_datetime(pred_df["Date"])

print("Découpage chronologique strict :")
for split_name, info in summary["splits"].items():
    print(f"  - {split_name:10s} : {info['rows']:4d} séances ({info['start_date']} -> {info['end_date']})")
print(f"\\nMinimum RMSE Validation brut : {summary['selected_model_on_validation']}")
print(f"Test DM Validation (vs Historical_Mean) : DM={summary['validation_dm_vs_baseline']['dm_statistic']:+.3f}, p={summary['validation_dm_vs_baseline']['p_value']:.4f}")
print(f"Modèle retenu après filtre statistique (parcimonie) : {summary['selected_model_statistical']}")
print("\\nConclusion :", summary["conclusion"])
"""),
        _md("## 2. Ablation Base-7 vs Features Stationnaires & Benchmark Multi-Modèles sur Test"),
        _code("""
rows = []
for m_name, sp_dict in summary["metrics"].items():
    m_te = sp_dict["test"]
    m_va = sp_dict["validation"]
    m_tr = sp_dict["train"]
    dm = summary["diebold_mariano_tests"].get(f"{m_name}_vs_Zero", {"dm_statistic": 0.0, "p_value": 1.0})
    rows.append({
        "Modèle": m_name,
        "R2 Train": m_tr["r2"],
        "RMSE Val": m_va["rmse"],
        "RMSE Test": m_te["rmse"],
        "R2 Test": m_te["r2"],
        "R2 OOS vs 0": m_te["r2_oos_vs_zero"],
        "DA Test (%)": m_te["directional_accuracy"],
        "Rank IC": m_te["rank_correlation"],
        "DM p vs 0": dm["p_value"],
    })
bench_df = pd.DataFrame(rows).sort_values("RMSE Test")
display(bench_df.round(6))

print("\\nComparaison Base-7 (features non-stationnaires en USD) vs Stationnaires (Test RMSE) :")
for m in ["Zero_Baseline", "Linear_Regression", "Ridge", "Random_Forest"]:
    b_rmse = summary["base_7_ablation_metrics"][m]["test"]["rmse"]
    s_rmse = summary["metrics"][m]["test"]["rmse"]
    print(f"  {m:<18s} : Base-7={b_rmse:.6f} | Stationnaire={s_rmse:.6f} (delta={(s_rmse-b_rmse)/b_rmse*100:+.2f}%)")
"""),
        _md("## 3. Walk-Forward expansif (~450 séances) & Intervalles de confiance Bootstrap par blocs"),
        _code("""
wf_df = pd.DataFrame.from_dict(summary["walk_forward_results"], orient="index")
display(wf_df[["n_steps", "rmse", "rmse_zero_baseline", "rmse_hist_mean_baseline", "r2", "directional_accuracy", "rank_correlation", "dm_vs_zero_p"]].round(6))

ci_df = pd.DataFrame.from_dict(summary["bootstrap_confidence_intervals"], orient="index")
display(ci_df.round(6))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
yerr = [ci_df["rmse_mean"] - ci_df["ci_lower_95"], ci_df["ci_upper_95"] - ci_df["rmse_mean"]]
axes[0].errorbar(ci_df["rmse_mean"], ci_df.index, xerr=yerr, fmt="o", capsize=4, color="#0f4c81")
axes[0].axvline(ci_df.loc["Zero_Baseline", "rmse_mean"], color="#dc2626", ls="--", label="Zero Baseline")
axes[0].set_title("RMSE Test avec IC 95 % (Block Bootstrap, b=10)")
axes[0].set_xlabel("RMSE")
axes[0].legend()

base_no_zero = ci_df.drop(index=["Zero_Baseline"])
yerr_d = [base_no_zero["delta_rmse_mean"] - base_no_zero["delta_ci_lower_95"], base_no_zero["delta_ci_upper_95"] - base_no_zero["delta_rmse_mean"]]
axes[1].errorbar(base_no_zero["delta_rmse_mean"], base_no_zero.index, xerr=yerr_d, fmt="s", capsize=4, color="#d97706")
axes[1].axvline(0, color="black", ls="--")
axes[1].set_title("Delta-RMSE vs Zero Baseline (IC 95 % inclut 0 -> nul)")
axes[1].set_xlabel("RMSE_modèle - RMSE_zéro (< 0 = meilleur)")
plt.tight_layout()
plt.show()
"""),
        _md("## 4. La partie prédictible : Volatilité $|r_{t+1}|$ (HAR, GARCH(1,1), Ridge, RF, LightGBM) vs Rendements"),
        _code("""
vol_rows = []
for name, sp in summary["volatility_prediction"].items():
    dm_p = summary["volatility_diebold_mariano"].get(f"{name}_vs_Mean", {}).get("p_value", np.nan)
    vol_rows.append({
        "Modèle Volatilité": name,
        "RMSE Val": sp["validation"]["rmse"],
        "R2 Val": sp["validation"]["r2"],
        "RMSE Test": sp["test"]["rmse"],
        "R2 Test": sp["test"]["r2"],
        "Rank IC Test": sp["test"]["rank_correlation"],
        "DM p vs Mean": dm_p,
    })
vol_df = pd.DataFrame(vol_rows).sort_values("RMSE Test")
display(vol_df.round(6))

test_preds = pred_df[pred_df["Split"] == "test"]
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.5))
axes[0].plot(test_preds["Date_dt"], test_preds["Actual_Abs_Return"] * 100, label="|Return(t+1)| réel (%)", color="#64748b", alpha=0.65)
axes[0].plot(test_preds["Date_dt"], test_preds["Vol_LightGBM_Vol"] * 100, label="LightGBM_Vol (%)", color="#dc2626", lw=1.5)
axes[0].plot(test_preds["Date_dt"], test_preds["Vol_Ridge_Vol"] * 100, label="Ridge_Vol (%)", color="#0f4c81", lw=1.3, ls="--")
axes[0].set_title("Prédiction de volatilité |Return(t+1)| sur le jeu de Test")
axes[0].set_ylabel("Amplitude absolue (%)")
axes[0].legend()

# Contraste R2 Test : Rendements vs Volatilité
contrast_df = pd.DataFrame({
    "Tâche": ["Rendement (Ridge)", "Rendement (RF)", "Volatilité (HAR)", "Volatilité (Ridge_Vol)", "Volatilité (LightGBM_Vol)"],
    "R2 Test": [
        summary["metrics"]["Ridge"]["test"]["r2"],
        summary["metrics"]["Random_Forest"]["test"]["r2"],
        summary["volatility_prediction"]["HAR_Model"]["test"]["r2"],
        summary["volatility_prediction"]["Ridge_Vol"]["test"]["r2"],
        summary["volatility_prediction"]["LightGBM_Vol"]["test"]["r2"],
    ],
})
colors = ["#dc2626" if v < 0 else "#16a34a" for v in contrast_df["R2 Test"]]
axes[1].barh(contrast_df["Tâche"], contrast_df["R2 Test"], color=colors)
axes[1].axvline(0, color="black", lw=0.9)
axes[1].set_title("Contraste clé : R² Test Rendements (<= 0) vs Volatilité (> +5 %)")
axes[1].set_xlabel("R² Hors Échantillon (Test)")
plt.tight_layout()
plt.show()
"""),
        _md("## 5. Classification directionnelle, multi-horizons (5j/21j), Log-Return & Extension Exogène"),
        _code("""
print("=== Classification directionnelle (Test) ===")
clf_df = pd.DataFrame({k: v["test"] for k, v in summary["direction_classification"].items()}).T
display(clf_df.round(4))

print("=== Multi-horizons & Invariance Log-Return (Test) ===")
print("Horizon 5j :", json.dumps(summary["multi_horizon_results"]["horizon_5d"], indent=2))
print("Horizon 21j (attention : chevauchement 20j/21 -> n_eff ~ 10 blocs) :", json.dumps(summary["multi_horizon_results"]["horizon_21d"], indent=2))
print("Log-Return check :", json.dumps(summary["log_return_check"], indent=2))
print("Extension Exogène (SPY/QQQ/VIX/MSFT/NVDA) :", json.dumps(summary["exogenous_context_extension"], indent=2))
"""),
        _md("## 6. Interprétabilité XAI (SHAP Global + Local, Permutation Importance, VIF, Lasso)"),
        _code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

shap_ret = pd.Series(summary["shap_values_rf"]).nlargest(12).sort_values()
shap_ret.plot.barh(ax=axes[0], color="#64748b")
axes[0].set_title("SHAP Global (|SHAP|) — Rendement (RF, signal bruité)")
axes[0].set_xlabel("Mean |SHAP|")

shap_vol = pd.Series(summary["shap_values_volatility_rf"]).nlargest(12).sort_values()
shap_vol.plot.barh(ax=axes[1], color="#0f4c81")
axes[1].set_title("SHAP Global (|SHAP|) — Volatilité (RF_Vol, signal réel p < 0.05)")
axes[1].set_xlabel("Mean |SHAP|")
plt.tight_layout()
plt.show()

print("Permutation Importance Top 8 (Volatilité RF_Vol, baisse de RMSE quand permutée) :")
display(pd.Series(summary["permutation_importance_volatility_rf"]).head(8).to_frame("Importance RMSE"))

print("\\nÉtudes de cas SHAP locales (Volatilité RF_Vol) : Choc maximal vs Séance calme :")
for case in summary["shap_local_volatility_cases"]:
    print(f"\\n  [{case['case']}] Base={case['base_value']:.5f} | Cible réalisée={case['actual_target']:.5f}")
    display(pd.DataFrame(case["top_contributions"]).round(5))

print("Sélection Lasso (alpha=", summary["best_lasso_alpha"], ") : features non-nulles =", len(summary["lasso_nonzero_features"]), "/", summary["n_features"])
from src.modeling import detect_constant_models
_preds = pd.read_csv(PROJECT_ROOT / "models" / "predictions_history.csv")
_degeneres = detect_constant_models(_preds[[c for c in summary["metrics"] if c in _preds.columns]])
print("Modèles dégénérés (prévision constante, équivalents à une baseline) :")
for _m, _diag in _degeneres.items():
    print(f"  - {_m} : {_diag}")
print("Diagnostic surapprentissage :", summary["overfitting_analysis"]["diagnostic"])
print("\\nComparaison VIF Train (Base-7) :", {k: round(v, 2) for k, v in summary["train_vif_base7"].items()})
"""),
        _md("## 7. Évaluation économique avec coûts de transaction (0 / 5 / 10 bps, Test 225 jours)"),
        _code("""
eco_rows = []
for strat, vals in summary["economic_evaluation_test"].items():
    eco_rows.append({
        "Stratégie": strat,
        "Turnover ann.": vals["annual_turnover_x"],
        "Sharpe (0 bps)": vals["cost_0bps"]["sharpe"],
        "Sharpe (5 bps)": vals["cost_5bps"]["sharpe"],
        "Sharpe (10 bps)": vals["cost_10bps"]["sharpe"],
        "Rendement 10 bps (%)": vals["cost_10bps"]["annualized_return_pct"],
        "Max Drawdown 10 bps (%)": vals["cost_10bps"]["max_drawdown_pct"],
    })
eco_df = pd.DataFrame(eco_rows)
display(eco_df)
_eco = summary["economic_evaluation_test"]
_vm, _bh = _eco["Vol_Managed_RidgeVol"]["cost_10bps"], _eco["Buy_and_Hold_AAPL"]["cost_10bps"]
print(f"Conclusion économique : la stratégie directionnelle Ridge_Long_Short ({_eco['Ridge_Long_Short']['annual_turnover_x']}x/an)")
print("voit son Sharpe s'effondrer après 10 bps de frais : la prévision de rendement n'a pas d'utilité économique.")
print(f"Vol_Managed_RidgeVol : Sharpe {_vm['sharpe']:.3f} contre {_bh['sharpe']:.3f} pour l'achat simple (équivalent),")
print(f"rendement {_vm['annualized_return_pct']:.1f} % contre {_bh['annualized_return_pct']:.1f} %, drawdown {_vm['max_drawdown_pct']:.1f} % contre {_bh['max_drawdown_pct']:.1f} %.")
_rob_path = PROJECT_ROOT / "models" / "robustness_checks.json"
if _rob_path.exists():
    _t = json.loads(_rob_path.read_text(encoding="utf-8"))["strategie_volatilite_geree"]["test_ecart_sharpe"]
    print(f"Écart de Sharpe {_t['delta_sharpe']:+.3f}, IC 95 % [{_t['ic95'][0]:+.2f} ; {_t['ic95'][1]:+.2f}], p = {_t['p_value_bilaterale']:.2f} : non significatif.")
print("Sur 225 séances d'un marché haussier, la prévision de risque pilote l'exposition sans dégrader le couple")
print("rendement / risque ; ce n'est pas une preuve de surperformance.")
"""),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, output_path)


def create_notebook_03(output_path: Path = Path("notebooks/03_Monte_Carlo.ipynb")) -> None:
    """Notebook 3 : méthodes de Monte Carlo (VaR/ES, block bootstrap, intervalles, stress tests)."""
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md("""
# Phase 3 bis : Monte Carlo : VaR, Expected Shortfall, block bootstrap et stress tests (`AAPL`)

1. **VaR / ES par simulation** : $r_{t+1} = \\mu + \\hat{s}\\,\\widehat{|r|}_{t+1}\\,\\varepsilon$, avec $\\varepsilon \\sim \\mathcal{N}(0,1)$ ou Student $T_\\nu$ ; 20 000 tirages par séance, 450 séances hors échantillon.
2. **Backtest** : Kupiec (taux d'exceptions), Christoffersen (exceptions groupées), Acerbi-Székely (ES), perte quantile.
3. **Block bootstrap** : significativité de l'écart Ridge_Vol vs moyenne historique en gardant l'ordre du temps.
4. **Intervalles de prédiction** par bootstrap des résidus, et **stress tests**.

Tout est calculé par `python -m src.monte_carlo` ; ce notebook relit les résultats et les commente.
"""),
        _code("""
import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
res = json.loads((ROOT / "models" / "monte_carlo.json").read_text(encoding="utf-8"))
print(res["protocole"])
print("Calibration (dernière fenêtre) :", res["calibration_derniere_fenetre"])
"""),
        _md("## 1. Backtest de la VaR et de l'ES (450 séances hors échantillon)"),
        _code("""
rows = []
for niveau, bloc in res["var_es_backtest"].items():
    for modele, r in bloc.items():
        rows.append({"Niveau": niveau, "Modèle": modele,
                     "VaR moy. (%)": r["var_moyenne_pct"], "ES moy. (%)": r["es_moyenne_pct"],
                     "Exceptions": r["kupiec"]["exceptions"], "Attendues": r["kupiec"]["expected"],
                     "Kupiec p": r["kupiec"]["p_value"], "Christoffersen p": r["christoffersen"]["p_value"],
                     "Z2 (ES)": r["acerbi_szekely_z2"], "Perte quantile ×1e4": r["pinball_loss_x1e4"]})
display(pd.DataFrame(rows).round(3).sort_values(["Niveau", "Perte quantile ×1e4"]))
display(Image(filename=str(ROOT / "docs" / "figures" / "mc_var_backtest.png")))
"""),
        _code("""
display(pd.DataFrame(res["es_test_acerbi_szekely_monte_carlo"]).T)
display(pd.DataFrame(res["block_bootstrap"]["var_perte_quantile_450_seances"]).T[["r2_oos_vs_baseline_pct", "ic95_r2_pct", "p_value_unilaterale"]])
"""),
        _md("## 2. Trajectoires de prix sur 10 séances"),
        _code("""
traj = res["trajectoires_10_seances"]
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in traj.items() if k != "percentiles_prix"})
display(Image(filename=str(ROOT / "docs" / "figures" / "mc_trajectoires_prix.png")))
"""),
        _md("## 3. Block bootstrap : Ridge_Vol est-il significativement meilleur que la baseline ?"),
        _code("""
rows = []
for comp, lst in res["block_bootstrap"]["walk_forward_450_seances"].items():
    for r in lst:
        rows.append({"Comparaison": comp, "Bootstrap": r["type"], "Bloc": r["bloc"],
                     "R² vs baseline (%)": r["r2_oos_vs_baseline_pct"], "IC 95 % bas": r["ic95_r2_pct"][0],
                     "IC 95 % haut": r["ic95_r2_pct"][1], "p unilatérale": r["p_value_unilaterale"],
                     "p bilatérale": r["p_value_bilaterale"]})
display(pd.DataFrame(rows).round(4))
print(json.dumps(res["block_bootstrap"]["concentration_du_gain"], indent=1, ensure_ascii=False))
"""),
        _md("## 4. Intervalles de prédiction et stress tests"),
        _code("""
print(json.dumps(res["intervalles_prediction"], indent=1, ensure_ascii=False))
display(pd.DataFrame(res["stress_tests"]["scenarios"]).T.round(2))
"""),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, output_path)


if __name__ == "__main__":
    create_notebook_01()
    create_notebook_02()
    create_notebook_03()
    print("Notebooks régénérés avec succès.")
