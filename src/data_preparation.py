"""Couche 2 améliorée : Nettoyage, audit qualité, EDA approfondie et feature engineering avancé."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# 1. Indicateurs de base demandés par le cahier des charges
BASE_FEATURE_COLUMNS = [
    "Return",
    "SMA_7",
    "SMA_20",
    "RSI_14",
    "Volatility_20",
    "Volume",
    "High_Low_Range",
]

# 2. Variables avancées (causales et stationnaires)
# 14 variables conservées sur 20. Retirées après analyse
# (ablation, SHAP, permutation, VIF) :
#   Log_Return      : doublon de Return (corrélation = 1,000)
#   Intraday_Return : Return ≈ Overnight_Gap + Intraday_Return (VIF > 4 800)
#   Parkinson_Vol   : doublon de GarmanKlass_Vol (corrélation = 0,988)
#   Vol_Ratio_5_20  : simple ratio de deux variables déjà présentes, importance quasi nulle
#   Momentum_5d     : ≈ somme des 5 derniers rendements (VIF = 334), importance négative
#   DayOfWeek       : dernière variable en importance, aucun effet calendaire mesurable
REMOVED_FEATURE_COLUMNS = [
    "Log_Return",
    "Intraday_Return",
    "Parkinson_Vol",
    "Vol_Ratio_5_20",
    "Momentum_5d",
    "DayOfWeek",
]

ADVANCED_FEATURE_COLUMNS = [
    "Close_SMA20_Ratio",    # Close / SMA_20 - 1 : écart relatif stationnaire au trend
    "SMA7_SMA20_Ratio",     # SMA_7 / SMA_20 - 1 : croisement de moyennes mobiles normalisé
    "Overnight_Gap",        # Open_t / Close_{t-1} - 1 : saut hors séance
    "GarmanKlass_Vol",      # Estimateur de volatilité Garman-Klass (OHLC) sur 20 séances
    "Realized_Vol_5d",      # Volatilité réalisée court terme (5 séances) pour modèle HAR
    "Momentum_20d",         # Rendement cumulé sur 20 séances
    "Return_Lag1",
    "Return_Lag2",
    "Return_Lag3",
    "Return_Lag5",
    "Relative_Volume",      # ln(Volume / MA20(Volume)) : anomalie de liquidité stationnaire
    "Return_Squared",       # r_t^2 : proxy instantané de variance conditionnelle
    "MACD_Signal",          # (EMA_12 - EMA_26) / Close : momentum normalisé
    "BB_Width",             # (2 * std_20) / SMA_20 : largeur de Bollinger normalisée
]

# 3. Variables exogènes : contexte de marché et calendrier des résultats
# Toutes sont connues à la clôture de la séance t (aucune information de t+1) :
#   VIX_Level           : niveau de l'indice de peur VIX à la clôture t (en fraction : 0.20 = 20 points)
#   VIX_Change          : variation logarithmique du VIX entre t-1 et t
#   SPX_Return          : rendement du S&P 500 (via l'ETF SPY) sur la séance t
#   Days_To_Earnings    : nombre de séances avant la prochaine publication de résultats (plafonné à 30)
#   Earnings_Next_Session : 1 si Apple publie ses résultats après la clôture de t (la séance t+1 est la réaction)
# Le calendrier des résultats est annoncé par Apple environ 4 semaines à l'avance : il est donc connu à t.
EXOGENOUS_FEATURE_COLUMNS = [
    "VIX_Level",
    "VIX_Change",
    "SPX_Return",
    "Days_To_Earnings",
    "Earnings_Next_Session",
]
DAYS_TO_EARNINGS_CAP = 30

# Jeu strictement stationnaire pour la modélisation (sans SMA en USD ni Volume brut) : 18 + 5 = 23 variables
STATIONARY_FEATURE_COLUMNS = [
    "Return",
    "RSI_14",
    "Volatility_20",
    "High_Low_Range",
    *ADVANCED_FEATURE_COLUMNS,
    *EXOGENOUS_FEATURE_COLUMNS,
]

ALL_FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + ADVANCED_FEATURE_COLUMNS


@dataclass(frozen=True)
class DataQualityReport:
    """Rapport structuré de qualité du jeu de données brut et préparé."""

    raw_rows: int
    prepared_rows: int
    warmup_rows_dropped: int
    missing_values_raw: dict[str, int]
    duplicate_dates: int
    is_chronological: bool
    ohlc_violations: int
    non_positive_prices: int
    negative_volumes: int
    extreme_return_outliers_z3: int
    start_date: str
    end_date: str
    volatility_q75: float
    volatility_q90: float


@dataclass
class EDAReport:
    """Rapport EDA approfondie : autocorrélation, Ljung-Box, stationnarité ADF, queues, calendrier."""

    return_autocorr_lag1: float
    return_autocorr_lag2: float
    return_autocorr_lag5: float
    return_autocorr_lag10: float
    return_squared_autocorr_lag1: float
    return_squared_autocorr_lag5: float
    return_squared_autocorr_lag10: float
    return_abs_autocorr_lag1: float
    return_abs_autocorr_lag5: float
    ljung_box_return_lag5_p: float
    ljung_box_return_lag10_p: float
    ljung_box_return_lag20_p: float
    ljung_box_ret_sq_lag5_p: float
    ljung_box_ret_sq_lag10_p: float
    ljung_box_ret_sq_lag20_p: float
    return_skewness: float
    return_kurtosis: float
    return_jarque_bera_stat: float
    return_jarque_bera_p: float
    var_95_daily: float
    cvar_95_daily: float
    adf_tests: dict[str, dict[str, float]]
    pct_bullish_days: float
    mean_daily_return: float
    annualized_return: float            # taux composé (CAGR) : rendement réellement obtenu
    annualized_return_arithmetic: float  # moyenne quotidienne × 252 (sert au ratio de Sharpe)
    annualized_volatility: float
    sharpe_ratio_annualized: float
    max_drawdown_pct: float
    weekday_stats: list[dict] = field(default_factory=list)
    verified_outliers: list[dict] = field(default_factory=list)
    outlier_attribution_summary: dict[str, int] = field(default_factory=dict)


def compute_wilder_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Calcule le RSI de Wilder sur une fenêtre donnée sans fuite du futur."""
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    avg_gain = gains.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gains = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.mask(only_gains, 100.0).mask(both_zero, 50.0)
    rsi.iloc[:window] = np.nan
    return rsi


def audit_and_clean_raw(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Vérifie la structure, les types, l'ordre temporel et les invariants OHLCV."""
    df = df_raw.copy()
    missing_raw = {col: int(df[col].isna().sum()) for col in df.columns}

    df["Date"] = pd.to_datetime(df["Date"])
    duplicate_dates = int(df["Date"].duplicated().sum())
    is_chronological_input = bool(df["Date"].is_monotonic_increasing)

    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").astype("int64")

    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)

    ohlc_mask = (
        (df["Low"] <= df[["Open", "Close"]].min(axis=1) + 1e-6)
        & (df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-6)
    )
    ohlc_violations = int((~ohlc_mask).sum())
    non_positive_prices = int((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).sum())
    negative_volumes = int((df["Volume"] < 0).sum())

    if ohlc_violations > 0 or non_positive_prices > 0 or negative_volumes > 0:
        raise ValueError(
            f"Incohérences critiques OHLCV détectées : ohlc={ohlc_violations}, "
            f"prices<=0={non_positive_prices}, volume<0={negative_volumes}"
        )

    stats = {
        "raw_rows": int(len(df_raw)),
        "missing_values_raw": missing_raw,
        "duplicate_dates": duplicate_dates,
        "is_chronological": is_chronological_input,
        "ohlc_violations": ohlc_violations,
        "non_positive_prices": non_positive_prices,
        "negative_volumes": negative_volumes,
    }
    return df, stats


def add_financial_indicators(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Enrichit le jeu de données avec les 7 indicateurs de base et 20 indicateurs causaux avancés."""
    df = df_clean.copy()

    # 1. Indicateurs de base
    df["Return"] = df["Close"].pct_change()
    df["SMA_7"] = df["Close"].rolling(window=7, min_periods=7).mean()
    df["SMA_20"] = df["Close"].rolling(window=20, min_periods=20).mean()
    df["RSI_14"] = compute_wilder_rsi(df["Close"], window=14)
    df["Volatility_20"] = df["Return"].rolling(window=20, min_periods=20).std(ddof=1)
    df["High_Low_Range"] = (df["High"] - df["Low"]) / df["Close"]

    # 2. Indicateurs avancés stationnaires
    df["Close_SMA20_Ratio"] = df["Close"] / df["SMA_20"] - 1.0
    df["SMA7_SMA20_Ratio"] = df["SMA_7"] / df["SMA_20"] - 1.0
    df["Overnight_Gap"] = df["Open"] / df["Close"].shift(1) - 1.0

    log_hl = np.log(df["High"] / df["Low"])

    # Garman-Klass volatility estimator (20-day rolling)
    log_hl2 = log_hl ** 2
    log_co2 = np.log(df["Close"] / df["Open"]) ** 2
    gk_daily = 0.5 * log_hl2 - (2.0 * np.log(2.0) - 1.0) * log_co2
    df["GarmanKlass_Vol"] = np.sqrt(gk_daily.rolling(window=20, min_periods=20).mean().clip(lower=0.0))

    # Multi-horizon realized volatility (HAR inputs)
    df["Realized_Vol_5d"] = df["Return"].rolling(window=5, min_periods=5).std(ddof=1)

    # Multi-horizon price momentum
    df["Momentum_20d"] = df["Close"].pct_change(20)

    # Lagged returns
    for lag in [1, 2, 3, 5]:
        df[f"Return_Lag{lag}"] = df["Return"].shift(lag)

    # Relative volume (log ratio vs 20-day rolling mean)
    vol_ma20 = df["Volume"].rolling(window=20, min_periods=20).mean()
    df["Relative_Volume"] = np.log(df["Volume"] / vol_ma20)

    # Squared return (instantaneous variance proxy)
    df["Return_Squared"] = df["Return"] ** 2

    # MACD normalisé par Close
    ema12 = df["Close"].ewm(span=12, min_periods=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, min_periods=26, adjust=False).mean()
    df["MACD_Signal"] = (ema12 - ema26) / df["Close"]

    # Bollinger Band width normalisé
    bb_std = df["Close"].rolling(window=20, min_periods=20).std(ddof=1)
    df["BB_Width"] = (2.0 * bb_std) / df["SMA_20"]

    return df


def add_exogenous_features(df: pd.DataFrame, data_dir: Path = Path("data")) -> pd.DataFrame:
    """Ajoute les variables exogènes (VIX, S&P 500, calendrier des résultats) sans fuite du futur.

    Chaque valeur placée sur la ligne t n'utilise que des informations publiées au plus tard
    à la clôture de la séance t. Lève une erreur explicite si un fichier de contexte manque.
    """
    out = df.copy()
    dates = pd.to_datetime(out["Date"])
    ctx_path = data_dir / "market_context_real.csv"
    earn_path = data_dir / "aapl_earnings_real.csv"
    if not ctx_path.exists() or not earn_path.exists():
        raise FileNotFoundError(
            "Variables exogènes : fichiers manquants. Lancez d'abord `python -m src.market_context` "
            f"pour créer {ctx_path} et {earn_path}."
        )

    ctx = pd.read_csv(ctx_path)
    ctx["Date"] = pd.to_datetime(ctx["Date"])
    close = ctx.pivot_table(index="Date", columns="Ticker", values="Close").sort_index()

    # VIX : niveau et variation, alignés sur les séances AAPL (report de la dernière valeur connue si jour manquant)
    vix = close["^VIX"].dropna()
    vix_change = np.log(vix / vix.shift(1))
    out["VIX_Level"] = dates.map(vix).ffill().to_numpy() / 100.0
    out["VIX_Change"] = dates.map(vix_change).to_numpy()

    # S&P 500 (proxy : ETF SPY, corrélation > 0,999 avec l'indice ^GSPC)
    spx_ret = close["SPY"].dropna().pct_change()  # dropna : ignore les jours où seul le VIX cote
    out["SPX_Return"] = dates.map(spx_ret).to_numpy()

    # Calendrier des résultats trimestriels d'Apple (publication après la clôture de la date indiquée)
    earn = pd.read_csv(earn_path)
    earn_dates = np.sort(pd.to_datetime(earn["Date"]).unique())
    trading_days = pd.DatetimeIndex(dates)
    # position (en séances) de chaque publication dans le calendrier de cotation
    next_idx = np.searchsorted(earn_dates, trading_days.values, side="left")
    days_to = np.full(len(trading_days), float(DAYS_TO_EARNINGS_CAP))
    for i, d in enumerate(trading_days):
        if next_idx[i] < len(earn_dates):
            nxt = pd.Timestamp(earn_dates[next_idx[i]])
            n_sessions = int(((trading_days > d) & (trading_days <= nxt)).sum())
            if nxt > trading_days[-1]:
                n_sessions = int(np.busday_count(d.date(), nxt.date()))
            days_to[i] = min(n_sessions, DAYS_TO_EARNINGS_CAP)
    out["Days_To_Earnings"] = days_to
    out["Earnings_Next_Session"] = (out["Days_To_Earnings"] == 0).astype(int)
    return out


def _verify_outliers_against_calendars(
    df_prepared: pd.DataFrame,
    outliers_df: pd.DataFrame,
    data_dir: Path,
) -> tuple[list[dict], dict[str, int]]:
    """Vérifie empiriquement chaque outlier |Z|>3 face au calendrier réel AAPL et aux chocs SPY/VIX."""
    earnings_path = data_dir / "aapl_earnings_real.csv"
    context_path = data_dir / "market_context_real.csv"

    earnings_map: dict[str, float | None] = {}
    if earnings_path.exists():
        ed = pd.read_csv(earnings_path)
        for _, r in ed.iterrows():
            earnings_map[str(r["Date"])] = None if pd.isna(r.get("Surprise_Pct")) else float(r["Surprise_Pct"])

    spy_ret_map: dict[str, float] = {}
    qqq_ret_map: dict[str, float] = {}
    vix_close_map: dict[str, float] = {}
    if context_path.exists():
        ctx = pd.read_csv(context_path)
        for sym, target_map in [("SPY", spy_ret_map), ("QQQ", qqq_ret_map)]:
            sub = ctx[ctx["Ticker"] == sym]
            for _, r in sub.iterrows():
                if not pd.isna(r["Return"]):
                    target_map[str(r["Date"])] = float(r["Return"])
        sub_vix = ctx[ctx["Ticker"] == "^VIX"]
        for _, r in sub_vix.iterrows():
            vix_close_map[str(r["Date"])] = float(r["Close"])

    # Construire l'index chronologique des dates de séance pour repérer le jour t+1 après annonce 16:00 ET
    session_dates = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10] for d in df_prepared["Date"]]
    date_to_pos = {d: i for i, d in enumerate(session_dates)}

    ret_mean = df_prepared["Return"].mean()
    ret_std = df_prepared["Return"].std(ddof=1)

    verified: list[dict] = []
    counts = {"earnings_window": 0, "macro_market_shock": 0, "idiosyncratic": 0}

    for _, row in outliers_df.sort_values("Date").iterrows():
        d_str = row["Date"].strftime("%Y-%m-%d") if hasattr(row["Date"], "strftime") else str(row["Date"])[:10]
        pos = date_to_pos.get(d_str)
        prev_d_str = session_dates[pos - 1] if pos is not None and pos > 0 else None

        is_earn = False
        earn_surprise = None
        if d_str in earnings_map:
            is_earn = True
            earn_surprise = earnings_map[d_str]
        elif prev_d_str and prev_d_str in earnings_map:
            is_earn = True
            earn_surprise = earnings_map[prev_d_str]

        spy_r = spy_ret_map.get(d_str)
        qqq_r = qqq_ret_map.get(d_str)
        vix_c = vix_close_map.get(d_str)

        is_macro = (
            (spy_r is not None and abs(spy_r) >= 0.02)
            or (qqq_r is not None and abs(qqq_r) >= 0.025)
            or (vix_c is not None and vix_c >= 25.0)
        )

        if is_earn:
            category = "Résultats trimestriels AAPL"
            counts["earnings_window"] += 1
        elif is_macro:
            category = "Choc macro / marché (SPY/QQQ/VIX)"
            counts["macro_market_shock"] += 1
        else:
            category = "Choc spécifique AAPL (actualité / flux)"
            counts["idiosyncratic"] += 1

        z_val = (float(row["Return"]) - ret_mean) / ret_std
        verified.append(
            {
                "date": d_str,
                "return_pct": round(float(row["Return"]) * 100.0, 2),
                "z_score": round(float(z_val), 2),
                "close": round(float(row["Close"]), 2),
                "relative_volume": round(float(row["Relative_Volume"]), 2),
                "spy_return_pct": None if spy_r is None else round(spy_r * 100.0, 2),
                "vix_close": None if vix_c is None else round(vix_c, 2),
                "earnings_surprise_pct": earn_surprise,
                "category": category,
            }
        )
    return verified, counts


def run_deep_eda(df_prepared: pd.DataFrame, data_dir: Path = Path("data")) -> EDAReport:
    """Exécute une analyse exploratoire approfondie : ACF, Ljung-Box, ADF, normalité, VaR et outliers."""
    from scipy import stats as scipy_stats
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller

    ret = df_prepared["Return"].dropna()
    ret_sq = ret ** 2
    ret_abs = ret.abs()

    # Ljung-Box sur Return vs Return² (contraste clé : i.i.d. vs ARCH/clustering)
    lb_ret = acorr_ljungbox(ret, lags=[5, 10, 20], return_df=True)
    lb_sq = acorr_ljungbox(ret_sq, lags=[5, 10, 20], return_df=True)

    jb_stat, jb_p = scipy_stats.jarque_bera(ret.values)

    # VaR & CVaR historiques (95 %)
    var_95 = float(np.percentile(ret.values, 5.0))
    cvar_95 = float(ret[ret <= var_95].mean())

    # Tests de stationnarité ADF sur séries clés
    import warnings
    adf_results: dict[str, dict[str, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for col in ["Close", "SMA_20", "Return", "Close_SMA20_Ratio", "SMA7_SMA20_Ratio", "Volatility_20", "Relative_Volume"]:
            if col in df_prepared.columns:
                series = df_prepared[col].dropna().values
                stat, pval, usedlag, nobs, *_ = adfuller(series, maxlag=20, autolag="AIC")
                adf_results[col] = {
                    "adf_stat": float(stat),
                    "p_value": float(pval),
                    "used_lag": int(usedlag),
                    "is_stationary_5pct": bool(pval < 0.05),
                }

    # Statistiques de marché globales
    pct_bull = float((ret > 0).mean() * 100.0)
    mean_ret = float(ret.mean())
    cum_ret = (1.0 + ret).cumprod()
    # Rendement annualisé = taux composé (CAGR) sur le nombre réel de séances.
    # (1 + moyenne)^252 − 1 surestimerait le rendement de ~σ²/2 par an (≈ 4,7 points ici) : on ne l'utilise pas.
    ann_ret = float(cum_ret.iloc[-1] ** (252.0 / len(ret)) - 1.0)
    ann_ret_arith = float(mean_ret * 252.0)
    ann_vol = float(ret.std(ddof=1) * np.sqrt(252))
    # Sharpe (sans taux sans risque) : moyenne arithmétique annualisée / volatilité annualisée
    sharpe = ann_ret_arith / ann_vol if ann_vol > 0 else 0.0
    max_dd = float(((cum_ret - cum_ret.cummax()) / cum_ret.cummax()).min() * 100.0)

    # Effet jour de semaine
    day_names = {0: "Lundi", 1: "Mardi", 2: "Mercredi", 3: "Jeudi", 4: "Vendredi"}
    weekday_rows = []
    # Le jour de semaine n'est pas une variable du dataset : il est recalculé ici pour l'EDA seulement.
    if "Date" in df_prepared.columns:
        dow_series = pd.to_datetime(df_prepared["Date"]).dt.day_of_week
        for dow, grp in df_prepared.groupby(dow_series):
            weekday_rows.append(
                {
                    "day_index": int(dow),
                    "day_name": day_names.get(int(dow), str(dow)),
                    "count": int(len(grp)),
                    "mean_return_pct": float(grp["Return"].mean() * 100.0),
                    "std_return_pct": float(grp["Return"].std(ddof=1) * 100.0),
                    "pct_bullish": float((grp["Return"] > 0).mean() * 100.0),
                }
            )

    # Vérification empirique des outliers |Z| > 3
    z_scores = (df_prepared["Return"] - df_prepared["Return"].mean()) / df_prepared["Return"].std(ddof=1)
    outliers_df = df_prepared[z_scores.abs() > 3.0]
    verified_outliers, outlier_counts = _verify_outliers_against_calendars(df_prepared, outliers_df, data_dir)

    return EDAReport(
        return_autocorr_lag1=float(ret.autocorr(lag=1)),
        return_autocorr_lag2=float(ret.autocorr(lag=2)),
        return_autocorr_lag5=float(ret.autocorr(lag=5)),
        return_autocorr_lag10=float(ret.autocorr(lag=10)),
        return_squared_autocorr_lag1=float(ret_sq.autocorr(lag=1)),
        return_squared_autocorr_lag5=float(ret_sq.autocorr(lag=5)),
        return_squared_autocorr_lag10=float(ret_sq.autocorr(lag=10)),
        return_abs_autocorr_lag1=float(ret_abs.autocorr(lag=1)),
        return_abs_autocorr_lag5=float(ret_abs.autocorr(lag=5)),
        ljung_box_return_lag5_p=float(lb_ret.loc[5, "lb_pvalue"]),
        ljung_box_return_lag10_p=float(lb_ret.loc[10, "lb_pvalue"]),
        ljung_box_return_lag20_p=float(lb_ret.loc[20, "lb_pvalue"]),
        ljung_box_ret_sq_lag5_p=float(lb_sq.loc[5, "lb_pvalue"]),
        ljung_box_ret_sq_lag10_p=float(lb_sq.loc[10, "lb_pvalue"]),
        ljung_box_ret_sq_lag20_p=float(lb_sq.loc[20, "lb_pvalue"]),
        return_skewness=float(ret.skew()),
        return_kurtosis=float(ret.kurtosis()),
        return_jarque_bera_stat=float(jb_stat),
        return_jarque_bera_p=float(jb_p),
        var_95_daily=var_95,
        cvar_95_daily=cvar_95,
        adf_tests=adf_results,
        pct_bullish_days=pct_bull,
        mean_daily_return=mean_ret,
        annualized_return=ann_ret,
        annualized_return_arithmetic=ann_ret_arith,
        annualized_volatility=ann_vol,
        sharpe_ratio_annualized=sharpe,
        max_drawdown_pct=max_dd,
        weekday_stats=weekday_rows,
        verified_outliers=verified_outliers,
        outlier_attribution_summary=outlier_counts,
    )


def prepare_dataset(
    raw_csv: Path = Path("data/stock_AAPL_1500.csv"),
    prepared_csv: Path = Path("data/stock_AAPL_prepared.csv"),
    report_json: Path = Path("data/data_quality_report.json"),
    eda_json: Path = Path("data/eda_report.json"),
) -> tuple[pd.DataFrame, DataQualityReport, EDAReport]:
    """Exécute la chaîne complète Phase 1 + Phase 2 et sauvegarde le CSV préparé."""
    df_raw = pd.read_csv(raw_csv)
    df_clean, audit_stats = audit_and_clean_raw(df_raw)
    df_enriched = add_financial_indicators(df_clean)
    df_enriched = add_exogenous_features(df_enriched, data_dir=raw_csv.parent)

    rows_before_warmup = len(df_enriched)
    warmup_check_cols = list(ALL_FEATURE_COLUMNS) + EXOGENOUS_FEATURE_COLUMNS
    df_prepared = df_enriched.dropna(subset=warmup_check_cols).reset_index(drop=True)
    warmup_dropped = int(rows_before_warmup - len(df_prepared))

    ret_std = df_prepared["Return"].std(ddof=1)
    ret_mean = df_prepared["Return"].mean()
    extreme_count = int((((df_prepared["Return"] - ret_mean) / ret_std).abs() > 3.0).sum())

    eda_report = run_deep_eda(df_prepared, data_dir=raw_csv.parent)

    df_out = df_prepared.copy()
    df_out["Date"] = df_out["Date"].dt.strftime("%Y-%m-%d")

    prepared_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(prepared_csv, index=False, float_format="%.6f")

    report = DataQualityReport(
        raw_rows=audit_stats["raw_rows"],
        prepared_rows=int(len(df_out)),
        warmup_rows_dropped=warmup_dropped,
        missing_values_raw=audit_stats["missing_values_raw"],
        duplicate_dates=audit_stats["duplicate_dates"],
        is_chronological=audit_stats["is_chronological"],
        ohlc_violations=audit_stats["ohlc_violations"],
        non_positive_prices=audit_stats["non_positive_prices"],
        negative_volumes=audit_stats["negative_volumes"],
        extreme_return_outliers_z3=extreme_count,
        start_date=str(df_out["Date"].iloc[0]),
        end_date=str(df_out["Date"].iloc[-1]),
        volatility_q75=float(df_out["Volatility_20"].quantile(0.75)),
        volatility_q90=float(df_out["Volatility_20"].quantile(0.90)),
    )
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")

    eda_json.parent.mkdir(parents=True, exist_ok=True)
    eda_json.write_text(json.dumps(asdict(eda_report), indent=2, ensure_ascii=False), encoding="utf-8")

    return df_out, report, eda_report


if __name__ == "__main__":
    prepared, quality, eda = prepare_dataset()
    print(f"Dataset préparé : {quality.prepared_rows} séances ({quality.start_date} -> {quality.end_date})")
    print(f"Warm-up supprimé : {quality.warmup_rows_dropped} lignes | Outliers |Z|>3 conservés : {quality.extreme_return_outliers_z3}")
    print(f"Attribution outliers vérifiée : {eda.outlier_attribution_summary}")
    print(f"ACF Return lag1={eda.return_autocorr_lag1:.4f} (Ljung-Box p_lag10={eda.ljung_box_return_lag10_p:.4f})")
    print(f"ACF Return^2 lag1={eda.return_squared_autocorr_lag1:.4f} (Ljung-Box p_lag10={eda.ljung_box_ret_sq_lag10_p:.2e})")
    for k, v in eda.adf_tests.items():
        print(f"  ADF {k:<18s}: stat={v['adf_stat']:7.3f}, p={v['p_value']:.2e}, stationary={v['is_stationary_5pct']}")
