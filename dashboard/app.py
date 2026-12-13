"""Couche 6 : Tableau de bord interactif Streamlit — Financial Cognitive System (AAPL)."""

from __future__ import annotations

import hmac
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.copilot_view import render_copilot_view  # noqa: E402  (vue « Copilot »)
from dashboard.why_view import render_why_view  # noqa: E402  (vue « Pourquoi ? »)
from src.copilot.settings import get_setting  # noqa: E402
from knowledge_graph.queries_service import (  # noqa: E402
    PREDEFINED_QUERIES,
    count_company_sessions,
    fetch_graph_overview,
    run_cypher_query,
    try_connect_neo4j,
)

DATA_PREPARED_PATH = PROJECT_ROOT / "data" / "stock_AAPL_prepared.csv"
DATA_META_PATH = PROJECT_ROOT / "data" / "dataset_metadata.json"
QUALITY_REPORT_PATH = PROJECT_ROOT / "data" / "data_quality_report.json"
EDA_REPORT_PATH = PROJECT_ROOT / "data" / "eda_report.json"
MODEL_SUMMARY_PATH = PROJECT_ROOT / "models" / "modeling_summary.json"
PREDICTIONS_PATH = PROJECT_ROOT / "models" / "predictions_history.csv"
MONTE_CARLO_PATH = PROJECT_ROOT / "models" / "monte_carlo.json"
MC_VAR_PATH = PROJECT_ROOT / "models" / "monte_carlo_var_backtest.csv"
ONTO_VAL_PATH = PROJECT_ROOT / "ontology" / "ontology_validation_report.json"

st.set_page_config(
    page_title="Financial Cognitive System — AAPL",
    page_icon=":material/monitoring:",
    layout="wide",
)


@st.cache_data(ttl=3600)
def load_prepared_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date_dt"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date_dt").reset_index(drop=True)


@st.cache_data(ttl=3600)
def load_json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=3600)
def load_predictions_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date_dt"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date_dt").reset_index(drop=True)


@st.cache_resource
def get_cached_neo4j_connection():
    return try_connect_neo4j()


@st.cache_data(ttl=300)
def get_graph_session_count(_driver, database: str) -> int:
    try:
        return count_company_sessions(_driver, database)
    except Exception:
        return 0


def render_missing_artifact_error(label: str, path: Path, hint: str) -> None:
    st.error(
        f"Fichier requis introuvable : `{path.relative_to(PROJECT_ROOT)}` ({label}).\n\n{hint}",
        title="Artefact manquant",
        icon=":material/error:",
    )


if not DATA_PREPARED_PATH.exists():
    st.title("Système cognitif d'analyse financière — AAPL")
    render_missing_artifact_error(
        "Jeu de données préparé",
        DATA_PREPARED_PATH,
        "Exécutez `python -m src.data_acquisition` puis `python -m src.data_preparation`.",
    )
    st.stop()

df_all = load_prepared_data(DATA_PREPARED_PATH)
meta = load_json_file(DATA_META_PATH) if DATA_META_PATH.exists() else {}
quality = load_json_file(QUALITY_REPORT_PATH) if QUALITY_REPORT_PATH.exists() else {}
eda = load_json_file(EDA_REPORT_PATH) if EDA_REPORT_PATH.exists() else {}
onto_val = load_json_file(ONTO_VAL_PATH) if ONTO_VAL_PATH.exists() else {}

min_date = df_all["Date_dt"].min().date()
max_date = df_all["Date_dt"].max().date()

# --- Barre latérale : identité actif, filtre global & état des couches ---
with st.sidebar:
    st.subheader("Paramètres d'analyse", anchor=False)
    ticker = meta.get("ticker", "AAPL")
    company_name = meta.get("company_name", "Apple Inc.")
    sector = meta.get("sector", "Technology")
    market = meta.get("market", "NASDAQ")
    currency = meta.get("currency", "USD")

    with st.container(border=True):
        st.markdown(f"**{company_name} (`{ticker}`)**")
        st.caption(f"Secteur : {sector} · Marché : {market} · Devise : {currency}")
        st.caption(f"Source : {meta.get('source', 'Yahoo Finance')}")
        st.caption(f"Historique : {len(df_all)} séances ({min_date} → {max_date})")

    date_range = st.date_input(
        "Période d'observation",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="period_filter",
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    if start_d > end_d:
        st.warning("Date de début postérieure à la date de fin ; plage réinitialisée.")
        start_d, end_d = min_date, max_date

    st.divider()
    st.caption("État du système cognitif")
    st.badge("Données & EDA OK", icon=":material/check_circle:", color="green")
    if MODEL_SUMMARY_PATH.exists() and PREDICTIONS_PATH.exists():
        st.badge("Benchmark ML + XAI prêts", icon=":material/check_circle:", color="green")
    else:
        st.badge("Modèles ML manquants", icon=":material/warning:", color="orange")

    if onto_val.get("shacl_conforms"):
        st.badge("OWL 2 + SHACL valides", icon=":material/verified:", color="green")

    neo_driver, neo_err, neo_db = get_cached_neo4j_connection()
    if neo_driver is not None and get_graph_session_count(neo_driver, neo_db) == 0:
        # Base joignable mais pas encore peuplée : on reste sur les CSV pour éviter des vues vides.
        st.badge("Neo4j connecté, graphe vide", icon=":material/hub:", color="orange")
        neo_err = (f"La base « {neo_db} » est joignable mais ne contient aucune séance AAPL : "
                   "lancez l'import du graphe vers cette base.")
        neo_driver = None
    elif neo_driver is not None:
        st.badge("Neo4j connecté", icon=":material/hub:", color="green")
    else:
        st.badge("Neo4j hors ligne", icon=":material/cloud_off:", color="gray")

df_filtered = df_all[
    (df_all["Date_dt"].dt.date >= start_d) & (df_all["Date_dt"].dt.date <= end_d)
].copy()

# En-tête et navigation entre les 6 vues
st.title("Système cognitif d'analyse financière et de prévision")
st.caption(
    "Exploration des données boursières réelles d'Apple Inc. (AAPL), EDA économétrique, "
    "benchmark multi-modèles (Rendement vs Volatilité HAR/GARCH/ML), XAI SHAP et graphe sémantique."
)

VIEWS = [
    "Tableau de bord financier",
    "Analyse des indicateurs",
    "Résultats prédictifs",
    "Graphe de connaissances",
    "Pourquoi ? (agent explicatif)",
    "Copilot (chat IA)",
]
selected_view = st.segmented_control(
    "Navigation",
    options=VIEWS,
    default=VIEWS[0],
    key="main_navigation",
    label_visibility="collapsed",
)
if selected_view is None:
    selected_view = VIEWS[0]

if df_filtered.empty:
    st.warning(
        "Aucune séance boursière ne correspond à l'intervalle sélectionné.",
        title="Sélection vide",
        icon=":material/date_range:",
    )
    st.stop()


# ============================================================================
# VUE 1 : TABLEAU DE BORD FINANCIER & EDA APPROFONDIE
# ============================================================================
if selected_view == VIEWS[0]:
    st.header("Tableau de bord financier — Apple Inc. (AAPL)")

    last_row = df_filtered.iloc[-1]
    first_row = df_filtered.iloc[0]
    period_perf = ((last_row["Close"] - first_row["Close"]) / first_row["Close"]) * 100.0
    avg_vol_m = df_filtered["Volume"].mean() / 1e6

    with st.container(horizontal=True):
        st.metric(
            "Dernier cours ajusté",
            f"${last_row['Close']:.2f}",
            f"{last_row['Return'] * 100:+.2f}%",
            delta_description="dernière séance",
            border=True,
            chart_data=df_filtered["Close"].tail(30).tolist(),
            chart_type="line",
        )
        st.metric(
            "Performance période",
            f"{period_perf:+.2f}%",
            f"${last_row['Close'] - first_row['Close']:+.2f}",
            delta_description=f"{len(df_filtered)} séances",
            border=True,
        )
        if eda:
            st.metric(
                "Sharpe & Vol annualisés",
                f"{eda.get('sharpe_ratio_annualized', 0):.2f}",
                f"Vol {eda.get('annualized_volatility', 0) * 100:.1f}% · Jours + : {eda.get('pct_bullish_days', 0):.1f}%",
                delta_color="off",
                border=True,
            )
            st.metric(
                "Risque extrême (VaR 95% / MaxDD)",
                f"{eda.get('var_95_daily', 0) * 100:.2f}% / j",
                f"MaxDD : {eda.get('max_drawdown_pct', 0):.1f}% · CVaR : {eda.get('cvar_95_daily', 0) * 100:.2f}%",
                delta_color="off",
                border=True,
            )
        else:
            st.metric(
                "Volume moyen quotidien",
                f"{avg_vol_m:.1f} M",
                f"Dernier : {last_row['Volume'] / 1e6:.1f} M",
                delta_color="off",
                border=True,
            )

    col_left, col_right = st.columns([3, 2], gap="medium")
    with col_left:
        with st.container(border=True):
            st.subheader("Évolution du cours de clôture ajusté")
            close_chart = (
                alt.Chart(df_filtered)
                .mark_area(
                    line={"color": "#0f4c81", "strokeWidth": 2},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(15, 76, 129, 0.28)", offset=1),
                            alt.GradientStop(color="rgba(15, 76, 129, 0.02)", offset=0),
                        ],
                        x1=1, x2=1, y1=1, y2=0,
                    ),
                )
                .encode(
                    x=alt.X("Date_dt:T", title="Date"),
                    y=alt.Y("Close:Q", title="Clôture ajustée (USD)", scale=alt.Scale(zero=False)),
                    tooltip=[
                        alt.Tooltip("Date:N", title="Date"),
                        alt.Tooltip("Open:Q", title="Ouverture", format="$.2f"),
                        alt.Tooltip("High:Q", title="Plus haut", format="$.2f"),
                        alt.Tooltip("Low:Q", title="Plus bas", format="$.2f"),
                        alt.Tooltip("Close:Q", title="Clôture", format="$.2f"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(close_chart, alt="Évolution du cours de clôture ajusté AAPL")

    with col_right:
        with st.container(border=True):
            st.subheader("Volumes échangés")
            vol_df = df_filtered.assign(VolumeM=df_filtered["Volume"] / 1e6)
            vol_chart = (
                alt.Chart(vol_df)
                .mark_bar(color="#475569", opacity=0.8)
                .encode(
                    x=alt.X("Date_dt:T", title="Date"),
                    y=alt.Y("VolumeM:Q", title="Volume (millions d'actions)"),
                    tooltip=[
                        alt.Tooltip("Date:N", title="Date"),
                        alt.Tooltip("Volume:Q", title="Volume exact", format=","),
                        alt.Tooltip("Return:Q", title="Rendement", format=".2%"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(vol_chart, alt="Volumes quotidiens échangés sur AAPL")

    tab_recent, tab_eda = st.tabs(["Dernières séances", "EDA économétrique & Outliers vérifiés"])
    with tab_recent:
        display_cols = ["Date", "Open", "High", "Low", "Close", "Volume", "Return"]
        st.dataframe(
            df_filtered[display_cols].sort_values("Date", ascending=False).head(15),
            column_config={
                "Open": st.column_config.NumberColumn("Ouverture", format="$%.2f"),
                "High": st.column_config.NumberColumn("Plus haut", format="$%.2f"),
                "Low": st.column_config.NumberColumn("Plus bas", format="$%.2f"),
                "Close": st.column_config.NumberColumn("Clôture ajustée", format="$%.2f"),
                "Volume": st.column_config.NumberColumn("Volume", format="%d"),
                "Return": st.column_config.NumberColumn("Rendement", format="%.4f"),
            },
            hide_index=True,
            alt="Tableau des 15 dernières séances AAPL sur la période",
        )

    with tab_eda:
        if eda:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                with st.container(border=True):
                    st.subheader("Stationnarité (Tests ADF)")
                    adf_rows = [
                        {
                            "Série": k,
                            "ADF Stat": round(v["adf_stat"], 3),
                            "p-value": f"{v['p_value']:.2e}",
                            "Stationnaire": "Oui" if v["is_stationary_5pct"] else "Non (racine unitaire)",
                        }
                        for k, v in eda.get("adf_tests", {}).items()
                    ]
                    st.dataframe(pd.DataFrame(adf_rows), hide_index=True, alt="Résultats des tests de stationnarité ADF")
            with c2:
                with st.container(border=True):
                    st.subheader("Efficience vs Volatility Clustering (Ljung-Box)")
                    lb_rows = [
                        {
                            "Processus": "Rendements r_t",
                            "ACF(1)": round(eda.get("return_autocorr_lag1", 0), 4),
                            "Ljung-Box p(10)": f"{eda.get('ljung_box_return_lag10_p', 1):.4f}",
                            "Interprétation": "Bruit blanc (pas de signal linéaire)",
                        },
                        {
                            "Processus": "Rendements² r_t²",
                            "ACF(1)": round(eda.get("return_squared_autocorr_lag1", 0), 4),
                            "Ljung-Box p(10)": f"{eda.get('ljung_box_ret_sq_lag10_p', 1):.2e}",
                            "Interprétation": "Clustering fort -> volatilité prédictible",
                        },
                    ]
                    st.dataframe(pd.DataFrame(lb_rows), hide_index=True, alt="Tests de Ljung-Box Return vs Return au carré")
                    st.caption(
                        f"Normalité rejetée (Jarque-Bera = {eda.get('return_jarque_bera_stat', 0):.1f}, "
                        f"p ≈ 0 · Kurtosis en excès = {eda.get('return_kurtosis', 0):.2f} · Skew = {eda.get('return_skewness', 0):+.3f})."
                    )

            with st.container(border=True):
                attr = eda.get("outlier_attribution_summary", {})
                st.subheader("Vérification empirique des 17 événements extrêmes (|Z| > 3)")
                st.caption(
                    f"Croisement avec le calendrier officiel des résultats AAPL et les chocs SPY/QQQ/VIX : "
                    f"**{attr.get('macro_market_shock', 0)} chocs macro/marché**, "
                    f"**{attr.get('earnings_window', 0)} fenêtres de résultats trimestriels AAPL**, "
                    f"**{attr.get('idiosyncratic', 0)} chocs spécifiques**."
                )
                st.dataframe(
                    pd.DataFrame(eda.get("verified_outliers", [])),
                    hide_index=True,
                    alt="Audit empirique des 17 outliers boursiers face aux calendriers réels",
                )


# ============================================================================
# VUE 2 : ANALYSE DES INDICATEURS & FEATURE ENGINEERING
# ============================================================================
elif selected_view == VIEWS[1]:
    st.header("Analyse des indicateurs techniques et features avancées")

    ind_options = [
        "SMA_7", "SMA_20", "RSI_14", "Volatility_20",
        "GarmanKlass_Vol", "Close_SMA20_Ratio", "High_Low_Range",
    ]
    avail_opts = [c for c in ind_options if c in df_filtered.columns]
    selected_indicators = st.pills(
        "Indicateurs à comparer sur la période",
        options=avail_opts,
        default=[c for c in ["SMA_7", "SMA_20", "RSI_14", "Volatility_20", "GarmanKlass_Vol"] if c in avail_opts],
        selection_mode="multi",
        key="indicator_pills",
    )

    last = df_filtered.iloc[-1]
    with st.container(horizontal=True):
        st.metric("SMA 7 / SMA 20", f"${last['SMA_7']:.2f} / ${last['SMA_20']:.2f}", border=True)
        rsi_state = "Surachat (>70)" if last["RSI_14"] > 70 else ("Survente (<30)" if last["RSI_14"] < 30 else "Zone neutre")
        st.metric("RSI (14 séances)", f"{last['RSI_14']:.1f}", rsi_state, delta_color="off", border=True)
        st.metric("Volatilité 20j (Std)", f"{last['Volatility_20'] * 100:.2f}%", border=True)
        if "GarmanKlass_Vol" in last:
            st.metric("Garman-Klass 20j", f"{last['GarmanKlass_Vol'] * 100:.2f}%", border=True)

    if "SMA_7" in selected_indicators or "SMA_20" in selected_indicators:
        with st.container(border=True):
            st.subheader("Cours de clôture et moyennes mobiles (SMA_7, SMA_20)")
            cols_ma = ["Close"] + [c for c in ["SMA_7", "SMA_20"] if c in selected_indicators]
            ma_long = df_filtered.melt(id_vars=["Date_dt", "Date"], value_vars=cols_ma, var_name="Série", value_name="Prix")
            ma_chart = (
                alt.Chart(ma_long)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X("Date_dt:T", title="Date"),
                    y=alt.Y("Prix:Q", title="Prix (USD)", scale=alt.Scale(zero=False)),
                    color=alt.Color("Série:N", title="Série"),
                    tooltip=[alt.Tooltip("Date:N"), alt.Tooltip("Série:N"), alt.Tooltip("Prix:Q", format="$.2f")],
                )
                .properties(height=300)
            )
            st.altair_chart(ma_chart, alt="Comparaison Close et moyennes mobiles")

    c_rsi, c_vol = st.columns(2, gap="medium")
    with c_rsi:
        if "RSI_14" in selected_indicators:
            with st.container(border=True):
                st.subheader("Relative Strength Index (RSI_14)")
                rsi_line = (
                    alt.Chart(df_filtered)
                    .mark_line(color="#6366f1", strokeWidth=1.8)
                    .encode(
                        x=alt.X("Date_dt:T", title="Date"),
                        y=alt.Y("RSI_14:Q", title="RSI (0-100)", scale=alt.Scale(domain=[0, 100])),
                        tooltip=[alt.Tooltip("Date:N"), alt.Tooltip("RSI_14:Q", format=".2f")],
                    )
                )
                rules = (
                    alt.Chart(pd.DataFrame({"y": [30, 70], "Seuil": ["Survente (30)", "Surachat (70)"]}))
                    .mark_rule(strokeDash=[5, 4])
                    .encode(y="y:Q", color=alt.Color("Seuil:N", legend=None))
                )
                st.altair_chart((rsi_line + rules).properties(height=280), alt="Évolution du RSI_14")

    with c_vol:
        vol_cols = [c for c in ["Volatility_20", "GarmanKlass_Vol"] if c in selected_indicators]
        if vol_cols:
            with st.container(border=True):
                st.subheader("Comparaison des estimateurs de volatilité (%)")
                v_df = df_filtered[["Date_dt", "Date"] + vol_cols].copy()
                for c in vol_cols:
                    v_df[c] = v_df[c] * 100.0
                v_long = v_df.melt(id_vars=["Date_dt", "Date"], value_vars=vol_cols, var_name="Estimateur", value_name="VolPct")
                vol_chart = (
                    alt.Chart(v_long)
                    .mark_line(strokeWidth=1.8)
                    .encode(
                        x=alt.X("Date_dt:T", title="Date"),
                        y=alt.Y("VolPct:Q", title="Volatilité (%)"),
                        color=alt.Color("Estimateur:N"),
                        tooltip=[alt.Tooltip("Date:N"), alt.Tooltip("Estimateur:N"), alt.Tooltip("VolPct:Q", format=".3f")],
                    )
                    .properties(height=280)
                )
                st.altair_chart(vol_chart, alt="Estimateurs de volatilité glissante")

    if "Close_SMA20_Ratio" in selected_indicators:
        with st.container(border=True):
            st.subheader("Ratio stationnaire (Close / SMA_20 - 1)")
            r_df = df_filtered.assign(DevPct=df_filtered["Close_SMA20_Ratio"] * 100.0)
            r_chart = (
                alt.Chart(r_df)
                .mark_area(color="#059669", opacity=0.35, line={"color": "#059669", "strokeWidth": 1.6})
                .encode(
                    x=alt.X("Date_dt:T", title="Date"),
                    y=alt.Y("DevPct:Q", title="Écart relatif au trend (%)"),
                    tooltip=[alt.Tooltip("Date:N"), alt.Tooltip("DevPct:Q", format=".2f")],
                )
                .properties(height=230)
            )
            st.altair_chart(r_chart, alt="Écart relatif stationnaire Close vs SMA20")

    with st.container(border=True):
        st.subheader("Statistiques descriptives des variables sur la période")
        stat_cols = [c for c in ["Close", "Return", "Close_SMA20_Ratio", "RSI_14", "Volatility_20", "GarmanKlass_Vol", "Relative_Volume"] if c in df_filtered.columns]
        st.dataframe(
            df_filtered[stat_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(5),
            alt="Statistiques descriptives des indicateurs sélectionnés",
        )


# ============================================================================
# VUE 3 : RÉSULTATS PRÉDICTIFS, VOLATILITÉ, WALK-FORWARD, XAI & BACKTEST
# ============================================================================
elif selected_view == VIEWS[2]:
    st.header("Résultats prédictifs, benchmarking statistique et XAI")

    if not MODEL_SUMMARY_PATH.exists() or not PREDICTIONS_PATH.exists():
        render_missing_artifact_error(
            "Résultats de modélisation",
            MODEL_SUMMARY_PATH,
            "Exécutez `python -m src.modeling` pour générer les modèles et métriques.",
        )
        st.stop()

    summary = load_json_file(MODEL_SUMMARY_PATH)
    pred_df = load_predictions_data(PREDICTIONS_PATH)
    metrics = summary["metrics"]
    vol_metrics = summary.get("volatility_prediction", {})
    sel_raw = summary["selected_model_on_validation"]
    sel_stat = summary.get("selected_model_statistical", "Historical_Mean")
    val_dm = summary.get("validation_dm_vs_baseline", {})

    with st.container(horizontal=True):
        st.metric(
            "Choix statistique (parcimonie)",
            sel_stat.replace("_", " "),
            f"Min Val brut : {sel_raw} (DM Val p={val_dm.get('p_value', 1.0):.3f})",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Baseline Zéro (RMSE Test 1j)",
            f"{metrics['Zero_Baseline']['test']['rmse']:.5f}",
            f"R² : {metrics['Zero_Baseline']['test']['r2']:.4f}",
            delta_color="off",
            border=True,
        )
        if "LightGBM_Vol" in vol_metrics:
            lgb_vol_dm = summary.get("volatility_diebold_mariano", {}).get("LightGBM_Vol_vs_Mean", {}).get("p_value", 1.0)
            st.metric(
                "Volatilité LightGBM_Vol (Test)",
                f"R² {vol_metrics['LightGBM_Vol']['test']['r2'] * 100:+.2f}%",
                f"Rank IC : {vol_metrics['LightGBM_Vol']['test']['rank_correlation']:+.3f} (DM p={lgb_vol_dm:.3f})",
                border=True,
            )
        if "Ridge_Vol" in vol_metrics:
            r_vol_dm = summary.get("volatility_diebold_mariano", {}).get("Ridge_Vol_vs_Mean", {}).get("p_value", 1.0)
            st.metric(
                "Volatilité Ridge_Vol (Test)",
                f"R² {vol_metrics['Ridge_Vol']['test']['r2'] * 100:+.2f}%",
                f"Rank IC : {vol_metrics['Ridge_Vol']['test']['rank_correlation']:+.3f} (DM p={r_vol_dm:.3f})",
                border=True,
            )

    st.info(summary.get("conclusion", ""), title="Constat scientifique principal", icon=":material/science:")

    tab_ret, tab_wf, tab_vol, tab_xai, tab_mc = st.tabs([
        "Benchmark Rendements & Ablation",
        "Walk-Forward expansif",
        "Volatilité (HAR / GARCH / ML)",
        "XAI (SHAP) & Backtest Coûts",
        "Monte Carlo : VaR, bootstrap, stress",
    ])

    with tab_ret:
        dm_tests = summary.get("diebold_mariano_tests", {})
        rows = []
        for m_name, sp in metrics.items():
            dm_p = dm_tests.get(f"{m_name}_vs_Zero", {}).get("p_value", None)
            rows.append({
                "Modèle": m_name,
                "RMSE Val": sp["validation"]["rmse"],
                "RMSE Test": sp["test"]["rmse"],
                "R² Train": sp["train"]["r2"],
                "R² Test": sp["test"]["r2"],
                "R² OOS vs 0": sp["test"].get("r2_oos_vs_zero", 0.0),
                "DA Test (%)": sp["test"].get("directional_accuracy", 0.0),
                "Rank IC": sp["test"].get("rank_correlation", 0.0),
                "DM p vs 0": dm_p,
            })
        st.dataframe(
            pd.DataFrame(rows).sort_values("RMSE Test"),
            hide_index=True,
            alt="Comparatif complet des modèles et baselines sur rendements 1 jour",
        )

        c_ci, c_abl = st.columns(2, gap="medium")
        with c_ci:
            with st.container(border=True):
                st.subheader("Bootstrap par blocs (IC 95 % Delta-RMSE vs Zéro)")
                ci_data = summary.get("bootstrap_confidence_intervals", {})
                ci_rows = [
                    {
                        "Modèle": k,
                        "RMSE Mean": v["rmse_mean"],
                        "Delta RMSE": v.get("delta_rmse_mean", 0.0),
                        "IC 95% inf": v.get("delta_ci_lower_95", 0.0),
                        "IC 95% sup": v.get("delta_ci_upper_95", 0.0),
                    }
                    for k, v in ci_data.items() if k != "Zero_Baseline"
                ]
                ci_df = pd.DataFrame(ci_rows)
                st.dataframe(ci_df.round(6), hide_index=True, alt="Intervalles de confiance bootstrap par blocs")
                st.caption("Tous les intervalles de Delta-RMSE contiennent 0 : aucune différence exploitable.")
        with c_abl:
            with st.container(border=True):
                st.subheader("Ablation, Classification & Contexte Exogène")
                clf_rows = [
                    {
                        "Classifieur": k,
                        "Acc Test (%)": v["test"]["accuracy"],
                        "BalAcc Test (%)": v["test"]["balanced_accuracy"],
                        "ROC-AUC Test": v["test"]["roc_auc"],
                    }
                    for k, v in summary.get("direction_classification", {}).items()
                ]
                st.dataframe(pd.DataFrame(clf_rows).round(3), hide_index=True, alt="Classification directionnelle vs Always Bullish")
                exog = summary.get("exogenous_context_extension", {})
                if exog.get("available"):
                    st.caption(
                        f"Extension Exogène (SPY/QQQ/VIX/MSFT/NVDA, 30 variables) : "
                        f"RF Test RMSE = {exog['RF_Exogenous']['rmse']:.6f} vs Zero = {exog['Zero_Baseline']['rmse']:.6f} "
                        f"(DM p = {exog['RF_Exogenous']['dm_p']:.3f} — non significatif)."
                    )

    with tab_wf:
        wf_dict = summary.get("walk_forward_results", {})
        if wf_dict:
            wf_df = pd.DataFrame.from_dict(wf_dict, orient="index").reset_index().rename(columns={"index": "Modèle Walk-Forward"})
            st.dataframe(
                wf_df[["Modèle Walk-Forward", "n_steps", "rmse", "rmse_zero_baseline", "r2", "directional_accuracy", "rank_correlation", "dm_vs_zero_p"]].round(6),
                hide_index=True,
                alt="Résultats du walk-forward expansif hors échantillon",
            )
        test_preds = pred_df[pred_df["Split"] == "test"].copy()
        cols_plot = [c for c in ["Actual_Next_Return", "Ridge", "Random_Forest", "Historical_Mean"] if c in test_preds.columns]
        ts_long = test_preds[["Date_dt", "Date"] + cols_plot].melt(id_vars=["Date_dt", "Date"], var_name="Série", value_name="Rendement")
        ts_long["Rendement (%)"] = ts_long["Rendement"] * 100.0
        st.altair_chart(
            alt.Chart(ts_long).mark_line(strokeWidth=1.6).encode(
                x=alt.X("Date_dt:T", title="Date"),
                y=alt.Y("Rendement (%):Q", title="Rendement suivant (%)"),
                color=alt.Color("Série:N"),
            ).properties(height=320),
            alt="Rendements réels vs prédits sur le jeu de Test",
        )

    with tab_vol:
        st.subheader("Contraste fondamental : Volatilité |Return(t+1)| (HAR, GARCH(1,1) & ML)")
        vol_dm = summary.get("volatility_diebold_mariano", {})
        v_rows = [
            {
                "Modèle": name,
                "RMSE Val": sp["validation"]["rmse"],
                "R² Val": sp["validation"]["r2"],
                "RMSE Test": sp["test"]["rmse"],
                "R² Test": sp["test"]["r2"],
                "Rank IC Test": sp["test"]["rank_correlation"],
                "DM p vs Mean": vol_dm.get(f"{name}_vs_Mean", {}).get("p_value", None),
            }
            for name, sp in vol_metrics.items()
        ]
        st.dataframe(pd.DataFrame(v_rows).sort_values("RMSE Test").round(6), hide_index=True, alt="Benchmark des modèles de volatilité")

        if "Actual_Abs_Return" in pred_df.columns and "Vol_LightGBM_Vol" in pred_df.columns:
            sub_v = pred_df[pred_df["Split"] == "test"].copy()
            v_cols = [c for c in ["Actual_Abs_Return", "Vol_LightGBM_Vol", "Vol_Ridge_Vol", "Vol_HAR_Model"] if c in sub_v.columns]
            v_long = sub_v[["Date_dt", "Date"] + v_cols].melt(id_vars=["Date_dt", "Date"], var_name="Modèle", value_name="Amp")
            v_long["Amplitude (%)"] = v_long["Amp"] * 100.0
            st.altair_chart(
                alt.Chart(v_long).mark_line(strokeWidth=1.7).encode(
                    x=alt.X("Date_dt:T", title="Date"),
                    y=alt.Y("Amplitude (%):Q", title="|Rendement t+1| (%)"),
                    color=alt.Color("Modèle:N"),
                ).properties(height=320),
                alt="Volatilité réalisée vs prévisions HAR / Ridge_Vol / LightGBM_Vol sur Test",
            )

    with tab_mc:
        if not MONTE_CARLO_PATH.exists() or not MC_VAR_PATH.exists():
            st.warning("Résultats Monte Carlo absents : lancez `python -m src.monte_carlo`.")
        else:
            mc_res = load_json_file(MONTE_CARLO_PATH)
            mc_var = pd.read_csv(MC_VAR_PATH)
            st.caption(mc_res.get("protocole", ""))
            niveau = st.segmented_control("Niveau de VaR", ["VaR_99", "VaR_95"], default="VaR_99", key="mc_level")
            niveau = niveau or "VaR_99"
            rows = [
                {
                    "Modèle": m, "VaR moy. (%)": r["var_moyenne_pct"], "ES moy. (%)": r["es_moyenne_pct"],
                    "Exceptions": r["kupiec"]["exceptions"], "Attendues": r["kupiec"]["expected"],
                    "Kupiec p": r["kupiec"]["p_value"], "Christoffersen p": r["christoffersen"]["p_value"],
                    "Perte quantile ×1e4": r["pinball_loss_x1e4"],
                }
                for m, r in mc_res["var_es_backtest"][niveau].items()
            ]
            st.dataframe(pd.DataFrame(rows).sort_values("Perte quantile ×1e4").round(3), hide_index=True,
                         alt="Backtest des VaR Monte Carlo")
            tag = niveau.split("_")[1]
            chart_df = pd.DataFrame({
                "Date": pd.to_datetime(mc_var["Target_Date"]),
                "Rendement réalisé (%)": mc_var["Actual_Return"] * 100,
                f"−VaR {tag} Ridge + Student (%)": -mc_var[f"Ridge_MC_Student_VaR{tag}"] * 100,
                f"−VaR {tag} vol. constante (%)": -mc_var[f"VolConstante_MC_Student_VaR{tag}"] * 100,
            }).melt(id_vars="Date", var_name="Série", value_name="%")
            st.altair_chart(
                alt.Chart(chart_df).mark_line(strokeWidth=1.3).encode(
                    x=alt.X("Date:T"), y=alt.Y("%:Q"), color=alt.Color("Série:N")
                ).properties(height=300),
                alt="Rendements réalisés et VaR Monte Carlo",
            )
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.subheader("Block bootstrap : Ridge_Vol vs baseline")
                b_rows = [
                    {"Comparaison": comp, "Bootstrap": r["type"], "Bloc": r["bloc"],
                     "R² (%)": r["r2_oos_vs_baseline_pct"], "p unilatérale": r["p_value_unilaterale"]}
                    for comp, lst in mc_res["block_bootstrap"]["walk_forward_450_seances"].items() for r in lst
                    if r["bloc"] == 10
                ]
                st.dataframe(pd.DataFrame(b_rows).round(4), hide_index=True, alt="Tests de block bootstrap")
            with c2:
                st.subheader("Stress tests (VaR 99 %, Student)")
                s_rows = [{"Scénario": k, "|r| prédit (%)": v["abs_return_predit_pct"], "VaR 99 % (%)": v["var99_pct"],
                           "ES 99 % (%)": v["es99_pct"]} for k, v in mc_res["stress_tests"]["scenarios"].items()]
                st.dataframe(pd.DataFrame(s_rows).round(2), hide_index=True, alt="Stress tests")
            traj = mc_res["trajectoires_10_seances"]
            st.metric("VaR 99 % à 10 séances (Monte Carlo)", f"{traj['var99_10j_pct']:.2f} %",
                      f"ES 99 % : {traj['es99_10j_pct']:.2f} %", border=True)

    with tab_xai:
        c_shap1, c_shap2 = st.columns(2, gap="medium")
        with c_shap1:
            with st.container(border=True):
                st.subheader("SHAP Global — Volatilité (RF_Vol, signal réel)")
                sv_df = pd.DataFrame([
                    {"Variable": k, "Mean |SHAP|": v}
                    for k, v in list(summary.get("shap_values_volatility_rf", {}).items())[:12]
                ])
                st.altair_chart(
                    alt.Chart(sv_df).mark_bar(color="#0f4c81").encode(
                        x=alt.X("Mean |SHAP|:Q"),
                        y=alt.Y("Variable:N", sort="-x"),
                    ).properties(height=310),
                    alt="Importance SHAP globale sur la prédiction de volatilité",
                )
        with c_shap2:
            with st.container(border=True):
                st.subheader("Permutation Importance — Volatilité (Validation)")
                pi_df = pd.DataFrame([
                    {"Variable": k, "Permutation RMSE": v}
                    for k, v in list(summary.get("permutation_importance_volatility_rf", {}).items())[:12]
                ])
                st.altair_chart(
                    alt.Chart(pi_df).mark_bar(color="#059669").encode(
                        x=alt.X("Permutation RMSE:Q"),
                        y=alt.Y("Variable:N", sort="-x"),
                    ).properties(height=310),
                    alt="Permutation Importance sur la prédiction de volatilité",
                )

        with st.container(border=True):
            st.subheader("Évaluation économique avec coûts de transaction (Test 225 séances)")
            eco = summary.get("economic_evaluation_test", {})
            eco_rows = [
                {
                    "Stratégie": k,
                    "Turnover ann. (x)": v["annual_turnover_x"],
                    "Sharpe (0 bps)": v["cost_0bps"]["sharpe"],
                    "Sharpe (10 bps)": v["cost_10bps"]["sharpe"],
                    "Rendement net 10 bps (%)": v["cost_10bps"]["annualized_return_pct"],
                    "Max Drawdown 10 bps (%)": v["cost_10bps"]["max_drawdown_pct"],
                }
                for k, v in eco.items()
            ]
            st.dataframe(pd.DataFrame(eco_rows), hide_index=True, alt="Évaluation économique avec coûts de transaction")


# ============================================================================
# VUE 4 : GRAPHE DE CONNAISSANCES (OWL 2 + SHACL + NEO4J)
# ============================================================================
elif selected_view == VIEWS[3]:
    st.header("Exploration du graphe de connaissances (OWL 2, SHACL & Neo4j)")

    if onto_val:
        with st.container(border=True):
            st.subheader("Ontologie OWL 2 alignée FIBO & Validation formelle SHACL")
            st.caption(
                f"Triplets : **{onto_val.get('triples_count', 0)}** · "
                f"Validation SHACL (`pyshacl`) : **{'Conforme ✅' if onto_val.get('shacl_conforms') else 'Non conforme ❌'}** · "
                f"Axiomes OWL (disjonction, irréflexivité/asymétrie `NEXT_SESSION`) : **{'Cohérents ✅' if onto_val.get('axioms_audit', {}).get('axioms_consistent') else 'Incohérent'}**."
            )
            with st.expander("Table de mapping OWL 2 ↔ Neo4j documentée (Section 8.4 ↔ Section 9.2)"):
                st.dataframe(
                    pd.DataFrame(onto_val.get("owl_neo4j_property_mapping", [])),
                    hide_index=True,
                    alt="Correspondance des noms de propriétés entre OWL 2 et Neo4j",
                )

    with st.container(border=True):
        st.subheader("Schéma multi-entités du graphe de connaissances")
        graph_option = {
            "tooltip": {"trigger": "item"},
            "series": [
                {
                    "type": "graph",
                    "layout": "none",
                    "roam": True,
                    "symbolSize": 52,
                    "label": {"show": True, "fontSize": 11},
                    "edgeSymbol": ["circle", "arrow"],
                    "edgeSymbolSize": [4, 9],
                    "edgeLabel": {"show": True, "fontSize": 9, "formatter": "{c}"},
                    "data": [
                        {"name": "Company\n(AAPL)", "x": 320, "y": 160, "itemStyle": {"color": "#0f4c81"}},
                        {"name": "Peers\n(MSFT, NVDA)", "x": 320, "y": 40, "itemStyle": {"color": "#1d4ed8"}},
                        {"name": "Sector\n(Technology)", "x": 90, "y": 60, "itemStyle": {"color": "#059669"}},
                        {"name": "Market\n(NASDAQ)", "x": 90, "y": 180, "itemStyle": {"color": "#059669"}},
                        {"name": "Benchmark\n(SPY/QQQ/VIX)", "x": 90, "y": 300, "itemStyle": {"color": "#0d9488"}},
                        {"name": "TradingSession\n(t)", "x": 570, "y": 160, "itemStyle": {"color": "#d97706"}},
                        {"name": "TradingSession\n(t+1)", "x": 820, "y": 160, "itemStyle": {"color": "#d97706"}},
                        {"name": "MarketRegime\n(Vol Q90)", "x": 570, "y": 40, "itemStyle": {"color": "#7c3aed"}},
                        {"name": "MarketEvent\n(|Z|>3)", "x": 820, "y": 40, "itemStyle": {"color": "#b91c1c"}},
                        {"name": "Prediction", "x": 570, "y": 300, "itemStyle": {"color": "#6366f1"}},
                        {"name": "PredictionModel", "x": 820, "y": 300, "itemStyle": {"color": "#dc2626"}},
                    ],
                    "links": [
                        {"source": "Company\n(AAPL)", "target": "Sector\n(Technology)", "value": "BELONGS_TO"},
                        {"source": "Company\n(AAPL)", "target": "Market\n(NASDAQ)", "value": "LISTED_ON"},
                        {"source": "Company\n(AAPL)", "target": "Benchmark\n(SPY/QQQ/VIX)", "value": "BENCHMARKED"},
                        {"source": "Company\n(AAPL)", "target": "Peers\n(MSFT, NVDA)", "value": "CO_MOVES_WITH"},
                        {"source": "Company\n(AAPL)", "target": "TradingSession\n(t)", "value": "HAS_SESSION"},
                        {"source": "TradingSession\n(t)", "target": "TradingSession\n(t+1)", "value": "NEXT_SESSION"},
                        {"source": "TradingSession\n(t)", "target": "MarketRegime\n(Vol Q90)", "value": "IN_REGIME"},
                        {"source": "TradingSession\n(t)", "target": "MarketEvent\n(|Z|>3)", "value": "TRIGGERED_BY"},
                        {"source": "TradingSession\n(t)", "target": "Prediction", "value": "HAS_PREDICTION"},
                        {"source": "Prediction", "target": "PredictionModel", "value": "GENERATED_BY"},
                    ],
                    "lineStyle": {"opacity": 0.9, "width": 1.8, "curveness": 0.08},
                }
            ],
        }
        st.echarts_chart(graph_option, height=380, alt="Schéma conceptuel du graphe de connaissances financier multi-entités")

    if neo_driver is None:
        st.warning(
            "L'instance Neo4j n'est pas connectée actuellement.\n\n"
            "Pour activer l'interrogation Cypher en direct :\n"
            "1. En local : copiez `.env.example` vers `.env` et démarrez Neo4j via `docker compose up -d neo4j`. "
            "En ligne : créez une instance Neo4j AuraDB Free et ajoutez `NEO4J_URI`, `NEO4J_USERNAME` et "
            "`NEO4J_PASSWORD` dans les secrets Streamlit.\n"
            "2. Peuplez le graphe avec `python -m knowledge_graph.import_graph` "
            "(ou `--env-file` suivi du fichier d'identifiants Aura).\n\n"
            f"Détail technique : `{neo_err}`",
            title="Mode hors ligne Neo4j",
            icon=":material/cloud_off:",
        )
    else:
        overview = fetch_graph_overview(neo_driver, neo_db)
        c_n, c_r = st.columns(2, gap="medium")
        with c_n:
            with st.container(border=True):
                st.subheader("Nœuds dans Neo4j")
                st.dataframe(pd.DataFrame(overview["nodes"]), hide_index=True, alt="Comptage des nœuds Neo4j")
        with c_r:
            with st.container(border=True):
                st.subheader("Relations dans Neo4j")
                st.dataframe(pd.DataFrame(overview["relationships"]), hide_index=True, alt="Comptage des relations Neo4j")

    admin_password = get_setting("ADMIN_PASSWORD")
    if admin_password and get_setting("NEO4J_PASSWORD"):
        # Chargement du graphe depuis le serveur de l'application (utile si le port 7687 est bloqué
        # sur le poste local). Protégé par ADMIN_PASSWORD, défini uniquement dans les secrets.
        with st.expander("Administration : charger le graphe dans Neo4j", icon=":material/admin_panel_settings:"):
            st.caption("Import idempotent (contraintes + MERGE) : il peut être relancé sans créer de doublon. "
                       "Durée : environ une minute.")
            with st.form("admin_import_graph"):
                saisie = st.text_input("Mot de passe administrateur", type="password")
                lancer = st.form_submit_button("Charger le graphe", icon=":material/upload:")
            if lancer:
                if not hmac.compare_digest(saisie.encode(), admin_password.encode()):
                    st.error("Mot de passe incorrect.")
                else:
                    from knowledge_graph.import_graph import import_explainer_layer, import_knowledge_graph

                    try:
                        with st.status("Chargement du graphe…", expanded=True) as status:
                            status.write("Séances, modèles, prédictions et événements…")
                            counts = import_knowledge_graph()
                            status.write(f"Graphe de base : {counts}")
                            status.write("Couche de l'agent explicatif…")
                            status.write(f"Agent explicatif : {import_explainer_layer()}")
                            status.update(label="Graphe chargé", state="complete")
                    except Exception as exc:  # message lisible plutôt qu'une trace
                        st.error(f"Échec du chargement : {exc}")
                    else:
                        get_cached_neo4j_connection.clear()
                        get_graph_session_count.clear()
                        st.success("Graphe chargé. Rechargez la page pour utiliser Neo4j dans toutes les vues.")

    tab_sessions, tab_preds, tab_cypher = st.tabs(
        ["Consultation des séances", "Consultation des prédictions", "Requêtes Cypher documentées (R1–R7)"]
    )

    with tab_sessions:
        if neo_driver is not None:
            session_rows = run_cypher_query(
                neo_driver,
                neo_db,
                """
                MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
                RETURN s.date AS date, round(s.close, 2) AS close, s.volume AS volume,
                       round(s.return * 100, 3) AS returnPct, round(s.RSI, 2) AS RSI,
                       round(s.volatility, 5) AS volatility
                ORDER BY s.date DESC
                LIMIT 50
                """,
            )
            st.dataframe(pd.DataFrame(session_rows), hide_index=True, alt="Séances TradingSession extraites de Neo4j")
        else:
            st.caption("Aperçu local issu du jeu préparé (en attendant la connexion Neo4j) :")
            st.dataframe(
                df_filtered[["Date", "Close", "Volume", "Return", "RSI_14", "Volatility_20"]]
                .sort_values("Date", ascending=False)
                .head(30),
                hide_index=True,
                alt="Aperçu local des séances TradingSession",
            )

    with tab_preds:
        if neo_driver is not None:
            pred_rows = run_cypher_query(
                neo_driver,
                neo_db,
                """
                MATCH (s:TradingSession)-[:HAS_PREDICTION]->(p:Prediction)-[:GENERATED_BY]->(m:PredictionModel)
                RETURN p.predictionDate AS predictionDate, p.targetDate AS targetDate,
                       p.split AS split, m.name AS modelName,
                       round(p.predictedReturn * 100, 4) AS predictedPct,
                       round(p.actualReturn * 100, 4) AS actualPct
                ORDER BY p.predictionDate DESC, m.name ASC
                LIMIT 60
                """,
            )
            st.dataframe(pd.DataFrame(pred_rows), hide_index=True, alt="Prédictions stockées dans Neo4j")
        elif PREDICTIONS_PATH.exists():
            st.caption("Aperçu local issu de `models/predictions_history.csv` :")
            p_cols = [c for c in ["Date", "Target_Date", "Split", "Actual_Next_Return", "Historical_Mean", "Ridge", "Random_Forest", "LightGBM"] if c in load_predictions_data(PREDICTIONS_PATH).columns]
            st.dataframe(
                load_predictions_data(PREDICTIONS_PATH)[p_cols]
                .sort_values("Date", ascending=False)
                .head(30),
                hide_index=True,
                alt="Aperçu local des prédictions",
            )

    with tab_cypher:
        query_map = {q.title: q for q in PREDEFINED_QUERIES}
        chosen_title = st.selectbox(
            "Choisir une requête Cypher documentée",
            options=list(query_map.keys()),
            key="cypher_selector",
        )
        chosen_q = query_map[chosen_title]
        st.caption(f"**Objectif :** {chosen_q.objective}")
        st.code(chosen_q.cypher, language="cypher")

        if st.button("Exécuter la requête sur Neo4j", type="primary", icon=":material/play_arrow:"):
            if neo_driver is None:
                st.error(
                    "Impossible d'exécuter la requête : Neo4j est hors ligne ou `.env` n'est pas configuré.",
                    title="Connexion Neo4j requise",
                )
            else:
                results = run_cypher_query(neo_driver, neo_db, chosen_q.cypher)
                if results:
                    st.success(f"{len(results)} résultat(s) retourné(s).")
                    st.dataframe(pd.DataFrame(results), hide_index=True, alt=f"Résultats de {chosen_q.title}")
                else:
                    st.info("La requête s'est exécutée avec succès mais n'a retourné aucune ligne.")


# ============================================================================
# VUE 5 : POURQUOI ? — AGENT EXPLICATIF (code dans dashboard/why_view.py)
# ============================================================================
elif selected_view == VIEWS[4]:
    render_why_view(neo_driver, neo_db)

# ============================================================================
# VUE 6 : COPILOT — CHAT IA ANCRÉ SUR LES RÉSULTATS (code dans dashboard/copilot_view.py)
# ============================================================================
else:
    render_copilot_view(neo_driver, neo_db)
