"""Rapports à gabarit fixe, remplis par code (aucun LLM, donc aucun chiffre inventé).

Usage : python -m src.copilot.reports modelisation|risque|chutes|fiche  > rapport.md
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import pandas as pd

from src.copilot import sources as S
from src.copilot.tools import ToolContext, backtest_var, chutes_aapl, donnees_marche

AVERTISSEMENT = ("> Rapport descriptif généré automatiquement à partir des fichiers de résultats du projet. "
                 "Ce n'est pas un conseil d'investissement.")

REPORT_TYPES = {
    "fiche": "Fiche AAPL (cours, rendement, risque historique)",
    "modelisation": "Rapport de modélisation (rendement et volatilité)",
    "risque": "Rapport de risque (VaR/ES Monte Carlo, stress tests)",
    "chutes": "Rapport « Pourquoi ? » (chutes expliquées par l'agent)",
}


def _pct(x, d: int = 2) -> str:
    return "n.d." if x is None or pd.isna(x) else f"{100 * float(x):.{d}f} %".replace(".", ",")


def _num(x, d: int = 4) -> str:
    return "n.d." if x is None or pd.isna(x) else f"{float(x):.{d}f}".replace(".", ",")


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _header(titre: str) -> list[str]:
    return [f"# {titre}", "", f"*Généré le {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC*", "", AVERTISSEMENT, ""]


def rapport_fiche(ctx: ToolContext) -> str:
    df = ctx.csv(S.PREPARED_CSV)
    stats = donnees_marche(ctx, df["Date"].iloc[0], df["Date"].iloc[-1])
    close = df["Close"]
    dd = close / close.cummax() - 1
    eda = ctx.store.data("eda") if "eda" in ctx.store.available else {}
    meta = ctx.store.data("jeu_de_donnees") if "jeu_de_donnees" in ctx.store.available else {}
    L = _header(f"Fiche {meta.get('company_name', 'Apple Inc.')} ({meta.get('ticker', 'AAPL')})")
    L += ["## Résumé", "", _table(["Élément", "Valeur", "Source"], [
        ["Période analysée", f"{stats['source'].split('›')[1].split('(')[0].strip()}", S.PREPARED_CSV],
        ["Nombre de séances", stats["nombre_seances"], S.PREPARED_CSV],
        ["Clôture début → fin", f"{_num(stats['cloture_debut'], 2)} → {_num(stats['cloture_fin'], 2)} USD", S.PREPARED_CSV],
        ["Variation de la clôture", f"{_num(stats['variation_cloture_pct'], 2)} %", "calcul sur Close"],
        ["Drawdown maximal", f"{_pct(dd.min())} (le {df.loc[dd.idxmin(), 'Date']})", "calcul sur Close"],
        ["Pire séance", f"{_num(stats['pire_seance']['rendement_pct'], 2)} % ({stats['pire_seance']['date']})", S.PREPARED_CSV],
        ["Meilleure séance", f"{_num(stats['meilleure_seance']['rendement_pct'], 2)} % ({stats['meilleure_seance']['date']})", S.PREPARED_CSV],
        ["Écart-type quotidien", f"{_num(stats['ecart_type_quotidien_pct'], 2)} %", S.PREPARED_CSV],
        ["Séances haussières", f"{_num(stats['seances_haussieres_pct'], 1)} %", S.PREPARED_CSV],
    ]), ""]
    if eda:
        L += ["## Propriétés statistiques des rendements", "", _table(["Élément", "Valeur", "Source"], [
            ["Rendement annualisé (définition du rapport EDA)", _pct(eda.get("annualized_return")), "data/eda_report.json › annualized_return"],
            ["Asymétrie (skewness)", _num(eda.get("return_skewness"), 3), "data/eda_report.json › return_skewness"],
            ["Kurtosis", _num(eda.get("return_kurtosis"), 2), "data/eda_report.json › return_kurtosis"],
            ["VaR historique 95 % quotidienne", _pct(eda.get("var_95_daily")), "data/eda_report.json › var_95_daily"],
            ["CVaR historique 95 % quotidienne", _pct(eda.get("cvar_95_daily")), "data/eda_report.json › cvar_95_daily"],
            ["Ljung-Box rendements (lag 10), p", _num(eda.get("ljung_box_return_lag10_p"), 3), "data/eda_report.json"],
            ["Ljung-Box rendements² (lag 10), p", f"{eda.get('ljung_box_ret_sq_lag10_p', float('nan')):.2e}", "data/eda_report.json"],
        ]), "", "Lecture : les rendements ne sont pas autocorrélés, mais leurs carrés le sont (regroupement de la volatilité).", ""]
    L += ["## Limites", "", f"- Données arrêtées au {df['Date'].iloc[-1]} : aucune information en temps réel.",
          "- Une seule action est modélisée en détail (AAPL).", ""]
    return "\n".join(L)


def rapport_modelisation(ctx: ToolContext) -> str:
    d = ctx.store.data("modelisation")
    src = ctx.store.fichier("modelisation")
    L = _header("Rapport de modélisation")
    sp = d.get("splits", {})
    L += ["## Données et protocole", "", _table(["Échantillon", "Séances", "Début", "Fin"],
          [[k, v.get("rows"), v.get("start_date"), v.get("end_date")] for k, v in sp.items()]), "",
          f"Cible : `{d.get('target')}` · {d.get('n_features')} variables · source : `{src} › splits`", ""]
    L += ["## Rendement du lendemain (test)", ""]
    rows = []
    ref = d.get("metrics", {}).get("Historical_Mean", {}).get("test", {})
    for m, v in d.get("metrics", {}).items():
        t = v.get("test", {})
        dm = d.get("diebold_mariano_tests", {}).get(f"{m}_vs_Zero", {})
        constant = m != "Historical_Mean" and ref and all(abs(t.get(k, 0) - ref.get(k, 0)) < 1e-9 for k in ("rmse", "mae"))
        rows.append([m + (" *(identique à la moyenne historique)*" if constant else ""), _num(t.get("rmse"), 5), _pct(t.get("r2_oos_vs_zero")), _num(t.get("directional_accuracy"), 1) + " %",
                     _num(dm.get("p_value"), 3) if dm else "—"])
    L += [_table(["Modèle", "RMSE", "R² hors échantillon vs zéro", "Direction correcte", "DM vs zéro, p"], rows), "",
          f"Modèle retenu sur la validation : **{d.get('selected_model_on_validation')}** ; "
          f"prévision statistique officielle : **{d.get('selected_model_statistical')}**.", "",
          f"Conclusion enregistrée : « {d.get('conclusion')} »", f"Source : `{src} › metrics, diebold_mariano_tests, conclusion`", ""]
    L += ["## Volatilité du lendemain (test)", ""]
    rows = []
    for m, v in d.get("volatility_prediction", {}).items():
        t = v.get("test", {})
        dm = d.get("volatility_diebold_mariano", {}).get(f"{m}_vs_Mean", {})
        rows.append([m, _num(t.get("rmse"), 5), _pct(t.get("r2")), _num(dm.get("p_value"), 3) if dm else "—"])
    L += [_table(["Modèle", "RMSE", "R²", "DM vs moyenne, p"], rows), "", f"Source : `{src} › volatility_prediction`", ""]
    ov = d.get("overfitting_analysis", {})
    if ov:
        L += ["## Surapprentissage", "", _table(["Modèle", "R² train", "R² validation", "R² test"], [
            ["Random Forest", _pct(ov.get("rf_train_r2")), _pct(ov.get("rf_val_r2")), _pct(ov.get("rf_test_r2"))],
            ["Ridge", _pct(ov.get("ridge_train_r2")), _pct(ov.get("ridge_val_r2")), _pct(ov.get("ridge_test_r2"))]]), "",
            f"Diagnostic : {ov.get('diagnostic', '')}", ""]
    L += ["## Limites", "", "- Une absence de différence significative sur 225 séances n'est pas une preuve d'absence de signal.", ""]
    return "\n".join(L)


def rapport_risque(ctx: ToolContext) -> str:
    L = _header("Rapport de risque (Monte Carlo)")
    for niveau in (95, 99):
        b = backtest_var(ctx, niveau)
        if "erreur" in b:
            return "\n".join(L + [b["erreur"]])
        L += [f"## Backtest VaR {niveau} %", "", _table(
            ["Méthode", "VaR moyenne", "ES moyenne", "Exceptions (attendues)", "Kupiec p", "Christoffersen p"],
            [[r["methode"], f"{_num(r['var_moyenne_pct'], 2)} %", f"{_num(r['es_moyenne_pct'], 2)} %",
              f"{r['exceptions']} ({_num(r['exceptions_attendues'], 1)})", _num(r["kupiec_p"], 3), _num(r["christoffersen_p"], 3)]
             for r in b["lignes"]]), "", f"Source : `{b['source']}` · {b['protocole']}", ""]
    mc = ctx.store.data("monte_carlo")
    tr = mc.get("trajectoires_10_seances", {})
    if tr:
        L += ["## Trajectoires de prix sur 10 séances", "", _table(["Élément", "Valeur"], [
            ["Départ", f"{tr.get('date_depart')} à {_num(tr.get('prix_depart'), 2)} USD"],
            ["Trajectoires simulées", tr.get("n_trajectoires")],
            ["VaR 95 % à 10 séances", f"{_num(tr.get('var95_10j_pct'), 2)} %"],
            ["VaR 99 % à 10 séances", f"{_num(tr.get('var99_10j_pct'), 2)} %"],
            ["ES 99 % à 10 séances", f"{_num(tr.get('es99_10j_pct'), 2)} %"],
            ["Probabilité d'une baisse de 10 % en 10 séances", _pct(tr.get("proba_baisse_10pct_sur_10j"))]]),
            "", f"Source : `{ctx.store.fichier('monte_carlo')} › trajectoires_10_seances`", ""]
    st = mc.get("stress_tests", {})
    if st.get("scenarios"):
        L += ["## Stress tests", "", _table(["Scénario", "VaR 99 %", "ES 99 %", "VaR 99 % (USD)"],
              [[k, f"{_num(v.get('var99_pct'), 2)} %", f"{_num(v.get('es99_pct'), 2)} %", _num(v.get("var99_usd"), 0)]
               for k, v in st["scenarios"].items()]), "",
              f"Position : {_num(st.get('position_usd'), 0)} USD. {st.get('note', '')}", ""]
    return "\n".join(L)


def rapport_chutes(ctx: ToolContext) -> str:
    data = chutes_aapl(ctx)
    L = _header("Rapport « Pourquoi ? » : chutes anormales d'AAPL")
    L += [f"L'agent explicatif a traité **{data['nombre_de_chutes']}** séances (critère : {data['critere']}).", ""]
    L += [_table(["Date", "Rendement", "Part marché", "Niveau de preuve"],
                 [[r["date"], _pct(r["rendement"]), _pct(r["poids_marche"], 0), r["niveau_preuve"]] for r in data["chutes_les_plus_fortes"]]), ""]
    top = data["chutes_les_plus_fortes"][0]
    det = chutes_aapl(ctx, top["date"])
    L += [f"## Exemple détaillé : {top['date']}", "", det.get("texte", ""), "", f"Source : `{det['source']}`", ""]
    L += ["## Limites", "", "- La part « marché » est une décomposition à un facteur (bêta × S&P 500), pas une preuve causale.",
          "- Un événement daté le même jour est une hypothèse de cause, pas une validation.", ""]
    return "\n".join(L)


BUILDERS = {"fiche": rapport_fiche, "modelisation": rapport_modelisation, "risque": rapport_risque, "chutes": rapport_chutes}


def generer_rapport(ctx: ToolContext, type_rapport: str) -> str:
    if type_rapport not in BUILDERS:
        raise ValueError(f"Type inconnu : {type_rapport}. Choisir parmi {list(BUILDERS)}")
    return BUILDERS[type_rapport](ctx)


if __name__ == "__main__":
    from src.copilot.facts import FactStore

    ctx = ToolContext(S.ROOT, FactStore())
    print(generer_rapport(ctx, sys.argv[1] if len(sys.argv) > 1 else "modelisation"))
