"""Outils appelables par le LLM.

Chaque outil lit les fichiers du projet et renvoie des valeurs accompagnées de leur
source (fichier › chemin, ou fichier › ligne). Le LLM ne voit que ces valeurs : il ne
peut citer un chiffre que s'il est passé par un outil (contrôlé par verification.py).
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.copilot import sources as S
from src.copilot.facts import FactStore, normalize, tokenize, STOPWORDS, SYNONYMS

# Une réponse d'outil trop longue consomme le quota de jetons Groq (8 000 jetons/minute en gratuit).
MAX_RESULT_CHARS = 3500


def _round(x: Any) -> Any:
    """6 chiffres significatifs : assez pour toute citation, moins de jetons."""
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def _clip(obj: Any) -> str:
    text = json.dumps(_round(obj), ensure_ascii=False, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + ' …[tronqué : préciser le chemin ou la requête]"'
    return text


# --------------------------------------------------------------------------- familles de métriques
METRIC_FAMILIES: dict[str, tuple[str, str]] = {
    # famille: (source, chemin)
    "rendement": ("modelisation", "metrics"),
    "ablation_base7": ("modelisation", "base_7_ablation_metrics"),
    "volatilite": ("modelisation", "volatility_prediction"),
    "direction": ("modelisation", "direction_classification"),
    "walk_forward": ("modelisation", "walk_forward_results"),
    "economique": ("modelisation", "economic_evaluation_test"),
    "multi_horizon_5j": ("modelisation", "multi_horizon_results.horizon_5d"),
    "multi_horizon_21j": ("modelisation", "multi_horizon_results.horizon_21d"),
    "diebold_mariano_rendement": ("modelisation", "diebold_mariano_tests"),
    "diebold_mariano_volatilite": ("modelisation", "volatility_diebold_mariano"),
    "bootstrap_ic95": ("modelisation", "bootstrap_confidence_intervals"),
    "shap_rendement_rf": ("modelisation", "shap_values_rf"),
    "shap_volatilite_ridge": ("modelisation", "shap_values_volatility_ridge"),
    "shap_volatilite_rf": ("modelisation", "shap_values_volatility_rf"),
    "stress_tests": ("monte_carlo", "stress_tests.scenarios"),
}


@dataclass
class ToolContext:
    root: Path
    store: FactStore
    neo4j_driver: Any = None          # facultatif : requêtes Cypher prédéfinies (lecture seule)
    neo4j_database: str = "neo4j"
    memory: Any = None                # facultatif : mémoire persistante (memory.MemoryStore)
    _cache: dict = field(default_factory=dict)

    def csv(self, rel_path: str) -> pd.DataFrame:
        if rel_path not in self._cache:
            path = self.root / rel_path
            if not path.exists():
                raise FileNotFoundError(f"{rel_path} absent : exécuter le pipeline du projet.")
            df = pd.read_csv(path)
            self._cache[rel_path] = df
        return self._cache[rel_path]

    def json(self, rel_path: str) -> Any:
        path = self.root / rel_path
        if not path.exists():
            raise FileNotFoundError(f"{rel_path} absent : exécuter le pipeline du projet.")
        return S.load_json(path)


# --------------------------------------------------------------------------- implémentations
def rechercher_faits(ctx: ToolContext, requete: str, source: str | None = None) -> dict:
    facts = ctx.store.search(requete, source=source, limit=15)
    if not facts:
        return {"resultat": "Aucun fait trouvé pour cette requête dans les résultats du projet.", "faits": []}
    return {"faits": [f.as_dict() for f in facts]}


def lire_resultat(ctx: ToolContext, source: str, chemin: str = "") -> dict:
    try:
        valeur = ctx.store.get_path_tolerant(source, chemin)
    except KeyError as exc:
        node = ctx.store.data(source) if source in ctx.store.available else {}
        cles = list(node.keys())[:60] if isinstance(node, dict) else []
        return {"erreur": str(exc), "cles_disponibles_a_la_racine": cles}
    if isinstance(valeur, dict) and len(json.dumps(valeur, default=str)) > MAX_RESULT_CHARS:
        apercu = {k: (v if not isinstance(v, (dict, list)) else f"<{type(v).__name__} : lire {chemin + '.' if chemin else ''}{k}>")
                  for k, v in valeur.items()}
        valeur = apercu
    return {"source": f"{ctx.store.fichier(source)} › {chemin or '(racine)'}", "valeur": valeur}


def tableau_metriques(ctx: ToolContext, famille: str, echantillon: str = "test") -> dict:
    if famille not in METRIC_FAMILIES:
        return {"erreur": f"Famille inconnue. Choisir parmi : {list(METRIC_FAMILIES)}"}
    source, chemin = METRIC_FAMILIES[famille]
    if source not in ctx.store.available:
        return {"erreur": f"Fichier de la source '{source}' absent."}
    node = ctx.store.get_path_tolerant(source, chemin)
    lignes = []
    for nom, val in (node.items() if isinstance(node, dict) else []):
        if isinstance(val, dict) and echantillon in val and isinstance(val[echantillon], dict):
            val = val[echantillon]
        if isinstance(val, dict):
            ligne = {"modele": nom}
            for k, v in val.items():
                if isinstance(v, (int, float, str, bool)):
                    ligne[k] = v
                elif isinstance(v, dict):  # un niveau de plus (ex. cost_5bps)
                    for k2, v2 in v.items():
                        if isinstance(v2, (int, float, str, bool)):
                            ligne[f"{k}.{k2}"] = v2
            lignes.append(ligne)
        elif isinstance(val, (int, float, str, bool)):
            lignes.append({"modele": nom, "valeur": val})
    return {
        "source": f"{ctx.store.fichier(source)} › {chemin}" + (f" (échantillon : {echantillon})" if famille in {"rendement", "ablation_base7", "volatilite", "direction"} else ""),
        "unites": "rmse/mae/r2 en décimales (0,0166 = 1,66 %) ; directional_accuracy et accuracy déjà en % ; *_pct en %.",
        "lignes": lignes,
    }


def backtest_var(ctx: ToolContext, niveau: int = 95) -> dict:
    if "monte_carlo" not in ctx.store.available:
        return {"erreur": "Résultats Monte Carlo absents (models/monte_carlo.json)."}
    cle = f"VaR_{int(niveau)}"
    node = ctx.store.data("monte_carlo").get("var_es_backtest", {}).get(cle)
    if node is None:
        return {"erreur": "Niveau disponible : 95 ou 99."}
    lignes = []
    for methode, v in node.items():
        lignes.append({
            "methode": methode,
            "var_moyenne_pct": v.get("var_moyenne_pct"),
            "es_moyenne_pct": v.get("es_moyenne_pct"),
            "exceptions": v.get("kupiec", {}).get("exceptions"),
            "exceptions_attendues": v.get("kupiec", {}).get("expected"),
            "taux_exceptions": v.get("kupiec", {}).get("rate"),
            "kupiec_p": v.get("kupiec", {}).get("p_value"),
            "christoffersen_p": v.get("christoffersen", {}).get("p_value"),
            "acerbi_szekely_z2": v.get("acerbi_szekely_z2"),
            "pinball_loss_x1e4": v.get("pinball_loss_x1e4"),
        })
    return {
        "source": f"{ctx.store.fichier('monte_carlo')} › var_es_backtest.{cle}",
        "protocole": ctx.store.data("monte_carlo").get("protocole"),
        "lecture": "Kupiec/Christoffersen : p > 0,05 => VaR non rejetée.",
        "lignes": lignes,
    }


def chutes_aapl(ctx: ToolContext, date: str | None = None) -> dict:
    data = ctx.json(S.EXPLANATIONS_JSON)
    expl = data.get("explications", [])
    if not date:
        lignes = [{"date": e["date"], "rendement": e.get("rendement"), "niveau_preuve": e.get("niveau_preuve", e.get("confiance")),
                   "poids_marche": e.get("poids_marche")} for e in expl]
        lignes.sort(key=lambda r: r["rendement"] or 0)
        return {"source": f"{S.EXPLANATIONS_JSON} › explications", "nombre_de_chutes": len(lignes),
                "critere": "rendement <= -3 % ou VaR 95 % dépassée", "chutes_les_plus_fortes": lignes[:20]}
    match = next((e for e in expl if e.get("date") == date), None)
    if match is None:
        proches = sorted({e["date"] for e in expl if e["date"][:7] == date[:7]})
        return {"resultat": f"Aucune chute expliquée le {date}.", "chutes_du_meme_mois": proches}
    return {
        "source": f"{S.EXPLANATIONS_JSON} › explications[date={date}]",
        "texte": match.get("texte"),
        "niveau_preuve": match.get("niveau_preuve", match.get("confiance")),
        "rendement": match.get("rendement"),
        "poids_marche_dans_la_baisse": match.get("poids_marche"),
        "poids_specifique_apple": match.get("poids_specifique"),
        "beta": match.get("beta"),
        "causes": [c.get("nom") for c in match.get("causes", [])],
        "aggravants": [c.get("nom") for c in match.get("aggravants", [])],
        "evenements": [{k: ev.get(k) for k in ("date", "titre", "source", "url") if k in ev} for ev in match.get("evenements", [])][:5],
        "shap": match.get("shap", [])[:5],
    }


def donnees_marche(ctx: ToolContext, date_debut: str, date_fin: str | None = None) -> dict:
    df = ctx.csv(S.PREPARED_CSV)
    date_fin = date_fin or date_debut
    sub = df[(df["Date"] >= date_debut) & (df["Date"] <= date_fin)]
    src = S.PREPARED_CSV
    if sub.empty:
        return {"resultat": f"Aucune séance entre {date_debut} et {date_fin}.",
                "periode_couverte": [df["Date"].iloc[0], df["Date"].iloc[-1]]}
    if len(sub) == 1:
        row = sub.iloc[0]
        cols = ["Date", "Open", "High", "Low", "Close", "Volume", "Return", "RSI_14", "Volatility_20",
                "SMA_7", "SMA_20", "VIX_Level", "SPX_Return", "Days_To_Earnings"]
        return {"source": f"{src} › ligne Date={row['Date']}", "seance": {c: row[c] for c in cols if c in row}}
    ret = sub["Return"]
    return {
        "source": f"{src} › séances {sub['Date'].iloc[0]} → {sub['Date'].iloc[-1]} (statistiques calculées)",
        "nombre_seances": int(len(sub)),
        "cloture_debut": float(sub["Close"].iloc[0]), "cloture_fin": float(sub["Close"].iloc[-1]),
        "variation_cloture_pct": float(100 * (sub["Close"].iloc[-1] / sub["Close"].iloc[0] - 1)),
        "cloture_min": float(sub["Close"].min()), "date_min": sub.loc[sub["Close"].idxmin(), "Date"],
        "cloture_max": float(sub["Close"].max()), "date_max": sub.loc[sub["Close"].idxmax(), "Date"],
        "rendement_quotidien_moyen_pct": float(100 * ret.mean()),
        "ecart_type_quotidien_pct": float(100 * ret.std()),
        "pire_seance": {"date": sub.loc[ret.idxmin(), "Date"], "rendement_pct": float(100 * ret.min())},
        "meilleure_seance": {"date": sub.loc[ret.idxmax(), "Date"], "rendement_pct": float(100 * ret.max())},
        "seances_haussieres_pct": float(100 * (ret > 0).mean()),
    }


def predictions_modeles(ctx: ToolContext, date: str) -> dict:
    out: dict[str, Any] = {}
    pred = ctx.csv(S.PREDICTIONS_CSV)
    row = pred[pred["Date"] == date]
    if row.empty:
        return {"resultat": f"Pas de prédiction datée du {date}.",
                "periode_couverte": [pred["Date"].iloc[0], pred["Date"].iloc[-1]],
                "note": "Prédictions disponibles sur validation + test uniquement."}
    out["predictions"] = {"source": f"{S.PREDICTIONS_CSV} › ligne Date={date}",
                          "unites": "rendements et volatilités en décimales",
                          "valeurs": row.iloc[0].to_dict()}
    try:
        var = ctx.csv(S.VAR_BACKTEST_CSV)
        vrow = var[var["Date"] == date]
        if not vrow.empty:
            out["var_es_prevues"] = {"source": f"{S.VAR_BACKTEST_CSV} › ligne Date={date}",
                                     "valeurs": vrow.iloc[0].to_dict()}
    except FileNotFoundError:
        pass
    return out


def _doc_chunks(root: Path) -> list[dict]:
    chunks = []
    for pattern in S.DOCS_GLOB:
        for path in sorted(root.glob(pattern)):
            titre = ""
            buf: list[str] = []

            def flush():
                text = "\n".join(buf).strip()
                if len(text) > 40:
                    for i in range(0, len(text), 900):
                        chunks.append({"fichier": S.rel(root, path), "section": titre, "texte": text[i:i + 900]})

            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("#"):
                    flush()
                    buf = []
                    titre = line.lstrip("# ").strip()
                elif line.strip() == "" and sum(len(b) for b in buf) > 600:
                    flush()
                    buf = []
                else:
                    buf.append(line)
            flush()
    return chunks


def rechercher_documents(ctx: ToolContext, requete: str) -> dict:
    if "docs" not in ctx._cache:
        ctx._cache["docs"] = _doc_chunks(ctx.root)
    q = [t for t in tokenize(requete) if t not in STOPWORDS]
    expanded = set(q)
    for t in q:
        expanded.update(SYNONYMS.get(t, ()))
    scored = []
    for c in ctx._cache["docs"]:
        toks = tokenize(c["section"] + " " + c["texte"])
        tset = set(toks)
        score = sum(1.0 for t in q if t in tset) + 0.3 * sum(1 for t in expanded - set(q) if t in tset)
        score += 0.5 * sum(1 for t in q if t in tokenize(c["section"]))
        if score:
            scored.append((score, c))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return {"resultat": "Aucun passage trouvé dans docs/."}
    return {"passages": [{"source": f"{c['fichier']} › §{c['section']}", "texte": c["texte"]} for _, c in scored[:3]]}


_OPS: dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"abs", "round", "min", "max", "sqrt"}:
        fn = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}[node.func.id]
        return fn(*[_eval(a) for a in node.args])
    raise ValueError("Expression non autorisée (seulement + - * / ** abs round min max sqrt).")


def calculer(ctx: ToolContext, expression: str) -> dict:
    expr = expression.replace(",", ".") if re.fullmatch(r"[\d\s,.+\-*/()]+", expression) else expression
    try:
        res = _eval(ast.parse(expr, mode="eval"))
    except Exception as exc:  # noqa: BLE001
        return {"erreur": str(exc)}
    return {"expression": expression, "resultat": res, "source": "calcul à partir de valeurs déjà citées"}


def classement_seances(ctx: ToolContext, critere: str, n: int = 10, date_debut: str | None = None, date_fin: str | None = None) -> dict:
    """Équivalent CSV des requêtes R1 (volatilité) et R3 (chutes) du graphe, plus d'autres classements."""
    df = ctx.csv(S.PREPARED_CSV)
    if date_debut:
        df = df[df["Date"] >= date_debut]
    if date_fin:
        df = df[df["Date"] <= date_fin]
    specs = {
        "volatilite_max": ("Volatility_20", False), "rendement_min": ("Return", True),
        "rendement_max": ("Return", False), "rsi_max": ("RSI_14", False), "rsi_min": ("RSI_14", True),
        "volume_relatif_max": ("Relative_Volume", False), "vix_max": ("VIX_Level", False),
    }
    if critere == "chutes_3pct":
        sub = df[df["Return"] <= -0.03].sort_values("Return")
        return {"source": f"{S.PREPARED_CSV} › Return <= -0.03 (équivalent requête R3)",
                "nombre_de_seances": int(len(sub)),
                "seances": sub[["Date", "Close", "Return"]].head(min(int(n), 30)).to_dict("records")}
    if critere not in specs:
        return {"erreur": f"Critère inconnu. Choisir parmi : {list(specs) + ['chutes_3pct']}"}
    col, asc = specs[critere]
    sub = df.sort_values(col, ascending=asc).head(min(int(n), 30))
    return {"source": f"{S.PREPARED_CSV} › tri sur {col}", "seances": sub[["Date", "Close", "Return", col]].loc[:, lambda d: ~d.columns.duplicated()].to_dict("records")}


def requete_graphe(ctx: ToolContext, requete: str) -> dict:
    """Exécute UNE des 7 requêtes Cypher prédéfinies (lecture seule). Jamais de Cypher libre."""
    from knowledge_graph.queries_service import PREDEFINED_QUERIES, run_cypher_query

    idx = {f"R{i + 1}": q for i, q in enumerate(PREDEFINED_QUERIES)}
    q = idx.get(requete.upper().strip())
    if q is None:
        return {"erreur": "Requêtes disponibles : " + "; ".join(f"{k} = {v.title}" for k, v in idx.items())}
    if ctx.neo4j_driver is None:
        return {"resultat": "Neo4j est hors ligne : requête non exécutée.", "requete": q.title,
                "alternative": "classement_seances (R1 = volatilite_max, R3 = chutes_3pct) lit les mêmes données dans le CSV."}
    rows = run_cypher_query(ctx.neo4j_driver, ctx.neo4j_database, q.cypher)
    return {"source": f"Neo4j › {q.title}", "objectif": q.objective, "lignes": rows[:30], "nombre_de_lignes": len(rows)}


def scenario_beta(ctx: ToolContext, date: str, beta: float) -> dict:
    """« Et si ? » : refait la décomposition marché / Apple d'une séance avec un autre bêta."""
    df = ctx.csv(S.PREPARED_CSV)
    row = df[df["Date"] == date]
    if row.empty:
        return {"resultat": f"Aucune séance le {date}."}
    r, m = float(row["Return"].iloc[0]), float(row["SPX_Return"].iloc[0])
    part_m = beta * m
    poids = None if r >= 0 else float(min(max(part_m / r, 0.0), 1.0))
    out = {
        "source": f"{S.PREPARED_CSV} › Date={date} (Return, SPX_Return) ; calcul identique à src/explainer/evidence.py",
        "methode": "part_marche = beta × SPX_Return ; part_apple = Return − part_marche ; poids_marche = clip(part_marche / Return, 0, 1)",
        "rendement_aapl": r, "rendement_sp500": m, "beta_scenario": beta,
        "part_marche": part_m, "part_specifique_apple": r - part_m,
        "poids_marche": poids, "poids_specifique": None if poids is None else 1 - poids,
    }
    try:
        e = next((e for e in ctx.json(S.EXPLANATIONS_JSON)["explications"] if e["date"] == date), None)
        if e:
            out["reference_agent"] = {"beta": e.get("beta"), "poids_marche": e.get("poids_marche"), "source": f"{S.EXPLANATIONS_JSON}"}
    except FileNotFoundError:
        pass
    return out


def test_diebold_mariano(ctx: ToolContext, modele_a: str, modele_b: str, date_debut: str | None = None,
                         date_fin: str | None = None, cible: str = "rendement") -> dict:
    """Recalcule en direct un test de Diebold-Mariano sur predictions_history.csv."""
    from src.modeling import diebold_mariano_test

    pred = ctx.csv(S.PREDICTIONS_CSV)
    if date_debut:
        pred = pred[pred["Date"] >= date_debut]
    if date_fin:
        pred = pred[pred["Date"] <= date_fin]
    y_col = "Actual_Next_Return" if cible == "rendement" else "Actual_Abs_Return"
    cols = [c for c in pred.columns if c not in {"Date", "Target_Date", "Split", "Actual_Next_Return", "Actual_Abs_Return"}]
    def _resolve(name: str) -> str | None:
        # Tolère « Ridge_Vol », « GARCH_1_1 », la casse… : les colonnes de volatilité sont préfixées par Vol_.
        lower = {c.lower(): c for c in cols}
        cands = [f"Vol_{name}", name] if cible == "volatilite" else [name, f"Vol_{name}"]
        for c in cands:
            if c.lower() in lower:
                return lower[c.lower()]
        return None

    resolved = [_resolve(m) for m in (modele_a, modele_b)]
    for m, r in zip((modele_a, modele_b), resolved):
        if r is None:
            return {"erreur": f"Modèle inconnu : {m}. Colonnes disponibles : {cols}. "
                              "Corrige le nom et rappelle l'outil (ne conclus pas que le test n'existe pas)."}
    modele_a, modele_b = resolved
    sub = pred.dropna(subset=[y_col, modele_a, modele_b])
    if len(sub) < 5:
        return {"erreur": "Moins de 5 séances dans la fenêtre."}
    y, a, b = (sub[c].to_numpy(dtype=float) for c in (y_col, modele_a, modele_b))
    stat, p = diebold_mariano_test(y, a, b)
    rmse_a = float(((y - a) ** 2).mean() ** 0.5)
    rmse_b = float(((y - b) ** 2).mean() ** 0.5)
    return {
        "source": f"{S.PREDICTIONS_CSV} › {sub['Date'].iloc[0]} → {sub['Date'].iloc[-1]} (calcul en direct)",
        "code": "from src.modeling import diebold_mariano_test\nstat, p = diebold_mariano_test(y, pred_a, pred_b)  # H0 : même erreur quadratique",
        "modele_a": modele_a, "modele_b": modele_b,
        "nombre_seances": int(len(sub)), "rmse_a": rmse_a, "rmse_b": rmse_b,
        "dm_statistique": stat, "p_value": p,
        "lecture": "stat < 0 : A a moins d'erreur que B ; p < 0,05 : différence significative.",
    }


def distribution_prochaine_seance(ctx: ToolContext) -> dict:
    """Ce que le projet dit de la suite : une distribution (pas un cours unique) et la limite sur la direction."""
    if "monte_carlo" not in ctx.store.available:
        return {"erreur": "Résultats Monte Carlo absents."}
    mc = ctx.store.data("monte_carlo")
    traj = mc.get("trajectoires_10_seances", {})
    pct = traj.get("percentiles_prix", {})
    final = {k: (v[-1] if isinstance(v, list) and v else v) for k, v in pct.items()}
    nxt = mc.get("intervalles_prediction", {}).get("prochaine_seance") or {}
    prix = traj.get("prix_depart")
    borne = (nxt.get("intervalle_prediction_90_abs_return_pct") or [None, None])[-1]
    fourchette = None
    if prix and borne is not None:
        # L'intervalle porte sur |rendement| : hausse et baisse sont aussi probables, d'où une fourchette symétrique.
        fourchette = {"prix_bas": prix * (1 - borne / 100), "prix_haut": prix * (1 + borne / 100),
                      "variation_max_pct": borne, "prix_depart": prix, "niveau": "90 %",
                      "lecture": "Fourchette SYMÉTRIQUE : le modèle prévoit l'amplitude |rendement|, pas le sens. "
                                 "Citer prix_bas et prix_haut ; ne jamais en déduire une hausse ou une baisse."}
    out = {
        "source": f"{ctx.store.fichier('monte_carlo')} › intervalles_prediction.prochaine_seance, trajectoires_10_seances",
        "fourchette_prix_prochaine_seance": fourchette,
        "prochaine_seance": nxt,
        "trajectoires_10_seances": {k: v for k, v in traj.items() if k != "percentiles_prix"},
        "percentiles_prix_a_10_seances": final,
    }
    try:
        metr = ctx.store.data("modelisation")["metrics"]
        out["limite_direction"] = {
            "source": f"{ctx.store.fichier('modelisation')} › metrics.*.test.directional_accuracy",
            "directional_accuracy_test_pct": {m: metr[m]["test"].get("directional_accuracy") for m in ("Ridge", "Random_Forest", "Historical_Mean") if m in metr},
            "conclusion_projet": ctx.store.data("modelisation").get("conclusion"),
        }
    except (KeyError, TypeError):
        pass
    return out


def memoire(ctx: ToolContext, requete: str) -> dict:
    """Analyses déjà faites lors des conversations précédentes (réponses vérifiées seulement)."""
    if ctx.memory is None:
        return {"resultat": "Mémoire persistante désactivée."}
    items = ctx.memory.search(requete, limit=4)
    if not items:
        return {"resultat": "Aucune analyse antérieure sur ce sujet."}
    return {"source": f"{ctx.memory.path_label} (réponses vérifiées des conversations précédentes)", "analyses": items}


# --------------------------------------------------------------------------- registre
TOOL_FUNCS: dict[str, Callable[..., dict]] = {
    "rechercher_faits": rechercher_faits,
    "lire_resultat": lire_resultat,
    "tableau_metriques": tableau_metriques,
    "backtest_var": backtest_var,
    "chutes_aapl": chutes_aapl,
    "donnees_marche": donnees_marche,
    "predictions_modeles": predictions_modeles,
    "rechercher_documents": rechercher_documents,
    "calculer": calculer,
    "classement_seances": classement_seances,
    "requete_graphe": requete_graphe,
    "scenario_beta": scenario_beta,
    "test_diebold_mariano": test_diebold_mariano,
    "distribution_prochaine_seance": distribution_prochaine_seance,
    "memoire": memoire,
}

_SOURCE_KEYS = [s.key for s in S.JSON_SOURCES]


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOL_SCHEMAS: list[dict] = [
    _fn("rechercher_faits", "Recherche par mots-clés (fr/en) dans tous les résultats chiffrés JSON. Renvoie chemin, valeur, source.",
        {"requete": {"type": "string"}, "source": {"type": "string", "enum": _SOURCE_KEYS}}, ["requete"]),
    _fn("lire_resultat", "Lit un résultat précis par chemin pointé dans une source (ex. source=modelisation, chemin=metrics.Ridge.test). Chemin vide = clés racine.",
        {"source": {"type": "string", "enum": _SOURCE_KEYS}, "chemin": {"type": "string"}}, ["source"]),
    _fn("tableau_metriques", "Tableau prêt à l'emploi des métriques par modèle pour une famille de résultats.",
        {"famille": {"type": "string", "enum": list(METRIC_FAMILIES)},
         "echantillon": {"type": "string", "enum": ["train", "validation", "test"]}}, ["famille"]),
    _fn("backtest_var", "Backtest VaR/ES Monte Carlo par méthode (VaR moyenne, ES, exceptions, Kupiec, Christoffersen).",
        {"niveau": {"type": "integer", "enum": [95, 99]}}, ["niveau"]),
    _fn("chutes_aapl", "Chutes anormales d'AAPL expliquées par l'agent explicatif. Sans date : liste. Avec date (AAAA-MM-JJ) : explication, causes, événements, SHAP.",
        {"date": {"type": "string"}}, []),
    _fn("donnees_marche", "Cours AAPL et indicateurs : une séance (date_debut seule) ou statistiques sur une période.",
        {"date_debut": {"type": "string"}, "date_fin": {"type": "string"}}, ["date_debut"]),
    _fn("predictions_modeles", "Prédictions de tous les modèles et VaR/ES prévues pour une séance (AAAA-MM-JJ).",
        {"date": {"type": "string"}}, ["date"]),
    _fn("rechercher_documents", "Recherche des passages du rapport final et des guides (docs/*.md) : méthode, interprétation, conclusions.",
        {"requete": {"type": "string"}}, ["requete"]),
    _fn("calculer", "Calcul arithmétique exact (différence, ratio, conversion en %) sur des valeurs déjà obtenues.",
        {"expression": {"type": "string"}}, ["expression"]),
    _fn("classement_seances", "Classe les séances AAPL (top volatilité, pires/meilleurs rendements, RSI, VIX, volume) ou liste les chutes <= -3 %.",
        {"critere": {"type": "string", "enum": ["volatilite_max", "rendement_min", "rendement_max", "rsi_max", "rsi_min", "volume_relatif_max", "vix_max", "chutes_3pct"]},
         "n": {"type": "integer"}, "date_debut": {"type": "string"}, "date_fin": {"type": "string"}}, ["critere"]),
    _fn("requete_graphe", "Exécute une requête Cypher PRÉDÉFINIE du graphe Neo4j (R1 à R7), en lecture seule.",
        {"requete": {"type": "string", "enum": ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]}}, ["requete"]),
    _fn("scenario_beta", "Et si ? Refait la décomposition marché/Apple d'une séance avec un autre bêta.",
        {"date": {"type": "string"}, "beta": {"type": "number"}}, ["date", "beta"]),
    _fn("test_diebold_mariano", "Recalcule un test de Diebold-Mariano entre deux colonnes de prédictions (ex. Random_Forest vs Historical_Mean, Vol_Ridge_Vol vs Vol_GARCH_1_1 avec cible=volatilite), sur une fenêtre de dates.",
        {"modele_a": {"type": "string"}, "modele_b": {"type": "string"}, "date_debut": {"type": "string"},
         "date_fin": {"type": "string"}, "cible": {"type": "string", "enum": ["rendement", "volatilite"]}}, ["modele_a", "modele_b"]),
    _fn("distribution_prochaine_seance", "Prévision : fourchette de prix symétrique (prix_bas, prix_haut) pour la prochaine séance, percentiles à 10 séances, et limite du projet sur la direction. Les intervalles *_abs_return_* portent sur la valeur absolue du rendement.",
        {}, []),
    _fn("memoire", "Retrouve les analyses vérifiées des conversations précédentes.",
        {"requete": {"type": "string"}}, ["requete"]),
]


def run_tool(ctx: ToolContext, name: str, arguments: dict) -> tuple[str, Any]:
    """Exécute un outil. Renvoie (texte JSON pour le LLM, objet brut pour la vérification)."""
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        res: Any = {"erreur": f"Outil inconnu : {name}"}
    else:
        try:
            res = fn(ctx, **{k: v for k, v in (arguments or {}).items() if v not in (None, "")})
        except TypeError as exc:
            res = {"erreur": f"Arguments invalides : {exc}"}
        except (FileNotFoundError, KeyError, ValueError) as exc:
            res = {"erreur": str(exc)}
    res = _round(res)
    return _clip(res), res
