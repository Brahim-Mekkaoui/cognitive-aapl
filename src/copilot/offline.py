"""Mode hors ligne (sans LLM) : la démo fonctionne sans Internet ni clé API.

Les outils sont choisis par mots-clés et leurs résultats sont restitués tels quels,
sous forme de tableau Élément | Valeur | Source. Aucun texte n'est généré.
"""

from __future__ import annotations

import json
import re

from src.copilot.facts import normalize
from src.copilot.tools import ToolContext, run_tool


def _route(question: str) -> list[tuple[str, dict]]:
    q = normalize(question)
    calls: list[tuple[str, dict]] = []
    date = re.search(r"\d{4}-\d{2}-\d{2}", question)
    if date and any(w in q for w in ("pourquoi", "chute", "baisse", "explication")):
        calls.append(("chutes_aapl", {"date": date.group(0)}))
    elif date and any(w in q for w in ("prediction", "prevu", "modele")):
        calls.append(("predictions_modeles", {"date": date.group(0)}))
    elif date:
        calls.append(("donnees_marche", {"date_debut": date.group(0)}))
    if any(w in q for w in ("demain", "prevision", "futur", "prochaine seance", "va faire")):
        calls.append(("distribution_prochaine_seance", {}))
    if re.search(r"\bvar\b|value at risk|kupiec|backtest", q):
        calls.append(("backtest_var", {"niveau": 99 if "99" in q else 95}))
    if any(w in q for w in ("chutes", "pires seances")) and not date:
        calls.append(("chutes_aapl", {}))
    if not calls:
        calls.append(("rechercher_faits", {"requete": question}))
        calls.append(("rechercher_documents", {"requete": question}))
    return calls


def _rows(obj, prefix: str = "", source: str = "") -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    if isinstance(obj, dict):
        source = obj.get("source", source)
        if "faits" in obj:
            return [(f["chemin"], json.dumps(f["valeur"], ensure_ascii=False), f["source"]) for f in obj["faits"][:15]]
        if "passages" in obj:
            return [(p["source"], p["texte"][:400].replace("\n", " ").replace("|", "/"), p["source"]) for p in obj["passages"]]
        for k, v in obj.items():
            if k == "source":
                continue
            rows.extend(_rows(v, f"{prefix}{k}." if isinstance(v, dict) else f"{prefix}{k}", source))
    elif isinstance(obj, list):
        rows.append((prefix.rstrip("."), json.dumps(obj, ensure_ascii=False)[:300].replace("|", "/"), source))
    else:
        rows.append((prefix.rstrip("."), str(obj).replace("\n", " ").replace("|", "/")[:1500], source))
    return rows


def answer_offline(ctx: ToolContext, question: str):
    from src.copilot.agent import CopilotAnswer, ToolStep, _sources_from_text

    ans = CopilotAnswer(question=question, texte="", mode="hors_ligne")
    lignes = ["**Mode hors ligne (sans LLM)** : résultats bruts des fichiers du projet, sans reformulation.", "",
              "| Élément | Valeur | Source |", "|---|---|---|"]
    for name, args in _route(question):
        text, obj = run_tool(ctx, name, args)
        ans.etapes.append(ToolStep(name, args, text))
        ans.sources.extend(s for s in _sources_from_text(text) if s not in ans.sources)
        for el, val, src in _rows(obj)[:25]:
            lignes.append(f"| {el} | {val} | {src} |")
    if len(lignes) == 4:
        lignes.append("| — | Cette information n'est pas dans les résultats du projet. | — |")
    ans.texte = "\n".join(lignes)
    return ans
