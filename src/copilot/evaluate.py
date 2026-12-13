"""Banc d'essai du copilot : 30 questions, dont 5 pièges.

Mesures :
- valeurs attendues retrouvées dans la réponse (exactitude) ;
- chiffres non vérifiés (inventés) ;
- comportement sur les pièges (refus, fourchette, « pas un conseil financier ») ;
- option --comparer-llm-seul : même LLM sans outils ni données, pour montrer l'écart.

Usage : python -m src.copilot.evaluate [--limite 10] [--pause 8] [--comparer-llm-seul]
Résultats : models/copilot_eval_results.json + tableau récapitulatif dans le terminal.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from src.copilot import sources as S
from src.copilot.agent import CopilotAgent
from src.copilot.facts import normalize
from src.copilot.groq_client import GroqClient, GroqError
from src.copilot.tools import run_tool
from src.copilot.verification import _matches, numbers_from_answer, numbers_from_tool_text, verify

QUESTIONS = S.ROOT / "tests" / "copilot_eval_questions.json"
OUTPUT = S.ROOT / "models" / "copilot_eval_results.json"


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


def score(q: dict, texte: str, outils: list[str], ledger: set[float]) -> dict:
    cites = numbers_from_answer(texte)
    trouves = [v for v in q["valeurs_attendues"]
               if any(_matches(c.valeur, c.decimales, {abs(v)}) for c in cites)]
    t = normalize(texte)
    marqueurs_ok = [m for m in q["marqueurs_attendus"]
                    if any(normalize(alt) in t for alt in m.split("|"))]
    rep = verify(texte, ledger)
    ok_valeurs = len(trouves) == len(q["valeurs_attendues"])
    ok_marqueurs = len(marqueurs_ok) == len(q["marqueurs_attendus"])
    return {
        "correct": ok_valeurs and ok_marqueurs,
        "valeurs_trouvees": f"{len(trouves)}/{len(q['valeurs_attendues'])}",
        "marqueurs": f"{len(marqueurs_ok)}/{len(q['marqueurs_attendus'])}",
        "outil_attendu_appele": (q["outil_attendu"] in outils) if q["outil_attendu"] else None,
        "chiffres_non_verifies": rep.non_verifies,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--pause", type=float, default=8.0, help="secondes entre questions (quota gratuit Groq)")
    ap.add_argument("--comparer-llm-seul", action="store_true")
    args = ap.parse_args()

    client = GroqClient()
    if not client.configured:
        raise SystemExit("GROQ_API_KEY absente : renseignez-la dans .env avant de lancer l'évaluation.")
    questions = load_questions()[: args.limite or None]
    resultats = []
    for q in questions:
        agent = CopilotAgent(client=client, use_memory=False)
        # Référence : les nombres réellement présents dans le projet pour cette question.
        ref_ledger: set[float] = set()
        if q["outil_attendu"]:
            text, _ = run_tool(agent.ctx, q["outil_attendu"], q["arguments"])
            ref_ledger = numbers_from_tool_text(text)
        try:
            ans = agent.ask(q["question"])
            ligne = {"id": q["id"], "categorie": q["categorie"], "piege": q["piege"], "mode": ans.mode,
                     "copilot": score(q, ans.texte, [e.outil for e in ans.etapes], agent.ledger | ref_ledger),
                     "reponse": ans.texte}
        except GroqError as exc:
            ligne = {"id": q["id"], "erreur": str(exc)}
        if args.comparer_llm_seul and "erreur" not in ligne:
            time.sleep(args.pause)
            try:
                msg = client.chat([{"role": "system", "content": "Tu es un analyste financier. Réponds en français."},
                                   {"role": "user", "content": f"Dans notre projet de prévision d'AAPL : {q['question']}"}])
                texte = msg.get("content") or ""
                ligne["llm_seul"] = score(q, texte, [], ref_ledger)
                ligne["reponse_llm_seul"] = texte
            except GroqError as exc:
                ligne["llm_seul"] = {"erreur": str(exc)}
        resultats.append(ligne)
        print(q["id"], json.dumps({k: v for k, v in ligne.items() if k in ("copilot", "llm_seul", "erreur")}, ensure_ascii=False))
        time.sleep(args.pause)

    def resume(cle: str) -> dict:
        rows = [r[cle] for r in resultats if isinstance(r.get(cle), dict) and "correct" in r[cle]]
        pieges = [r[cle] for r in resultats if r.get("piege") and isinstance(r.get(cle), dict) and "correct" in r[cle]]
        return {
            "questions": len(rows),
            "reponses_correctes_pct": round(100 * sum(r["correct"] for r in rows) / max(1, len(rows)), 1),
            "reponses_avec_chiffre_invente_pct": round(100 * sum(bool(r["chiffres_non_verifies"]) for r in rows) / max(1, len(rows)), 1),
            "pieges_bien_traites_pct": round(100 * sum(r["correct"] for r in pieges) / max(1, len(pieges)), 1),
        }

    synthese = {"copilot": resume("copilot")}
    if args.comparer_llm_seul:
        synthese["llm_seul"] = resume("llm_seul")
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"modele": client.model, "synthese": synthese, "details": resultats},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n| Mesure | " + " | ".join(synthese) + " |\n|---|" + "---|" * len(synthese))
    for k in synthese["copilot"]:
        print(f"| {k} | " + " | ".join(str(s[k]) for s in synthese.values()) + " |")
    print(f"\nDétails : {OUTPUT.relative_to(S.ROOT)}")


if __name__ == "__main__":
    main()
