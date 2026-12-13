"""Exécute le raisonneur Pellet sur l'ontologie (règles SWRL) et compare ses déductions à l'agent Python.

Le raisonneur déduit la relation `suggestsCause` (TradingSession -> ExplanationRule) à partir des
12 règles SWRL exportées par `ontology_extension.py`. On vérifie que, pour chaque séance expliquée
présente dans l'ontologie, les règles déduites par Pellet sont exactement les règles exprimables en
SWRL que le moteur Python a déclenchées (R03 et R12 ne s'écrivent pas simplement en SWRL).

Dépendances optionnelles (hors requirements.txt) : Java 11+ et owlready2==0.46
(les versions plus récentes d'owlready2 embarquent un Pellet compilé pour Java 25).

Usage : pip install -r requirements-reasoner.txt
        python -m src.explainer.reasoner_check  ->  ontology/reasoner_report.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.explainer import config

OWL_PATH = config.ROOT / "ontology" / "financial_ontology.owl"
REPORT_JSON = config.ROOT / "ontology" / "reasoner_report.json"


def run_reasoner_check(owl_path: Path = OWL_PATH, out_json: Path = REPORT_JSON) -> dict:
    from owlready2 import default_world, get_ontology, sync_reasoner_pellet

    onto = get_ontology(owl_path.resolve().as_uri()).load()
    regles_swrl = {r.head[0].arguments[1].name for r in onto.rules()} if list(onto.rules()) else set()
    start = time.time()
    with onto:
        sync_reasoner_pellet(infer_property_values=True, infer_data_property_values=True, debug=0)
    duree = time.time() - start

    prop = onto.search_one(iri="*suggestsCause")
    deduit: dict[str, set[str]] = {}
    for s, o in prop.get_relations() if prop else []:
        date = s.name.replace("Session_AAPL_", "").replace("_", "-")
        deduit.setdefault(date, set()).add(o.name)

    explications = json.loads(config.OUTPUT_JSON.read_text(encoding="utf-8"))["explications"]
    comparaison = []
    for e in explications:
        date = e["date"]
        if onto.search_one(iri=f"*Session_AAPL_{date.replace('-', '_')}") is None:
            continue  # séance absente de l'ontologie (seules quelques séances y sont matérialisées)
        python = {c["id"] for c in e["causes"] + e["aggravants"]}
        python_swrl = python & regles_swrl
        pellet = deduit.get(date, set())
        comparaison.append(
            {
                "date": date,
                "regles_python": sorted(python),
                "regles_python_exprimables_en_swrl": sorted(python_swrl),
                "regles_deduites_par_pellet": sorted(pellet),
                "identiques": python_swrl == pellet,
            }
        )

    rapport = {
        "raisonneur": "Pellet 2.3.1 (owlready2)",
        "duree_s": round(duree, 2),
        "classes_incoherentes": [c.name for c in default_world.inconsistent_classes()],
        "nombre_regles_swrl": len(regles_swrl),
        "relations_suggestsCause_deduites": sum(len(v) for v in deduit.values()),
        "deductions_par_seance": {d: sorted(v) for d, v in sorted(deduit.items())},
        "comparaison_avec_agent_python": comparaison,
        "accord_total": all(c["identiques"] for c in comparaison),
        "lecture": (
            "Pellet déduit suggestsCause à partir des faits de l'ontologie et des règles SWRL. Pour une séance "
            "expliquée, il retrouve exactement les règles exprimables en SWRL que l'agent Python a déclenchées. "
            "Une séance non détectée comme chute peut aussi recevoir une déduction (ex. volume anormal) : "
            "en SWRL, les règles s'appliquent à toute séance, l'agent ne les évalue que sur les chutes."
        ),
    }
    out_json.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    return rapport


def main() -> None:
    r = run_reasoner_check()
    print(f"Pellet : {r['duree_s']} s, classes incohérentes : {r['classes_incoherentes'] or 'aucune'}")
    print(f"{r['relations_suggestsCause_deduites']} relations suggestsCause déduites par {r['nombre_regles_swrl']} règles SWRL")
    for c in r["comparaison_avec_agent_python"]:
        etat = "OK" if c["identiques"] else "ÉCART"
        print(f"  {c['date']} [{etat}] Pellet={c['regles_deduites_par_pellet']} Python(SWRL)={c['regles_python_exprimables_en_swrl']}")


if __name__ == "__main__":
    main()
