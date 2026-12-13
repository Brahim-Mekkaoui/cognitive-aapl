"""Chef d'orchestre de l'agent explicatif.

    python -m src.explainer.agent --date 2025-04-03          # une séance (Neo4j si disponible)
    python -m src.explainer.agent --date 2025-04-03 --csv    # forcer la voie hors ligne
    python -m src.explainer.agent --toutes                   # toutes les chutes -> models/explanations.json
    python -m src.explainer.agent --toutes --ecrire-graphe   # ... et les enregistrer dans Neo4j

Le résultat (classe Explication) contient le texte ET la trace complète :
quelles données, quelle règle, quel poids.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from src.explainer import config
from src.explainer.attribution import ExpliqueurRisque, decomposer
from src.explainer.detection import detecter_chutes
from src.explainer.evidence import DonneesLocales, collecter_csv, collecter_neo4j
from src.explainer.facts import FAITS, formater
from src.explainer.narration import rediger
from src.explainer.rules import appliquer, charger_regles


@dataclass
class Explication:
    date: str
    rendement: float
    texte: str
    sections: dict
    niveau_preuve: str          # forte / moyenne / faible / insuffisante (voir config.py)
    poids_marche: float | None
    poids_specifique: float | None
    beta: float
    causes: list[dict]          # règles déclenchées (familles marche / specifique), ordonnées
    aggravants: list[dict]      # règles déclenchées de la famille contexte
    evenements: list[dict]      # événements cités
    shap: list[dict]            # contributions SHAP du modèle de risque (top N)
    trace: list[dict] = field(default_factory=list)  # les 5 étapes, pour l'affichage « Pourquoi ? »
    backend: str = "csv"
    genere_le: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def niveau_preuve(causes, poids_marche) -> tuple[str, str]:
    """Niveau de preuve : quel type d'élément soutient l'explication (règle simple et explicable).

    Ce n'est pas une probabilité que l'explication soit vraie : l'agent ne vérifie pas ses causes
    contre une source externe, et un événement le même jour reste une co-occurrence.
    """
    if any(c.evenements for c in causes):
        return "forte", "un événement daté et sourcé est relié à la séance ; c'est une co-occurrence, pas une preuve de causalité"
    if poids_marche is not None and poids_marche >= config.MARKET_SHARE_FOR_MEDIUM_EVIDENCE and any(
        c.regle.famille == "marche" for c in causes
    ):
        return "moyenne", (
            "aucun événement sourcé ; la décomposition bêta × S&P 500 attribue au marché au moins la moitié "
            "de la baisse, ce qui est une mesure statistique et non une cause identifiée"
        )
    if causes:
        return "faible", "des règles se déclenchent mais aucun événement sourcé ni mouvement de marché dominant ne les confirme"
    return "insuffisante", "aucune cause identifiée dans les données"


class AgentExplicatif:
    """Enchaîne les 5 étapes. `driver` Neo4j optionnel : sans lui, voie CSV."""

    def __init__(self, driver=None, database: str = "neo4j"):
        self.driver = driver
        self.database = database
        self.donnees = DonneesLocales()
        self.regles = charger_regles()
        self.risque = ExpliqueurRisque(self.donnees.seances)

    # Étape 1
    def detecter(self):
        return detecter_chutes(self.donnees.seances, self.donnees.var)

    # Étapes 2 à 5
    def expliquer(self, date: str) -> Explication:
        trace = []

        # --- Étape 2 : collecter ---------------------------------------------
        if self.driver is not None:
            ev = collecter_neo4j(date, self.driver, self.database, self.donnees)
        else:
            ev = collecter_csv(date, self.donnees)
        trace.append(
            {
                "etape": "2. Collecter les faits",
                "description": "Faits lus dans le knowledge graph (Cypher)" if ev.backend == "neo4j" else "Faits lus dans les fichiers CSV (Neo4j non connecté)",
                "faits": [
                    {"fait": n, "libelle": FAITS[n].libelle, "moment": FAITS[n].moment, "valeur": formater(n, f.valeur), "source": f.source}
                    for n, f in ev.faits.items()
                ],
                "evenements": ev.evenements,
                "requetes": ev.requetes,
            }
        )

        # --- Étape 3 : mesurer ------------------------------------------------
        beta = self._beta(ev)
        parts = decomposer(ev, beta)
        expl = self.risque.expliquer(date)
        top = expl.contributions[: config.SHAP_TOP_N] if expl else []
        trace.append(
            {
                "etape": "3. Mesurer le poids des causes",
                "description": "Décomposition rendement = bêta × marché + part propre à Apple ; SHAP du modèle de risque Ridge_Vol (prévision de la veille).",
                "beta": beta,
                "poids_marche": parts.poids_marche,
                "poids_specifique": parts.poids_specifique,
                "shap_date_prevision": expl.date_prevision if expl else None,
                "shap_prediction": expl.prediction if expl else None,
                "shap_valeur_de_base": expl.valeur_de_base if expl else None,
                "shap_contributions": expl.contributions if expl else [],
            }
        )

        # --- Étape 4 : raisonner ----------------------------------------------
        resultats = appliquer(self.regles, ev)
        declenchees = [r for r in resultats if r.declenchee]
        poids_famille = {"marche": parts.poids_marche or 0.0, "specifique": parts.poids_specifique or 0.0}
        causes = sorted(
            [r for r in declenchees if r.regle.famille != "contexte"],
            key=lambda r: (-poids_famille[r.regle.famille], r.regle.priorite),
        )
        aggravants = sorted([r for r in declenchees if r.regle.famille == "contexte"], key=lambda r: r.regle.priorite)
        preuve = niveau_preuve(causes, parts.poids_marche)
        trace.append(
            {
                "etape": "4. Raisonner avec les règles",
                "description": f"{len(self.regles)} règles évaluées (config/explanation_rules.toml), {len(declenchees)} déclenchées. "
                "Causes ordonnées par poids de leur famille (marché ou Apple), puis par priorité.",
                "regles": [
                    {
                        "id": r.regle.id,
                        "nom": r.regle.nom,
                        "famille": r.regle.famille,
                        "condition": r.regle.condition_texte(),
                        "declenchee": r.declenchee,
                        "poids_famille": poids_famille.get(r.regle.famille),
                        "details": r.details,
                        "justification": r.regle.justification,
                    }
                    for r in resultats
                ],
                "niveau_preuve": preuve,
            }
        )

        # --- Étape 5 : rédiger ------------------------------------------------
        sections = rediger(ev, parts, causes, aggravants, expl, preuve, config.SHAP_TOP_N)
        trace.append(
            {
                "etape": "5. Rédiger",
                "description": "Texte assemblé à partir des phrases types des règles déclenchées et des modèles de src/explainer/narration.py.",
            }
        )

        def resume(r):
            return {"id": r.regle.id, "nom": r.regle.nom, "famille": r.regle.famille, "poids_famille": poids_famille.get(r.regle.famille), "phrase": r.regle.phrase}

        return Explication(
            date=date,
            rendement=float(ev.valeur("rendement")),
            texte=sections["texte"],
            sections={k: v for k, v in sections.items() if k != "texte"},
            niveau_preuve=preuve[0],
            poids_marche=parts.poids_marche,
            poids_specifique=parts.poids_specifique,
            beta=beta,
            causes=[resume(r) for r in causes],
            aggravants=[resume(r) for r in aggravants],
            evenements=[e for r in causes for e in r.evenements],
            shap=top,
            trace=trace,
            backend=ev.backend,
            genere_le=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def _beta(self, ev) -> float:
        return ev.beta if ev.beta is not None else self.donnees.beta


def _connexion_neo4j():
    """Essaie de se connecter à Neo4j (.env) ; renvoie (driver, database) ou (None, None)."""
    try:
        from knowledge_graph.import_graph import Neo4jConfig, get_driver

        cfg = Neo4jConfig.from_env()
        return get_driver(cfg), cfg.database
    except Exception:
        return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent explicatif des chutes d'AAPL (sans LLM)")
    parser.add_argument("--date", help="date de la séance à expliquer (AAAA-MM-JJ)")
    parser.add_argument("--toutes", action="store_true", help="expliquer toutes les chutes détectées")
    parser.add_argument("--csv", action="store_true", help="ne pas utiliser Neo4j")
    parser.add_argument("--ecrire-graphe", action="store_true", help="enregistrer Event/Explanation dans Neo4j")
    parser.add_argument("--trace", action="store_true", help="afficher la trace complète (JSON)")
    args = parser.parse_args()

    driver, database = (None, None) if args.csv else _connexion_neo4j()
    agent = AgentExplicatif(driver, database or "neo4j")
    print(f"Source des faits : {'Neo4j (Cypher)' if driver else 'fichiers CSV'}")
    try:
        if args.toutes:
            chutes = agent.detecter()
            explications = [agent.expliquer(d) for d in chutes["Date"]]
            config.OUTPUT_JSON.write_text(
                json.dumps(
                    {
                        "detection": chutes.to_dict("records"),
                        "explications": [e.to_dict() for e in explications],
                    },
                    ensure_ascii=False,
                    indent=1,
                    default=str,
                ),
                encoding="utf-8",
            )
            print(f"{len(explications)} chutes expliquées -> {config.OUTPUT_JSON}")
            if args.ecrire_graphe and driver:
                from src.explainer.graph_writer import ecrire_explications

                n = ecrire_explications(driver, database, explications)
                print(f"{n} nœuds Explanation écrits dans Neo4j")
        elif args.date:
            e = agent.expliquer(args.date)
            print(e.texte)
            if args.trace:
                print(json.dumps(e.trace, ensure_ascii=False, indent=1, default=str))
        else:
            print(agent.detecter().to_string())
    finally:
        if driver:
            driver.close()


if __name__ == "__main__":
    main()
