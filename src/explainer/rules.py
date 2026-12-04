"""Étape 4 : RAISONNER avec des règles déclarées.

Les règles sont écrites dans config/explanation_rules.toml (pas dans le code) et
exportées dans l'ontologie (classe ExplanationRule + règles SWRL) par
ontology_extension.py. Ce module les lit et les évalue sur les faits collectés.

Une règle est « déclenchée » si ses conditions sont vraies (ET : toutes, OU : au moins une).
Pour chaque condition on garde : le fait, sa valeur, l'opérateur, le seuil et le résultat.
C'est cette trace qui permet de dire « la règle R01 s'est déclenchée PARCE QUE
rendement_marche = -4,9 % <= -2 % ».
"""

from __future__ import annotations

import operator
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from src.explainer import config
from src.explainer.facts import FAITS, Evidence, formater

OPERATEURS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "contient": lambda liste, x: x in (liste or []),
}
FAMILLES = ("marche", "specifique", "contexte")


@dataclass
class Condition:
    fait: str
    op: str
    seuil: object

    def texte(self) -> str:
        seuil = self.seuil if isinstance(self.seuil, str) else formater(self.fait, self.seuil)
        return f"{self.fait} {self.op} {seuil}"


@dataclass
class Regle:
    id: str
    nom: str
    famille: str
    priorite: int
    logique: str
    conditions: list[Condition]
    phrase: str
    justification: str = ""

    def condition_texte(self) -> str:
        lien = " ET " if self.logique == "ET" else " OU "
        return lien.join(c.texte() for c in self.conditions)


@dataclass
class ResultatRegle:
    regle: Regle
    declenchee: bool
    details: list[dict] = field(default_factory=list)  # une entrée par condition
    evenements: list[dict] = field(default_factory=list)


def charger_regles(chemin: Path = config.RULES_TOML) -> list[Regle]:
    """Lit et vérifie le fichier de règles (erreur claire si une règle est mal écrite)."""
    data = tomllib.loads(chemin.read_text(encoding="utf-8"))
    regles, ids = [], set()
    for brut in data.get("regle", []):
        rid = brut.get("id", "?")
        if rid in ids:
            raise ValueError(f"Règle {rid} : identifiant en double")
        ids.add(rid)
        if brut.get("famille") not in FAMILLES:
            raise ValueError(f"Règle {rid} : famille '{brut.get('famille')}' inconnue {FAMILLES}")
        if brut.get("logique", "ET") not in ("ET", "OU"):
            raise ValueError(f"Règle {rid} : logique doit valoir ET ou OU")
        conds = []
        for c in brut.get("conditions", []):
            if c["fait"] not in FAITS:
                raise ValueError(f"Règle {rid} : fait '{c['fait']}' inconnu (voir src/explainer/facts.py)")
            if c["op"] not in OPERATEURS:
                raise ValueError(f"Règle {rid} : opérateur '{c['op']}' inconnu {list(OPERATEURS)}")
            conds.append(Condition(c["fait"], c["op"], c["seuil"]))
        if not conds:
            raise ValueError(f"Règle {rid} : aucune condition")
        regles.append(
            Regle(
                id=rid,
                nom=brut["nom"],
                famille=brut["famille"],
                priorite=int(brut.get("priorite", 99)),
                logique=brut.get("logique", "ET"),
                conditions=conds,
                phrase=brut["phrase"],
                justification=brut.get("justification", ""),
            )
        )
    return regles


def evaluer(regle: Regle, ev: Evidence) -> ResultatRegle:
    """Évalue une règle sur les faits ; une donnée manquante rend la condition fausse."""
    details, resultats = [], []
    for c in regle.conditions:
        valeur = ev.valeur(c.fait)
        ok = False if valeur is None else bool(OPERATEURS[c.op](valeur, c.seuil))
        resultats.append(ok)
        details.append(
            {
                "condition": c.texte(),
                "valeur_observee": formater(c.fait, valeur),
                "source": ev.faits[c.fait].source if c.fait in ev.faits else "fait non collecté",
                "vraie": ok,
            }
        )
    declenchee = all(resultats) if regle.logique == "ET" else any(resultats)
    evenements = []
    if declenchee:
        cats = [c.seuil for c in regle.conditions if c.op == "contient"]
        evenements = [e for e in ev.evenements if e["categorie"] in cats]
    return ResultatRegle(regle, declenchee, details, evenements)


def appliquer(regles: list[Regle], ev: Evidence) -> list[ResultatRegle]:
    """Évalue toutes les règles ; renvoie la liste complète (déclenchées ou non) pour la trace."""
    return [evaluer(r, ev) for r in regles]
