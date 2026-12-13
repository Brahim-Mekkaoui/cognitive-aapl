"""Étape 5 : RÉDIGER l'explication à partir de phrases types (sans LLM).

Toutes les phrases viennent :
  * soit du champ `phrase` des règles déclenchées (config/explanation_rules.toml),
  * soit des modèles ci-dessous (MODELES).
Aucune phrase n'est inventée : chaque chiffre du texte est un fait collecté à l'étape 2
ou un poids calculé à l'étape 3.
"""

from __future__ import annotations

from src.explainer.attribution import ExplicationModele, PartsMarche
from src.explainer.facts import FAITS, Evidence, formater
from src.explainer.rules import ResultatRegle

MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]

MODELES = {
    "titre": "Le {date_longue}, Apple (AAPL) a perdu {rendement_abs}.",
    "decomposition": (
        "Environ {poids_marche} de la baisse s'explique par le marché (bêta {beta} × S&P 500 {rendement_marche} "
        "= {part_marche}) et {poids_specifique} est propre à Apple ({part_specifique})."
    ),
    "decomposition_marche_hausse": (
        "Le marché était stable ou en hausse ({rendement_marche}) : la baisse est entièrement propre à Apple ({part_specifique})."
    ),
    "aucune_cause": (
        "Aucune règle ne s'est déclenchée et aucun événement daté n'est relié à cette séance dans le graphe : "
        "la cause reste inconnue avec les données disponibles (piste : ajouter un événement dans data/events_calendar.csv)."
    ),
    "modele_var_depassee": (
        "Le modèle de risque n'avait pas anticipé une telle perte : la VaR à 95 % prévue la veille était de {var95_prevue}, "
        "la perte l'a dépassée."
    ),
    "modele_var_respectee": (
        "Le modèle de risque avait prévu une séance agitée : la VaR à 95 % prévue la veille était de {var95_prevue}, "
        "et la perte est restée dans cette limite."
    ),
    "modele_shap": (
        "La veille, le modèle Ridge_Vol prévoyait une amplitude de {prediction} (moyenne habituelle {base}). "
        "Variables qui ont le plus pesé (SHAP) : {top}."
    ),
    "niveau_preuve": "Niveau de preuve : {niveau} ({raison}).",
}


def date_longue(date: str) -> str:
    a, m, j = date.split("-")
    return f"{int(j)} {MOIS[int(m) - 1]} {a}"


def pct(x: float | None, signe: bool = True) -> str:
    if x is None:
        return "n.d."
    s = f"{100 * x:.1f}".replace(".", ",")
    return f"{'+' if signe and x >= 0 else ''}{s} %"


def faits_formates(ev: Evidence) -> dict[str, str]:
    return {nom: formater(nom, ev.valeur(nom)) for nom in FAITS}


def phrase_regle(res: ResultatRegle, ev: Evidence) -> str:
    valeurs = faits_formates(ev)
    valeurs["evenements"] = " ; ".join(f"« {e['titre']} » (source : {e['source']})" for e in res.evenements) or "n.d."
    return res.regle.phrase.format(**valeurs)


def texte_modele(expl: ExplicationModele | None, ev: Evidence, top_n: int) -> list[str]:
    phrases = []
    var95 = ev.valeur("var95_prevue")
    r = ev.valeur("rendement")
    if var95 is not None and r is not None:
        cle = "modele_var_depassee" if -r > var95 else "modele_var_respectee"
        phrases.append(MODELES[cle].format(var95_prevue=pct(var95, signe=False)))
    if expl is not None:
        top = ", ".join(
            f"{c['libelle']} ({'+' if c['shap'] >= 0 else '−'}{abs(100 * c['shap']):.2f} pt)".replace(".", ",")
            for c in expl.contributions[:top_n]
        )
        phrases.append(
            MODELES["modele_shap"].format(
                prediction=pct(expl.prediction, signe=False), base=pct(expl.valeur_de_base, signe=False), top=top
            )
        )
    return phrases


def rediger(
    ev: Evidence,
    parts: PartsMarche,
    causes: list[ResultatRegle],
    aggravants: list[ResultatRegle],
    expl: ExplicationModele | None,
    niveau_preuve: tuple[str, str],
    top_n: int,
) -> dict[str, object]:
    """Assemble le texte final, section par section (chaque section reste visible séparément)."""
    sections: dict[str, object] = {}
    sections["resume"] = MODELES["titre"].format(
        date_longue=date_longue(ev.date), rendement_abs=pct(abs(ev.valeur("rendement") or 0), signe=False)
    )
    if parts.poids_marche is None:
        sections["decomposition"] = ""
    elif (ev.valeur("rendement_marche") or 0) >= 0:
        sections["decomposition"] = MODELES["decomposition_marche_hausse"].format(
            rendement_marche=pct(ev.valeur("rendement_marche")), part_specifique=pct(parts.part_specifique)
        )
    else:
        sections["decomposition"] = MODELES["decomposition"].format(
            poids_marche=f"{100 * parts.poids_marche:.0f} %",
            poids_specifique=f"{100 * parts.poids_specifique:.0f} %",
            beta=f"{parts.beta:.2f}".replace(".", ","),
            rendement_marche=pct(ev.valeur("rendement_marche")),
            part_marche=pct(parts.part_marche),
            part_specifique=pct(parts.part_specifique),
        )
    sections["causes"] = [phrase_regle(c, ev) for c in causes] or [MODELES["aucune_cause"]]
    sections["aggravants"] = [phrase_regle(c, ev) for c in aggravants]
    sections["modele"] = texte_modele(expl, ev, top_n)
    sections["niveau_preuve"] = MODELES["niveau_preuve"].format(niveau=niveau_preuve[0], raison=niveau_preuve[1])

    lignes = [sections["resume"]]
    if sections["decomposition"]:
        lignes.append(sections["decomposition"])
    lignes.append("Causes identifiées :")
    lignes += [f"  {i}. {p}" for i, p in enumerate(sections["causes"], 1)]
    if sections["aggravants"]:
        lignes.append("Facteurs aggravants :")
        lignes += [f"  - {p}" for p in sections["aggravants"]]
    if sections["modele"]:
        lignes.append("Ce que le modèle avait prévu :")
        lignes += [f"  - {p}" for p in sections["modele"]]
    lignes.append(sections["niveau_preuve"])
    sections["texte"] = "\n".join(lignes)
    return sections
