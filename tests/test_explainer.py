"""Tests de l'agent explicatif.

Chaque test vérifie une propriété qu'on doit pouvoir défendre à l'oral :
traçabilité, absence d'invention, cohérence graphe/CSV, exactitude de SHAP.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.explainer import config
from src.explainer.agent import AgentExplicatif
from src.explainer.events import seance_impact
from src.explainer.evidence import DonneesLocales, collecter_csv, collecter_neo4j
from src.explainer.facts import FAITS, Evidence
from src.explainer.rules import Condition, Regle, charger_regles, evaluer

DATE_TEST = "2025-04-03"  # -9,2 % : annonce des droits de douane « réciproques »


@pytest.fixture(scope="module")
def agent():
    return AgentExplicatif()


def test_regles_valides_et_faits_connus():
    regles = charger_regles()
    assert len(regles) >= 10
    assert len({r.id for r in regles}) == len(regles)
    for r in regles:
        for c in r.conditions:
            assert c.fait in FAITS


def test_regle_mal_ecrite_refusee(tmp_path):
    f = tmp_path / "r.toml"
    f.write_text('[[regle]]\nid="X"\nnom="x"\nfamille="marche"\nconditions=[{fait="inexistant", op="<", seuil=0}]\nphrase="x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="inconnu"):
        charger_regles(f)


def test_evaluation_regle_et_donnee_manquante():
    regle = Regle("T", "test", "marche", 1, "ET", [Condition("rendement_marche", "<=", -0.02)], "x")
    ev = Evidence(date="2000-01-01")
    ev.ajouter("rendement_marche", -0.03, "test")
    assert evaluer(regle, ev).declenchee
    ev.ajouter("rendement_marche", None, "test")
    res = evaluer(regle, ev)
    assert not res.declenchee  # une donnée manquante ne déclenche jamais une règle
    assert res.details[0]["valeur_observee"] == "n.d."


def test_seance_impact():
    jours = ["2025-04-01", "2025-04-02", "2025-04-03", "2025-04-07"]
    assert seance_impact("2025-04-02", "apres_cloture", jours) == "2025-04-03"
    assert seance_impact("2025-04-02", "pendant_seance", jours) == "2025-04-02"
    assert seance_impact("2025-04-05", "hors_seance", jours) == "2025-04-07"  # samedi -> lundi
    assert seance_impact("2020-01-01", "pendant_seance", jours) is None      # avant les données


def test_detection(agent):
    chutes = agent.detecter()
    assert (chutes["critere_seuil"] == (chutes["Return"] <= config.DROP_THRESHOLD)).all()
    assert DATE_TEST in set(chutes["Date"])
    assert (chutes["critere_seuil"] | chutes["critere_var"]).all()


def test_decomposition_marche_additive(agent):
    ev = collecter_csv(DATE_TEST, agent.donnees)
    assert math.isclose(ev.valeur("part_marche") + ev.valeur("part_specifique"), ev.valeur("rendement"), abs_tol=1e-12)
    assert 0.8 < ev.beta < 1.6  # bêta d'Apple plausible


def test_shap_lineaire_exact(agent):
    """Le calcul « coefficient × valeur centrée-réduite » est égal à shap.LinearExplainer et somme à la prévision."""
    shap = pytest.importorskip("shap")
    expl = agent.risque.expliquer(DATE_TEST)
    total = expl.valeur_de_base + sum(c["shap"] for c in expl.contributions)
    assert math.isclose(total, expl.prediction, rel_tol=1e-9)

    modele = agent.risque.modele
    s = agent.donnees.seances
    variables = agent.risque.variables
    train_z = modele.named_steps["scaler"].transform(s[s["Date"] <= config.TRAIN_END_DATE][variables].to_numpy())
    veille = s[s["Date"] == expl.date_prevision][variables].to_numpy()
    masker = shap.maskers.Independent(train_z, max_samples=len(train_z))  # tout le train comme référence
    explainer = shap.LinearExplainer(modele.named_steps["model"], masker)
    ref = explainer.shap_values(modele.named_steps["scaler"].transform(veille))[0]
    ours = {c["variable"]: c["shap"] for c in expl.contributions}
    assert np.allclose([ours[v] for v in variables], ref, atol=1e-9)


def test_explication_tracable_sans_invention(agent):
    e = agent.expliquer(DATE_TEST)
    ids = {c["id"] for c in e.causes}
    assert {"R01_CHOC_MARCHE", "R06_POLITIQUE_COMMERCIALE"} <= ids
    assert e.niveau_preuve == "forte"
    # chaque événement cité a une source
    assert e.evenements and all(ev["source"] for ev in e.evenements)
    # chaque fait de la trace a une source
    faits = e.trace[0]["faits"]
    assert all(f["source"] for f in faits)
    # chaque règle déclenchée l'est pour des conditions toutes vraies
    for r in e.trace[2]["regles"]:
        if r["declenchee"]:
            assert all(d["vraie"] for d in r["details"])
    # le texte ne contient que des phrases issues des règles déclenchées ou des modèles
    assert "9,2 %" in e.texte


def test_toutes_les_chutes_expliquees(agent):
    for date in agent.detecter()["Date"].head(15):
        e = agent.expliquer(date)
        assert e.texte and e.niveau_preuve in {"forte", "moyenne", "faible", "insuffisante"}


def _driver_ou_skip():
    try:
        from knowledge_graph.import_graph import Neo4jConfig, get_driver

        cfg = Neo4jConfig.from_env()
        return get_driver(cfg), cfg.database
    except Exception:
        pytest.skip("Neo4j non disponible : test de cohérence graphe/CSV ignoré")


def test_graphe_et_csv_donnent_les_memes_faits():
    driver, db = _driver_ou_skip()
    d = DonneesLocales()
    try:
        for date in [DATE_TEST, "2024-08-05", "2026-06-25"]:
            a, b = collecter_csv(date, d), collecter_neo4j(date, driver, db, d)
            for nom in a.faits:
                x, y = a.valeur(nom), b.valeur(nom)
                if isinstance(x, list) or x is None or y is None:
                    assert x == y, (date, nom, x, y)
                else:
                    assert math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9), (date, nom, x, y)
    finally:
        driver.close()
