"""Tests du copilot : vérificateur de chiffres, outils, boucle LLM (client simulé), mode hors ligne.

Aucun appel réseau : le client Groq est remplacé par un faux client scripté.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.copilot.agent import CopilotAgent
from src.copilot.verification import numbers_from_answer, numbers_from_tool_text, verify

ROOT = Path(__file__).resolve().parent.parent
HAS_RESULTS = (ROOT / "models" / "modeling_summary.json").exists() and (ROOT / "data" / "stock_AAPL_prepared.csv").exists()
needs_results = pytest.mark.skipif(not HAS_RESULTS, reason="résultats du pipeline absents (data/, models/)")


# ----------------------------------------------------------------------------- vérificateur
def test_verifier_accepte_arrondis_et_pourcentages():
    ledger = numbers_from_tool_text('{"rmse": 0.0166386, "p_value": 0.793563, "rows": 1049, "VaR_95": {"exceptions": 20}}')
    rep = verify("RMSE 1,66 % (0,0166), p = 0,79, 1 049 séances, VaR 95 % : 20 exceptions.", ledger)
    assert rep.ok, rep.non_verifies


def test_verifier_bloque_un_chiffre_invente():
    ledger = numbers_from_tool_text('{"sharpe": 1.489}')
    rep = verify("Le Sharpe vaut 1,489 mais le R² atteint 12,7 %.", ledger)
    assert rep.non_verifies == ["12,7"]


def test_verifier_ignore_dates_identifiants_et_petits_entiers():
    cites = [n.texte for n in numbers_from_answer("Le 3 avril 2025 (2025-04-03), SMA_20, Ridge_Shrink_0.3, étape 2.")]
    assert cites == []


# ----------------------------------------------------------------------------- faux client Groq
class FakeClient:
    """Rejoue une suite de messages assistant (format OpenAI/Groq)."""

    model = "faux-modele"
    on_wait = None

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    @property
    def configured(self) -> bool:
        return True

    def chat(self, messages, tools=None, **_):
        self.calls.append(list(messages))
        return self.script.pop(0)


def _tool_call(name: str, args: dict, i: int = 0) -> dict:
    return {"content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                                           "function": {"name": name, "arguments": json.dumps(args)}}]}


@needs_results
def test_boucle_outils_puis_correction_du_chiffre_invente(tmp_path):
    script = [
        _tool_call("tableau_metriques", {"famille": "volatilite", "echantillon": "test"}),
        {"content": "Ridge_Vol atteint un R² de 9,42 % contre 55,5 % pour GARCH."},  # 55,5 inventé
        {"content": "**Réponse** : Ridge_Vol atteint un R² de 9,42 % contre -3,86 % pour GARCH_1_1."},
    ]
    client = FakeClient(script)
    agent = CopilotAgent(client=client, use_memory=False)
    ans = agent.ask("Ridge_Vol est-il meilleur que GARCH ?")
    assert ans.corrige
    assert ans.verification.ok, ans.verification.non_verifies
    assert ans.etapes[0].outil == "tableau_metriques"
    assert any("volatility_prediction" in s for s in ans.sources)
    # Le message de correction cite bien le nombre inventé.
    assert "55,5" in client.calls[-1][-1]["content"]


@needs_results
def test_chiffre_toujours_invente_est_marque(tmp_path):
    script = [
        _tool_call("backtest_var", {"niveau": 95}),
        {"content": "La VaR a 777 exceptions."},
        {"content": "La VaR a 777 exceptions, vraiment."},
    ]
    ans = CopilotAgent(client=FakeClient(script), use_memory=False).ask("VaR ?")
    assert not ans.verification.ok
    assert "⚠️" in ans.texte


@needs_results
def test_memoire_ne_garde_que_les_reponses_verifiees(tmp_path):
    from src.copilot.memory import MemoryStore

    mem = MemoryStore(tmp_path / "mem.json")
    script = [_tool_call("backtest_var", {"niveau": 95}),
              {"content": "Ridge_MC_Student : 15 exceptions pour 22,5 attendues."}]
    agent = CopilotAgent(client=FakeClient(script), memory=mem)
    assert agent.ask("Exceptions de la VaR 95 % ?").verification.ok
    assert mem.search("exceptions VaR")[0]["question"] == "Exceptions de la VaR 95 % ?"


# ----------------------------------------------------------------------------- outils
@needs_results
def test_outils_renvoient_les_valeurs_des_fichiers():
    from src.copilot.tools import run_tool

    agent = CopilotAgent(client=FakeClient([]), use_memory=False)
    summary = json.loads((ROOT / "models" / "modeling_summary.json").read_text(encoding="utf-8"))
    _, res = run_tool(agent.ctx, "lire_resultat", {"source": "modelisation", "chemin": "metrics.Ridge.test"})
    assert res["valeur"]["rmse"] == pytest.approx(summary["metrics"]["Ridge"]["test"]["rmse"], rel=1e-5)
    _, res = run_tool(agent.ctx, "lire_resultat", {"source": "modelisation", "chemin": "metrics.Ridge_Shrink_0.3.test"})
    assert "rmse" in res["valeur"]
    _, res = run_tool(agent.ctx, "requete_graphe", {"requete": "R9"})
    assert "erreur" in res  # seules les requêtes prédéfinies R1-R7 existent
    _, res = run_tool(agent.ctx, "calculer", {"expression": "__import__('os')"})
    assert "erreur" in res


@needs_results
@pytest.mark.parametrize("q", json.loads((ROOT / "tests" / "copilot_eval_questions.json").read_text(encoding="utf-8")),
                         ids=lambda q: q["id"])
def test_banc_essai_les_reponses_attendues_sont_dans_les_outils(q):
    """Chaque valeur attendue du banc d'essai est bien renvoyée par l'outil prévu."""
    from src.copilot.tools import run_tool

    if not q["outil_attendu"]:
        return
    agent = CopilotAgent(client=FakeClient([]), use_memory=False)
    text, res = run_tool(agent.ctx, q["outil_attendu"], q["arguments"])
    assert "erreur" not in res, res
    ledger = numbers_from_tool_text(text)
    for v in q["valeurs_attendues"]:
        assert any(abs(abs(v) - x) < 1e-5 for x in ledger), (v, text[:300])
    for m in ([] if q["piege"] else q["marqueurs_attendus"]):
        assert any(alt in text for alt in m.split("|"))


@needs_results
def test_mode_hors_ligne_sans_cle():
    class NoKey(FakeClient):
        @property
        def configured(self):
            return False

    ans = CopilotAgent(client=NoKey([]), use_memory=False).ask("Pourquoi AAPL a chuté le 2025-04-03 ?")
    assert ans.mode == "hors_ligne"
    assert ans.etapes[0].outil == "chutes_aapl"
    assert "explications" in ans.texte


@needs_results
def test_rapports_a_gabarit_fixe():
    from src.copilot.reports import REPORT_TYPES, generer_rapport

    agent = CopilotAgent(client=FakeClient([]), use_memory=False)
    for t in REPORT_TYPES:
        md = generer_rapport(agent.ctx, t)
        assert "pas un conseil d'investissement" in md


def test_client_groq_relance_apres_sortie_mal_formee(monkeypatch):
    """HTTP 400 « Parsing failed » (appel d'outil mal formé) : relance automatique."""
    from src.copilot import groq_client

    class Resp:
        def __init__(self, code, body):
            self.status_code, self._body, self.headers, self.text = code, body, {}, ""

        def json(self):
            return self._body

    responses = [
        Resp(400, {"error": {"message": "Parsing failed. The model generated output that could not be parsed.",
                             "failed_generation": "..."}}),
        Resp(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}),
    ]
    sent = []
    monkeypatch.setattr(groq_client.requests, "post", lambda url, json, **kw: sent.append(dict(json)) or responses.pop(0))
    msg = groq_client.GroqClient(api_key="test").chat([{"role": "user", "content": "x"}])
    assert msg["content"] == "ok"
    assert sent[1]["temperature"] > sent[0]["temperature"]


@needs_results
def test_prevision_fourchette_symetrique():
    from src.copilot.tools import run_tool

    agent = CopilotAgent(client=FakeClient([]), use_memory=False)
    _, res = run_tool(agent.ctx, "distribution_prochaine_seance", {})
    f = res["fourchette_prix_prochaine_seance"]
    assert f["prix_bas"] < f["prix_depart"] < f["prix_haut"]
    assert abs((f["prix_haut"] - f["prix_depart"]) - (f["prix_depart"] - f["prix_bas"])) < 1e-2


@needs_results
def test_diebold_mariano_accepte_les_noms_sans_prefixe_vol():
    from src.copilot.tools import run_tool

    agent = CopilotAgent(client=FakeClient([]), use_memory=False)
    _, res = run_tool(agent.ctx, "test_diebold_mariano", {"modele_a": "Ridge_Vol", "modele_b": "GARCH_1_1", "cible": "volatilite"})
    assert res["modele_a"] == "Vol_Ridge_Vol" and res["modele_b"] == "Vol_GARCH_1_1"
    assert res["nombre_seances"] == 450
