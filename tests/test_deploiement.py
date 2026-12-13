"""Tests du déploiement public : secrets, modèle de secours, limite de questions par visiteur."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.copilot import groq_client as G
from src.copilot.settings import get_int, get_setting

APP_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"


class _Resp:
    def __init__(self, status: int, body: dict | None = None, headers: dict | None = None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}
        self.text = ""

    def json(self):
        return self._body


def test_reglage_lu_depuis_l_environnement(monkeypatch):
    monkeypatch.setenv("COPILOT_MAX_QUESTIONS", "7")
    assert get_int("COPILOT_MAX_QUESTIONS", 0) == 7
    monkeypatch.delenv("COPILOT_MAX_QUESTIONS")
    assert get_setting("REGLAGE_INEXISTANT_XYZ", "defaut") == "defaut"


def test_bascule_sur_le_modele_de_secours_si_quota_epuise(monkeypatch):
    appels = []

    def fake_post(url, json, headers, timeout):
        appels.append(json["model"])
        if json["model"] == G.DEFAULT_MODEL:
            return _Resp(429, {"error": {"message": "quota"}}, {"retry-after": "3600"})
        return _Resp(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(G.requests, "post", fake_post)
    client = G.GroqClient(api_key="cle-de-test", model=G.DEFAULT_MODEL)
    bascules = []
    client.on_fallback = lambda old, new: bascules.append((old, new))
    assert client.chat([{"role": "user", "content": "q"}])["content"] == "ok"
    assert client.last_model == G.FALLBACK_MODELS[0]
    assert bascules == [(G.DEFAULT_MODEL, G.FALLBACK_MODELS[0])]
    # Le modèle épuisé n'est plus retenté pendant la session.
    client.chat([{"role": "user", "content": "q"}])
    assert appels == [G.DEFAULT_MODEL, G.FALLBACK_MODELS[0], G.FALLBACK_MODELS[0]]


def test_quota_epuise_partout_leve_une_erreur_quota(monkeypatch):
    monkeypatch.setattr(G.requests, "post",
                        lambda *a, **k: _Resp(429, {"error": {"message": "quota"}}, {"retry-after": "3600"}))
    client = G.GroqClient(api_key="cle-de-test")
    try:
        client.chat([{"role": "user", "content": "q"}])
    except G.GroqError as exc:
        assert exc.quota
        assert "Quota Groq épuisé" in str(exc)
    else:
        raise AssertionError("GroqError attendue")


def test_limite_de_questions_par_visiteur_en_demo_publique(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.secrets["PUBLIC_DEMO"] = True
    at.secrets["COPILOT_MAX_QUESTIONS"] = 1
    at.secrets["GROQ_API_KEY"] = "cle-de-test"
    at.session_state["copilot_llm_count"] = 1  # ce visiteur a déjà utilisé sa question
    at.run()
    at.segmented_control(key="main_navigation").set_value("Copilot (chat IA)").run()
    assert not at.exception
    # Pas de bouton de mémoire persistante en démo publique.
    assert not [t for t in at.toggle if t.key == "copilot_memory"]
    at.chat_input(key="copilot_input").set_value("La VaR 95 % est-elle bien calibrée ?").run()
    assert not at.exception
    assert any("limite chaque visiteur à 1 questions" in i.value for i in at.info)


# --------------------------------------------------------------------------- Neo4j en ligne (Aura)
import pytest  # noqa: E402

from knowledge_graph.queries_service import (  # noqa: E402
    PREDEFINED_QUERIES,
    ReadOnlyQueryError,
    ensure_read_only,
    run_cypher_query,
)


@pytest.mark.parametrize("cypher", [
    "MATCH (n) DETACH DELETE n",
    "CREATE (:Hack)",
    "MATCH (c:Company) SET c.name = 'x'",
    "merge (n:X {id: 1})",
    "LOAD CSV FROM 'http://x' AS row RETURN row",
    "CALL dbms.security.createUser('a', 'b')",
    "CALL apoc.create.node(['X'], {})",
])
def test_requetes_d_ecriture_refusees(cypher):
    with pytest.raises(ReadOnlyQueryError):
        ensure_read_only(cypher)


def test_requetes_de_lecture_acceptees():
    for q in PREDEFINED_QUERIES:
        ensure_read_only(q.cypher)
    ensure_read_only("MATCH (e:MarketEvent) WHERE e.label = 'CREATE event' RETURN e // pas de SET ici")


def test_neo4j_lu_depuis_les_secrets_streamlit(monkeypatch):
    for var in ("NEO4J_URI", "NEO4J_USER", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("knowledge_graph.import_graph.load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr("src.copilot.settings._load_dotenv", lambda: None)
    fake = {"NEO4J_URI": "neo4j+s://abcd1234.databases.neo4j.io", "NEO4J_USERNAME": "abcd1234",
            "NEO4J_PASSWORD": "secret"}
    monkeypatch.setattr("src.copilot.settings._from_streamlit_secrets", fake.get)
    from knowledge_graph.import_graph import Neo4jConfig

    cfg = Neo4jConfig.from_env()
    assert (cfg.uri, cfg.user, cfg.password, cfg.database) == (fake["NEO4J_URI"], "abcd1234", "secret", "")


def test_transaction_en_lecture_bloque_l_ecriture_sur_neo4j():
    from neo4j.exceptions import Neo4jError

    from knowledge_graph.import_graph import open_neo4j

    try:
        driver, db = open_neo4j()
    except Exception:
        pytest.skip("Neo4j non disponible")
    try:
        assert run_cypher_query(driver, db, "MATCH (c:Company) RETURN count(c) AS n")[0]["n"] >= 1
        # Même si le contrôle des clauses était contourné, Neo4j refuse l'écriture en lecture seule.
        with driver.session(database=db) as session, pytest.raises(Neo4jError):
            session.execute_read(lambda tx: tx.run("CREATE (:IntrusionTest) RETURN 1").consume())
    finally:
        driver.close()
