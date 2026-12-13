"""Tests d'intégration de l'application Streamlit (AppTest) et du service Cypher."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from knowledge_graph.queries_service import PREDEFINED_QUERIES

APP_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"


def test_predefined_cypher_queries_count_and_non_empty():
    assert len(PREDEFINED_QUERIES) == 7  # 6 obligatoires + 1 extension multi-entités
    for q in PREDEFINED_QUERIES:
        assert q.title
        assert q.objective
        assert "MATCH" in q.cypher
        assert "RETURN" in q.cypher


def test_streamlit_all_views_render_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception

    views = [
        "Tableau de bord financier",
        "Analyse des indicateurs",
        "Résultats prédictifs",
        "Graphe de connaissances",
        "Pourquoi ? (agent explicatif)",
        "Copilot (chat IA)",
    ]
    for view_name in views:
        at.segmented_control(key="main_navigation").set_value(view_name).run()
        assert not at.exception, f"Exception dans la vue {view_name}: {at.exception}"
