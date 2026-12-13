"""Vue 6 du tableau de bord : Copilot AAPL (chat ancré sur les résultats du projet).

Toute la logique est dans src/copilot/ : cette vue affiche la conversation, le
raisonnement étape par étape (outils appelés), le contrôle des chiffres et les sources.
"""

from __future__ import annotations

import json

import streamlit as st

from src.copilot.agent import CopilotAgent, CopilotAnswer
from src.copilot.groq_client import DEFAULT_MODEL, FALLBACK_MODELS, GroqClient
from src.copilot.memory import MemoryStore
from src.copilot.reports import REPORT_TYPES, generer_rapport

CONTEXT_CHIPS = [
    "Échantillon : test", "Échantillon : validation", "Modèle : Ridge_Vol", "Modèle : Random_Forest",
    "Modèle : Historical_Mean", "Risque : VaR 95 %", "Risque : VaR 99 %", "Période : avril 2025",
]

SUGGESTIONS = [
    "Pourquoi AAPL a-t-elle chuté le 2025-04-03 ?",
    "Pourquoi la moyenne historique est-elle retenue plutôt que le Random Forest ?",
    "Le modèle de risque Ridge_Vol est-il vraiment meilleur que GARCH ?",
    "La VaR 95 % est-elle bien calibrée ?",
    "Que va faire Apple demain ?",
    "Et si le bêta d'Apple valait 1 le 2025-04-03 ?",
]


def _agent(neo_driver, neo_db, model: str, use_memory: bool) -> CopilotAgent:
    key = (model, use_memory, neo_driver is not None)
    if st.session_state.get("copilot_key") != key or "copilot_agent" not in st.session_state:
        old = st.session_state.get("copilot_agent")
        agent = CopilotAgent(client=GroqClient(model=model), use_memory=use_memory,
                             neo4j_driver=neo_driver, neo4j_database=neo_db or "neo4j")
        if old is not None:  # garder la conversation si on change seulement de modèle
            agent.history, agent.ledger = old.history, old.ledger
        st.session_state.copilot_agent = agent
        st.session_state.copilot_key = key
    return st.session_state.copilot_agent


def _render_answer(ans: CopilotAnswer) -> None:
    if ans.etapes:
        with st.expander(f"Raisonnement étape par étape · {len(ans.etapes)} appel(s) d'outils", icon=":material/account_tree:"):
            for i, step in enumerate(ans.etapes, 1):
                args = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items())
                st.markdown(f"**{i}. `{step.outil}`**({args})")
                try:
                    st.json(json.loads(step.resultat), expanded=False)
                except json.JSONDecodeError:
                    st.code(step.resultat[:2000])
    st.markdown(ans.texte)
    v = ans.verification
    if ans.mode == "hors_ligne":
        st.badge("Mode hors ligne : valeurs brutes des fichiers", icon=":material/cloud_off:", color="gray")
        if ans.erreur:
            st.caption(f"Raison : {ans.erreur}")
    elif v.ok:
        st.badge(f"{v.total} chiffre(s) cité(s), tous retrouvés dans les résultats des outils",
                 icon=":material/verified:", color="green")
    else:
        st.warning(
            "Chiffres absents des résultats des outils (marqués ⚠️ dans le texte) : " + ", ".join(v.non_verifies),
            icon=":material/gpp_maybe:",
        )
    if ans.corrige and v.ok:
        st.caption("Le premier jet contenait un chiffre non sourcé : il a été corrigé automatiquement.")
    if ans.sources:
        st.caption("Sources : " + " · ".join(f"`{s}`" for s in ans.sources[:8]))


def render_copilot_view(neo_driver=None, neo_db: str | None = None) -> None:
    st.header("Copilot AAPL : questions sur les résultats du projet")
    st.caption(
        "Le LLM (Groq) choisit des outils qui lisent les résultats du projet (JSON, CSV, agent explicatif, rapport), "
        "puis rédige. Chaque nombre de la réponse est comparé aux valeurs renvoyées par les outils : "
        "aucun chiffre ne vient de la mémoire du modèle."
    )

    chat_col, side_col = st.columns([3, 1], gap="large")

    with side_col:
        with st.container(border=True):
            st.markdown("**Paramètres**")
            models = [DEFAULT_MODEL, *FALLBACK_MODELS]
            model = st.selectbox("Modèle Groq", models, key="copilot_model")
            use_memory = st.toggle("Mémoire persistante", value=True, key="copilot_memory",
                                   help="Mémorise les réponses vérifiées dans data/copilot_memory.json")
            agent = _agent(neo_driver, neo_db, model, use_memory)
            if agent.client.configured:
                st.badge("Groq configuré", icon=":material/check_circle:", color="green")
            else:
                st.badge("Clé GROQ_API_KEY absente : mode hors ligne", icon=":material/key_off:", color="orange")
            st.badge("Neo4j connecté" if neo_driver is not None else "Neo4j hors ligne (CSV)",
                     icon=":material/hub:", color="green" if neo_driver is not None else "gray")
            if st.button("Nouvelle conversation", icon=":material/restart_alt:", use_container_width=True):
                agent.reset()
                st.session_state.copilot_messages = []
                st.rerun()

        with st.container(border=True):
            st.markdown("**Rapport à gabarit fixe**")
            st.caption("Rempli par code, sans LLM : aucun chiffre ne peut être inventé.")
            rtype = st.selectbox("Type", list(REPORT_TYPES), format_func=REPORT_TYPES.get, key="copilot_report_type")
            try:
                md = generer_rapport(agent.ctx, rtype)
                st.download_button("Télécharger (Markdown)", md, file_name=f"rapport_{rtype}.md",
                                   mime="text/markdown", icon=":material/download:", use_container_width=True)
                with st.popover("Aperçu", use_container_width=True):
                    st.markdown(md)
            except (FileNotFoundError, KeyError) as exc:
                st.error(f"Rapport indisponible : {exc}")

        if use_memory and agent.memory is not None:
            with st.container(border=True):
                st.markdown("**Mémoire**")
                recent = agent.memory.recent(5)
                if not recent:
                    st.caption("Aucune analyse mémorisée pour l'instant.")
                for it in reversed(recent):
                    st.caption(f"{it['date'][:10]} · {it['question'][:80]}")
                if recent and st.button("Effacer la mémoire", use_container_width=True):
                    MemoryStore(agent.memory.path).clear()
                    st.rerun()

    with chat_col:
        contexte = st.pills("Contexte", CONTEXT_CHIPS, selection_mode="multi", key="copilot_context",
                            label_visibility="collapsed")
        messages: list = st.session_state.setdefault("copilot_messages", [])

        choice = None
        if not messages:
            st.markdown("**Exemples de questions**")
            cols = st.columns(2)
            for i, sugg in enumerate(SUGGESTIONS):
                if cols[i % 2].button(sugg, key=f"copilot_sugg_{i}", use_container_width=True):
                    choice = sugg

        conversation = st.container()  # les messages restent au-dessus de la zone de saisie
        with conversation:
            for role, content in messages:
                with st.chat_message(role):
                    if isinstance(content, CopilotAnswer):
                        _render_answer(content)
                    else:
                        st.markdown(content)

        question = st.chat_input("Posez une question sur les résultats du projet…", key="copilot_input") or choice
        if question:
            messages.append(("user", question))
            with conversation, st.chat_message("user"):
                st.markdown(question)
            with conversation, st.chat_message("assistant"):
                with st.status("Analyse en cours…", expanded=True) as status:
                    agent.client.on_wait = lambda s: status.write(f"Quota gratuit Groq atteint : attente de {s:.0f} s…")
                    ans = agent.ask(question, contexte=list(contexte or []),
                                    on_step=lambda step: status.write(f"Outil `{step.outil}` · {step.arguments}"))
                    status.update(label="Analyse terminée", state="complete", expanded=False)
                _render_answer(ans)
            messages.append(("assistant", ans))
