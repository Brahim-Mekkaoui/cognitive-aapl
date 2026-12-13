"""Vue 5 du tableau de bord : « Pourquoi ? » (agent explicatif, sans LLM).

Affiche l'explication d'une chute, puis le raisonnement étape par étape :
quelles données, quelle règle, quel poids. Toute la logique est dans src/explainer/ :
cette vue ne fait qu'afficher.
"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.explainer.agent import AgentExplicatif


@st.cache_resource
def _agent(_driver, database: str | None, use_graph: bool) -> AgentExplicatif:
    return AgentExplicatif(_driver if use_graph else None, database or "neo4j")


@st.cache_data(ttl=3600)
def _chutes(_agent_obj: AgentExplicatif, cle: str) -> pd.DataFrame:
    return _agent_obj.detecter()


def _fmt_pct(x) -> str:
    return "n.d." if x is None or pd.isna(x) else f"{100 * x:+.2f} %".replace(".", ",")


def render_why_view(neo_driver, neo_db) -> None:
    st.header("Pourquoi AAPL a-t-elle chuté ? — Agent explicatif")
    st.caption(
        "Agent sans LLM (Large Language Model) : 1. détecter la chute · 2. collecter les faits dans le graphe (Cypher) · "
        "3. mesurer le poids des causes (bêta et SHAP) · 4. appliquer les règles déclarées dans l'ontologie · "
        "5. rédiger à partir de phrases types. Chaque conclusion est reliée à ses données."
    )

    use_graph = False
    if neo_driver is not None:
        use_graph = st.toggle("Lire les faits dans Neo4j (Cypher)", value=True, key="why_use_graph")
    else:
        st.info(
            "Neo4j est hors ligne : les faits sont lus dans les fichiers CSV (mêmes valeurs, vérifié par les tests).",
            icon=":material/cloud_off:",
        )

    try:
        agent = _agent(neo_driver, neo_db, use_graph)
        chutes = _chutes(agent, "neo4j" if use_graph else "csv")
    except FileNotFoundError as exc:
        st.error(f"Fichier manquant pour l'agent : {exc}", title="Agent indisponible")
        return

    # ---------------- Étape 1 : choix de la séance ----------------
    with st.container(border=True):
        st.subheader("1. Détecter : les chutes anormales", anchor=False)
        st.caption(
            f"{len(chutes)} séances retenues : rendement inférieur ou égal à -3 % (seuil de la requête R3) "
            "ou perte supérieure à la VaR (Value at Risk) à 95 % prévue la veille par Monte Carlo."
        )
        options = chutes["Date"].tolist()
        defaut = options.index("2025-04-03") if "2025-04-03" in options else 0
        date = st.selectbox(
            "Séance à expliquer",
            options,
            index=defaut,
            format_func=lambda d: f"{d}  ({_fmt_pct(chutes.loc[chutes['Date'] == d, 'Return'].iloc[0])}) — "
            + chutes.loc[chutes["Date"] == d, "raisons"].iloc[0],
            key="why_date",
        )
        with st.expander("Voir toutes les chutes détectées"):
            vue = chutes[["Date", "Return", "VaR95_prevue", "raisons"]].copy()
            vue["Return"] = vue["Return"].map(_fmt_pct)
            vue["VaR95_prevue"] = vue["VaR95_prevue"].map(lambda v: "—" if pd.isna(v) else f"{100 * v:.2f} %")
            st.dataframe(vue, hide_index=True, alt="Liste des chutes détectées")

    try:
        e = agent.expliquer(date)
    except ValueError as exc:
        if not use_graph:
            st.error(f"L'agent n'a pas pu expliquer le {date} : {exc}", title="Erreur de l'agent")
            return
        # Graphe incomplet (import partiel ou ancien) : mêmes faits lus dans les CSV.
        st.warning(f"{exc} : les faits de cette séance sont lus dans les fichiers CSV.", icon=":material/sync_problem:")
        e = _agent(None, neo_db, False).expliquer(date)
    except Exception as exc:  # message clair plutôt qu'une trace Python
        st.error(f"L'agent n'a pas pu expliquer le {date} : {exc}", title="Erreur de l'agent")
        return

    # ---------------- Résultat ----------------
    with st.container(border=True):
        couleur = {"forte": "green", "moyenne": "orange", "faible": "gray", "insuffisante": "gray"}[e.niveau_preuve]
        st.badge(f"Niveau de preuve : {e.niveau_preuve}", color=couleur)
        st.markdown(f"#### {e.sections['resume']}")
        if e.sections.get("decomposition"):
            st.markdown(e.sections["decomposition"])
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**Causes identifiées**")
            for i, p in enumerate(e.sections["causes"], 1):
                st.markdown(f"{i}. {p}")
            if e.sections["aggravants"]:
                st.markdown("**Facteurs aggravants**")
                for p in e.sections["aggravants"]:
                    st.markdown(f"- {p}")
            if e.sections["modele"]:
                st.markdown("**Ce que le modèle avait prévu**")
                for p in e.sections["modele"]:
                    st.markdown(f"- {p}")
            st.caption(e.sections["niveau_preuve"])
        with c2:
            if e.poids_marche is not None:
                parts = pd.DataFrame(
                    {"Part": ["Marché", "Propre à Apple"], "Poids": [e.poids_marche, e.poids_specifique]}
                )
                chart = (
                    alt.Chart(parts)
                    .mark_bar()
                    .encode(
                        x=alt.X("Poids:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("Part:N", title=None, axis=alt.Axis(labelLimit=200)),
                        color=alt.Color("Part:N", legend=None, scale=alt.Scale(range=["#2563eb", "#dc2626"])),
                        tooltip=["Part", alt.Tooltip("Poids:Q", format=".0%")],
                    )
                    .properties(height=150, title="Poids des deux familles de causes")
                )
                st.altair_chart(chart, use_container_width=True)
            st.download_button(
                "Télécharger la trace (JSON)",
                data=json.dumps(e.to_dict(), ensure_ascii=False, indent=1, default=str),
                file_name=f"explication_{e.date}.json",
                mime="application/json",
                icon=":material/download:",
            )

    # ---------------- Raisonnement étape par étape ----------------
    st.subheader("Le raisonnement, étape par étape", anchor=False)
    t2, t3, t4, t5 = st.tabs(["2. Faits collectés", "3. Poids des causes", "4. Règles", "5. Rédaction"])
    etapes = {t["etape"][0]: t for t in e.trace}

    with t2:
        s2 = etapes["2"]
        st.caption(s2["description"])
        st.dataframe(
            pd.DataFrame(s2["faits"]).rename(
                columns={"fait": "Fait", "libelle": "Signification", "moment": "Connu", "valeur": "Valeur", "source": "Source exacte"}
            ),
            hide_index=True,
            alt="Faits collectés et leur source",
        )
        st.markdown("**Événements datés reliés à la séance (relation AFFECTS)**")
        if s2["evenements"]:
            st.dataframe(pd.DataFrame(s2["evenements"]), hide_index=True, alt="Événements reliés")
        else:
            st.caption("Aucun. Pour en ajouter un : une ligne dans data/events_calendar.csv, puis relancer l'import du graphe.")
        if s2["requetes"]:
            st.markdown("**Requêtes Cypher exécutées**")
            for q in s2["requetes"]:
                with st.expander(q["nom"]):
                    st.code(q["cypher"], language="cypher")
                    st.caption(f"Paramètres : {q['parametres']}")

    with t3:
        s3 = etapes["3"]
        st.caption(s3["description"])
        a, b, c = st.columns(3)
        a.metric("Bêta d'Apple (train)", f"{s3['beta']:.2f}".replace(".", ","))
        a.caption("Quand le S&P 500 bouge de 1 %, Apple bouge en moyenne de bêta %.")
        b.metric("Part marché", "n.d." if s3["poids_marche"] is None else f"{100 * s3['poids_marche']:.0f} %")
        c.metric("Part propre à Apple", "n.d." if s3["poids_specifique"] is None else f"{100 * s3['poids_specifique']:.0f} %")
        if s3["shap_contributions"]:
            st.markdown(
                f"**SHAP du modèle de risque Ridge_Vol** (prévision faite le {s3['shap_date_prevision']}) : "
                f"valeur de base {_fmt_pct(s3['shap_valeur_de_base']).lstrip('+')} + somme des contributions = "
                f"prévision {_fmt_pct(s3['shap_prediction']).lstrip('+')}."
            )
            shap_df = pd.DataFrame(s3["shap_contributions"][:10])
            shap_df["Contribution (pt de %)"] = 100 * shap_df["shap"]
            chart = (
                alt.Chart(shap_df)
                .mark_bar()
                .encode(
                    x=alt.X("Contribution (pt de %):Q"),
                    y=alt.Y("libelle:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
                    color=alt.condition("datum.shap > 0", alt.value("#dc2626"), alt.value("#2563eb")),
                    tooltip=["variable", "valeur", alt.Tooltip("Contribution (pt de %):Q", format=".3f")],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, use_container_width=True)
            st.caption("Rouge : la variable a fait monter le risque prévu. Bleu : elle l'a fait baisser.")

    with t4:
        s4 = etapes["4"]
        st.caption(s4["description"])
        regles = pd.DataFrame(
            [
                {
                    "Déclenchée": "✅" if r["declenchee"] else "—",
                    "Règle": r["id"],
                    "Nom": r["nom"],
                    "Famille": r["famille"],
                    "Condition": r["condition"],
                    "Valeur observée": " ; ".join(d["valeur_observee"] for d in r["details"]),
                }
                for r in s4["regles"]
            ]
        ).sort_values("Déclenchée", ascending=False)
        st.dataframe(regles, hide_index=True, alt="Évaluation de chaque règle")
        for r in s4["regles"]:
            if r["declenchee"]:
                with st.expander(f"{r['id']} — {r['nom']}"):
                    st.markdown(f"**Pourquoi cette règle ?** {r['justification']}")
                    st.dataframe(pd.DataFrame(r["details"]), hide_index=True, alt=f"Conditions de {r['id']}")
        st.caption("Les règles se modifient dans config/explanation_rules.toml (voir le guide).")

    with t5:
        st.caption(etapes["5"]["description"])
        st.code(e.texte, language=None)
