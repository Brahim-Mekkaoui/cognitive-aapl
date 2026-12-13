"""Boucle du copilot : question -> appels d'outils -> réponse -> vérification des chiffres.

Le LLM (Groq) ne fait que : choisir les outils, lire leurs résultats, rédiger.
Les chiffres viennent des outils ; verification.py contrôle chaque nombre de la réponse.
Sans clé API (ou si Groq est injoignable), un mode hors ligne répond par simple
recherche dans les résultats, sans LLM.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.copilot import sources as S
from src.copilot.facts import FactStore
from src.copilot.groq_client import GroqClient, GroqError
from src.copilot.memory import MemoryStore
from src.copilot.tools import TOOL_SCHEMAS, ToolContext, run_tool
from src.copilot.verification import VerificationReport, numbers_from_tool_text, verify

MAX_TOOL_ROUNDS = 6
MAX_HISTORY_TURNS = 4
UNVERIFIED_MARK = " ⚠️(non vérifié)"


@dataclass
class ToolStep:
    outil: str
    arguments: dict
    resultat: str  # JSON tel que vu par le LLM


@dataclass
class CopilotAnswer:
    question: str
    texte: str
    etapes: list[ToolStep] = field(default_factory=list)
    verification: VerificationReport = field(default_factory=VerificationReport)
    sources: list[str] = field(default_factory=list)
    mode: str = "llm"            # "llm" ou "hors_ligne"
    modele: str | None = None
    corrige: bool = False        # une passe de correction a été nécessaire
    erreur: str | None = None


def _dataset_period(store: FactStore) -> str:
    try:
        q = store.data("qualite")
        return f"du {q['start_date']} au {q['end_date']}"
    except (KeyError, TypeError):
        try:
            m = store.data("jeu_de_donnees")
            return f"du {m['start_date']} au {m['end_date']}"
        except (KeyError, TypeError):
            return "(période inconnue)"


def _splits_text(store: FactStore) -> str:
    try:
        sp = store.data("modelisation")["splits"]
        return " ; ".join(f"{k} : {v['rows']} séances ({v['start_date']} → {v['end_date']})" for k, v in sp.items())
    except (KeyError, TypeError):
        return "inconnu"


def build_system_prompt(store: FactStore) -> str:
    catalogue = "\n".join(f"- {s.key} : {s.description}" for s in S.JSON_SOURCES if s.key in store.available)
    return f"""Tu es le Copilot du projet « Financial Cognitive System — AAPL » (Apple, données Yahoo Finance {_dataset_period(store)}).
Découpage chronologique (source models/modeling_summary.json › splits) : {_splits_text(store)}.
Tu réponds en français, comme un analyste quantitatif senior, UNIQUEMENT à partir des résultats du projet obtenus par tes outils.

RÈGLES ABSOLUES
1. Aucun chiffre de mémoire. Chaque nombre écrit doit apparaître dans un résultat d'outil de cette conversation. Pour une différence, un ratio ou une conversion, appelle l'outil calculer.
2. Si l'information n'est pas dans les résultats : écris « Cette information n'est pas dans les résultats du projet. » Ne devine jamais.
3. Étiquette chaque affirmation : [Mesuré] (valeur d'un outil), [Hypothèse] (ton interprétation), [Hors projet] (culture générale, sans aucun chiffre).
4. Prévision (« demain », « cours futur ») : appelle distribution_prochaine_seance ; cite la fourchette symétrique prix_bas – prix_haut (jamais un cours unique, jamais une fourchette seulement haussière) et rappelle que la direction du lendemain n'est pas prévisible selon le projet.
5. Décision (« acheter », « vendre ») : présente des scénarios et les résultats mesurés, sans ordre ferme, et termine par « Ceci n'est pas un conseil financier. »
6. « Pourquoi AAPL a chuté le … » : appelle chutes_aapl(date) (agent explicatif du projet) et explique ses causes.
7. Les données s'arrêtent à la fin de la période ci-dessus : aucune information en temps réel.
8. Unités : rmse, mae, r2, rendements sont en décimales (0,0166 = 1,66 %) ; les clés *_pct et directional_accuracy sont déjà en %.

MÉTHODE : appelle d'abord les outils nécessaires (plusieurs si besoin), puis rédige. Si un outil renvoie une erreur, corrige les arguments et rappelle-le : une erreur d'outil ne prouve pas qu'un résultat n'existe pas. Pour comparer deux modèles entre eux, utilise test_diebold_mariano (comparaison directe), pas leurs tests contre la baseline.

FORMAT DE RÉPONSE (Markdown)
**Réponse** : 2 à 3 phrases qui répondent directement.
Un tableau | Élément | Valeur | Source | où Source = « fichier › chemin » donné par l'outil (ou la phrase exacte du document).
**Analyse** : le raisonnement étape par étape (pourquoi, comparaison à la baseline, significativité).
**Limites** : ce qui est incertain ou absent des résultats.

SOURCES DISPONIBLES (paramètre source des outils)
{catalogue}
"""


def _sources_from_text(text: str) -> list[str]:
    found = re.findall(r'"source":\s*"([^"]+)"', text)
    return list(dict.fromkeys(found))


class CopilotAgent:
    def __init__(self, root: Path | None = None, client: GroqClient | None = None,
                 memory: MemoryStore | None = None, use_memory: bool = True,
                 neo4j_driver=None, neo4j_database: str = "neo4j"):
        self.root = Path(root) if root else S.ROOT
        self.store = FactStore(self.root)
        self.memory = memory if memory is not None else (MemoryStore() if use_memory else None)
        self.ctx = ToolContext(self.root, self.store, neo4j_driver, neo4j_database, self.memory)
        self.client = client if client is not None else GroqClient()
        self.history: list[dict] = []          # échanges précédents (questions + réponses finales)
        self.ledger: set[float] = set()        # nombres vus dans les résultats d'outils (toute la conversation)
        self.system_prompt = build_system_prompt(self.store)
        # Les chiffres du prompt système viennent eux aussi des fichiers (découpage des données).
        self.base_ledger = numbers_from_tool_text(_splits_text(self.store))

    # ------------------------------------------------------------------ API
    def reset(self) -> None:
        self.history.clear()
        self.ledger.clear()

    def ask(self, question: str, contexte: list[str] | None = None,
            on_step: Callable[[ToolStep], None] | None = None) -> CopilotAnswer:
        if not self.client.configured:
            return self.ask_offline(question, raison="Clé GROQ_API_KEY absente")
        try:
            ans = self._ask_llm(question, contexte or [], on_step)
        except GroqError as exc:
            ans = self.ask_offline(question, raison=str(exc))
            return ans
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": ans.texte}]
        self.history = self.history[-2 * MAX_HISTORY_TURNS:]
        if self.memory is not None and ans.verification.ok and ans.etapes:
            self.memory.add(question, ans.texte, ans.sources)
        return ans

    # ------------------------------------------------------------- LLM + outils
    def _run_tools(self, msg: dict, messages: list[dict], ans: CopilotAnswer, on_step) -> None:
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         "tool_calls": msg["tool_calls"]})
        for call in msg["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            text, _ = run_tool(self.ctx, name, args)
            self.ledger |= numbers_from_tool_text(text)
            step = ToolStep(name, args, text)
            ans.etapes.append(step)
            ans.sources.extend(s for s in _sources_from_text(text) if s not in ans.sources)
            if on_step:
                on_step(step)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})

    def _loop(self, messages: list[dict], ans: CopilotAnswer, on_step) -> str:
        for _ in range(MAX_TOOL_ROUNDS):
            msg = self.client.chat(messages, tools=TOOL_SCHEMAS)
            if msg.get("tool_calls"):
                self._run_tools(msg, messages, ans, on_step)
                continue
            return (msg.get("content") or "").strip()
        # Trop d'appels : on force une réponse sans outils.
        messages.append({"role": "user", "content": "Rédige maintenant ta réponse finale avec les résultats obtenus."})
        return (self.client.chat(messages).get("content") or "").strip()

    def _ask_llm(self, question: str, contexte: list[str], on_step) -> CopilotAnswer:
        ans = CopilotAnswer(question=question, texte="", modele=self.client.model)
        user = question if not contexte else f"{question}\n\n[Contexte sélectionné : {', '.join(contexte)}]"
        messages = [{"role": "system", "content": self.system_prompt}, *self.history,
                    {"role": "user", "content": user}]
        texte = self._loop(messages, ans, on_step)
        allowed = self.ledger | self.base_ledger | numbers_from_tool_text(question)
        rep = verify(texte, allowed)
        if not rep.ok:
            # Une passe de correction : le LLM doit sourcer ou retirer les nombres non vérifiés.
            ans.corrige = True
            messages += [
                {"role": "assistant", "content": texte},
                {"role": "user", "content": (
                    "Contrôle automatique : ces nombres ne figurent dans aucun résultat d'outil : "
                    f"{', '.join(rep.non_verifies)}. Appelle les outils nécessaires pour les obtenir, "
                    "ou retire-les. Réécris la réponse complète, au même format.")},
            ]
            texte = self._loop(messages, ans, on_step)
            allowed = self.ledger | self.base_ledger | numbers_from_tool_text(question)
            rep = verify(texte, allowed)
            for raw in sorted(set(rep.non_verifies), key=len, reverse=True):
                texte = re.sub(rf"(?<![\w.,]){re.escape(raw)}(?![\w]|[.,]\d)", raw + UNVERIFIED_MARK, texte)
        ans.texte, ans.verification = texte, rep
        return ans

    # ------------------------------------------------------------- hors ligne
    def ask_offline(self, question: str, raison: str = "") -> CopilotAnswer:
        """Sans LLM : sélection d'outils par mots-clés et restitution brute des résultats."""
        from src.copilot.offline import answer_offline

        ans = answer_offline(self.ctx, question)
        ans.erreur = raison or None
        for st in ans.etapes:
            self.ledger |= numbers_from_tool_text(st.resultat)
        ans.verification = verify(ans.texte, self.ledger | self.base_ledger | numbers_from_tool_text(question))
        return ans
