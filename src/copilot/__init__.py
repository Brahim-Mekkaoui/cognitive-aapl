"""Copilot AAPL : chatbot ancré sur les résultats du projet (LLM Groq + outils).

Principe : le LLM (Large Language Model) ne connaît aucun chiffre. Il appelle des
outils Python qui lisent les fichiers de résultats du projet (data/, models/, docs/),
puis rédige sa réponse. Chaque nombre de la réponse est ensuite vérifié contre les
valeurs renvoyées par les outils : un nombre introuvable est signalé.

Modules :
- sources.py      : où sont les fichiers de résultats et comment les lire
- facts.py        : catalogue des faits chiffrés (chemin -> valeur -> fichier source)
- tools.py        : les outils appelables par le LLM (schémas JSON + implémentations)
- verification.py : contrôle « aucun chiffre inventé »
- groq_client.py  : appel HTTP de l'API Groq (compatible OpenAI)
- agent.py        : boucle question -> appels d'outils -> réponse vérifiée
"""

from src.copilot.agent import CopilotAgent, CopilotAnswer

__all__ = ["CopilotAgent", "CopilotAnswer"]
