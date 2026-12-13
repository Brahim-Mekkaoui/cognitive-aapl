"""Copilot en ligne de commande.

python -m src.copilot "Pourquoi AAPL a chuté le 2025-04-03 ?"   (une question)
python -m src.copilot                                           (conversation interactive)
"""

from __future__ import annotations

import sys

from src.copilot.agent import CopilotAgent


def _print(ans) -> None:
    for i, st in enumerate(ans.etapes, 1):
        print(f"  [{i}] {st.outil}({st.arguments})")
    print()
    print(ans.texte)
    v = ans.verification
    print()
    if ans.mode == "hors_ligne":
        print(f"(mode hors ligne{' : ' + ans.erreur if ans.erreur else ''})")
    elif v.ok:
        print(f"✓ {v.total} chiffre(s) cité(s), tous retrouvés dans les résultats des outils.")
    else:
        print(f"⚠ Chiffres non vérifiés : {', '.join(v.non_verifies)}")


def main() -> None:
    agent = CopilotAgent()
    if len(sys.argv) > 1:
        _print(agent.ask(" ".join(sys.argv[1:])))
        return
    print(f"Copilot AAPL ({agent.client.model if agent.client.configured else 'mode hors ligne'}). Ctrl+C pour quitter.")
    while True:
        try:
            q = input("\nVous > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            _print(agent.ask(q))


if __name__ == "__main__":
    main()
