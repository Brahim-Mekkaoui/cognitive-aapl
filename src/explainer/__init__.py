"""Agent explicatif (version simple, sans LLM).

Il répond à la question « Pourquoi AAPL a-t-elle chuté tel jour ? » en 5 étapes
traçables :

    1. detection.py    -> repérer les chutes anormales
    2. evidence.py     -> collecter les faits dans le graphe Neo4j (Cypher) ou, hors ligne, dans les CSV
    3. attribution.py  -> mesurer le poids des causes (part marché / part Apple) et lire SHAP
    4. rules.py        -> appliquer les règles déclarées (config/explanation_rules.toml, ontologie)
    5. narration.py    -> rédiger le texte à partir de phrases types

Le chef d'orchestre est agent.py. Le guide docs/Guide_Agent_Explicatif.md explique chaque étape.
"""
