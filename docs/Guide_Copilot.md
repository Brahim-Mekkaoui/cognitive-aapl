# Guide du Copilot AAPL (chat IA ancré sur les résultats)

Le Copilot est un assistant de conversation qui répond aux questions sur le projet uniquement à partir de ses résultats : métriques des modèles, backtests de VaR, explications des chutes, données de marché, rapport final. Il s'appuie sur l'agent explicatif existant (`src/explainer/`) pour les questions « pourquoi ? » et ajoute l'analyse, les calculs « et si ? », la mémoire et les rapports.

> Principe : le LLM (Large Language Model) ne connaît aucun chiffre. Il choisit des outils Python qui lisent les fichiers du projet, puis rédige. Un vérificateur compare ensuite chaque nombre de la réponse aux valeurs renvoyées par les outils.

## 1. Lancer le Copilot

1. Créez une clé gratuite sur [console.groq.com/keys](https://console.groq.com/keys).
2. Copiez `.env.example` vers `.env` (si ce n'est pas déjà fait) et renseignez :
   ```
   GROQ_API_KEY=gsk_...
   GROQ_MODEL=openai/gpt-oss-120b
   ```
3. Vérifiez que les résultats du pipeline existent (`data/` et `models/`, voir README § 3).
4. Lancez l'interface :
   ```powershell
   streamlit run dashboard/app.py      # vue « Copilot (chat IA) »
   ```
   ou le terminal :
   ```powershell
   python -m src.copilot "Pourquoi AAPL a-t-elle chuté le 2025-04-03 ?"
   python -m src.copilot                # conversation interactive
   ```

Sans clé (ou sans Internet), le Copilot passe en mode hors ligne : il choisit les outils par mots-clés et affiche les valeurs brutes des fichiers, sans LLM. La démo fonctionne donc toujours.

## 2. Ce que montre l'interface

| Élément | Rôle |
|---|---|
| Puces de contexte (« Échantillon : test », « Modèle : Ridge_Vol »…) | Précisent ce que l'assistant doit regarder |
| Raisonnement étape par étape | Liste des outils appelés, avec leurs arguments et leur résultat JSON |
| Réponse au format fixe | **Réponse** courte, tableau *Élément / Valeur / Source*, **Analyse**, **Limites** |
| Étiquettes | [Mesuré] valeur d'un outil · [Hypothèse] interprétation · [Hors projet] culture générale sans chiffre |
| Badge vert | Tous les chiffres cités ont été retrouvés dans les résultats des outils |
| Alerte orange | Chiffres non retrouvés, marqués ⚠️ dans le texte |
| Rapport à gabarit fixe | Fiche AAPL, modélisation, risque, « Pourquoi ? » : rempli par code, sans LLM, téléchargeable en Markdown |
| Mémoire | Les réponses **vérifiées** sont gardées dans `data/copilot_memory.json` et réutilisables (outil `memoire`) |

## 3. Architecture (`src/copilot/`)

```text
question ──► agent.py ──► Groq (choisit les outils)
                │
                ├─► tools.py ──► JSON/CSV du projet, agent explicatif, docs/*.md, Neo4j (R1–R7)
                │
                ├─► Groq rédige la réponse
                │
                └─► verification.py : chaque nombre est-il dans un résultat d'outil ?
                        non ► une passe de correction, puis marquage ⚠️
```

| Fichier | Rôle |
|---|---|
| `sources.py` | Liste des fichiers de résultats lus |
| `facts.py` | Aplatit les JSON en faits « chemin → valeur → fichier » et les cherche par mots-clés fr/en |
| `tools.py` | Les 15 outils (voir ci-dessous) |
| `verification.py` | Extraction des nombres (format français) et comparaison aux résultats d'outils |
| `groq_client.py` | Appel HTTP de Groq, attente automatique en cas de quota (HTTP 429) |
| `agent.py` | Boucle outils → réponse → vérification, historique de conversation |
| `memory.py` | Mémoire persistante (réponses vérifiées uniquement) |
| `offline.py` | Mode hors ligne sans LLM |
| `reports.py` | Rapports à gabarit fixe |
| `evaluate.py` | Banc d'essai de 30 questions |

Choix volontaires : une simple boucle d'appels d'outils (pas de LangGraph), une recherche par mots-clés (pas de base vectorielle), et seulement les 7 requêtes Cypher prédéfinies, en lecture seule (jamais de Cypher écrit par le LLM).

### Les outils

| Outil | Ce qu'il lit ou calcule |
|---|---|
| `rechercher_faits` | Recherche dans tous les JSON de résultats |
| `lire_resultat` | Une valeur précise par chemin (ex. `metrics.Ridge.test`) |
| `tableau_metriques` | Tableau par modèle : rendement, volatilité, direction, walk-forward, économique, DM, SHAP, stress tests |
| `backtest_var` | VaR/ES 95 % ou 99 % : exceptions, Kupiec, Christoffersen |
| `chutes_aapl` | Les 65 chutes et leur explication par l'agent explicatif |
| `donnees_marche` | Une séance ou des statistiques sur une période (`stock_AAPL_prepared.csv`) |
| `classement_seances` | Top volatilité, pires séances, RSI, VIX, chutes ≤ −3 % (équivalent CSV de R1 et R3) |
| `requete_graphe` | Requêtes Neo4j prédéfinies R1 à R7 |
| `predictions_modeles` | Prédictions et VaR prévues pour une date |
| `rechercher_documents` | Passages du rapport final et des guides |
| `test_diebold_mariano` | Recalcule le test DM en direct sur une fenêtre choisie (code affiché) |
| `scenario_beta` | « Et si ? » : décomposition marché / Apple avec un autre bêta |
| `distribution_prochaine_seance` | Fourchettes Monte Carlo et limite du projet sur la direction |
| `calculer` | Arithmétique exacte (différence, ratio, conversion) |
| `memoire` | Analyses vérifiées des conversations précédentes |

## 4. Garde-fous

1. **Prompt strict** : aucun chiffre de mémoire, « Cette information n'est pas dans les résultats du projet » sinon.
2. **Vérificateur de chiffres** : chaque nombre de la réponse doit correspondre (à l'arrondi affiché près, ou ×100 pour un pourcentage : 0.0204 ↔ 2,04 %) à une valeur renvoyée par un outil, à la question ou au découpage des données. Les dates, les identifiants (`SMA_20`, `VaR_95`) et les petits entiers de numérotation sont ignorés ; les seuils conventionnels (0,05, 95 %, 99 %, 252) sont admis.
3. **Correction automatique** : si un nombre n'est pas retrouvé, le LLM doit le sourcer ou le retirer ; sinon il reste marqué ⚠️.
4. **Prévision** : une fourchette (Monte Carlo), jamais un cours unique, avec le rappel que la direction du lendemain n'est pas prévisible selon le projet.
5. **Décision** : des scénarios et des résultats mesurés, sans ordre ferme, avec « Ceci n'est pas un conseil financier. »
6. **Données datées** : les données s'arrêtent au 27/11/2026 ; aucune information en temps réel.
7. **Température 0** et mémoire filtrée (seules les réponses vérifiées sont mémorisées).

Aucun système à base de LLM ne garantit zéro erreur : ces garde-fous rendent les erreurs rares et visibles, ce que mesure le banc d'essai.

## 5. Banc d'essai (30 questions dont 5 pièges)

Les questions et réponses attendues sont dans `tests/copilot_eval_questions.json` (pourquoi, analyse, faits, calculs, rapports, pièges).

```powershell
pytest tests/test_copilot.py -v                       # hors ligne : vérificateur, outils, boucle simulée
python -m src.copilot.evaluate --pause 8              # avec Groq : 30 questions
python -m src.copilot.evaluate --comparer-llm-seul    # compare au même LLM sans outils
```

Le résultat (`models/copilot_eval_results.json`) donne le tableau de soutenance : réponses correctes, réponses contenant un chiffre inventé, pièges bien traités, pour le Copilot et pour le LLM seul.

## 6. Limites

- **Quota gratuit Groq** : environ 8 000 jetons par minute pour `openai/gpt-oss-120b`. Une question qui appelle plusieurs outils peut dépasser ce quota : le Copilot attend alors le délai indiqué par Groq (message « Quota gratuit Groq atteint »). Si l'attente devient gênante, essayez un autre modèle dans le menu.
- Le vérificateur contrôle les chiffres, pas le sens des phrases : une interprétation peut rester discutable, d'où les étiquettes [Hypothèse].
- Une seule action (AAPL) est modélisée en détail.
