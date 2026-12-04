# Financial Cognitive System — Analyse des marchés financiers, Prévision & XAI (`AAPL`)

Système cognitif modulaire combinant l'acquisition de données boursières réelles (Yahoo Finance : `AAPL` + contexte `SPY`, `QQQ`, `^VIX`, `MSFT`, `NVDA` & calendrier de résultats), une EDA économétrique rigoureuse, un benchmark multi-modèles (*Rendement vs Volatilité HAR/GARCH/ML*) avec tests statistiques (Diebold-Mariano, Block Bootstrap, Walk-Forward), l'interprétabilité XAI (SHAP & Permutation Importance), une ontologie OWL 2 alignée FIBO validée par SHACL, un graphe de connaissances Neo4j multi-entités et un tableau de bord Streamlit.

> **Version 5 (agent explicatif sans LLM)** : nouveau paquet `src/explainer/`. Pour chaque chute anormale (rendement ≤ −3 % ou VaR 95 % dépassée, 65 séances), l'agent collecte les faits dans le graphe Neo4j (4 requêtes Cypher, ou les CSV si Neo4j est arrêté), mesure le poids de chaque cause (décomposition bêta marché/Apple et SHAP exact du modèle de risque), applique 14 règles déclarées dans `config/explanation_rules.toml` et dans l'ontologie (classes `Event`, `Explanation`, `ExplanationRule`, règles SWRL), cite les événements datés et sourcés de `data/events_calendar.csv`, puis rédige le texte à partir de phrases types. Aucune phrase n'est générée par un LLM : chaque conclusion est traçable (donnée, règle, poids). Lancement : `python -m src.explainer.agent --date 2025-04-03 --trace`. Vue « Pourquoi ? » dans le tableau de bord. Guide complet : `docs/Guide_Agent_Explicatif.md` ; détail : `docs/CHANGELOG_v5.md`.
>
> **Version 4 (Monte Carlo)** : nouvelle couche `src/monte_carlo.py`. VaR (Value at Risk) et ES (Expected Shortfall) par simulation à partir de la volatilité prédite par Ridge_Vol (lois normale et de Student) avec backtest (Kupiec, Christoffersen, Acerbi-Székely), trajectoires de prix sur 10 séances, block bootstrap de l'écart Ridge_Vol vs baseline, intervalles de prédiction par bootstrap des résidus et stress tests. Lancement : `python -m src.monte_carlo` (résultats dans `models/monte_carlo_v4.json`, notebook `notebooks/03_Monte_Carlo.ipynb`, onglet « Monte Carlo » du tableau de bord). Détail : `docs/Ameliorations_Monte_Carlo_v4.md`.
>
> **Version 3 (variables exogènes)** : ajout de 5 variables de contexte connues à la clôture de chaque séance : VIX (`VIX_Level`, `VIX_Change`), S&P 500 (`SPX_Return`) et calendrier des résultats d'Apple (`Days_To_Earnings`, `Earnings_Next_Session`). Leur apport est évalué en walk-forward par `python -m src.exogenous_evaluation` (résultats dans `models/exogenous_comparison_v3.json`). Détail : `docs/CHANGELOG_v3.md`.
>
> **Version 2 (allégée)** : 6 variables redondantes ou sans apport mesuré ont été retirées du dataset préparé (`Log_Return`, `Intraday_Return`, `Parkinson_Vol`, `Vol_Ratio_5_20`, `Momentum_5d`, `DayOfWeek`). Les modèles, l'ontologie et les notebooks ont été régénérés. Détail et justification : `docs/CHANGELOG_v2.md`.

---

## 1. Architecture et arborescence du projet

```text
projet-ml/
├── config/
│   └── explanation_rules.toml         # v5 : 14 règles explicatives (conditions, phrases, justifications)
├── data/
│   ├── stock_AAPL_1500.csv            # Données brutes réelles Yahoo Finance (1 525 séances)
│   ├── stock_AAPL_prepared.csv        # Données préparées & 21 indicateurs causaux (1 500 séances) — v2 allégée
│   ├── market_context_real.csv        # Contexte marché réel (SPY, QQQ, ^VIX, MSFT, NVDA)
│   ├── aapl_earnings_real.csv         # Calendrier historique des résultats trimestriels AAPL
│   ├── dataset_metadata.json          # Provenance, devise, période, empreinte SHA-256
│   ├── data_quality_report.json       # Audit qualité OHLCV & quantiles de volatilité
│   ├── events_calendar.csv            # v5 : événements datés et sourcés (Fed, tarifs, Apple…)
│   └── eda_report.json                # ADF, Ljung-Box, Jarque-Bera, VaR/CVaR, outliers vérifiés
├── notebooks/
│   ├── 01_Data_Preparation.ipynb      # Phase 1 & 2 exécutées (EDA, stationnarité, outliers)
│   ├── 02_Predictive_Modeling.ipynb   # Phase 3 exécutée (Benchmark, WF, HAR/GARCH, XAI, coûts)
│   └── 03_Monte_Carlo.ipynb           # v4 : VaR/ES Monte Carlo, block bootstrap, stress tests
├── models/
│   ├── *.pkl                          # Modèles sérialisés (OLS, Ridge, Lasso, ENet, RF, LGBM, Vol)
│   ├── model_artifacts_metadata.json  # Versions Python/libs & empreintes SHA-256 des modèles
│   ├── modeling_summary.json          # Métriques complètes, DM tests, CI 95%, WF, SHAP, backtest
│   ├── predictions_history.csv        # Prédictions datées (Validation + Test, rendement & vol)
│   ├── monte_carlo_v4.json            # v4 : backtest VaR/ES, bootstrap, intervalles, stress tests
│   ├── monte_carlo_var_backtest.csv   # v4 : VaR/ES quotidiennes de chaque méthode (450 séances)
│   └── explanations.json              # v5 : explications des 65 chutes (texte + trace)
├── ontology/
│   ├── financial_ontology.owl         # Ontologie OWL 2 alignée FIBO (2 649 triplets RDF, v5)
│   ├── financial_shapes.ttl           # Contraintes formelles SHACL
│   └── ontology_validation_report.json# Rapport d'exécution pyshacl & vérification axiomatique
├── knowledge_graph/
│   ├── import_graph.py                # Importation Neo4j transactionnelle & idempotente (MERGE)
│   ├── cypher_queries.cypher          # 7 requêtes Cypher documentées (R1-R6 + R7 multi-entités)
│   ├── explanation_queries.cypher     # v5 : requêtes de l'agent explicatif
│   └── queries_service.py             # Service d'interrogation Neo4j partagé
├── dashboard/
│   ├── app.py                         # Application interactive Streamlit (5 vues)
│   └── why_view.py                    # v5 : vue « Pourquoi ? » de l'agent explicatif
├── src/
│   ├── data_acquisition.py            # Téléchargement réel Yahoo Finance (AAPL)
│   ├── market_context.py              # Téléchargement réel SPY/QQQ/^VIX/MSFT/NVDA & résultats
│   ├── data_preparation.py            # Audit OHLCV, indicateurs causaux & EDA économétrique
│   ├── modeling.py                    # Benchmark, Walk-Forward, HAR/GARCH, XAI & backtest
│   ├── exogenous_evaluation.py        # v3 : apport des variables exogènes
│   ├── monte_carlo.py                 # v4 : VaR/ES Monte Carlo, block bootstrap, stress tests
│   ├── explainer/                     # v5 : agent explicatif (detection, evidence, attribution, rules, narration, agent, graph_writer, ontology_extension)
│   ├── ontology_builder.py            # Construction OWL 2 + validation SHACL (pyshacl)
│   └── build_notebooks.py             # Génération reproductible des notebooks
├── tests/
│   ├── test_pipeline.py               # Tests unitaires (OHLCV, causalité, métriques, SHACL, Neo4j)
│   ├── test_dashboard.py              # Tests UI Streamlit (AppTest sur les 5 vues) & Cypher
│   ├── test_monte_carlo.py            # v4 : convergence MC, Kupiec/Christoffersen, bootstrap, absence de fuite
│   └── test_explainer.py              # v5 : règles, détection, SHAP exact, traçabilité, graphe = CSV
├── docs/
│   ├── Rapport_Final.md               # Rapport complet (12 sections, chiffres v5, figures et captures)
│   ├── Guide_Agent_Explicatif.md      # v5 : guide pas à pas de l'agent (comprendre, contribuer)
│   ├── Captures_Protege_Etapes.md     # v5 : étapes exactes pour les captures Protégé
│   ├── figures/ et captures/          # Figures du rapport, captures Neo4j et Streamlit
│   └── Presentation_Orale.md          # Notes de soutenance (le support final est Presentation_AAPL_v5.pptx)
├── docker-compose.yml                 # Stack reproductible Neo4j 5.26 + Streamlit
├── Dockerfile                         # Image applicative Python 3.11
├── .env.example                       # Modèle de configuration Neo4j (sans secret)
├── requirements.txt                   # Dépendances Python
└── README.md
```

---

## 2. Installation de l'environnement

Prérequis : **Python 3.11+** (nécessaire pour `tomllib`, qui lit les règles de l'agent) et, pour la partie graphe en direct, **Docker** (recommandé) ou **Neo4j Community Edition** + **Protégé** (visualisation OWL).

```powershell
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
pip install -r requirements.txt
```

---

## 3. Exécution complète du pipeline (de bout en bout)

```powershell
# Phase 0 : Acquisition des données réelles AAPL + contexte marché (SPY/QQQ/^VIX/MSFT/NVDA)
python -m src.data_acquisition
python -m src.market_context

# Phase 1 & 2 : Nettoyage OHLCV, indicateurs causaux & EDA économétrique
python -m src.data_preparation

# Phase 3 : Benchmark multi-modèles, Walk-Forward, HAR/GARCH, SHAP & Backtest
python -m src.modeling
python -m src.exogenous_evaluation   # v3 : apport des variables exogènes (walk-forward v2 vs v3)
python -m src.monte_carlo            # v4 : VaR/ES Monte Carlo, block bootstrap, stress tests (~20 s)

# Phase 4 : Ontologie OWL 2 + validation formelle SHACL
python -m src.ontology_builder

# Phase 5 : Regénérer et exécuter les notebooks
python -m src.build_notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/01_Data_Preparation.ipynb notebooks/02_Predictive_Modeling.ipynb notebooks/03_Monte_Carlo.ipynb

# Phase 6 (v5) : agent explicatif
python -m src.explainer.agent --toutes              # explique les 65 chutes -> models/explanations.json
python -m src.explainer.agent --date 2025-04-03 --trace   # une chute, avec la trace complète
python -m src.explainer.agent --toutes --ecrire-graphe    # écrit Event/Explanation dans Neo4j

# Exécution de la suite de tests automatisés
pytest -v
```

---

## 4. Configuration et peuplement de Neo4j (Docker ou local)

**Sécurité :** aucun identifiant ou mot de passe n'est inscrit dans le code source.

### Option A — Via Docker Compose (recommandé)
```powershell
Copy-Item .env.example .env
# Éditez .env pour définir NEO4J_PASSWORD
docker compose up -d neo4j
python -m knowledge_graph.import_graph   # importe aussi la couche explicative v5
```

### Option B — Neo4j Community Edition local
1. Copiez `.env.example` vers `.env` et renseignez `NEO4J_PASSWORD`.
2. Initialisez le mot de passe lors de la première installation avec `neo4j-admin dbms set-initial-password "<VOTRE_MOT_DE_PASSE>"` puis lancez `neo4j console`.
3. Peuplez le graphe de façon transactionnelle et idempotente :
   ```powershell
   python -m knowledge_graph.import_graph
   ```
4. Ouvrez Neo4j Browser (`http://localhost:7474`) pour exécuter les requêtes de `knowledge_graph/cypher_queries.cypher`.

---

## 5. Lancement du tableau de bord Streamlit

```powershell
streamlit run dashboard/app.py
```

L'application expose 5 vues interactives :
1. **Tableau de bord financier** : KPIs, cours/volumes, EDA économétrique (ADF, Ljung-Box, Jarque-Bera) et audit des 17 outliers vérifiés.
2. **Analyse des indicateurs** : `SMA_7`, `SMA_20`, `RSI_14` (seuils 30/70), estimateurs `Volatility_20` / `GarmanKlass_Vol`, ratios stationnaires.
3. **Résultats prédictifs** : Ablation `Base-7` vs `Stationnaire`, Walk-Forward, Bootstrap IC 95%, contraste **Rendement vs Volatilité (HAR / GARCH / Ridge_Vol / LightGBM_Vol)**, XAI SHAP & backtest avec coûts (`0 / 5 / 10 bps`).
4. **Graphe de connaissances** : validation OWL/SHACL, table de mapping OWL↔Neo4j, schéma multi-entités ECharts et exécution des 7 requêtes Cypher (`R1`–`R7`).
5. **Pourquoi ? (agent explicatif)** : choix d'une chute détectée, explication rédigée avec niveau de confiance, part marché/Apple, faits collectés (avec la requête source), poids SHAP, règles déclenchées et téléchargement JSON de la trace. Fonctionne avec Neo4j ou en mode CSV.
