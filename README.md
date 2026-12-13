# Système cognitif d'analyse boursière : Apple (`AAPL`)

Projet de cours sur l'action Apple. On récupère six ans de cours (Yahoo Finance) avec le contexte de marché (S&P 500, Nasdaq-100, VIX, Microsoft, NVIDIA), on calcule les indicateurs, puis on teste ce qui est prévisible : le rendement du lendemain ne l'est pas, son amplitude l'est en partie. Les résultats sont rangés dans une ontologie OWL et un graphe Neo4j, consultables dans un tableau de bord Streamlit, et un agent à base de règles explique les fortes baisses en citant ses sources.

## Outils et technologies

<div align="center">

**Langage & environnement**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-nbconvert_%E2%89%A57.0-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

**Données & calcul**

![pandas](https://img.shields.io/badge/pandas-3.0.5-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5.3-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18.1-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-1.8.0-6001D2?style=for-the-badge&logo=yahoo&logoColor=white)

**Modélisation & XAI**

![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-2E7D32?style=for-the-badge)
![statsmodels](https://img.shields.io/badge/statsmodels-0.15.0-4051B5?style=for-the-badge)
![arch (GARCH)](https://img.shields.io/badge/arch_%28GARCH%29-9.0.0-6A1B9A?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-0.54.1-FF0D57?style=for-the-badge)

**Web sémantique & graphe**

![OWL 2 / Protégé](https://img.shields.io/badge/OWL_2_%2F_Prot%C3%A9g%C3%A9-5.6.4-8E44AD?style=for-the-badge&logo=w3c&logoColor=white)
![rdflib](https://img.shields.io/badge/rdflib-7.6.0-005A9C?style=for-the-badge&logo=w3c&logoColor=white)
![pySHACL](https://img.shields.io/badge/pySHACL-0.40.2-005A9C?style=for-the-badge&logo=w3c&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-5.26-4581C3?style=for-the-badge&logo=neo4j&logoColor=white)
![neo4j driver](https://img.shields.io/badge/neo4j_driver-6.4.1-018BFF?style=for-the-badge&logo=neo4j&logoColor=white)

**Visualisation & interface**

![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=for-the-badge)
![seaborn](https://img.shields.io/badge/seaborn-0.13.2-4C72B0?style=for-the-badge)
![Altair](https://img.shields.io/badge/Altair-6.4.0-1F77B4?style=for-the-badge)

</div>

> Versions **figées** dans `requirements.txt` (celles qui ont créé les modèles sauvegardés, voir `models/model_artifacts_metadata.json`) ; Neo4j 5.26 provient de `docker-compose.yml`, Python 3.13 du `Dockerfile`.

### Fonctionnalités principales

- **Données réelles** : cours `AAPL` (Yahoo Finance), contexte marché (`SPY`, `QQQ`, `^VIX`, `MSFT`, `NVDA`) et calendrier des résultats trimestriels d'Apple.
- **Préparation & EDA** : audit OHLCV, 21 indicateurs causaux, variables exogènes connues à la clôture (VIX, S&P 500, proximité des résultats), tests ADF, Ljung-Box et Jarque-Bera.
- **Modélisation** : benchmark rendement vs volatilité (OLS, Ridge, Lasso, ElasticNet, Random Forest, LightGBM, HAR, GARCH), walk-forward, tests de Diebold-Mariano et block bootstrap.
- **Risque Monte Carlo** : VaR et Expected Shortfall simulées (lois normale et de Student) avec backtests de Kupiec, Christoffersen et Acerbi-Székely, trajectoires de prix et stress tests.
- **Interprétabilité** : SHAP et permutation importance.
- **Ontologie & graphe** : ontologie OWL 2 alignée FIBO validée par SHACL, graphe de connaissances Neo4j multi-entités interrogé en Cypher.
- **Agent explicatif sans LLM** (`src/explainer/`) : pour chaque chute anormale (rendement ≤ −3 % ou VaR 95 % dépassée), il collecte les faits dans Neo4j (ou dans les CSV si Neo4j est arrêté), mesure la part marché/Apple et les poids SHAP, applique 14 règles déclarées dans `config/explanation_rules.toml` et dans l'ontologie (règles SWRL), cite les événements datés et sourcés, puis rédige une explication entièrement traçable. Guide : `docs/Guide_Agent_Explicatif.md`.
- **Copilot AAPL, chat IA ancré sur les résultats** (`src/copilot/`, LLM Groq gratuit) : le LLM ne connaît aucun chiffre ; il appelle 15 outils en lecture seule (JSON/CSV de résultats, agent explicatif, rapport, requêtes Cypher R1–R7, test de Diebold-Mariano recalculé, scénario « et si ? » sur le bêta), puis un vérificateur contrôle que chaque nombre de la réponse figure dans les résultats des outils. Mémoire des analyses vérifiées, rapports à gabarit fixe, mode hors ligne sans clé, banc d'essai de 30 questions. Guide : `docs/Guide_Copilot.md`.
- **Tableau de bord Streamlit** à 6 vues, dont « Pourquoi ? » et « Copilot ».

---

## 1. Architecture et arborescence du projet

```text
projet-ml/
├── config/
│   └── explanation_rules.toml         # 14 règles explicatives (conditions, phrases, justifications)
├── data/
│   ├── stock_AAPL_1500.csv            # Données brutes réelles Yahoo Finance (1 525 séances)
│   ├── stock_AAPL_prepared.csv        # Données préparées & 21 indicateurs causaux (1 500 séances)
│   ├── market_context_real.csv        # Contexte marché réel (SPY, QQQ, ^VIX, MSFT, NVDA)
│   ├── aapl_earnings_real.csv         # Calendrier historique des résultats trimestriels AAPL
│   ├── dataset_metadata.json          # Provenance, devise, période, empreinte SHA-256
│   ├── data_quality_report.json       # Audit qualité OHLCV & quantiles de volatilité
│   ├── events_calendar.csv            # Événements datés et sourcés (Fed, tarifs, Apple…)
│   └── eda_report.json                # ADF, Ljung-Box, Jarque-Bera, VaR/CVaR, outliers vérifiés
├── notebooks/
│   ├── 01_Data_Preparation.ipynb      # Phase 1 & 2 exécutées (EDA, stationnarité, outliers)
│   ├── 02_Predictive_Modeling.ipynb   # Phase 3 exécutée (Benchmark, WF, HAR/GARCH, XAI, coûts)
│   └── 03_Monte_Carlo.ipynb           # VaR/ES Monte Carlo, block bootstrap, stress tests
├── models/
│   ├── *.pkl                          # Modèles sérialisés (OLS, Ridge, Lasso, ENet, RF, LGBM, Vol)
│   ├── model_artifacts_metadata.json  # Versions Python/libs & empreintes SHA-256 des modèles
│   ├── modeling_summary.json          # Métriques complètes, DM tests, CI 95%, WF, SHAP, backtest
│   ├── predictions_history.csv        # Prédictions datées (Validation + Test, rendement & vol)
│   ├── exogenous_comparison.json      # Apport des variables exogènes (walk-forward)
│   ├── monte_carlo.json               # Backtest VaR/ES, bootstrap, intervalles, stress tests
│   ├── monte_carlo_var_backtest.csv   # VaR/ES quotidiennes de chaque méthode (450 séances)
│   └── explanations.json              # Explications des 65 chutes (texte + trace)
├── ontology/
│   ├── financial_ontology.owl         # Ontologie OWL 2 alignée FIBO (2 715 triplets RDF)
│   ├── financial_shapes.ttl           # Contraintes formelles SHACL
│   └── ontology_validation_report.json# Rapport d'exécution pyshacl & vérification axiomatique
├── knowledge_graph/
│   ├── import_graph.py                # Importation Neo4j transactionnelle & idempotente (MERGE)
│   ├── cypher_queries.cypher          # 7 requêtes Cypher documentées (R1-R6 + R7 multi-entités)
│   ├── explanation_queries.cypher     # Requêtes de l'agent explicatif
│   └── queries_service.py             # Service d'interrogation Neo4j partagé
├── dashboard/
│   ├── app.py                         # Application interactive Streamlit (6 vues)
│   ├── why_view.py                    # Vue « Pourquoi ? » de l'agent explicatif
│   └── copilot_view.py                # Vue « Copilot » (chat IA)
├── src/
│   ├── data_acquisition.py            # Téléchargement réel Yahoo Finance (AAPL)
│   ├── market_context.py              # Téléchargement réel SPY/QQQ/^VIX/MSFT/NVDA & résultats
│   ├── data_preparation.py            # Audit OHLCV, indicateurs causaux & EDA économétrique
│   ├── modeling.py                    # Benchmark, Walk-Forward, HAR/GARCH, XAI & backtest
│   ├── exogenous_evaluation.py        # Apport des variables exogènes
│   ├── monte_carlo.py                 # VaR/ES Monte Carlo, block bootstrap, stress tests
│   ├── copilot/                       # Copilot IA (Groq) : outils, vérificateur de chiffres, mémoire, rapports, banc d'essai
│   ├── explainer/                     # Agent explicatif (detection, evidence, attribution, rules, narration, agent, graph_writer, ontology_extension)
│   ├── ontology_builder.py            # Construction OWL 2 + validation SHACL (pyshacl)
│   └── build_notebooks.py             # Génération reproductible des notebooks
├── tests/
│   ├── test_pipeline.py               # Tests unitaires (OHLCV, causalité, métriques, SHACL, Neo4j)
│   ├── test_dashboard.py              # Tests UI Streamlit (AppTest sur les 6 vues) & Cypher
│   ├── test_monte_carlo.py            # Convergence MC, Kupiec/Christoffersen, bootstrap, absence de fuite
│   ├── test_explainer.py              # Règles, détection, SHAP exact, traçabilité, graphe = CSV
│   ├── test_robustness.py             # Modèles dégénérés, rendement composé, puissance, stratégie, versions figées
│   └── test_copilot.py                # Vérificateur de chiffres, outils, boucle LLM simulée, mode hors ligne
├── docs/
│   ├── Rapport_Final.md               # Rapport complet (12 sections, figures et captures)
│   ├── Guide_Agent_Explicatif.md      # Guide pas à pas de l'agent (comprendre, contribuer)
│   ├── Guide_Copilot.md               # Copilot IA : lancement, outils, garde-fous, évaluation
│   ├── Monte_Carlo.md                 # Méthodes de Monte Carlo : VaR/ES, block bootstrap, stress tests
│   └── figures/ et captures/          # Figures du rapport, captures Neo4j et Streamlit
├── livrables/                         # Rapport final (docx, pdf) et présentation (pptx, pdf)
├── docker-compose.yml                 # Stack reproductible Neo4j 5.26 + Streamlit
├── Dockerfile                         # Image applicative Python 3.13 (même version que les modèles)
├── .env.example                       # Modèle de configuration Neo4j (sans secret)
├── requirements.txt                   # Dépendances Python figées (==), pytest inclus
├── requirements-reasoner.txt          # Optionnel : owlready2 pour exécuter Pellet (Java requis)
└── README.md
```

---

## 2. Installation de l'environnement

Prérequis : **Python 3.13** (même version que l'image Docker et que les modèles sauvegardés : un `.pkl` scikit-learn n'est pas garanti d'une version à l'autre ; 3.11 est le minimum pour `tomllib`) et, pour la partie graphe en direct, **Docker** (recommandé) ou **Neo4j Community Edition** + **Protégé** (visualisation OWL).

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
python -m src.exogenous_evaluation   # apport des variables exogènes (walk-forward)
python -m src.monte_carlo            # VaR/ES Monte Carlo, block bootstrap, stress tests (~20 s)
python -m src.robustness_checks      # contrôles de robustesse -> models/robustness_checks.json (~10 s)

# Phase 4 : Ontologie OWL 2 + validation formelle SHACL
python -m src.ontology_builder
# Optionnel (Java 11+) : raisonneur Pellet sur les règles SWRL, comparé à l'agent Python
pip install -r requirements-reasoner.txt && python -m src.explainer.reasoner_check

# Phase 5 : Regénérer et exécuter les notebooks
python -m src.build_notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/01_Data_Preparation.ipynb notebooks/02_Predictive_Modeling.ipynb notebooks/03_Monte_Carlo.ipynb

# Phase 6 : agent explicatif
python -m src.explainer.agent --toutes              # explique les 65 chutes -> models/explanations.json
python -m src.explainer.agent --date 2025-04-03 --trace   # une chute, avec la trace complète
python -m src.explainer.agent --toutes --ecrire-graphe    # écrit Event/Explanation dans Neo4j

# Phase 7 : Copilot IA (clé GROQ_API_KEY dans .env ; sans clé : mode hors ligne)
python -m src.copilot "Pourquoi AAPL a-t-elle chuté le 2025-04-03 ?"
python -m src.copilot.reports risque > rapport_risque.md   # rapport à gabarit fixe, sans LLM
python -m src.copilot.evaluate --comparer-llm-seul         # banc d'essai de 30 questions

# Exécution de la suite de tests automatisés (82 tests)
pytest -v
```

---

## 4. Configuration et peuplement de Neo4j (Docker ou local)

**Sécurité :** aucun identifiant ou mot de passe n'est inscrit dans le code source. `docker compose` refuse de démarrer si `NEO4J_PASSWORD` n'est pas défini dans `.env` (aucun mot de passe par défaut), et les ports 7474, 7687 et 8501 ne sont publiés que sur `127.0.0.1`.

### Option A — Via Docker Compose (recommandé)
```powershell
Copy-Item .env.example .env
# Éditez .env pour définir NEO4J_PASSWORD
docker compose up -d neo4j
python -m knowledge_graph.import_graph   # importe aussi la couche explicative
```

### Option B — Neo4j Community Edition local
1. Copiez `.env.example` vers `.env` et renseignez `NEO4J_PASSWORD`.
2. Initialisez le mot de passe lors de la première installation avec `neo4j-admin dbms set-initial-password "<VOTRE_MOT_DE_PASSE>"` puis lancez `neo4j console`.
3. Peuplez le graphe de façon transactionnelle et idempotente :
   ```powershell
   python -m knowledge_graph.import_graph
   ```
4. Ouvrez Neo4j Browser (`http://localhost:7474`, publié sur la machine locale uniquement) pour exécuter les requêtes de `knowledge_graph/cypher_queries.cypher`.

---

## 5. Lancement du tableau de bord Streamlit

```powershell
streamlit run dashboard/app.py
```

L'application expose 6 vues interactives :
1. **Tableau de bord financier** : KPIs, cours/volumes, EDA économétrique (ADF, Ljung-Box, Jarque-Bera) et audit des 17 outliers vérifiés.
2. **Analyse des indicateurs** : `SMA_7`, `SMA_20`, `RSI_14` (seuils 30/70), estimateurs `Volatility_20` / `GarmanKlass_Vol`, ratios stationnaires.
3. **Résultats prédictifs** : Ablation `Base-7` vs `Stationnaire`, Walk-Forward, Bootstrap IC 95%, contraste **Rendement vs Volatilité (HAR / GARCH / Ridge_Vol / LightGBM_Vol)**, XAI SHAP & backtest avec coûts (`0 / 5 / 10 bps`).
4. **Graphe de connaissances** : validation OWL/SHACL, table de mapping OWL↔Neo4j, schéma multi-entités ECharts et exécution des 7 requêtes Cypher (`R1`–`R7`).
5. **Pourquoi ? (agent explicatif)** : choix d'une chute détectée, explication rédigée avec son niveau de preuve (forte : événement sourcé ; moyenne : décomposition de marché ; faible ; insuffisante), part marché/Apple, faits collectés (avec la requête source), poids SHAP, règles déclenchées et téléchargement JSON de la trace. Fonctionne avec Neo4j ou en mode CSV.
6. **Copilot (chat IA)** : conversation avec mémoire, puces de contexte, raisonnement étape par étape (outils appelés), tableau *Élément / Valeur / Source*, badge de vérification des chiffres et rapports téléchargeables. Configuration : ajoutez `GROQ_API_KEY` (clé gratuite sur https://console.groq.com/keys) dans `.env`. Voir `docs/Guide_Copilot.md`.

### Déploiement en ligne (Streamlit Community Cloud)

Le tableau de bord peut être publié gratuitement sur Streamlit Community Cloud, sans Neo4j : toutes les vues lisent les CSV et JSON du dépôt, seule l'exploration Cypher en direct reste indisponible.

1. Sur https://share.streamlit.io, se connecter avec GitHub, puis **Create app** > **Deploy a public app from GitHub**.
2. Choisir le dépôt, la branche `main` et le fichier principal `dashboard/app.py`.
3. Dans **Advanced settings**, choisir **Python 3.13** (version qui a créé les modèles sauvegardés), puis coller les secrets en s'inspirant de `.streamlit/secrets.toml.example`.
4. Cliquer sur **Deploy**.

La clé Groq est lue dans `st.secrets` en ligne et dans `.env` en local. Tous les visiteurs partagent le même quota Groq : `COPILOT_MAX_QUESTIONS` limite le nombre de questions traitées par l'IA par visiteur, le Copilot bascule automatiquement sur un modèle de secours quand le quota du modèle principal est épuisé, puis répond en mode hors ligne (valeurs brutes des fichiers) avec un message explicite. `PUBLIC_DEMO = true` désactive la mémoire persistante, qui serait partagée entre visiteurs. `packages.txt` installe `libgomp1`, nécessaire à LightGBM.

#### Neo4j en ligne (Neo4j AuraDB Free)

1. Créer une instance **AuraDB Free** sur https://console.neo4j.io et télécharger le fichier d'identifiants proposé à la création (il contient `NEO4J_URI`, `NEO4J_USERNAME` et `NEO4J_PASSWORD`).
2. Charger le graphe une fois depuis un poste où le projet est installé : `python -m knowledge_graph.import_graph --env-file chemin/vers/Neo4j-xxxx.txt`. L'import est idempotent : il peut être relancé sans créer de doublon.
   Si le port 7687 est bloqué sur ce poste (erreur « Unable to retrieve routing information »), ajouter `ADMIN_PASSWORD` dans les secrets et utiliser le bouton **Administration : charger le graphe** de la vue *Graphe de connaissances* : l'import est alors lancé depuis le serveur Streamlit.
3. Ajouter ces trois valeurs dans les secrets de l'application Streamlit, puis redémarrer l'application (**Reboot app**).

Le site étant public, toutes les requêtes Cypher du tableau de bord passent par une transaction en lecture seule, et toute clause d'écriture (`CREATE`, `MERGE`, `SET`, `DELETE`…) est refusée avant d'être envoyée. Une instance AuraDB Free inactive est mise en pause après quelques jours : il suffit alors de la relancer depuis la console Aura.
