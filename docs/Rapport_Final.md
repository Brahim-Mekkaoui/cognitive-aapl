---
title: "Système cognitif d'analyse des marchés financiers et de prévision"
subtitle: "Apple Inc. (AAPL) : des données au graphe de connaissances, avec un agent qui explique les chutes. Rapport final"
lang: fr-FR
---

**Sigles utilisés.** AAPL : symbole boursier d'Apple Inc. · EDA : Exploratory Data Analysis (analyse exploratoire) · OHLC : Open, High, Low, Close (ouverture, plus haut, plus bas, clôture) · SMA : Simple Moving Average (moyenne mobile simple) · RSI : Relative Strength Index (indice de force relative) · ML : Machine Learning (apprentissage automatique) · MAE : Mean Absolute Error (erreur absolue moyenne) · RMSE : Root Mean Squared Error (racine de l'erreur quadratique moyenne) · R² : coefficient de détermination · VaR : Value at Risk (valeur à risque) · SHAP : SHapley Additive exPlanations · OWL : Web Ontology Language · SWRL : Semantic Web Rule Language · SHACL : Shapes Constraint Language · FIBO : Financial Industry Business Ontology · VIX : indice de volatilité du CBOE (Chicago Board Options Exchange) · ETF : Exchange-Traded Fund (fonds coté) · LLM : Large Language Model (grand modèle de langage).

# 1. Introduction et présentation de la problématique

Un système cognitif imite les étapes du raisonnement humain : percevoir, comprendre, mémoriser, raisonner, apprendre, expliquer. Ce projet en construit un sur une seule action, Apple (AAPL), cotée au NASDAQ.

**Problématique.** Comment construire, à partir de données boursières réelles, un système qui (1) décrit le comportement d'une action avec des indicateurs financiers, (2) mesure ce qui est réellement prévisible, (3) range ces connaissances dans une ontologie et un graphe interrogeable, (4) explique à un humain *pourquoi* une chute s'est produite, en citant ses sources, et (5) répond en langage naturel aux questions sur ses propres résultats sans inventer de chiffres ?

| Fonction cognitive | Ce qui la réalise dans le projet |
|---|---|
| Percevoir | Collecte Yahoo Finance et nettoyage (sections 2 et 3) |
| Comprendre | Indicateurs : rendement, SMA, RSI, volatilité (section 4) |
| Apprendre et prédire | Modèles de rendement et de risque, Monte Carlo (sections 5 et 6) |
| Raisonner | Ontologie OWL et règles SWRL (section 7) |
| Mémoriser et structurer | Graphe Neo4j (section 8), requêtes Cypher (section 9) |
| Expliquer et interagir | Streamlit, agent explicatif « Pourquoi ? » et Copilot (section 10) |

![Architecture du système : 6 couches, l'agent explicatif et le Copilot](figures/f8_architecture.png)

# 2. Présentation du jeu de données et de sa provenance

- **Actif :** Apple Inc. (AAPL), secteur Technologie, marché NASDAQ, devise USD.
- **Source :** Yahoo Finance via la bibliothèque `yfinance` (`src/data_acquisition.py`), prix ajustés des divisions d'actions et dividendes.
- **Fichier brut :** `data/stock_AAPL_1500.csv`, 1 525 séances du 2 novembre 2020 au 27 novembre 2026, colonnes Date, Open, High, Low, Close, Volume. Provenance, période, devise et empreinte SHA-256 dans `data/dataset_metadata.json`.
- **Données de contexte (bonus) :** S&P 500 (ETF SPY), Nasdaq-100 (QQQ), VIX, Microsoft et NVIDIA (`data/market_context_real.csv`), et le calendrier des résultats d'Apple (`data/aapl_earnings_real.csv`). AAPL reste le jeu de données principal.
- **Événements :** `data/events_calendar.csv`, 65 événements datés et sourcés (réunions de la Fed, inflation, droits de douane, actualités d'Apple), utilisés par l'agent explicatif.

# 3. Préparation et analyse exploratoire

## 3.1 Nettoyage

| Contrôle | Résultat |
|---|---|
| Valeurs manquantes (6 colonnes) | 0 |
| Doublons de date | 0 |
| Ordre chronologique | strictement croissant |
| Cohérence OHLC (Low ≤ Open, Close ≤ High) | 0 violation |
| Prix ≤ 0, volume < 0 | 0 |
| Séances de démarrage retirées (indicateurs incomplets) | 25 premières, sans remplissage artificiel |
| **Jeu préparé** | **1 500 séances**, 8 décembre 2020 → 27 novembre 2026, 0 valeur manquante |

**Une forte variation n'est pas une erreur.** 17 séances ont un rendement à plus de 3 écarts-types de la moyenne. Chacune a été confrontée aux données de marché et aux dates de résultats : 10 sont des chocs de marché (ex. 3 avril 2025 : AAPL −9,25 %, S&P 500 −4,93 %, VIX 30), 4 suivent une publication de résultats, 3 sont propres à Apple. Elles sont conservées : les supprimer ferait disparaître exactement les événements qu'un système de risque doit connaître.

## 3.2 Visualisations commentées

![Cours de clôture et moyennes mobiles](figures/f1_cours_sma.png)

**Comment évolue le cours ?** Le cours passe de 120,66 $ (décembre 2020) à 358,54 $ (novembre 2026), soit un rendement annualisé composé de +20,2 % par an (taux composé sur 1 500 séances ; 22,2 % en moyenne arithmétique × 252). Le chemin n'est pas régulier : point bas à 113 $ en mars 2021, baisse de 2022 (hausse des taux), choc d'avril 2025 (droits de douane), puis forte hausse en 2026. La perte maximale depuis un sommet (drawdown) atteint −33,4 %.

![Zoom sur les moyennes mobiles au printemps 2025](figures/f1b_sma_zoom.png)

La SMA 7 suit le cours de près ; la SMA 20 lisse le bruit et réagit avec retard. Quand le cours passe sous sa SMA 20 (avril 2025), la tendance de court terme devient baissière.

![Volume quotidien](figures/f2_volume.png)

Les pics de volume coïncident avec les chocs (avril 2025, publications de résultats) : les grandes variations se font avec beaucoup d'échanges.

![Rendements quotidiens et leur distribution](figures/f3_rendements.png)

Les rendements oscillent autour de zéro (moyenne +0,09 % par jour) mais avec des queues épaisses : kurtosis en excès de 6,0 (une loi normale aurait 0). 61 séances sont sous −3 %.

![RSI 14 jours](figures/f4_rsi.png)

**RSI pendant les fortes variations.** Le RSI moyen vaut 54 sur toute la période mais seulement 46 pendant les 150 séances de haute volatilité : les épisodes agités sont surtout des épisodes de baisse. Le RSI est descendu à 17,9 le 20 janvier 2026 (survente extrême). 146 séances ont un RSI au-dessus de 70 (requête R2).

![Volatilité 20 jours](figures/f5_volatilite.png)

**Périodes de forte volatilité.** La volatilité dépasse son 90e centile (2,30 % par jour) surtout en mai-juin et octobre-novembre 2022, avril-mai 2025 et juillet 2026. Elle arrive par grappes : un jour agité est souvent suivi d'un autre. C'est ce qui rend le risque prévisible alors que le rendement ne l'est pas (section 6).

![Matrice de corrélation](figures/f6_correlation.png)

**Relations entre indicateurs.** SMA 7 et SMA 20 sont corrélées à 1,00 entre elles (redondantes, d'où l'utilisation de ratios dans les modèles). Le rendement d'Apple est corrélé à 0,70 avec celui du S&P 500 : Apple suit fortement le marché. Volatilité, amplitude haut-bas et VIX sont corrélés entre eux (0,40 à 0,53) : ils mesurent tous le stress. Le RSI est corrélé positivement au rendement (0,33) et négativement au VIX (−0,39).

**Limites d'une analyse sur une seule entreprise.** On ne peut pas séparer ce qui est propre à Apple de ce qui vient du marché sans données de contexte (d'où le S&P 500 et le VIX en bonus) ; les conclusions ne se généralisent pas à d'autres actions ; une seule trajectoire historique donne peu d'événements extrêmes pour apprendre.

# 4. Construction des indicateurs financiers

| Indicateur | Formule | Signification |
|---|---|---|
| Return | (Close_t − Close_t−1) / Close_t−1 | Variation relative d'une séance à l'autre |
| SMA_7 | moyenne des 7 dernières clôtures | Tendance de très court terme |
| SMA_20 | moyenne des 20 dernières clôtures | Tendance d'environ un mois de bourse |
| RSI_14 | 100 − 100 / (1 + moyenne des hausses / moyenne des baisses), sur 14 séances (lissage de Wilder) | Entre 0 et 100 ; > 70 surachat, < 30 survente |
| Volatility_20 | écart-type des 20 derniers rendements | Niveau de risque récent |
| High_Low_Range | (High − Low) / Close | Amplitude de la séance |

Tous les indicateurs n'utilisent que des informations disponibles à la clôture du jour (aucune fuite du futur, vérifiée par un test). 14 variables supplémentaires (ratios stationnaires, retards, volatilité Garman-Klass, volume relatif) et 5 variables de contexte (niveau et variation du VIX, rendement du S&P 500, jours avant les résultats), soit 19 indicateurs ajoutés, servent aux modèles avec 4 des 6 indicateurs imposés : 23 variables au total.

# 5. Méthodologie de modélisation prédictive

- **Cible :** `Target_Next_Return` = rendement de la séance suivante (`Return.shift(-1)`) ; 1 499 observations supervisées.
- **Découpage chronologique, sans mélange :**

| Ensemble | Séances | Période |
|---|---|---|
| Entraînement (70 %) | 1 049 | 8 décembre 2020 → 11 février 2025 |
| Validation (15 %) | 225 | 12 février 2025 → 5 janvier 2026 |
| Test (15 %) | 225 | 6 janvier 2026 → 25 novembre 2026 |

- **On ajuste sur le train seulement :** normalisations dans des `Pipeline` scikit-learn ajustés sur l'entraînement ; hyperparamètres choisis par validation croisée temporelle (`TimeSeriesSplit`) sur l'entraînement ; le test n'est utilisé qu'une fois.
- **Modèles obligatoires :** régression linéaire, Random Forest, et la baseline au rendement nul (prédire 0 %). Modèles complémentaires : moyenne historique, AR(1), Ridge, Lasso, ElasticNet, LightGBM.
- **Modèles dégénérés.** Après réglage par validation croisée, Lasso, ElasticNet et LightGBM (ainsi que sa variante rétrécie) prédisent une constante : le Lasso élimine les 23 variables, et LightGBM ne fait aucune coupure (ses valeurs SHAP sont toutes nulles). Leurs prévisions sont identiques à la moyenne historique (écart < 10⁻⁹). Ce ne sont donc pas des concurrents distincts : ils sont marqués `isDegenerate = true` dans l'ontologie et le graphe, et détectés automatiquement (`detect_constant_models` dans `src/modeling.py`). Ce résultat est cohérent avec la conclusion : la régularisation la plus forte juge qu'aucune variable n'aide à prévoir le rendement.
- **Métriques :** MAE, RMSE, R². Comparaison statistique par le test de Diebold-Mariano (les écarts de RMSE sont-ils significatifs ?).
- **Bonus risque :** prévision de l'amplitude |rendement| (modèle Ridge_Vol), et VaR par simulation Monte Carlo.

# 6. Évaluation et interprétation des résultats

## 6.1 Rendement du lendemain : les deux modèles obligatoires face à la baseline

| Modèle | MAE val. | RMSE val. | R² val. | MAE test | RMSE test | R² test |
|---|---|---|---|---|---|---|
| **Baseline rendement nul** | 1,256 % | 2,054 % | −0,001 | 1,196 % | 1,638 % | −0,009 |
| Moyenne historique | 1,253 % | 2,052 % | 0,000 | 1,191 % | 1,633 % | −0,002 |
| **Régression linéaire** | 1,307 % | 2,094 % | −0,041 | 1,228 % | 1,685 % | −0,067 |
| **Random Forest** | 1,265 % | **2,047 %** | **+0,006** | **1,191 %** | 1,633 % | −0,003 |

![RMSE des modèles obligatoires et des baselines](figures/f7_modeles.png)

**Interprétation.**

1. **Entre les deux modèles obligatoires, Random Forest est le moins mauvais.** Son RMSE de validation (2,047 %) est inférieur de 0,3 % à celui de la baseline nulle (2,054 %) et il bat la régression linéaire sur validation et sur test. Cet avantage relève du bruit (voir point 2). La régression linéaire fait pire que la baseline : elle sur-réagit au bruit.
2. **Mais le gain n'est pas significatif.** L'écart avec la moyenne historique n'est pas statistiquement significatif (Diebold-Mariano sur la validation : p = 0,79). Sur le test, Random Forest est à égalité avec la moyenne historique (1,633 %) et à peine meilleur que la baseline nulle (p = 0,61). Par prudence, le système retient la moyenne historique comme prévision de rendement « officielle » (`isSelected` dans le graphe).
3. **Un R² proche de 0 est normal en finance.** Si le rendement de demain était prévisible à partir d'informations publiques, les investisseurs l'exploiteraient et l'écart disparaîtrait : c'est l'hypothèse d'efficience des marchés (Fama, 1970). Le Random Forest a un R² de +0,07 sur l'entraînement mais −0,003 sur le test : il apprend du bruit (surapprentissage).
4. **Limite de puissance statistique.** Avec 225 séances de test et une volatilité quotidienne de 1,6 %, seul un R² d'au moins 3,5 % serait détecté 8 fois sur 10 ; un vrai R² de 0,5 % ne le serait que 18 fois sur 100, et il faudrait environ 1 570 séances (six ans) pour le détecter. « Aucun modèle ne bat la baseline » est donc une absence de preuve, pas une preuve d'absence d'un petit signal (`models/robustness_checks.json`).

## 6.2 Ce qui est prévisible : le risque

| Modèle d'amplitude du rendement | R² validation | RMSE test | R² test |
|---|---|---|---|
| Moyenne (baseline) | 0,000 | 1,121 % | −0,003 |
| GARCH(1,1) | −0,014 | 1,141 % | −0,039 |
| HAR (Corsi, 2009) | +0,141 | 1,115 % | +0,007 |
| **Ridge_Vol** | **+0,195** | **1,065 %** | **+0,094** |

Contrairement au rendement, l'amplitude du lendemain est en partie prévisible : Ridge_Vol explique 9,4 % de sa variance sur le test. L'écart avec la baseline n'atteint pas le seuil de 5 % de Diebold-Mariano (p = 0,18), mais le signe est stable sur validation et test. Les variables qui pèsent le plus (SHAP) sont la volatilité Garman-Klass et le niveau du VIX : un marché déjà agité le reste.

**Hyperparamètres des modèles de volatilité.** Ridge_Vol (α = 50) et RF_Vol (profondeur 4) ont été fixés à la main, contrairement aux modèles de rendement. Un contrôle par validation croisée temporelle sur l'entraînement seul (`src/robustness_checks.py`) choisit α = 250 et une profondeur de 3 ; sur toute la grille α ∈ [0,1 ; 1 000], le R² test de Ridge_Vol reste entre 6,9 % et 9,6 % (8,8 % pour α = 250). La conclusion « le risque est en partie prévisible » ne dépend donc pas de ce réglage, mais le chiffre de 9,4 % est un peu favorable.

**VaR Monte Carlo (450 séances).** La VaR à 95 % de Ridge_Vol + loi de Student est dépassée 15 fois pour 22,5 attendues, soit 3,3 % au lieu de 5 % : elle est plutôt conservatrice que parfaitement calibrée, et le test de Kupiec est limite (p ≈ 0,085). Sur 450 séances, le nombre d'exceptions d'une VaR exacte fluctue entre 14 et 32 (bande binomiale à 95 %) : les écarts de couverture avec les autres méthodes (14 à 26 exceptions) sont dans le bruit. L'argument solide est ailleurs : c'est la VaR la plus basse en moyenne (2,62 %, plus faible perte quantile) à couverture acceptable, et ses exceptions ne se regroupent pas (Christoffersen p = 0,52). Détail : `docs/Monte_Carlo.md`.

![Backtest de la VaR Monte Carlo](figures/mc_var_backtest.png)

**Évaluation économique (test, frais de 10 points de base).** Une stratégie long/short sur le signe prédit par Ridge perd 29 % par an (102 allers-retours par an). Une stratégie qui réduit l'exposition quand le risque prévu monte (Moreira et Muir, 2017) obtient un ratio de Sharpe équivalent à celui de l'achat simple (1,497 contre 1,489 ; écart de +0,007, IC 95 % par bootstrap par blocs [−0,48 ; +0,54], p = 0,98). Elle gagne moins (30,7 % contre 38,7 % par an, car son exposition moyenne est de 0,85) et sa perte maximale est un peu plus faible (−10,7 % contre −12,7 %). Ce test porte sur 225 séances d'un marché très haussier : il montre que la prévision de risque peut servir à piloter l'exposition sans dégrader le couple rendement / risque, pas qu'elle crée de la surperformance. La prévision de rendement, elle, n'a aucune utilité économique.

## 6.3 Expliquer après coup : l'agent explicatif

Les sections 6.1 et 6.2 montrent qu'on ne prévoit pas les chutes. On peut en revanche les expliquer une fois survenues, en croisant le graphe de connaissances, la décomposition marché / Apple et le modèle de risque. C'est le rôle de l'agent explicatif, sans LLM, détaillé dans `docs/Guide_Agent_Explicatif.md`.

![Les 5 étapes de l'agent](figures/f9_agent.png)

1. **Détecter :** 65 séances (rendement ≤ −3 % ou VaR 95 % dépassée). *Attention : la VaR prévue n'existe que sur les 450 dernières séances (validation + test). Avant février 2025, seul le seuil de −3 % s'applique ; les 4 chutes détectées par la VaR seule sont donc toutes récentes.*
2. **Collecter :** 4 requêtes Cypher lisent 15 faits (séance, veille via `NEXT_SESSION`, pairs via `CO_MOVES_WITH`, série de baisses via `NEXT_SESSION*`, événements via `AFFECTS`). La même collecte sur les CSV donne exactement les mêmes valeurs (0 écart sur 65 séances, vérifié par un test).
3. **Mesurer :** rendement = bêta × S&P 500 + part propre à Apple, avec un bêta de 1,23 estimé sur l'entraînement ; SHAP exact du modèle de risque pour la prévision de la veille.
4. **Raisonner :** 14 règles déclarées dans `config/explanation_rules.toml` et exportées dans l'ontologie (individus `ExplanationRule` + 12 règles SWRL). Garde-fou : un événement de marché (Fed, statistique macroéconomique, choc mondial) n'est retenu comme cause que si le S&P 500 a lui aussi baissé d'au moins 0,5 % ce jour-là ; sinon une chute un jour de réunion de la Fed se verrait attribuer la Fed automatiquement.
5. **Rédiger :** phrases types ; chaque chiffre et chaque source restent dans une trace consultable.

**Exemple : 3 avril 2025, −9,2 %.** 65 % de la baisse vient du marché (1,23 × −4,9 %), 35 % est propre à Apple. Causes : annonce des droits de douane « réciproques » la veille au soir (source : Maison-Blanche), chute du S&P 500, bond du VIX de +33 %, baisse de Microsoft et NVIDIA (−5,1 % en moyenne) ; volume 1,9 fois la normale. La VaR prévue (3,1 %) a été dépassée. Niveau de preuve : forte (événement daté et sourcé).

![Décomposition marché / Apple du 3 avril 2025](figures/f11_decomposition.png)

**Niveau de preuve, et non « confiance ».** L'agent ne vérifie pas ses causes contre une source externe : il indique seulement quel type d'élément soutient l'explication. Ce n'est pas une probabilité que l'explication soit juste, mais un niveau de preuve à 4 degrés :

| Niveau de preuve | Définition | Chutes |
|---|---|---|
| **Forte** | un événement daté et sourcé est cité (co-occurrence, pas preuve de causalité) | 18 |
| **Moyenne** | pas d'événement ; la décomposition bêta × S&P 500 attribue au marché au moins la moitié de la baisse | 22 |
| **Faible** | des règles se déclenchent sans événement ni dominante marché | 19 |
| **Insuffisante** | aucune règle ne se déclenche : l'agent dit qu'il ne sait pas | 6 |

Les 22 explications « moyennes » reposent sur une décomposition mécanique (rendement = bêta × marché + reste), qui dit *combien* de la baisse accompagne le marché, pas *pourquoi* le marché a baissé. Pour 47 chutes sur 65, aucun événement n'est cité ; compléter `data/events_calendar.csv` est la meilleure façon d'améliorer l'agent. Exemple instructif : le 25 juin 2026 (−6,1 %), le marché monte (+0,1 %) ; l'agent attribue 100 % de la baisse à Apple et cite la hausse des prix des Mac et iPad annoncée le jour même.

# 7. Conception de l'ontologie

![Schéma de l'ontologie : classes et relations principales](figures/f10_ontologie.png)

**Les 6 classes imposées** : `Company` (entreprise cotée), `Sector` (secteur), `Market` (marché de cotation), `TradingSession` (une séance, avec ses prix et indicateurs), `Prediction` (une prévision datée), `PredictionModel` (le modèle qui l'a produite, avec ses métriques).

**Les 6 relations imposées**, avec domaine → portée :

| Relation | Domaine → Portée | Rôle | Caractéristiques OWL |
|---|---|---|---|
| BELONGS_TO | Company → Sector | appartenance sectorielle | fonctionnelle |
| LISTED_ON | Company → Market | cotation | |
| HAS_SESSION | Company → TradingSession | historique boursier | inverse fonctionnelle |
| NEXT_SESSION | TradingSession → TradingSession | ordre du temps | fonctionnelle, asymétrique, irréflexive |
| HAS_PREDICTION | TradingSession → Prediction | prévision émise à la clôture | |
| GENERATED_BY | Prediction → PredictionModel | traçabilité du modèle | fonctionnelle |

**Hiérarchie.** Les classes sont rangées sous `DomainEntity` (Company, Sector, Market), `ObservationEvent` (TradingSession) et `AnalyticalArtifact` (Prediction, PredictionModel). `PredictionModel` a 4 sous-classes (modèles de référence, linéaires, ensemblistes, économétriques). Les 6 classes imposées sont déclarées disjointes. Liens vers FIBO par `rdfs:seeAlso`.

**Classes de l'agent explicatif.**

- `Event` et 6 sous-classes (EarningsRelease, MonetaryPolicyDecision, TradePolicyAnnouncement, MacroDataRelease, CompanyNews, GlobalMarketShock) : un fait extérieur daté et sourcé, *cause possible*. À distinguer de `MarketEvent` (déjà présent), qui est le choc observé sur le cours, c'est-à-dire *l'effet*.
- `Explanation` (l'explication produite) et `ExplanationRule` (une règle de l'agent, 14 individus).
- Relations `AFFECTS` (Event → TradingSession), `EXPLAINS`, `CITES`, `USES_RULE`, `BASED_ON`, et `suggestsCause` (TradingSession → ExplanationRule), déduite par les règles SWRL.

**Validation.** 2 715 triplets RDF. SHACL (pyshacl) : conforme. Axiomes (disjonction, `NEXT_SESSION` irréflexive et asymétrique) : cohérents. Les 12 règles SWRL se chargent sans erreur dans Protégé.

**Protégé.** L'ontologie (`ontology/financial_ontology.owl`) a été vérifiée dans Protégé 5.6.4 : hiérarchie des classes, relations, individus et règles SWRL.

![Protégé : métriques de l'ontologie (27 classes, 16 relations, 59 propriétés de données, 192 individus)](captures/protege/protege_01_ontologie.png)

![Protégé : hiérarchie des classes et instances de TradingSession](captures/protege/protege_02_classes.png)

![Protégé : relations (object properties) et caractéristiques de NEXT_SESSION](captures/protege/protege_03_proprietes_objet.png)

![Protégé : un modèle dégénéré (ElasticNet, isDegenerate = true)](captures/protege/protege_04_individu_modele_degenere.png)

![Protégé, onglet SWRLTab : les 12 règles SWRL de l'agent](captures/protege/protege_05_swrltab_regles.png)

![Protégé, SWRLTab : exécution des règles (moteur Drools, 837 axiomes inférés)](captures/protege/protege_06_swrl_drools_execution.png)

![Protégé : relations suggestsCause déduites pour la séance du 3 avril 2025](captures/protege/protege_07_inference_suggestsCause_2025_04_03.png)

**Raisonnement.** Les règles SWRL contiennent des comparaisons numériques (*built-ins* comme `swrlb:lessThanOrEqual`), que HermiT ne gère pas : HermiT sert à vérifier la cohérence des axiomes OWL, et les règles sont exécutées par le moteur Drools de SWRLTab dans Protégé, ainsi que par le raisonneur Pellet en script (`python -m src.explainer.reasoner_check`, rapport dans `ontology/reasoner_report.json`). Résultat : aucune classe incohérente, et pour le 3 avril 2025 les règles déduites (R01, R02, R06, R13) sont exactement celles que l'agent Python a déclenchées parmi les règles exprimables en SWRL (R03, moyenne des pairs, ne s'écrit pas en SWRL). Une séance non détectée comme chute peut aussi recevoir une déduction (le 20 novembre 2026, volume anormal) : en SWRL, une règle s'applique à toute séance, alors que l'agent ne l'évalue que sur les chutes.

# 8. Construction du graphe de connaissances

**Import reproductible** (`python -m knowledge_graph.import_graph`) : 12 contraintes d'unicité, `MERGE` partout (relancer ne crée pas de doublon), identifiants stables (`AAPL_2025-04-03`), transactions, et aucun mot de passe dans le code (lu dans `.env`, absent du dépôt).

| Nœuds | Nombre | Relations principales |
|---|---|---|
| TradingSession | 4 500 (AAPL, MSFT, NVDA) | HAS_SESSION, NEXT_SESSION, IN_REGIME |
| Prediction | 4 050 (9 modèles × 450 séances, dont 3 modèles dégénérés marqués `isDegenerate`) | HAS_PREDICTION, GENERATED_BY |
| Event | 86 | AFFECTS |
| Explanation | 65 | EXPLAINS, CITES, USES_RULE, BASED_ON |
| MarketEvent | 17 | TRIGGERED_BY |
| ExplanationRule | 14 | |
| PredictionModel | 9 (6 distincts + Lasso, ElasticNet, LightGBM dégénérés) | |
| Company, BenchmarkIndex, MarketRegime, Sector, Market | 3, 3, 2, 1, 1 | BELONGS_TO, LISTED_ON, CO_MOVES_WITH, BENCHMARKED_AGAINST |
| **Total** | **8 751 nœuds** | **15 988 relations** |

![Schéma du graphe dans Neo4j Browser (db.schema.visualization)](captures/neo4j/neo4j_00_schema.png)

![Extrait du graphe peuplé : Apple, son secteur, son marché, ses pairs, une chaîne de séances jusqu'au 3 avril 2025, son régime, sa prédiction et l'événement qui l'affecte](captures/neo4j/neo4j_01_graphe_peuple.png)

**Ce que le graphe apporte par rapport à un tableau.** Dans un tableau, chaque séance est une ligne isolée ; les liens (séance suivante, entreprise comparable, événement, modèle qui a prédit) sont implicites et doivent être recalculés par des jointures à chaque question. Dans le graphe, ces liens sont stockés comme des relations : on les suit directement, on peut parcourir un nombre variable d'étapes (`NEXT_SESSION*`), et on ajoute un nouveau type d'information (les événements, les explications) sans changer la structure existante. C'est ce qui permet à l'agent de « remonter » d'une chute vers ses causes.

# 9. Présentation des requêtes Cypher

Les requêtes sont dans `knowledge_graph/cypher_queries.cypher` (et exécutables depuis la vue 4 de Streamlit). Les rendements sont stockés en décimal (−0,03 = −3 %).

**R1 — Les 10 séances les plus volatiles.** *Objectif :* repérer les épisodes d'instabilité maximale. *Résultat :* toutes en avril-mai 2025, pic le 24 avril 2025 (volatilité 5,15 % par jour). *Interprétation :* le choc des droits de douane a laissé une volatilité élevée pendant près d'un mois.

![Résultat de R1](captures/neo4j/cypher_R1.png)

**R2 — Séances avec RSI > 70.** *Objectif :* détecter les phases de surachat. *Résultat :* 146 séances (9,7 % de l'historique), la plus récente le 17 juillet 2026 (RSI 71,7). *Interprétation :* le surachat signale une accélération, pas une baisse imminente : la règle R10 de l'agent ne le traite que comme facteur aggravant.

![Résultat de R2](captures/neo4j/cypher_R2.png)

**R3 — Séances avec rendement < −3 %.** *Objectif :* recenser les fortes baisses. *Résultat :* 61 séances ; les pires : 3 avril 2025 (−9,25 %), 31 juillet 2026 (−7,35 %), 4 avril 2025 (−7,29 %). *Interprétation :* ce sont les séances que l'agent explique (critère 1 de détection).

![Résultat de R3](captures/neo4j/cypher_R3.png)

**R4 — Forte volatilité (≥ 90e centile) et rendement négatif.** *Objectif :* caractériser les séances de stress, en combinant TradingSession, MarketRegime et HAS_SESSION. *Résultat :* 70 séances, en tête le 16 avril 2025 (volatilité 5,05 %, −3,89 %).

![Résultat de R4](captures/neo4j/cypher_R4.png)

**R5 — Séances, prédictions et modèles.** *Objectif :* parcourir Company → TradingSession → Prediction → PredictionModel. *Résultat :* 4 050 prédictions datées avec leur erreur. *Interprétation :* chaque prévision est traçable jusqu'au modèle qui l'a produite.

![Résultat de R5](captures/neo4j/cypher_R5.png)

**R6 (requête libre) — 3 baisses consécutives avec volatilité croissante, et ce qu'a prévu le modèle retenu.** *Objectif :* montrer un motif temporel sur plusieurs relations (NEXT_SESSION ×3, BELONGS_TO, HAS_PREDICTION, GENERATED_BY). *Résultat :* 22 séquences, par exemple 30 octobre → 3 novembre 2026, suivie de +5,31 %. *Interprétation :* en SQL il faudrait trois auto-jointures ; en Cypher le motif se lit comme un dessin.

![Résultat de R6](captures/neo4j/cypher_R6.png)

**R7 (extension) — Chocs d'Apple et réaction de Microsoft et NVIDIA.** *Résultat :* 34 lignes. Le 9 avril 2025, tous montent ensemble (AAPL +15,3 %, MSFT +10,1 %) : choc de marché. Le 31 juillet 2026, Apple baisse seule (−7,35 % alors que MSFT et NVDA montent) : choc propre à Apple. *Interprétation :* c'est exactement la distinction que fait l'agent (règle R03 et décomposition marché / Apple).

![Résultat de R7](captures/neo4j/cypher_R7.png)

**Requêtes de l'agent** (`knowledge_graph/explanation_queries.cypher`). Q_SEANCE, Q_PAIRS, Q_SERIE et Q_EVENEMENTS collectent les faits ; la requête ci-dessous montre une explication enregistrée et ses preuves.

![L'explication du 3 avril 2025 dans Neo4j : règles utilisées, événement cité, séance expliquée, prédiction de la veille](captures/neo4j/neo4j_agent_explication_2025_04_03.png)

# 10. Développement de l'application Streamlit

Lancement : `streamlit run dashboard/app.py`. Les données sont mises en cache (`st.cache_data`) : aucun calcul lourd à chaque clic. Si Neo4j n'est pas lancé, l'application l'indique et passe en mode hors ligne ; si un fichier manque, un message dit quelle commande lancer.

| Vue | Contenu |
|---|---|
| 1. Tableau de bord financier | indicateurs clés, cours, volume, analyse exploratoire, 17 chocs vérifiés |
| 2. Analyse des indicateurs | SMA 7 et 20, RSI avec seuils 30/70, volatilité |
| 3. Résultats prédictifs | comparaison des modèles, volatilité, SHAP, Monte Carlo |
| 4. Graphe de connaissances | validation de l'ontologie, schéma, exécution des requêtes R1 à R7 |
| **5. Pourquoi ?** | choix d'une chute, explication, puis le raisonnement en onglets : faits et sources, poids (bêta, SHAP), règles évaluées, texte |
| **6. Copilot (chat IA)** | questions libres sur les résultats, outils appelés étape par étape, chiffres vérifiés, rapports à gabarit fixe (section 10.1) |

![Vue 1 : tableau de bord](captures/streamlit/streamlit_vue1.png)

![Vue 5 : l'agent explicatif](captures/streamlit/streamlit_vue5.png)

![Vue 5, onglet « Poids des causes » : bêta et SHAP du modèle de risque](captures/streamlit/streamlit_pourquoi_3.png)

![Vue 5, onglet « Règles » : chaque règle, sa condition, la valeur observée](captures/streamlit/streamlit_pourquoi_4.png)

## 10.1 Vue 6 : le Copilot, dialoguer avec les résultats

Les vues 1 à 5 répondent aux questions prévues par leurs graphiques. Le Copilot permet de poser une question libre sur les résultats du projet (« Ridge_Vol est-il vraiment meilleur que GARCH ? », « Pourquoi tous les modèles ont-ils un R² proche de 0 ? ») et d'obtenir une réponse chiffrée et sourcée. Il s'appuie sur un LLM accessible gratuitement par l'API Groq (modèle `openai/gpt-oss-120b`), mais ce LLM ne fournit aucun chiffre lui-même (code dans `src/copilot/`, guide dans `docs/Guide_Copilot.md`) :

1. **Choisir des outils.** Le LLM choisit parmi 15 outils Python en lecture seule : métriques des modèles, backtest de la VaR, chutes expliquées par l'agent, données de marché, requêtes Cypher R1 à R7, passages du rapport, test de Diebold-Mariano recalculé en direct, scénario « et si ? » sur le bêta, mémoire des analyses déjà vérifiées.
2. **Rédiger.** La réponse suit un format fixe : une réponse courte, un tableau *Élément / Valeur / Source*, une analyse et ses limites. Chaque affirmation est étiquetée [Mesuré] (valeur d'un outil) ou [Hypothèse] (interprétation).
3. **Vérifier.** Un vérificateur extrait chaque nombre de la réponse et le cherche dans les résultats des outils. Si un nombre est introuvable, le LLM doit le sourcer ou le retirer ; sinon il reste marqué ⚠️ et un avertissement s'affiche. Seules les réponses entièrement vérifiées sont gardées en mémoire.

Sans clé Groq ou sans connexion, le Copilot passe en mode hors ligne : il choisit les outils par mots-clés et affiche leurs valeurs brutes. La vue propose aussi des rapports à gabarit fixe (fiche AAPL, modélisation, risque, « Pourquoi ? »), remplis par code et téléchargeables en Markdown.

**Agent explicatif et Copilot : deux rôles différents.**

| | Agent explicatif (vue 5) | Copilot (vue 6) |
|---|---|---|
| Question traitée | une seule : pourquoi cette chute ? | toute question sur les résultats du projet |
| Fonctionnement | 5 étapes fixes et 14 règles écrites à la main, sans LLM | un LLM choisit des outils, puis rédige |
| Production | `models/explanations.json` (65 explications) et nœuds `Explanation` dans Neo4j, calculés une fois pour toutes | une réponse à la demande, dans une conversation avec mémoire |
| Texte | phrases types, entièrement déterministes | rédaction libre, contrôlée par le vérificateur de chiffres |
| Croisement des résultats | non : une chute à la fois | oui : modèles, risque, graphe, agent et rapport dans une même réponse |
| Garantie | chaque mot vient d'une règle ou d'un fait | chaque chiffre vient d'un outil ; l'interprétation peut rester discutable |

Les deux se complètent : pour une question « pourquoi ? », le Copilot appelle l'agent (outil `chutes_aapl`) et reformule son explication sans en changer les causes ni les chiffres.

![Vue 6 : le Copilot, ses questions d'exemple et ses paramètres (modèle Groq, mémoire, état de Neo4j)](captures/streamlit/streamlit_copilot.png)

![Conversation 1 : le Copilot appelle l'agent explicatif pour la chute du 3 avril 2025 ; les 24 chiffres cités sont retrouvés dans le résultat de l'outil](captures/streamlit/copilot_conv_chute.png){width=55%}

![Conversation 2 : le Copilot croise le tableau des métriques de volatilité et un test de Diebold-Mariano qu'il recalcule en direct (p ≈ 0,056) : Ridge_Vol fait mieux que GARCH, sans écart significatif au seuil de 5 %](captures/streamlit/copilot_conv_ridge_garch.png){width=60%}

![Conversation 3 : R² de test des 12 modèles de rendement, lus dans models/modeling_summary.json](captures/streamlit/copilot_conv_r2.png){width=50%}

## 10.2 Tests et reproductibilité

**Tests :** 82 tests automatisés (`pytest`) couvrent les données, l'absence de fuite, les métriques, l'ontologie (SHACL), l'import Neo4j, les 6 vues Streamlit, l'agent (règles, SHAP exact, traçabilité, cohérence graphe / CSV), le Copilot (vérificateur de chiffres, outils, boucle avec un client LLM simulé, mode hors ligne) et les contrôles complémentaires (modèles dégénérés, rendement composé, puissance statistique, stratégie, versions figées).

**Reproductibilité.** Toutes les dépendances sont figées (`requirements.txt`, `==`) aux versions qui ont créé les modèles sauvegardés, et l'image Docker utilise la même version de Python (3.13) : un fichier `.pkl` scikit-learn n'est pas garanti d'une version à l'autre. La date de fin d'entraînement utilisée par l'agent est lue dans `models/modeling_summary.json` et non écrite en dur. Neo4j ne démarre pas sans mot de passe défini dans `.env` et ses ports ne sont publiés que sur la machine locale.

# 11. Difficultés rencontrées et limites

- **Rendement imprévisible à un jour.** Aucun modèle ne bat significativement la baseline : c'est un résultat, pas un échec, mais il faut le défendre. Avec 225 séances de test, un petit signal (R² < 3,5 %) passerait inaperçu : c'est une absence de preuve, pas une preuve d'absence.
- **Modèles dégénérés.** Lasso, ElasticNet et LightGBM se ramènent à la moyenne historique ; ils sont conservés pour la traçabilité mais signalés comme tels.
- **Échantillon de test court.** Les conclusions sur la stratégie à volatilité gérée et sur la couverture de la VaR portent sur 225 à 450 séances, dans un marché surtout haussier.
- **Une seule action.** Les conclusions valent pour Apple sur 2020-2026 ; d'autres actions ou périodes pourraient différer.
- **Agent explicatif :** règles et seuils écrits à la main ; liste d'événements incomplète (47 chutes sur 65 sans événement sourcé : le niveau de preuve repose alors sur la décomposition de marché) ; un événement le même jour n'est pas une preuve de causalité ; aucune explication n'est encore validée contre une source externe ; la détection mélange deux critères selon l'époque (la VaR n'existe que sur les 450 dernières séances) ; bêta fixe ; SHAP explique le modèle, pas le marché ; 2 règles sur 14 ne s'écrivent pas simplement en SWRL.
- **Copilot :** il dépend d'un service externe (API Groq, quota gratuit d'environ 8 000 jetons par minute, d'où des attentes sur les questions qui appellent plusieurs outils) ; le vérificateur contrôle les chiffres, pas le raisonnement, d'où les étiquettes [Hypothèse] ; les données s'arrêtent au 27 novembre 2026.
- **Périmètre.** Le projet dépasse le cahier des charges (modèles supplémentaires, Monte Carlo, contexte de marché) : ces ajouts sont présentés comme bonus, les livrables imposés restant au centre.

# 12. Conclusion et perspectives

Le système va des données brutes à un tableau de bord interactif en passant par l'apprentissage, l'ontologie et le graphe. Ses résultats sont nets : le rendement du lendemain n'est pas prévisible (R² proche de 0, conforme à l'efficience des marchés), le risque l'est en partie (R² de 9,4 % pour l'amplitude), le graphe permet d'expliquer après coup les fortes baisses, en disant à chaque fois sur quel niveau de preuve repose l'explication (18 sur 65 citent un événement sourcé, 22 reposent sur la décomposition de marché), et le Copilot rend l'ensemble interrogeable en langage naturel sans qu'aucun chiffre ne vienne de la mémoire du LLM. Le ML apporte l'apprentissage, le graphe la mémoire et le raisonnement, et leur combinaison donne un système qui prédit ce qui peut l'être et explique ce qui ne peut pas l'être.

**Perspectives.** Compléter le fichier d'événements et vérifier un échantillon d'explications contre la presse de l'époque ; estimer un bêta glissant ; expliquer aussi les hausses ; utiliser la structure du graphe comme variables d'apprentissage (pairs, événements à venir) ; mesurer la fiabilité du Copilot sur son banc d'essai de 30 questions face au même LLM sans outils, puis l'autoriser à écrire ses propres requêtes Cypher en lecture seule ; stocker les erreurs de prévision dans le graphe pour réentraîner là où le modèle se trompe.

**Références.** Fama (1970), *Efficient Capital Markets*, Journal of Finance. Diebold et Mariano (1995), *Comparing Predictive Accuracy*, JBES. Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*, Journal of Financial Econometrics. Garman et Klass (1980), *On the Estimation of Security Price Volatilities*, Journal of Business. Lundberg et Lee (2017), *A Unified Approach to Interpreting Model Predictions*, NeurIPS. Moreira et Muir (2017), *Volatility-Managed Portfolios*, Journal of Finance. Wilder (1978), *New Concepts in Technical Trading Systems*.
