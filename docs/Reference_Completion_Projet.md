# Document de référence : compléter le projet (version 2)

*Équipe : A, I, B. Base de travail : `projet_v2/projet_ml_v2.zip`.*

---

## 1. Où en est le projet

| Bloc du cahier des charges | État | Reste à faire |
|---|---|---|
| Données brutes + préparées | ✅ fait (v2 allégée) | — |
| Notebooks 01 et 02 | ✅ exécutés sans erreur | Relecture des commentaires |
| Modèles (Linéaire, Random Forest, baseline) | ✅ réentraînés en v2 | Mettre à jour les chiffres du rapport |
| Ontologie OWL | ✅ fichier généré et validé (SHACL) | **Ouverture dans Protégé, raisonneur HermiT, captures** |
| Graphe Neo4j | 🟡 script prêt | **Lancer Neo4j, importer, captures du graphe** |
| Requêtes Cypher R1–R7 | 🟡 code prêt | **Exécuter, capturer, vérifier les chiffres** |
| Application Streamlit | ✅ 4 vues, tests OK | Test sur machine propre + captures |
| README, requirements | ✅ | Figer les versions |
| Rapport final | 🟡 Markdown sans figures | **Mise à jour v2 + figures + export PDF** |
| Présentation orale | 🟡 plan Markdown | **Vraies slides + répétition** |

---

## 2. Ce qui a changé en version 2

### 2.1. Les 6 variables retirées

| Variable | Pourquoi on l'a retirée |
|---|---|
| `Log_Return` | Corrélation de **1,000** avec `Return` : c'est la même information. |
| `Intraday_Return` | `Return ≈ Overnight_Gap + Intraday_Return` : une des trois est de trop (VIF > 4 800). On garde `Return`, imposé par le cahier, et `Overnight_Gap`, qui a un sens métier fort. |
| `Parkinson_Vol` | Corrélation de **0,988** avec `GarmanKlass_Vol`. Garman-Klass utilise 4 prix au lieu de 2 : c'est l'estimateur le plus précis. |
| `Vol_Ratio_5_20` | Simple division de deux variables déjà présentes. Avant-dernière en importance. |
| `Momentum_5d` | ≈ somme des 5 derniers rendements, déjà présents en « lags » (VIF 334). Importance par permutation négative. |
| `DayOfWeek` | Dernière en importance. Aucun effet jour de semaine sur Apple. Il reste calculé dans l'EDA pour le montrer. |

### 2.2. Résultat : mêmes performances, modèle plus simple

| Indicateur | v1 (23 variables) | v2 (18 variables) |
|---|---|---|
| Colinéarité maximale (VIF) | 7 255 | **82** |
| Random Forest, R² validation (rendement) | +0,54 % | **+0,94 %** |
| Random Forest, RMSE test (rendement) | 0,016341 | **0,016331** |
| Régression linéaire, R² test | -3,02 % | -3,34 % |
| Modèle retenu | moyenne historique | moyenne historique (inchangé, DM p = 0,697) |
| Meilleur modèle de volatilité, R² test | LightGBM_Vol +6,70 % | LightGBM_Vol +5,75 % (p = 0,037) |
| Ridge_Vol, R² test | +5,34 % (p = 0,024) | +5,02 % (p = 0,022) |

**Phrase pour l'oral :** « Nous avons retiré 6 variables redondantes. Les performances restent identiques à l'intérieur du bruit statistique, mais la colinéarité est divisée par 90. À performance égale, on préfère le modèle le plus simple. »

### 2.3. Pourquoi on garde chacune des 21 variables restantes

**Les 7 variables imposées par le cahier des charges (gardées par obligation et testées dans l'ablation « Base-7 »)**

| Variable | Pourquoi on la garde |
|---|---|
| `Return` | Imposée. C'est la base de la cible et de tous les indicateurs. |
| `SMA_7`, `SMA_20` | Imposées. Utilisées pour l'EDA, Streamlit et le graphe. **Exclues du jeu de modélisation stationnaire**, car elles sont en dollars (VIF ≈ 180) ; elles y sont remplacées par leurs ratios. |
| `RSI_14` | Imposée. N°5 en SHAP pour la volatilité (v2) : les excès de RSI précèdent les journées agitées. Sert aux requêtes Cypher R2. |
| `Volatility_20` | Imposée. **N°2 en SHAP pour le rendement** (v2). C'est la mesure de risque de référence et elle définit le régime `HighVolRegime` du graphe. |
| `Volume` | Imposé. Utilisé dans Base-7 et Streamlit, et remplacé dans le jeu stationnaire par `Relative_Volume`. |
| `High_Low_Range` | Imposée. **N°3 en SHAP pour la volatilité** (v2). Entrée du modèle HAR. |

**Les 14 variables ajoutées et conservées**

| Variable | Famille | Pourquoi on la garde (preuve v2) |
|---|---|---|
| `Close_SMA20_Ratio` | Tendance | **N°1 en SHAP pour le rendement**, n°2 en permutation. C'est la version stationnaire de la SMA_20. |
| `SMA7_SMA20_Ratio` | Tendance | Croisement de moyennes en pourcentage. Remplace SMA_7 et SMA_20 en dollars. C'est le signal le plus utilisé par les traders. |
| `Momentum_20d` | Tendance | **N°1 en permutation pour le rendement** et n°3 en SHAP. C'est l'effet momentum documenté (Jegadeesh et Titman, 1993). |
| `MACD_Signal` | Tendance | N°5 en permutation pour le rendement et **n°2 en permutation pour la volatilité**. |
| `Overnight_Gap` | Décomposition | Capte les chocs de résultats publiés après la clôture. Très peu colinéaire (VIF 1,5). Utile pour expliquer les séances extrêmes. |
| `GarmanKlass_Vol` | Volatilité | **N°1 absolu pour la volatilité** (SHAP et permutation). C'est la variable la plus importante du projet. |
| `Realized_Vol_5d` | Volatilité | N°5 en SHAP pour le rendement. Entrée obligatoire du modèle HAR (Corsi, 2009). |
| `BB_Width` | Volatilité | Seule mesure de dispersion **des prix**, et non des rendements. Signale les phases de compression. VIF 1,7. |
| `Return_Squared` | Volatilité | Mesure instantanée de la variance. Matérialise le regroupement de volatilité (autocorrélation 0,16, Ljung-Box p ≈ 10⁻³¹). |
| `Return_Lag1`, `Return_Lag2`, `Return_Lag3`, `Return_Lag5` | Mémoire | Test direct de l'efficience des marchés : le Lasso les élimine, ce qui **démontre** que le passé ne prédit pas le rendement. `Return_Lag5` est n°4 en SHAP et en permutation. |
| `Relative_Volume` | Liquidité | **N°2 en SHAP pour la volatilité** : un volume anormal annonce des mouvements amples. |

---

## 3. Répartition du travail entre A, I et B

Principe : **chacun est propriétaire d'un bloc de fichiers**, pour limiter les conflits Git.

### 👤 A : Données et Intelligence artificielle (couches 1 à 3)

**Fichiers dont A est propriétaire :** `src/data_*.py`, `src/modeling.py`, `src/build_notebooks.py`, `notebooks/`, `data/`, `models/`

| # | Tâche | Livrable |
|---|---|---|
| A1 | Relire les notebooks 01 et 02 en v2 et vérifier que chaque graphique est commenté (exigence 6.5) | Notebooks validés |
| A2 | Produire le **tableau comparatif officiel** Linéaire / Random Forest / Baseline zéro (MAE, RMSE, R² sur validation et test), mis en avant | Tableau pour le rapport |
| A3 | Mettre à jour les **sections 2 à 6 du rapport** avec les chiffres v2 (source : `models/modeling_summary.json` et `docs/CHANGELOG_v2.md`) | Sections 2 à 6 |
| A4 | Exporter les figures des notebooks en PNG dans `docs/figures/` | ~7 figures |
| A5 | Préparer les réponses du jury sur les données et la modélisation (s'appuyer sur `reference_preparation_donnees.md`) | Fiche oral |

### 👤 I : Ingénierie des connaissances (couches 4 et 5)

**Fichiers dont I est propriétaire :** `src/ontology_builder.py`, `ontology/`, `knowledge_graph/`, `docker-compose.yml`

| # | Tâche | Livrable |
|---|---|---|
| I1 | Ouvrir `ontology/financial_ontology.owl` dans **Protégé** ; lancer le raisonneur **HermiT** (Reasoner → HermiT → Start) | Ontologie cohérente |
| I2 | **Captures Protégé** : hiérarchie des classes, propriétés d'objet (domaine et portée), propriétés de données, quelques individus, résultat du raisonneur | ≥ 5 captures |
| I3 | Lancer Neo4j : copier `.env.example` en `.env`, choisir un mot de passe, puis `docker compose up -d neo4j` et `python -m knowledge_graph.import_graph` | Graphe peuplé |
| I4 | **Capture du graphe** dans Neo4j Browser (`CALL db.schema.visualization()` + un extrait AAPL → séances → prédictions) | 2 à 3 captures |
| I5 | Exécuter **R1 à R7** de `cypher_queries.cypher`, faire **une capture par requête** et vérifier que les chiffres du rapport (146, 61, 70 séances…) sont toujours exacts | 7 captures + chiffres |
| I6 | Rédiger les **sections 7 à 9 du rapport** : justification de l'ontologie, différence entre classe, propriété d'objet, propriété de données et individu, intérêt du graphe par rapport à un tableau, objectif, code, capture et interprétation de chaque requête | Sections 7 à 9 |

### 👤 B : Intégration, interface et livrables (couche 6 et rendu)

**Fichiers dont B est propriétaire :** `dashboard/`, `tests/`, `README.md`, `requirements.txt`, `docs/` (mise en forme finale)

| # | Tâche | Livrable |
|---|---|---|
| B1 | Créer le **dépôt Git** et inviter A et I (voir section 5) | Dépôt prêt |
| B2 | Tester l'installation **sur une machine propre** : `pip install -r requirements.txt`, puis `streamlit run dashboard/app.py`, avec et sans Neo4j | Installation validée |
| B3 | **Figer les versions** dans `requirements.txt` (`pip freeze`, en ne gardant que les paquets utiles) | requirements.txt |
| B4 | **Captures Streamlit** : les 4 vues, plus le mode hors ligne de Neo4j | ~6 captures |
| B5 | Rédiger les **sections 1, 10, 11 et 12 du rapport** (introduction, Streamlit, difficultés, conclusion) | Sections 1, 10 à 12 |
| B6 | **Assembler le rapport final** (intégrer les sections de A et I, les figures et les captures) et l'exporter en PDF | Rapport PDF |
| B7 | Construire les **slides** à partir de `docs/Presentation_Orale.md` | Diaporama |
| B8 | Préparer le **zip de rendu final** (sans `.env`, `__pycache__` ni `.pytest_cache`) | Zip final |

### Ordre et calendrier conseillés

| Étape | A | I | B |
|---|---|---|---|
| **Jour 1** | Clone + A1 | Clone + I1, I3 | **B1** (avant tout le monde), puis B2 |
| **Jours 2-3** | A2, A3, A4 | I2, I4, I5 | B3, B4, B5 |
| **Jour 4** | Relecture des sections de I | Relecture des sections de A | **B6** : assemblage du rapport, puis B7 |
| **Jour 5** | Répétition de l'oral à 3 + B8 (rendu) | ← | ← |

**Dépendances à respecter :**
- I5 dépend de I3 : il faut d'abord que le graphe soit peuplé.
- B6 dépend de A3, A4, I2, I4, I5, I6 et B5.
- Si A réentraîne les modèles, I doit **relancer l'import Neo4j**, car les prédictions changent.

### Répartition de l'oral (13 livrables, environ 15 minutes)

| Partie | Qui | Durée |
|---|---|---|
| Problématique, données, préparation, indicateurs | A | 4 min |
| Modélisation, résultats, rendement vs volatilité | A | 3 min |
| Ontologie, graphe, requêtes Cypher (démo Neo4j) | I | 4 min |
| Démo Streamlit, architecture, limites, conclusion | B | 4 min |

---

## 4. Points d'attention pour tous

1. **Ne jamais commiter `.env`** : le mot de passe Neo4j doit rester hors des fichiers livrés (exigence 9.4). Le `.gitignore` le bloque déjà.
2. **Ne pas modifier les `.ipynb` à la main** : ils sont générés par `src/build_notebooks.py`. On modifie ce script, puis on régénère et on réexécute (voir le README).
3. **Une seule personne (A) relance le pipeline** (`src.data_preparation` puis `src.modeling`). Sinon, les fichiers `.pkl` et `.json` entrent en conflit.
4. **Présenter d'abord ce qui est obligatoire** (Linéaire + Random Forest + baseline zéro), puis les extensions (Ridge, LightGBM, HAR, SHAP…) comme bonus.
5. **Captures** : les ranger dans `docs/captures/` avec un nom explicite, par exemple `I_cypher_R2_rsi70.png`, `B_streamlit_vue3.png` ou `I_protege_hierarchie.png`.

---

## 5. Collaborer avec Git

### Mise en place (B, le jour 1)
1. Créer un dépôt **privé** sur GitHub (par exemple `financial-cognitive-system`).
2. Décompresser `projet_ml_v2.zip`, puis `git init`, `git add .`, `git commit -m "v2 : dataset allégé"` et `git push`.
3. Settings → Collaborators : inviter A et I.
4. Settings → Branches : protéger `main` (aucun push direct, une Pull Request obligatoire avec 1 relecture).

### Travail quotidien (tout le monde)
```bash
git checkout main && git pull                  # partir de la dernière version
git checkout -b I/cypher-captures              # une branche par tâche : <initiale>/<sujet>
# ... travailler ...
git add docs/captures/ knowledge_graph/
git commit -m "I5: captures et vérification des requêtes R1-R7"
git push -u origin I/cypher-captures
# Ouvrir une Pull Request sur GitHub → relecture par un autre membre → merge
```

### Conventions
- **Nom de branche** : `A/...`, `I/...`, `B/...`
- **Message de commit** : `<code tâche>: <ce qui est fait>`, par exemple `A3: chiffres v2 section 6`.
- **Relecture croisée** : A relit I, I relit B, B relit A.
- **Rapport** : chacun écrit ses sections dans un fichier séparé (`docs/rapport/sections_A.md`, `sections_I.md`, `sections_B.md`) pour éviter les conflits. B les assemble au jour 4.
- **Suivi** : un tableau GitHub Projects (ou un simple tableau partagé) avec les colonnes « À faire », « En cours » et « Fait », et les codes A1 à B8.

### Sans GitHub ?
Un dossier partagé (Google Drive ou OneDrive) peut suffire, à condition de garder les mêmes règles : chacun ne modifie que **ses** fichiers, et B fait l'assemblage final.
