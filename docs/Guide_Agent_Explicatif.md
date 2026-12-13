# Guide de l'agent explicatif

Ce guide explique comment fonctionne l'agent qui répond à la question « Pourquoi Apple a-t-elle chuté tel jour ? », d'où vient chacune de ses conclusions, et comment le modifier vous-mêmes (ajouter une règle, un événement, un fait). Il est écrit pour être lu avant l'oral et gardé ouvert pendant que vous travaillez sur le code.

## Sigles utilisés

| Sigle | Signification | En une phrase |
|---|---|---|
| AAPL | Symbole boursier d'Apple Inc. | L'action étudiée. |
| LLM | Large Language Model (grand modèle de langage) | Un modèle comme ChatGPT ou Gemini. **L'agent n'en utilise pas.** |
| VaR | Value at Risk (valeur à risque) | Perte qu'on ne devrait dépasser qu'un jour sur 20 (VaR à 95 %). |
| SHAP | SHapley Additive exPlanations | Méthode qui répartit une prédiction entre les variables qui l'ont produite. |
| RSI | Relative Strength Index (indice de force relative) | Entre 0 et 100 ; au-dessus de 70, l'action a beaucoup monté (surachat). |
| SMA | Simple Moving Average (moyenne mobile simple) | Moyenne des derniers cours de clôture (7 ou 20 séances). |
| VIX | CBOE Volatility Index | « Indice de la peur » : volatilité attendue du S&P 500. |
| S&P 500 | Standard & Poor's 500 | Indice des 500 grandes entreprises américaines ; ici mesuré via l'ETF SPY. |
| ETF | Exchange-Traded Fund (fonds coté) | Fonds qui réplique un indice. |
| FOMC | Federal Open Market Committee | Comité de la Réserve fédérale (Fed) qui fixe les taux d'intérêt. |
| CPI | Consumer Price Index (indice des prix à la consommation) | Mesure de l'inflation américaine. |
| OWL | Web Ontology Language | Langage standard pour écrire une ontologie (lu par Protégé). |
| SWRL | Semantic Web Rule Language | Langage de règles « si … alors … » ajouté à OWL. |
| SHACL | Shapes Constraint Language | Langage pour vérifier que les données respectent un schéma. |
| TOML | Tom's Obvious Minimal Language | Format de fichier de configuration lisible (comme un .ini amélioré). |
| CSV | Comma-Separated Values | Fichier tableur en texte. |
| JSON | JavaScript Object Notation | Format texte de données structurées. |

---

## 1. Ce que fait l'agent, en une minute

On lui donne une date (ou il trouve lui-même les chutes). Il rend un texte comme celui-ci, et la trace complète de son raisonnement :

```
Le 3 avril 2025, Apple (AAPL) a perdu 9,2 %.
Environ 65 % de la baisse s'explique par le marché (bêta 1,23 × S&P 500 -4,9 % = -6,0 %) et 35 % est propre à Apple (-3,2 %).
Causes identifiées :
  1. Une annonce de politique commerciale a touché les marchés : « Annonce des droits de douane « réciproques » par les États-Unis » (source : Maison-Blanche, fiche d'information du 2 avril 2025).
  2. Tout le marché a chuté le même jour (S&P 500 : -4,9 %) : la baisse d'Apple s'inscrit dans un mouvement général.
  3. L'indice de la peur VIX a bondi de +33,3 % (niveau 30,0 points) : les investisseurs ont vendu les actifs risqués.
  4. Les pairs du secteur ont aussi reculé (moyenne Microsoft et NVIDIA : -5,1 %) : la pression vient du secteur technologique.
Facteurs aggravants :
  - Le volume échangé a atteint 1,9 fois sa moyenne sur 20 séances : beaucoup de vendeurs pressés.
Ce que le modèle avait prévu :
  - Le modèle de risque n'avait pas anticipé une telle perte : la VaR à 95 % prévue la veille était de 3,1 %, la perte l'a dépassée.
  - La veille, le modèle Ridge_Vol prévoyait une amplitude de 1,5 % (moyenne habituelle 1,3 %). Variables qui ont le plus pesé (SHAP) : volatilité Garman-Klass (+0,15 pt), signal MACD (+0,07 pt), volume relatif (−0,06 pt).
Niveau de preuve : forte (un événement daté et sourcé est relié à la séance ; c'est une co-occurrence, pas une preuve de causalité).
```

**Il n'y a aucun LLM.** Chaque phrase vient d'une règle écrite à l'avance ; chaque chiffre vient d'un fait dont on connaît la source. C'est pour cela qu'on peut défendre chaque mot devant un jury.

### Comment le lancer

```powershell
python -m knowledge_graph.import_graph                 # peuple Neo4j (+ couche de l'agent)
python -m src.explainer.agent --date 2025-04-03        # une séance (lit Neo4j s'il est lancé)
python -m src.explainer.agent --date 2025-04-03 --trace  # + la trace complète en JSON
python -m src.explainer.agent --date 2025-04-03 --csv  # sans Neo4j (lit les CSV)
python -m src.explainer.agent --toutes --ecrire-graphe # toutes les chutes -> models/explanations.json + nœuds Explanation
streamlit run dashboard/app.py                         # vue 5 « Pourquoi ? »
pytest tests/test_explainer.py -v                      # 10 tests de l'agent
```

---

## 2. Où est le code (architecture)

```text
config/explanation_rules.toml      <- LES RÈGLES (le seul fichier à modifier pour ajouter une règle)
data/events_calendar.csv           <- les événements datés et sourcés
src/explainer/
  config.py          seuils et chemins de fichiers, commentés
  facts.py           la liste des « faits » utilisables dans les règles (catalogue FAITS)
  events.py          lecture des événements + calcul de la « séance d'impact »
  detection.py       ÉTAPE 1 : détecter les chutes
  evidence.py        ÉTAPE 2 : collecter les faits (4 requêtes Cypher, ou CSV)
  attribution.py     ÉTAPE 3 : bêta (part marché / part Apple) et SHAP du modèle de risque
  rules.py           ÉTAPE 4 : lire et évaluer les règles
  narration.py       ÉTAPE 5 : rédiger le texte avec des phrases types
  agent.py           le chef d'orchestre (enchaîne 1 à 5, construit la trace)
  graph_writer.py    écrit dans Neo4j : contexte, Event, ExplanationRule, Explanation
  ontology_extension.py  ajoute à l'ontologie OWL les classes, les règles et leur version SWRL
dashboard/why_view.py  la vue « Pourquoi ? » (affichage seulement)
knowledge_graph/explanation_queries.cypher  les requêtes de l'agent, à coller dans Neo4j Browser
tests/test_explainer.py  les tests
```

Chaque module ne fait qu'une chose. Pour comprendre une étape, il suffit de lire un fichier de 100 à 200 lignes.

![Le raisonnement en 5 étapes](figures/f9_agent.png)

---

## 3. Le raisonnement, étape par étape

### Étape 1 : Détecter (`detection.py`)

**Question :** quelles séances méritent une explication ?

Une séance est retenue si au moins un des deux critères est vrai :

| Critère | Règle | Pourquoi ce seuil |
|---|---|---|
| Seuil | rendement ≤ −3 % | C'est le seuil de la requête Cypher R3 imposée par le cahier des charges. |
| VaR | perte > VaR à 95 % prévue la veille | Le modèle Monte Carlo disait « pas plus de X % 19 jours sur 20 » ; s'il a été dépassé, la séance est anormale *par rapport à ce qui était attendu*. Disponible sur les 450 dernières séances. |

Résultat : 65 séances (61 sous −3 %, plus 4 séances où seule la VaR a été dépassée). La raison est gardée (« rendement ≤ −3 % + VaR 95 % dépassée »).

### Étape 2 : Collecter les faits (`evidence.py`)

**Question :** que sait-on de cette séance ?

L'agent pose 4 requêtes Cypher au graphe Neo4j :

| Requête | Ce qu'elle lit | Ce qu'elle montre sur l'intérêt du graphe |
|---|---|---|
| `Q_SEANCE` | la séance, **la veille** (relation `NEXT_SESSION`), le régime de volatilité, le bêta d'Apple | on « remonte le temps » en suivant une relation |
| `Q_PAIRS` | le rendement le même jour de Microsoft et NVIDIA | relation `CO_MOVES_WITH` : la notion de « pair » est dans le graphe, pas dans le code |
| `Q_SERIE` | le nombre de baisses d'affilée avant la chute | chemin de longueur variable `NEXT_SESSION*1..15`, pénible en SQL |
| `Q_EVENEMENTS` | les événements reliés à la séance | relation `AFFECTS` entre un `Event` et une `TradingSession` |

Elles produisent 15 faits, chacun avec sa source exacte :

| Fait | Connu | Source dans le graphe |
|---|---|---|
| `rendement` | jour J | `TradingSession.return` |
| `rendement_marche` | jour J | `TradingSession.spxReturn` |
| `variation_vix`, `niveau_vix` | jour J | `TradingSession.vixChange`, `vixLevel` |
| `rendement_pairs` | jour J | moyenne de `pair.return` via `CO_MOVES_WITH` |
| `volume_relatif` | jour J | `exp(TradingSession.relativeVolume)` |
| `rsi_veille`, `volatilite_veille`, `ecart_tendance_veille` | veille | propriétés de la séance reliée par `NEXT_SESSION` |
| `serie_baisses_avant` | veille | longueur du chemin `NEXT_SESSION*` |
| `categories_evenements` | jour J | `Event.category` via `AFFECTS` |
| `var95_prevue`, `vol_prevue` | veille | `TradingSession.var95Predicted`, `volPredicted` |
| `part_marche`, `part_specifique` | calcul | étape 3 |

**« Connu la veille » ou « jour J » ?** C'est important à l'oral. L'agent explique *après coup* : il a le droit d'utiliser ce qui s'est passé le jour même (le marché a baissé, le VIX a bondi). Mais il distingue ce qui était *déjà là avant* (RSI de la veille, volatilité de la veille) de ce qui *arrive en même temps*. Ce n'est pas une prédiction : il n'y a donc pas de fuite d'information.

**Sans Neo4j ?** `collecter_csv` calcule les mêmes 15 faits à partir des fichiers CSV. Le test `test_graphe_et_csv_donnent_les_memes_faits` vérifie qu'on obtient exactement les mêmes valeurs (0 écart sur les 65 chutes).

### Étape 3 : Mesurer le poids des causes (`attribution.py`)

Deux mesures différentes, qu'il ne faut pas confondre.

**A. La décomposition marché / Apple : sur ce qui s'est réellement passé.**

```
rendement d'Apple = bêta × rendement du S&P 500  +  part propre à Apple
```

- Le bêta mesure la sensibilité d'Apple au marché. Il vaut 1,23 : quand le S&P 500 perd 1 %, Apple perd en moyenne 1,23 %. Il est estimé (régression linéaire simple) sur la période d'entraînement seulement (jusqu'au 11 février 2025), pour respecter la règle « on ajuste sur le train ».
- Le 3 avril 2025 : 1,23 × (−4,9 %) = −6,0 % dus au marché, et −9,2 % − (−6,0 %) = −3,2 % propres à Apple. Soit 65 % / 35 %.
- Si le marché monte pendant qu'Apple baisse, la part marché vaut 0 % et toute la baisse est « propre à Apple ».

**B. SHAP sur le modèle de risque : sur ce que le modèle avait prévu la veille.**

Le modèle `Ridge_Vol` prévoit l'amplitude du lendemain |rendement|. SHAP dit quelles variables ont poussé cette prévision vers le haut ou vers le bas. Pour un modèle linéaire, la formule est exacte et simple :

```
contribution(variable) = coefficient × (valeur − moyenne du train) / écart-type du train
prévision = moyenne des prévisions sur le train + somme des contributions
```

Le test `test_shap_lineaire_exact` vérifie que ce calcul donne exactement le même résultat que la bibliothèque `shap` (`LinearExplainer`), et que la somme retombe sur la prévision.

**Pourquoi ne pas utiliser SHAP pour (A) ?** Parce que SHAP explique une *prédiction*, pas la réalité. Le modèle de rendement prédit presque toujours ~0 % (R² proche de 0, comme attendu en finance) : ses valeurs SHAP ne diraient rien de la chute. Le modèle de risque, lui, répond à une vraie question : « la chute était-elle attendue ? ».

### Étape 4 : Raisonner avec les règles (`rules.py` + `config/explanation_rules.toml`)

Une règle = des conditions sur des faits → une cause candidate. Exemple :

```toml
[[regle]]
id = "R01_CHOC_MARCHE"
nom = "Choc de marché général"
famille = "marche"
priorite = 5
logique = "ET"
conditions = [ { fait = "rendement_marche", op = "<=", seuil = -0.02 } ]
phrase = "Tout le marché a chuté le même jour (S&P 500 : {rendement_marche}) : ..."
justification = "Une action suit en grande partie son marché (bêta)..."
```

Les 14 règles sont rangées en 3 familles :

| Famille | Sens | Règles | Poids |
|---|---|---|---|
| `marche` | cause partagée avec tout le marché | R01 choc de marché, R02 peur (VIX), R03 pairs tech, R06 droits de douane, R07 Fed, R08 statistique macro, R14 choc mondial | la part marché (étape 3A) |
| `specifique` | cause propre à Apple | R04 résultats, R05 actualité Apple, R09 baisse propre à Apple | la part Apple (étape 3A) |
| `contexte` | facteur aggravant | R10 surachat la veille, R11 volatilité déjà haute, R12 série de baisses, R13 volume de panique | pas de % (ce n'est pas une cause à part entière) |

**Comment les causes sont classées :** d'abord par le poids de leur famille (si le marché explique 65 %, les causes de marché passent en premier), puis par la `priorite` de la règle. Les règles d'événement ont une priorité plus forte que les constats chiffrés : « droits de douane » est la *cause*, « le S&P 500 a baissé » en est la *manifestation*.

**Niveau de preuve** (`agent.py`, fonction `niveau_preuve`). Ce n'est pas une probabilité que l'explication soit juste : l'agent ne vérifie pas ses causes contre une source externe. Il dit seulement quel type d'élément soutient l'explication (les versions précédentes parlaient de « confiance », ce qui était trop fort) :

- **forte** : au moins un événement daté et sourcé est cité (pour un événement de marché, le S&P 500 doit aussi avoir baissé d'au moins 0,5 %) ;
- **moyenne** : pas d'événement, mais une règle de marché s'applique et la décomposition bêta × S&P 500 attribue au marché au moins 50 % de la baisse. C'est une mesure statistique (*combien* la baisse accompagne le marché), pas une cause identifiée ;
- **faible** : des règles se déclenchent mais rien ne les confirme ;
- **insuffisante** : aucune règle ne s'applique. L'agent le dit au lieu d'inventer : « la cause reste inconnue avec les données disponibles ».

Sur les 65 chutes : 18 en preuve forte, 22 moyenne, 19 faible, 6 insuffisante.

**Garde-fou contre les attributions automatiques.** Le calendrier contient environ 8 réunions de la Fed par an : sans précaution, toute chute un jour de Fed se verrait attribuer la Fed. Les règles R07 (Fed), R08 (statistique macroéconomique) et R14 (choc mondial) exigent donc aussi que le marché ait baissé (S&P 500 ≤ −0,5 %).

**Les règles sont aussi dans l'ontologie.** `ontology_extension.py` lit le même fichier TOML et crée :

1. un individu de la classe `ExplanationRule` par règle (avec sa condition, sa phrase, sa justification) ;
2. une règle SWRL quand c'est possible (12 sur 14), par exemple :
   `TradingSession(?s) ∧ spxReturn(?s, ?x) ∧ swrlb:lessThanOrEqual(?x, -0.02) → suggestsCause(?s, R01_CHOC_MARCHE)`.
   Elles sont visibles dans l'onglet *SWRLTab* de Protégé. R03 (moyenne des pairs) et R12 (série de longueur variable) ne s'écrivent pas simplement en SWRL : c'est une limite connue de SWRL, à citer à l'oral.

Il n'y a donc qu'une seule source de règles (le fichier TOML), exécutée en Python et déclarée dans l'ontologie.

### Étape 5 : Rédiger (`narration.py`)

Le texte est un assemblage de :
- la phrase `phrase` de chaque règle déclenchée, où `{rendement_marche}` est remplacé par la valeur formatée (« -4,9 % ») et `{evenements}` par le titre et la source des événements ;
- des modèles de phrases fixes du dictionnaire `MODELES` (titre, décomposition, VaR, SHAP, niveau de preuve).

Rien d'autre. Si une phrase vous semble fausse, elle vient forcément d'une règle ou d'un modèle que vous pouvez lire et corriger.

---

## 4. D'où vient chaque conclusion : la trace

Chaque explication contient une `trace` (affichée dans les onglets de la vue « Pourquoi ? » et téléchargeable en JSON) :

| Étape | Ce que contient la trace |
|---|---|
| 2. Faits | chaque fait, sa valeur, s'il est connu la veille ou le jour J, **sa source exacte** ; les événements ; le texte des requêtes Cypher et leurs paramètres |
| 3. Poids | bêta, part marché, part Apple ; date de la prévision, valeur de base et contribution SHAP de chaque variable |
| 4. Règles | **les 14 règles**, déclenchées ou non, avec pour chaque condition la valeur observée et vrai/faux, plus la justification |
| 5. Texte | les modèles utilisés |

Dans Neo4j, l'explication est aussi un nœud relié à ses preuves :

```cypher
MATCH (x:Explanation {explanationId: 'EXPL_AAPL_2025-04-03'})-[r]->(n) RETURN x, r, n
```

`(Explanation)-[:EXPLAINS]->(TradingSession)`, `-[:CITES]->(Event)`, `-[:USES_RULE]->(ExplanationRule)`, `-[:BASED_ON]->(Prediction)` (la prédiction du modèle retenu émise la veille).

---

## 5. Comment contribuer

### 5.1 Ajouter un événement (le plus simple, et le plus utile)

Sur les 65 chutes, 47 ne citent aucun événement sourcé (22 en preuve « moyenne », 19 « faible », 6 « insuffisante ») : il manque souvent la ligne. Exemple réel : le 16 janvier 2025 (−4,0 %), le marché n'a presque pas bougé (−0,2 %), donc 94 % de la baisse est propre à Apple, mais l'agent ne sait pas pourquoi.

1. Cherchez la cause dans la presse financière (Reuters, Bloomberg, CNBC, Les Échos).
2. Ajoutez une ligne dans `data/events_calendar.csv` :
   ```
   date,moment,categorie,titre,description,source,url
   2025-01-16,avant_ouverture,ACTUALITE_APPLE,"Titre court","Une phrase","Nom du média, date","https://..."
   ```
   - `moment` : `avant_ouverture`, `pendant_seance` (effet le jour même) ; `apres_cloture`, `hors_seance` (effet à la séance suivante).
   - `categorie` : `RESULTATS`, `FED`, `POLITIQUE_COMMERCIALE`, `DONNEE_MACRO`, `ACTUALITE_APPLE`, `CHOC_MONDIAL`.
3. Relancez : `python -m knowledge_graph.import_graph` puis `python -m src.explainer.agent --date 2025-01-16`.
4. Vérifiez que le niveau de preuve passe à « forte » et que l'événement est cité avec sa source.

Les dates de résultats d'Apple sont ajoutées automatiquement depuis `data/aapl_earnings_real.csv`. Une ligne écrite à la main pour la même date et la même catégorie remplace la ligne automatique (utile pour préciser « prévisions décevantes »).

### 5.2 Ajouter une règle

Exemple : « la chute arrive juste avant des résultats » (fébrilité avant publication).

1. Vérifiez que le fait existe dans `FAITS` (`src/explainer/facts.py`). Sinon, voir 5.3.
2. Copiez un bloc dans `config/explanation_rules.toml` et changez-le :
   ```toml
   [[regle]]
   id = "R15_AVANT_RESULTATS"
   nom = "Fébrilité avant les résultats"
   famille = "contexte"
   priorite = 5
   logique = "ET"
   conditions = [ { fait = "rsi_veille", op = "<", seuil = 40 } ]
   phrase = "..."
   justification = "..."
   ```
3. Lancez `pytest tests/test_explainer.py` : `test_regles_valides_et_faits_connus` refuse une règle qui cite un fait inconnu, une famille ou un opérateur invalide, avec un message clair.
4. Lancez `python -m src.ontology_builder` : la règle apparaît dans l'ontologie (individu + SWRL si traduisible).
5. Lancez `python -m knowledge_graph.import_graph` : la règle devient un nœud `ExplanationRule`.

### 5.3 Ajouter un fait

Exemple : le rendement du Nasdaq (QQQ) le même jour.

1. `facts.py` : ajoutez une entrée dans `FAITS` (libellé, format, description, moment).
2. `evidence.py` : calculez-le dans `collecter_csv` et dans `collecter_neo4j` (sinon le test de cohérence échoue, c'est voulu).
3. Si le fait doit venir du graphe, ajoutez la propriété dans `graph_writer.enrichir_graphe` et lisez-la dans `Q_SEANCE`.
4. Si vous voulez la règle en SWRL, ajoutez la correspondance dans `ontology_extension._ConstructeurSWRL.traduire`.

### 5.4 Changer un seuil

Tous les seuils sont soit dans la règle (`seuil = ...`), soit commentés dans `src/explainer/config.py` (seuil de détection −3 %, colonne de VaR, date de fin du train, nombre de variables SHAP affichées).

---

## 6. Limites (à dire au jury avant qu'il ne les trouve)

1. **Les règles sont écrites à la main.** Elles reflètent un raisonnement d'analyste, pas une vérité. Les seuils (−2 % pour le marché, +20 % pour le VIX) sont des conventions justifiées dans le fichier, pas des valeurs optimisées.
2. **Les événements ne sont pas exhaustifs.** 47 des 65 chutes ne citent aucun événement. 86 événements (résultats, réunions de la Fed, une quinzaine d'actualités sourcées). Une chute sans événement relié n'est pas forcément inexpliquée : il manque peut-être la ligne.
3. **Corrélation n'est pas causalité.** Que la Fed se réunisse le même jour ne prouve pas qu'elle a causé la baisse. C'est pour cela que l'agent donne un niveau de preuve (et non une « confiance »), cite ses sources, et n'accepte un événement de marché que si le marché a lui aussi baissé. Aucune explication n'a encore été vérifiée une à une contre la presse de l'époque : c'est la prochaine étape de validation.
4. **Le bêta est fixe** (estimé une fois sur le train). En période de crise, la sensibilité d'Apple au marché change.
5. **SHAP explique le modèle, pas le marché.** Si le modèle de risque se trompe, son explication SHAP explique une erreur.
6. **SWRL ne couvre pas tout** : 12 règles sur 14 sont traduites (pas de moyenne ni de chemin de longueur variable en SWRL simple).

## 7. Pistes d'amélioration

- Ajouter les événements manquants (5.1) : c'est la contribution la plus rentable.
- Estimer le bêta sur une fenêtre glissante (ex. 250 séances) au lieu d'une valeur fixe.
- Expliquer aussi les hausses anormales (même architecture, règles symétriques).
- Le dialogue en langage naturel est assuré par le Copilot (`docs/Guide_Copilot.md`) : il appelle l'agent comme un outil et reformule ses explications sans en changer les causes ni les chiffres.
- Mesurer la qualité : pour 20 chutes, comparer la cause donnée par l'agent à celle de la presse.
