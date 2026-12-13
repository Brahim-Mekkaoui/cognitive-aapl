# Méthodes de Monte Carlo (AAPL)

*Le calcul est dans `src/monte_carlo.py`, lancé par `python -m src.monte_carlo` (environ 20 secondes). Les résultats sont dans `models/monte_carlo.json`, le notebook `notebooks/03_Monte_Carlo.ipynb` et un onglet dédié du tableau de bord.*

## Sigles utilisés

| Sigle | Signification |
|---|---|
| **MC** | Monte Carlo : on répète un tirage aléatoire des milliers de fois et on lit le résultat sur la distribution obtenue |
| **VaR** | *Value at Risk* (valeur en risque) : la perte qui ne sera dépassée qu'avec une probabilité donnée (1 % pour une VaR 99 %) |
| **ES** | *Expected Shortfall* (perte moyenne au-delà de la VaR), aussi appelée CVaR (*Conditional Value at Risk*) |
| **VIX** | *CBOE Volatility Index*, l'« indice de la peur » : volatilité attendue du S&P 500 sur 30 jours |
| **GARCH** | *Generalized AutoRegressive Conditional Heteroskedasticity* : modèle de référence de la volatilité |
| **HAR** | *Heterogeneous AutoRegressive* (modèle de Corsi, 2009) |
| **DM** | test de Diebold-Mariano (comparaison de deux prévisions) |
| **MSE / RMSE** | *Mean Squared Error* / *Root Mean Squared Error* (erreur quadratique moyenne / sa racine) |
| **R² OOS** | coefficient de détermination *out-of-sample* (hors échantillon) : part de l'erreur de la baseline supprimée par le modèle |
| **IC** | intervalle de confiance |
| **OOS / walk-forward** | évaluation hors échantillon où l'on réentraîne le modèle toutes les 21 séances en n'utilisant que le passé |

**Protocole commun.** Toutes les évaluations se font sur les 450 dernières séances (de février 2025 à novembre 2026), en walk-forward expansif : départ à 70 % des données et réentraînement toutes les 21 séances. C'est exactement le protocole de l'évaluation des variables exogènes, donc les chiffres sont comparables. Toute calibration (échelle, degrés de liberté) est estimée uniquement sur la fenêtre d'entraînement ; un test automatique le vérifie (`test_calibration_uses_only_training_window`).

---

## 1. VaR et ES par simulation à partir de la volatilité prédite

### Intuition

Ridge_Vol prédit l'amplitude du mouvement de demain, |r(t+1)|, mais pas son signe. Pour un gestionnaire de risque, la vraie question est : « combien puis-je perdre demain, dans 1 % des cas ? ». Monte Carlo fait le pont. On transforme la volatilité prédite en une distribution complète de rendements possibles, on tire 20 000 scénarios pour chaque séance et on lit la perte au 1er percentile.

### Formules

1. **Rendements standardisés (calibration).** Sur la fenêtre d'entraînement, on calcule z = r(t+1) / p̂(t), où p̂(t) est le |rendement| prédit par Ridge_Vol.
   - Loi normale : z ~ N(0, s²), avec s = √(moyenne de z²).
   - Loi de Student : z ~ s · T(ν), avec ν (degrés de liberté) et s estimés par maximum de vraisemblance. Plus ν est petit, plus les queues sont épaisses. On trouve ν ≈ 6, ce qui confirme des queues nettement plus épaisses que la normale.
2. **Simulation.** Pour chaque séance t, on tire N = 20 000 valeurs : r⁽ⁱ⁾ = μ + s · p̂(t) · ε⁽ⁱ⁾, avec ε ~ N(0,1) ou ε ~ T(ν).
3. **Lecture.** VaR(α) = −quantile α des r⁽ⁱ⁾, et ES(α) = −moyenne des r⁽ⁱ⁾ situés sous ce quantile (α = 5 % ou 1 %).

Un test vérifie qu'avec 400 000 tirages, la VaR et l'ES simulées retrouvent les formules exactes de la loi normale à moins de 1,5 % près.

### Backtest (comment savoir si une VaR est bonne ?)

| Test | Question posée | Formule |
|---|---|---|
| **Kupiec** (1995) | Le nombre d'exceptions (perte > VaR) est-il le bon ? | LR = −2 ln[(1−α)^(n−x) α^x / ((1−x/n)^(n−x) (x/n)^x)] ~ χ²(1) |
| **Christoffersen** (1998) | Les exceptions arrivent-elles **groupées** ? Une bonne VaR doit réagir vite pour éviter des exceptions en série. | Rapport de vraisemblance sur les transitions « exception → exception » ~ χ²(1) |
| **Acerbi-Székely** (2014) | L'ES est-elle sous-estimée ? | Z2 = Σ Lₜ·1{Lₜ > VaRₜ} / (T·α·ESₜ) − 1, attendu 0. Sa p-value est elle-même obtenue **par Monte Carlo** : on régénère 2 000 historiques sous l'hypothèse que le modèle est vrai. |
| **Perte quantile** (*pinball loss*) | Quelle VaR est la plus précise ? | moyenne de (α − 1{r < −VaR}) · (r + VaR) ; plus bas = meilleur |

Les modèles comparés : Ridge_Vol avec la loi normale ou de Student, une volatilité constante (moyenne historique, c'est-à-dire la baseline), la simulation historique sur 250 jours (méthode classique des banques) et un GARCH(1,1) à innovations de Student, réestimé toutes les 21 séances.

### Résultats (450 séances hors échantillon)

**VaR 99 %** (4,5 exceptions attendues) :

| Méthode | VaR moy. | ES moy. | Exceptions | Kupiec p | Christoffersen p | Z2 (ES) | Perte quantile ×10⁴ |
|---|---|---|---|---|---|---|---|
| **Ridge + Student (MC)** | 4,21 % | 5,35 % | **6** | **0,50** | 0,06 | **+0,46** | **6,57** (la meilleure) |
| Ridge + normale (MC) | 3,87 % | 4,44 % | 7 | 0,27 | 0,09 | +0,91 | 6,65 |
| GARCH(1,1)-Student | 4,62 % | 6,04 % | 7 | 0,27 | 0,09 | +0,74 | 7,67 |
| Volatilité constante + Student | 4,62 % | 6,38 % | 7 | 0,27 | 0,09 | +0,68 | 7,82 |
| Simulation historique 250 j | 4,47 % | 6,26 % | 8 | 0,14 | 0,12 | +1,14 | 8,25 |

**VaR 95 %** (22,5 exceptions attendues) :

| Méthode | Exceptions | Kupiec p | Christoffersen p | Perte quantile ×10⁴ |
|---|---|---|---|---|
| **Ridge + Student (MC)** | 15 | 0,09 | **0,52** | **19,50** (la meilleure) |
| Ridge + normale (MC) | 14 | **0,049 (rejetée)** | 0,45 | 19,63 |
| GARCH(1,1)-Student | 20 | 0,58 | 0,28 | 21,33 |
| Volatilité constante + Student | 23 | 0,91 | **0,004 (rejetée)** | 22,09 |
| Simulation historique 250 j | 26 | 0,46 | **0,002 (rejetée)** | 22,29 |

![VaR 99 % hors échantillon](figures/mc_var_backtest.png)

**Lecture :**
- **Une VaR plutôt conservatrice.** Ridge + Student a 15 exceptions pour 22,5 attendues (3,3 % au lieu de 5 %), avec un test de Kupiec limite (p ≈ 0,085) : elle est prudente plutôt que parfaitement calibrée. Sur 450 séances, une VaR exacte donnerait entre 14 et 32 exceptions (bande binomiale à 95 %) : les écarts de couverture entre méthodes (14 à 26) restent dans le bruit d'échantillonnage. L'argument solide n'est donc pas la couverture, mais une VaR plus basse en moyenne à couverture acceptable (perte quantile minimale) et des exceptions qui ne se regroupent pas.
- **La loi de Student est nécessaire.** Avec la loi normale, l'échelle est gonflée par les queues épaisses : la VaR 95 % est trop prudente (rejetée par Kupiec) et l'ES 99 % est sous-estimée (Z2 = +0,91). La loi de Student corrige les deux.
- **Ridge rend les exceptions indépendantes.** Avec une volatilité constante ou la simulation historique, les exceptions arrivent en grappes : c'est la crise d'avril 2025, que ces méthodes ne voient pas venir. Le test de Christoffersen les rejette (p = 0,004 et 0,002). La VaR pilotée par Ridge, elle, monte avant les journées agitées, comme on le voit sur la figure.
- **ES 99 % de Ridge + Student** : Z2 = +0,44, p-value Monte Carlo = 0,18, donc l'ES n'est pas significativement sous-estimée. Pour la volatilité constante, p = 0,10.
- **La VaR Ridge + Student a la plus petite perte quantile**, devant GARCH. Le gain est testé par block bootstrap (voir partie 2) :

| VaR Ridge + Student contre… | Gain de perte quantile | p unilatérale | IC 95 % du gain |
|---|---|---|---|
| Volatilité constante (95 %) | +11,7 % | **0,039** | [−1,7 ; +21,8] |
| Simulation historique (95 %) | +12,5 % | **0,030** | [−0,5 ; +23,1] |
| GARCH-Student (95 %) | +8,6 % | **0,028** | [−0,3 ; +15,7] |
| Volatilité constante (99 %) | +16,0 % | 0,066 | [−5,6 ; +32,1] |
| Simulation historique (99 %) | +20,3 % | 0,053 | [−5,2 ; +39,6] |
| GARCH-Student (99 %) | +14,3 % | 0,056 | [−3,8 ; +26,2] |

À 95 %, la supériorité de la VaR Ridge est significative au seuil de 5 % en test unilatéral (l'hypothèse « Ridge fait mieux » était posée à l'avance) contre les trois références, y compris GARCH. À 99 %, les exceptions sont trop rares en 450 séances pour conclure (p ≈ 0,05 à 0,07).

### Trajectoires de prix sur 10 séances

On simule 20 000 trajectoires à partir de la dernière séance connue (27 novembre 2026, prix de clôture 358,54 $). La volatilité revient vers sa moyenne de long terme : σ(t+h) = σ̄ + φ^h · (σ(t+1) − σ̄), avec une persistance φ = 0,71 estimée sur la série des volatilités prédites. Le prix suit P(t+h) = P(t) · Π(1 + rₖ), avec des chocs de Student.

| Résultat (horizon 10 séances) | Valeur |
|---|---|
| VaR 95 % / ES 95 % | 7,3 % / 9,5 % |
| **VaR 99 % / ES 99 %** | **10,8 % / 12,6 %** |
| VaR 99 % par la règle « VaR 1 jour × √10 » | 12,0 % (surestime de 1,2 point) |
| Probabilité de perdre plus de 10 % en 10 séances | 1,6 % |
| Fourchette du prix à 10 séances (1 % – 99 %) | 320 $ – 408 $ |

![Trajectoires Monte Carlo](figures/mc_trajectoires_prix.png)

La règle de la racine du temps, utilisée par défaut dans la réglementation, suppose une volatilité constante et des queues qui restent épaisses. Monte Carlo prend en compte le retour à la moyenne de la volatilité et l'agrégation des chocs, et donne une VaR plus juste.

---

## 2. Block bootstrap : l'écart Ridge_Vol contre la baseline est-il significatif ?

### Intuition

Le test de Diebold-Mariano utilisé pour les variables exogènes suppose que les écarts d'erreur sont à peu près indépendants d'un jour à l'autre. Or la volatilité arrive en grappes : une journée agitée est souvent suivie d'autres journées agitées. Le block bootstrap rééchantillonne des blocs de séances consécutives, ce qui garde l'ordre du temps à l'intérieur de chaque bloc. On obtient ainsi la vraie variabilité de l'écart, sans hypothèse de loi.

### Formules

- Écart de perte quotidien : dₜ = (yₜ − p̂ₜ^Ridge)² − (yₜ − p̂ₜ^baseline)². Si d̄ < 0, Ridge fait mieux.
- R² OOS = 1 − Σ(y − p̂^Ridge)² / Σ(y − p̂^baseline)² = −d̄ / moyenne de la perte baseline.
- On tire B = 10 000 échantillons bootstrap :
  - **circulaire** : des blocs de longueur fixe b (5, 10 ou 21 séances), qui reprennent au début de la série une fois la fin atteinte ;
  - **stationnaire** (Politis et Romano, 1994) : des blocs de longueur aléatoire, de loi géométrique de moyenne b.
- Hypothèse H0 : E[d] = 0. On recentre les moyennes bootstrap (d̄* − d̄) pour obtenir leur distribution sous H0. La p-value unilatérale est P(d̄* − d̄ ≤ d̄).
- IC 95 % « de base » : [2d̄ − q₉₇,₅ ; 2d̄ − q₂,₅], converti en R². Il contient 0 exactement quand la p-value bilatérale dépasse 5 %, donc l'intervalle et le test disent toujours la même chose.

### Résultats

**Walk-forward, 450 séances** (cible |r(t+1)|, baseline = moyenne historique) :

| Comparaison | R² OOS | p unilatérale (6 variantes : 2 types × 3 longueurs de bloc) | IC 95 % (bloc de 10) |
|---|---|---|---|
| **Ridge avec exogènes contre moyenne historique** | **+16,8 %** | **0,079 – 0,091** | [−10,6 % ; +32,9 %] |
| Ridge sans exogènes contre moyenne historique | +13,4 % | 0,085 – 0,112 | [−11,6 % ; +28,2 %] |
| Ridge avec contre sans exogènes (apport des variables exogènes) | +3,9 % | 0,085 – 0,107 | [−2,2 % ; +9,0 %] |

**Jeu de test, 225 séances** (prédictions de `predictions_history.csv`) :

| Comparaison | R² | p unilatérale (blocs de 5, 10 et 21) |
|---|---|---|
| Ridge_Vol contre moyenne historique | +9,7 % | 0,092 – 0,099 |
| Ridge_Vol contre GARCH(1,1) | +12,8 % | **0,042** – 0,064 |

**D'où vient le gain ?** 81 % du gain total de Ridge sur la baseline vient de 6 séances : la crise des droits de douane (4, 8, 9, 10 et 11 avril 2025) et la publication des résultats du 31 juillet 2026. Sans les 3 séances les plus extrêmes, le R² tombe à +7,7 % (p unilatérale = 0,074).

**Verdict.** Le résultat est stable : quelles que soient la longueur des blocs et la méthode, la p-value unilatérale reste entre 0,08 et 0,11. Le gain de Ridge est donc significatif au seuil de 10 % mais pas au seuil de 5 %. La raison est claire : l'essentiel du gain se joue sur quelques journées de crise, qui sont rares dans 450 séances. En revanche, le gain est significatif à 5 % quand on l'évalue sur l'usage réel du modèle, c'est-à-dire la VaR 95 % (partie 1). Ce n'est pas contradictoire : la VaR ne dépend que de la capacité à classer les jours calmes et les jours agités, alors que l'erreur quadratique est dominée par l'ampleur exacte de quelques chocs extrêmes, imprévisibles par nature (+15,3 % le 9 avril 2025).

*Note : le R² walk-forward de Ridge avec exogènes est ici de 16,81 % contre 16,68 % dans l'évaluation des variables exogènes. La seule différence est un plancher de 0,3 % appliqué à la volatilité prédite, nécessaire pour simuler (une volatilité nulle ou négative n'a pas de sens).*

---

## 3. Intervalles de prédiction par bootstrap des résidus

### Intuition

Au lieu d'annoncer « 1,10 % », on annonce une fourchette. Il y a deux sources d'incertitude : l'aléa du marché (le bruit), et l'incertitude sur les coefficients du modèle, estimés sur un échantillon fini.

### Formules

- **Résidus multiplicatifs** : uₜ = yₜ / p̂ₜ sur la fenêtre d'entraînement. On les choisit multiplicatifs, et non additifs (y − p̂), parce que l'erreur grandit avec le niveau de volatilité.
- Intervalle de prédiction à 90 % : [p̂ₜ · q₅%(u) ; p̂ₜ · q₉₅%(u)].
- **Incertitude des paramètres** : on réentraîne Ridge sur 500 échantillons tirés par blocs de 21 séances, puis on prédit la même séance. La dispersion des 500 prédictions donne l'IC de la volatilité attendue. En multipliant chaque prédiction par des résidus tirés au hasard, on obtient l'intervalle de prédiction complet.

### Résultats

| Contrôle hors échantillon (450 séances) | Couverture visée | Couverture observée | Largeur moyenne |
|---|---|---|---|
| Intervalle à 80 % | 80 % | **81,3 %** | 2,5 points |
| Intervalle à 90 % | 90 % | **90,2 %** | 3,3 points |

Les intervalles sont bien calibrés. Pour la séance qui suit le 27 novembre 2026 :
- |rendement| attendu : 1,10 % ;
- IC à 90 % de cette valeur attendue (incertitude des paramètres) : [0,87 % ; 1,39 %] ;
- intervalle de prédiction à 90 % du mouvement réel : [0,09 % ; 2,99 %].

Le premier intervalle répond à la question « quel est le niveau de risque ? ». Le second répond à « de combien Apple va-t-il bouger ? », et il est forcément plus large, car un seul jour de bourse est très bruité.

---

## 4. Stress tests

### Intuition

On modifie les variables d'entrée selon un scénario extrême, on lit la volatilité que Ridge prédit, puis on simule 100 000 rendements (loi de Student) pour obtenir la VaR et l'ES. Les montants sont donnés pour une position de 100 000 $ en actions Apple.

### Résultats

| Scénario | \|r\| prédit | VaR 95 % | VaR 99 % | ES 99 % | ES 99 % sur 100 000 $ |
|---|---|---|---|---|---|
| Base (27 novembre 2026, VIX 28) | 1,10 % | 2,3 % | 3,7 % | 4,8 % | 4 820 $ |
| VIX installé à 40 (sans saut du jour) | 1,52 % | 3,1 % | 5,2 % | 6,7 % | 6 660 $ |
| VIX qui bondit de 28 à 40 dans la journée | 0,89 % | 1,8 % | 3,0 % | 3,9 % | 3 900 $ |
| Résultats d'Apple publiés ce soir | 2,73 % | 5,7 % | 9,5 % | 12,1 % | 12 070 $ |
| Krach (S&P 500 −4 %, Apple −6 %, VIX 45) | 3,51 % | 7,4 % | 12,0 % | 15,5 % | 15 470 $ |
| Krach + résultats ce soir | 5,14 % | 11,0 % | 17,8 % | 22,9 % | 22 930 $ |
| **Historique : 8 avril 2025 (VIX 52)** | 5,59 % | 11,9 % | 19,1 % | 24,6 % | 24 590 $ |

**Lecture :**
- La publication des résultats multiplie le risque par 2,5. C'est cohérent avec l'évaluation des variables exogènes : le mouvement moyen le lendemain d'une publication est 2,4 fois plus grand qu'un jour normal.
- **Scénario historique** : avec les vraies variables du 8 avril 2025, le modèle prédisait une VaR 99 % de 19 %. Le lendemain, Apple a fait +15,3 % (suspension des droits de douane). Le mouvement est resté dans la fourchette de risque, mais dans le sens de la hausse.
- **Le stress test révèle une limite du modèle.** Un VIX qui bondit à 40 dans la journée fait *baisser* le risque prédit, alors qu'un VIX installé à 40 l'augmente. En effet, la régression Ridge donne un coefficient négatif à `VIX_Change` : historiquement, après un pic soudain du VIX, la séance suivante est souvent plus calme, car la peur retombe en partie. Mais un modèle linéaire extrapole mal cette relation à un choc de cette taille (+35 % en un jour). C'est exactement ce que doit montrer un stress test : les scénarios cohérents (historique, krach complet) sont fiables, mais un choc isolé sur une seule variable peut tromper un modèle linéaire.
- **Choc de taux** : il n'y a pas de variable de taux d'intérêt dans le dataset, donc ce scénario ne peut pas être simulé directement. Pour l'ajouter, il faudrait télécharger le rendement à 10 ans américain (^TNX) dans `src/market_context.py`.
- **Lien avec le graphe de connaissances (piste)** : les nœuds `MarketEvent` du graphe Neo4j, comme les publications de résultats et les crises, pourraient servir à choisir automatiquement les journées historiques à rejouer en stress test.

---

## 5. Ce qu'il faut retenir

1. **Monte Carlo transforme une prédiction de volatilité en décision de risque** : VaR et ES quotidiennes, sur 10 séances et en scénario de crise.
2. **La VaR pilotée par Ridge + Student est la plus précise des cinq méthodes testées** (plus petite perte quantile), devant GARCH et la simulation historique. Comme GARCH, elle passe le test du nombre d'exceptions (Kupiec) et celui des exceptions groupées (Christoffersen) aux deux niveaux, alors que la volatilité constante et la simulation historique échouent au second. Son avantage est significatif à 5 % (test unilatéral) pour la VaR 95 %.
3. **Sur la précision brute (erreur quadratique), le gain de Ridge reste significatif à 10 % mais pas à 5 %**, et cela quelle que soit la variante du block bootstrap. La conclusion de l'évaluation des variables exogènes tient. Monte Carlo explique pourquoi : le gain se joue sur quelques journées de crise.
4. **Les intervalles de prédiction sont bien calibrés** (90,2 % de couverture observée pour 90 % visés).
5. **Les stress tests** chiffrent le risque en dollars et montrent honnêtement une limite du modèle linéaire face aux chocs isolés.

## 6. Fichiers concernés

- `src/monte_carlo.py` : les 4 méthodes, le backtest et les figures.
- `tests/test_monte_carlo.py` : 7 tests (convergence vers la formule exacte, queues de la loi de Student, Kupiec et Christoffersen, détection d'un vrai gain par le bootstrap, ordre du temps dans les blocs, aucune fuite du futur, complétude des résultats).
- `notebooks/03_Monte_Carlo.ipynb`, généré par `src/build_notebooks.py`.
- `dashboard/app.py` : onglet « Monte Carlo : VaR, bootstrap, stress » dans la vue « Résultats prédictifs ».
- `models/monte_carlo.json` et `models/monte_carlo_var_backtest.csv` (VaR et ES quotidiennes de chaque méthode).
- `docs/figures/mc_var_backtest.png` et `docs/figures/mc_trajectoires_prix.png`.

## Références

Kupiec (1995), *Techniques for verifying the accuracy of risk measurement models* ; Christoffersen (1998), *Evaluating interval forecasts* ; Politis et Romano (1994), *The stationary bootstrap* ; Künsch (1989), *The jackknife and the bootstrap for general stationary observations* ; Acerbi et Székely (2014), *Backtesting Expected Shortfall* ; Glasserman (2003), *Monte Carlo Methods in Financial Engineering* ; Comité de Bâle (2019), FRTB (*Fundamental Review of the Trading Book*), qui remplace la VaR 99 % par l'ES 97,5 %.
