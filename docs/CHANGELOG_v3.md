# Version 3 : variables exogènes (contexte de marché et résultats d'Apple)

*Base : version 2 (allégée). Mêmes 1 500 séances, même découpage 1 049 / 225 / 225 : la comparaison avec la v2 est donc directe.*

## 1. Les 5 variables ajoutées

Règle commune : **chaque valeur placée sur la ligne de la séance *t* est connue au plus tard à la clôture de *t***. On s'en sert pour prédire *t+1*. Un test automatique (`test_exogenous_features_have_no_future_leak`) vérifie que modifier les données du dernier jour ne change aucune ligne antérieure.

| Variable | Calcul | Sens en finance |
|---|---|---|
| `VIX_Level` | Clôture du VIX à *t*, divisée par 100 (0,20 = 20 points) | Le VIX est l'« indice de la peur ». Il mesure la volatilité que le marché des options **anticipe** sur le S&P 500 pour les 30 prochains jours. Sous 15, le marché est calme ; au-dessus de 30, il est en stress (36 en novembre 2026, 52 en avril 2025). C'est une information **tournée vers l'avenir**, contrairement aux volatilités historiques. |
| `VIX_Change` | ln(VIX_t / VIX_{t-1}) | Une **hausse brutale de la peur** en une journée, typique des débuts de crise. |
| `SPX_Return` | Rendement du S&P 500 sur la séance *t* (via l'ETF SPY, qui le réplique à plus de 99,9 %) | Le « facteur marché » : sur la période, 49 % des variations quotidiennes d'Apple s'expliquent par le marché (bêta de 1,15 : quand le S&P 500 fait +1 %, Apple fait en moyenne +1,15 %). Il permet de distinguer une baisse d'Apple liée à **tout le marché** d'une baisse **propre à Apple**. |
| `Days_To_Earnings` | Nombre de séances avant la prochaine publication de résultats d'Apple (plafonné à 30) | Les dates de publication sont **annoncées environ 4 semaines à l'avance** par Apple. À l'approche des résultats, l'incertitude monte et les options deviennent plus chères. |
| `Earnings_Next_Session` | 1 si Apple publie ses résultats **après la clôture** de *t*, 0 sinon | Signale que *t+1* est un **jour de réaction aux résultats**. Sur la période, la variation absolue moyenne le lendemain d'une publication est de **2,9 %, contre 1,2 %** un jour normal : 2,4 fois plus. |

### Ce qui n'a pas été ajouté, et pourquoi

- **Le gap d'ouverture** `(Open_t − Close_{t-1}) / Close_{t-1}` **existe déjà** depuis la v1 sous le nom `Overnight_Gap`. Le gap de *t+1* n'est pas connu à la clôture de *t* : l'utiliser serait une fuite du futur.
- **^GSPC (l'indice S&P 500 lui-même)** : le téléchargement depuis Yahoo Finance n'était pas possible dans l'environnement de travail. L'ETF SPY, déjà présent dans `data/market_context_real.csv`, réplique l'indice quasi parfaitement. Pour passer à ^GSPC, il suffit de l'ajouter à `src/market_context.py`.
- **`AAPL_Excess_SPX`** (Return − SPX_Return) a été testée puis **retirée** : c'est une combinaison exacte de deux variables déjà présentes, d'où une colinéarité parfaite (VIF infini).

## 2. Résultats : v2 contre v3

### 2.1. Rendement de demain (cible du cahier des charges)

| Modèle | Validation R² v2 → v3 | Test RMSE v2 → v3 | Test R² v2 → v3 | Walk-forward R² v2 → v3 | Test DM v3 vs v2 (walk-forward) |
|---|---|---|---|---|---|
| Régression linéaire | -2,62 % → -4,07 % | 0,016580 → 0,016847 | -3,34 % → -6,70 % | -2,55 % → -4,15 % | **v3 significativement pire** (p = 0,037) |
| Random Forest | +0,94 % → +0,57 % | 0,016331 → 0,016333 | -0,26 % → -0,28 % | +0,23 % → +0,28 % | aucune différence (p = 0,69) |
| Modèle retenu | moyenne historique | moyenne historique | | | |

**Lecture :** les variables exogènes **n'aident pas à prédire la direction** du prix d'Apple. Elles dégradent même la régression linéaire, qui surajuste avec 5 variables de plus. C'est cohérent avec l'efficience des marchés : le VIX et le S&P 500 sont publics, et leur information est déjà dans le prix d'Apple à la clôture.

### 2.2. Volatilité de demain (|rendement de t+1|)

| Modèle | Validation R² v2 → v3 | Test R² v2 → v3 | Test DM vs moyenne (p) v2 → v3 | Walk-forward R² v2 → v3 | DM v3 vs v2 (walk-forward) |
|---|---|---|---|---|---|
| **Ridge_Vol** | 15,90 % → **19,46 %** | 5,02 % → **9,42 %** | 0,022 → 0,181 | 13,27 % → **16,68 %** | v3 meilleur, **non significatif** (p = 0,127) |
| RF_Vol | 10,57 % → 10,03 % | 4,93 % → -1,36 % | 0,079 → 0,612 | 9,51 % → 7,04 % | v3 moins bon, non significatif (p = 0,112) |
| LightGBM_Vol | 9,72 % → 8,51 % | 5,75 % → 2,43 % | 0,037 → 0,398 | — | — |

**Ablation par groupe** (Ridge_Vol, walk-forward, R² par rapport à la moyenne historique) :

| Jeu | R² walk-forward | Différence avec la v2 (DM p) |
|---|---|---|
| v2 seule | 13,27 % | — |
| v2 + **VIX** | **15,10 %** | p = 0,053 (à la limite du seuil de 5 %) |
| v2 + résultats Apple | 14,91 % | p = 0,41 |
| v2 + S&P 500 | 13,22 % | p = 0,55 (aucun apport) |
| v2 + tout (v3) | 16,68 % | p = 0,127 |

**Les jours de réaction aux résultats** (7 dans la période hors échantillon) : l'erreur absolue moyenne de Ridge_Vol passe de 1,75 % à **1,55 %**. Le sens est cohérent, mais l'échantillon est trop petit pour conclure.

**Importance des variables (v3) :** pour la volatilité, `VIX_Level` devient la **variable n°1** en permutation pour Ridge et RF, et n°1 en SHAP pour RF, devant `GarmanKlass_Vol`. `Earnings_Next_Session` est n°4 en permutation pour Ridge. Pour le rendement, aucune variable exogène n'est dans le top 5.

**Évaluation économique (test, frais de 10 points de base) :** la stratégie « exposition ajustée à la volatilité prévue par Ridge_Vol » passe d'un Sharpe de 1,30 à **1,50** (rendement annualisé de 26,0 % à 30,7 %). C'est encourageant, mais cela reste une seule période de test de 225 jours.

## 3. Verdict

1. **Rendement : pas de gain.** C'est attendu et cohérent avec la théorie. Les modèles obligatoires (linéaire, Random Forest) ne s'améliorent pas, et la régression linéaire se dégrade.
2. **Volatilité : gain réel pour le modèle linéaire régularisé (Ridge)**, porté surtout par le **VIX**, puis par le calendrier des résultats. Le gain est visible sur la validation (+3,6 points de R²), sur le test (+4,4 points) et en walk-forward (+3,4 points), mais il **n'est pas statistiquement significatif** au seuil de 5 %.
3. Les modèles à base d'arbres (RF, LightGBM) **n'en profitent pas**. Avec 1 049 séances d'entraînement, ils ont du mal à exploiter des variables rares comme `Earnings_Next_Session` (24 cas seulement).
4. **Le S&P 500 du jour n'apporte rien** une fois le VIX et les variables d'Apple présentes.

**Recommandation pour la soutenance :** garder la v3 et la présenter comme une **expérience contrôlée**, en expliquant que le contexte de marché aide à prévoir le **risque** (VIX), mais pas la **direction**. Si l'équipe préfère des modèles obligatoires plus propres, une option simple est d'utiliser le jeu v2 pour le rendement et le jeu v3 pour la volatilité.

## 4. Fichiers modifiés

- `src/data_preparation.py` : `EXOGENOUS_FEATURE_COLUMNS` et `add_exogenous_features()`.
- `src/modeling.py` : l'extension exogène existante n'ajoute plus que QQQ, MSFT et NVDA (pas de doublon), et la phrase de conclusion est maintenant **calculée** à partir des tests au lieu d'être écrite en dur.
- `src/exogenous_evaluation.py` (nouveau) : comparaison walk-forward v2 contre v3 et ablation par groupe, avec les résultats dans `models/exogenous_comparison_v3.json`.
- `tests/test_pipeline.py` : 2 nouveaux tests (aucune fuite du futur, alignement du calendrier des résultats). Les 13 tests réussissent.
- Régénérés : dataset préparé (1 500 × 31), modèles, ontologie, notebooks (exécutés sans erreur).

**Impact pour l'équipe :** les prédictions ont changé, donc **I doit relancer `python -m knowledge_graph.import_graph`** avant de faire les captures Neo4j. **A** doit utiliser les chiffres v3 dans le rapport.
