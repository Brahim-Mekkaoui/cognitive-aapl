# Version 2 : dataset allégé (2 décembre 2026)

## Ce qui a changé

6 variables ont été retirées de `data/stock_AAPL_prepared.csv`. Le fichier passe de 32 à **26 colonnes**, et la modélisation de 23 à **18 variables**. Le nombre de séances ne change pas (1 500) et le découpage 70/15/15 non plus (1 049 / 225 / 225).

| Variable retirée | Raison mesurée dans le projet |
|---|---|
| `Log_Return` | Corrélation de 1,000 avec `Return` : doublon parfait. Déjà exclue des modèles en v1. |
| `Intraday_Return` | Return ≈ Overnight_Gap + Intraday_Return, donc VIF > 4 800. Importance faible sur les deux cibles. |
| `Parkinson_Vol` | Corrélation de 0,988 avec `GarmanKlass_Vol`, qui utilise plus d'information (OHLC). |
| `Vol_Ratio_5_20` | Simple ratio de `Realized_Vol_5d` / `Volatility_20`, déjà présentes. Importance avant-dernière. |
| `Momentum_5d` | ≈ somme des 5 derniers rendements, déjà présents en retards (VIF 334). Importance par permutation négative. |
| `DayOfWeek` | Dernière variable en importance. Pas d'effet jour de semaine mesurable sur AAPL. Il reste calculé pour l'EDA uniquement. |

## Fichiers modifiés

- `src/data_preparation.py` : nouvelle liste `REMOVED_FEATURE_COLUMNS`, calculs supprimés, effet jour de semaine recalculé localement dans l'EDA.
- `src/modeling.py` : `Log_Return` recalculé localement pour la seule vérification en log-rendement.
- `src/ontology_builder.py`, `knowledge_graph/import_graph.py` : propriété `parkinsonVol` retirée.
- `dashboard/app.py`, `src/build_notebooks.py`, `tests/test_pipeline.py` : références à `Parkinson_Vol` retirées.
- Régénérés : `data/stock_AAPL_prepared.csv`, `data/*_report.json`, `models/*`, `ontology/*`, `notebooks/*` (réexécutés sans erreur).
- Tests : 11/11 réussis.

## Impact sur les résultats

| Indicateur | v1 (23 variables) | v2 (18 variables) |
|---|---|---|
| VIF maximal (train) | 7 255 | **82** |
| Random Forest, R² validation (rendement) | +0,54 % | **+0,94 %** |
| Random Forest, RMSE test (rendement) | 0,016341 | **0,016331** |
| Régression linéaire, R² validation | -4,55 % | **-2,62 %** |
| Régression linéaire, R² test | -3,02 % | -3,34 % |
| DM validation RF vs moyenne historique | p = 0,815 | p = 0,697 |
| Modèle retenu | Historical_Mean | Historical_Mean (inchangé) |
| Ridge_Vol, R² test (volatilité) | +5,34 % (p = 0,024) | +5,02 % (p = 0,022) |
| LightGBM_Vol, R² test (volatilité) | +6,70 % (p = 0,029) | +5,75 % (p = 0,037) |
| RF_Vol, R² test (volatilité) | +4,52 % (p = 0,113) | +4,93 % (p = 0,079) |
| Variable n°1 pour la volatilité (SHAP RF) | GarmanKlass_Vol | GarmanKlass_Vol (son importance double, car elle absorbe Parkinson) |

**Conclusion :** avec 5 variables de moins, les performances sont **équivalentes** (écarts dans le bruit statistique), mais le modèle est beaucoup plus simple et la colinéarité a disparu. C'est le principe de parcimonie, et cela répond à la consigne « ne pas alourdir le projet ».

## À mettre à jour à la main

Les chiffres des sections 6.1 à 6.3 de `docs/Rapport_Final.md` et des diapositives 7, 8 et 14 de `docs/Presentation_Orale.md` sont encore ceux de la v1. Un bandeau en tête de chaque fichier le signale.
