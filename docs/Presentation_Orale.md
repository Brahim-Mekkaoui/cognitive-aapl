---

> ⚠️ **À METTRE À JOUR (version 3)** — Le dataset a été allégé (v2), puis enrichi de 5 variables exogènes (v3 : 23 variables de modélisation) et les modèles ont été réentraînés. Voir `docs/CHANGELOG_v2.md` et `docs/CHANGELOG_v3.md`. Les sections 4 (variables) sont à jour ; **les chiffres des sections 6.1, 6.2 et 6.3 sont encore ceux de la version 1**. Les nouvelles valeurs sont dans `models/modeling_summary.json` et résumées dans `docs/CHANGELOG_v2.md`.

marp: true
theme: default
paginate: true
header: "Système Cognitif d'Analyse Financière — AAPL"
footer: "Ingénierie Data, Econométrie, ML/XAI, OWL 2 / SHACL & Neo4j"
---

# Système Cognitif d'Analyse Financière & Prévision (`AAPL`)

**De la donnée boursière réelle au graphe de connaissances sémantique**  
Audit scientifique complet · Rendement vs Volatilité · XAI SHAP · OWL 2 / SHACL · Neo4j

> *Note orateur (45s) : Présenter la problématique : comment prédire rigoureusement sans data leakage ce qui est réellement prédictible sur un actif liquide comme Apple, puis structurer cette connaissance dans une ontologie et un graphe Neo4j.*

---

## 1. Architecture en 6 Couches Reproductibles

```mermaid
flowchart LR
    A["1. Yahoo Finance<br/>AAPL + SPY/QQQ/VIX + MSFT/NVDA<br/>1 525 séances + Calendrier EPS"] --> B["2. Préparation & EDA<br/>Audit OHLCV · Causalité stricte<br/>ADF · Ljung-Box · Outliers vérifiés"]
    B --> C["3. Benchmark ML & XAI<br/>Ablation Base-7 vs Stationnaire<br/>Walk-Forward · HAR/GARCH · SHAP"]
    C --> D["4. Ontologie OWL 2<br/>Alignée FIBO · 1 141 triplets<br/>Validation SHACL (pyshacl)"]
    D --> E["5. Graphe Neo4j<br/>Import transactionnel MERGE<br/>Multi-actifs & 7 Cypher"]
    E --> F["6. Dashboard Streamlit<br/>4 vues interactives · AppTest<br/>Docker Compose"]
```

---

## 2. Provenance des Données & Intégrité OHLCV

- **Source 100 % réelle :** Yahoo Finance (`stock_AAPL_1500.csv`, SHA-256 archivé)
- **Périmètre principal :** `1 525` séances brutes (`2020-11-02` → `2026-11-27`) → **`1 500` séances** après suppression de 25 lignes de warm-up (zéro *backfill*)
- **Contexte & Calendrier (`market_context.py`) :**
  - `SPY`, `QQQ`, `^VIX`, `MSFT`, `NVDA` (`8 794` observations réelles)
  - `99` dates officielles de résultats trimestriels `AAPL` (EPS & Surprise %)
- **Audit automatisé :** `0` NaN, `0` doublon, `0` violation OHLCV, causalité stricte prouvée par test unitaire de perturbation

---

## 3. Vérification Empirique des 17 Outliers ($|Z| > 3$)

| Catégorie vérifiée | Nb séances | Exemples réels observés |
|---|:---:|---|
| **Chocs macro / marché (`SPY`/`QQQ`/`VIX`)** | **10** | `2025-04-03` (`-9,25%`, VIX `30,0`), `2025-04-09` (`+15,33%`, SPY `+10,5%`), `2022-11-10` (`+8,90%`) |
| **Résultats trimestriels `AAPL`** | **4** | `2022-01-28` (`+6,98%`, surprise `+11,2%`), `2022-10-28` (`+7,56%`), `2026-07-31` (`-7,35%`) |
| **Chocs idiosyncratiques `AAPL`** | **3** | `2024-06-11` (`+7,26%`, SPY `+0,24%`), `2026-06-25` (`-6,12%`), `2026-11-04` (`+5,31%`) |

> *Note orateur : Aucun outlier n'est supprimé ; chaque pic est relié empiriquement à un nœud `MarketEvent` dans le graphe Neo4j.*

---

## 4. EDA Économétrique : Pourquoi la Direction Résiste au ML

| Test statistique | Résultat observé | Implication scientifique |
|---|---|---|
| **ADF Stationnarité** | `Close` $p=0{,}97$, `SMA_20` $p=0{,}998$ vs `Close_SMA20_Ratio` $p=2\times10^{-14}$ | Les niveaux USD sont non-stationnaires → passer aux **ratios stationnaires** |
| **Ljung-Box `Return`** | $\rho_1 = +0{,}0056$, $p_{10} = 0{,}6628$ | Rendements indiscernables d'un bruit blanc linéaire |
| **Ljung-Box `Return²`** | $\rho_1 = +0{,}1621$, $p_{10} = 2{,}79\times10^{-30}$ | **Clustering de volatilité massif** → la volatilité est prédictible |
| **Jarque-Bera** | Stat = `2270,9`, Kurtosis = `6,01`, VaR95 = `-2,69%` | Queues très épaisses : modèles gaussiens sous-optimaux |

---

## 5. Protocole Expérimental Sans Fuite du Futur

- **Découpage chronologique strict (1 499 observations) :**
  - `Train (70 %)` : `1 049` séances (`2020-12-08` → `2025-02-11`)
  - `Validation (15 %)` : `225` séances (`2025-02-12` → `2026-01-05`)
  - `Test (15 %)` : `225` séances (`2026-01-06` → `2026-11-25`)
- **Tuning sans biais :** `TimeSeriesSplit(5)` exclusivement sur `Train`
- **Baselines concurrentes :** `Zero_Baseline`, `Historical_Mean`, `AR1_Benchmark`, `Always_Bullish`
- **Validation renforcée :** Walk-Forward expansif (`450` séances), Block Bootstrap (`IC 95%`), test de Diebold-Mariano (HAC)

---

## 6. Résultats Rendements 1j : L'Honnêteté Scientifique (Fama 1970)

| Modèle (features stationnaires) | RMSE Test | $R^2$ Test | DA (%) | DM $p$ vs Zéro |
|---|:---:|:---:|:---:|:---:|
| **Historical_Mean (Baseline retenue)** | **`0.016327`** | **`-0.0022`** | `53.3%` | `0.292` |
| **Lasso / ElasticNet / LightGBM** | `0.016327` | `-0.0022` | `53.3%` | `0.292` |
| **Random_Forest** *(min Val brut, p=0.815)* | `0.016341` | `-0.0039` | `52.4%` | `0.715` |
| **Ridge** | `0.016397` | `-0.0107` | `51.6%` | `0.880` |
| **Linear_Regression (OLS)** | `0.016554` | `-0.0302` | `51.6%` | `0.284` |

- **Ablation Base-7 → Stationnaire :** réduit le RMSE OLS (`0.01686 → 0.01655`) sans créer de signal
- **Walk-Forward (450j) / Contexte Exogène (`SPY/QQQ/VIX`) / Direction AUC (`0.520`) :** **aucun alpha directionnel statistiquement significatif** (`DM p > 0.19`, tous les IC 95 % de $\Delta\text{RMSE}$ incluent 0)

---

## 7. Le Contraste Majeur : Prédiction de Volatilité $|r_{t+1}|$

| Modèle Volatilité | $R^2$ Val | RMSE Test | $R^2$ Test | Rank IC | DM $p$ vs Mean |
|---|:---:|:---:|:---:|:---:|:---:|
| **Mean_Baseline** | `0.0%` | `0.011207` | `-0.28%` | `0.000` | — |
| **GARCH(1,1)** | `-1.42%` | `0.011406` | `-3.86%` | `+0.016` | `0.146` |
| **HAR_Model (Corsi 2009)** | `+14.13%` | `0.011155` | `+0.65%` | `+0.137` | `0.680` |
| **RF_Vol** | `+10.82%` | `0.010936` | `+4.52%` | `+0.205` | `0.113` |
| **Ridge_Vol** | **`+14.80%`** | `0.010888` | **`+5.34%`** | **`+0.232`** | **`0.0243 *`** |
| **LightGBM_Vol** | `+9.71%` | **`0.010810`** | **`+6.70%`** | `+0.226` | **`0.0294 *`** |

> **Message clé :** *Rendements 1j = bruit (Fama 1970) · Volatilité = signal positif significatif à 5 %.*

---

## 8. Interprétabilité XAI (SHAP Global + Permutation Importance)

**Sur la cible prédictible (`RF_Vol`), SHAP et Permutation convergent à 100 % :**

1. `GarmanKlass_Vol` (SHAP `0.001022` | Perm `+0.000221`) — *estimateur OHLC optimal*
2. `Parkinson_Vol` (SHAP `0.000857` | Perm `+0.000157`) — *amplitude High/Low*
3. `Relative_Volume` (SHAP `0.000622` | Perm `+0.000095`) — *anomalie de liquidité*
4. `High_Low_Range` (SHAP `0.000362`) & `MACD_Signal` (SHAP `0.000209`)

> *Note orateur : Expliquer une prédiction sur un bruit pur n'a pas de sens physique ; appliquer SHAP sur le modèle de volatilité révèle exactement pourquoi l'ingénierie de variables OHLC surpasse GARCH(1,1).*

---

## 9. Évaluation Économique avec Coûts de Transaction (Test 10 bps)

| Stratégie | Turnover/an | Rendement 10 bps | Sharpe 10 bps | Max Drawdown |
|---|:---:|:---:|:---:|:---:|
| **Buy & Hold AAPL** | `1.12x` | `+38.65%` | `+1.489` | `-12.71%` |
| **Ridge Long-Short** | `128.8x` | **`-5.07%`** | **`-0.193`** | `-25.45%` |
| **RF Long-Flat** | `61.6x` | `+23.08%` | `+1.013` | `-13.43%` |
| **Vol_Managed_RidgeVol** | `26.0x` | `+27.42%` | `+1.378` | **`-9.79%`** |

- **Coûts de transaction :** détruisent toute stratégie directionnelle haute rotation (`Ridge_LS`)
- **Gestion par volatilité (Moreira & Muir, 2017) :** réduit le *Max Drawdown* de `-12.71 %` à **`-9.79 %`**

---

## 10. Ontologie OWL 2 Alignée FIBO & Validation SHACL

- **1 141 triplets RDF/OWL** (`ontology/financial_ontology.owl`) :
  - 6 classes principales disjointes (`owl:AllDisjointClasses`) + alignement **FIBO**
  - Extension : `BenchmarkIndex`, `MarketRegime`, `MarketEvent` (`EarningsAnnouncement`, `MacroMarketShock`), sous-classes de modèles (`BaselineModel`, `LinearModel`, `EnsembleModel`, `EconometricVolatilityModel`)
- **Cohérence OWL ↔ Neo4j :** table complète documentée (`rsi14 ↔ RSI`, `volatility20 ↔ volatility`, ajout de `sessionId`, `actualReturn`, `split`, `isSelected`, `highLowRange`)
- **Preuve formelle exécutée (`pyshacl`) :** `shacl_conforms = True` · `axioms_consistent = True`

---

## 11. Graphe Neo4j Multi-Entités & Apport Métier (R1–R7)

- **Import idempotent & atomique :** `9` contraintes d'unicité + transactions gérées (`session.execute_write`)
- **Multi-actifs réels :** `AAPL`, `MSFT`, `NVDA` (`CO_MOVES_WITH`), `SPY`/`QQQ`/`^VIX`, régimes `Vol >= Q90 (0.022996)` et `17` `MarketEvent` vérifiés
- **Requête R7 (Contagion vs Découplage) :**
  - `2025-04-09` (Macro VIX `33.6`) : `AAPL +15.33%` | `MSFT +10.13%` | `NVDA +18.72%` → *Choc systémique*
  - `2026-07-31` (Résultats AAPL VIX `16.0`) : `AAPL -7.35%` | `MSFT +3.02%` | `NVDA +2.93%` → *Choc idiosyncratique*

---

## 12. Tableau de Bord Streamlit, Tests & Reproductibilité

- **4 vues interactives :** Finance + EDA économétrique · Indicateurs · Benchmark ML/Volatilité/XAI · Graphe OWL/SHACL/Cypher
- **Qualité logicielle :** suite `pytest` complète (audit OHLCV, test strict de non-fuite du futur, métriques, Diebold-Mariano, bootstrap, validation SHACL, import Neo4j mocké, UI `AppTest` sur les 4 vues)
- **Sécurité & Reproductibilité :** `.env` protégé, checksums SHA-256 des données et des modèles (`model_artifacts_metadata.json`), stack **`docker-compose.yml`** (`Neo4j 5.26` + `Streamlit`)

---

## 13. Limites & Perspectives

- **Limites identifiées :** horizon 1 jour dominé par le bruit micro-structurel ; périmètre journalier sans flux NLP temps réel ni carnet d'ordres ; captures interactives Neo4j Browser & Protégé HermiT à réaliser localement.
- **Perspectives :**
  1. Étendre l'architecture à un univers S&P 500 complet pour exploiter des facteurs *cross-sectionnels* dans Neo4j.
  2. Déployer la prévision de volatilité (`LightGBM_Vol` / `Ridge_Vol`) pour le dimensionnement dynamique de couverture optionnelle ou de contrôle du risque.

---

## 14. Conclusion

> **Trois résultats à retenir :**
> 1. **Rigueur anti-biais :** inclure la baseline dans le benchmark et tester via Diebold-Mariano évite d'annoncer des gains illusoires sur les rendements quotidiens (`DM p > 0.19`).
> 2. **Signal réel sur la volatilité :** `LightGBM_Vol` ($R^2 = +6{,}70\,\%, p = 0{,}029$) et `Ridge_Vol` ($R^2 = +5{,}34\,\%, p = 0{,}024$) capturent significativement le clustering de volatilité grâce aux features OHLC (`GarmanKlass_Vol`, `Parkinson_Vol`).
> 3. **Système cognitif unifié :** données réelles, ML explicable, OWL 2/SHACL validé, Neo4j multi-entités transactionnel et Streamlit conteneurisé.
