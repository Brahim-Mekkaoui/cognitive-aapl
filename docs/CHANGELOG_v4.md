# CHANGELOG v4 : méthodes de Monte Carlo

- Nouveau module `src/monte_carlo.py` (`python -m src.monte_carlo`) :
  1. VaR et ES par simulation (20 000 tirages par séance) à partir de la volatilité prédite par Ridge_Vol, lois normale et de Student, avec backtest Kupiec, Christoffersen et Acerbi-Székely, plus une comparaison à GARCH-Student, à la simulation historique et à une volatilité constante ;
  2. trajectoires de prix sur 10 séances (VaR et ES à 10 jours) ;
  3. block bootstrap circulaire et stationnaire (blocs de 5, 10 et 21 séances) de l'écart Ridge_Vol vs baseline ;
  4. intervalles de prédiction par bootstrap des résidus et incertitude des paramètres ;
  5. stress tests hypothétiques et historiques.
- Nouveaux résultats : `models/monte_carlo_v4.json`, `models/monte_carlo_var_backtest.csv`, `docs/figures/`.
- Nouveau notebook `notebooks/03_Monte_Carlo.ipynb` et nouvel onglet Monte Carlo dans le tableau de bord.
- 7 nouveaux tests (`tests/test_monte_carlo.py`). Suite complète : 20 tests sur 20 réussis.
- Données, modèles v3 et ontologie inchangés.

Explications, formules et résultats : `docs/Ameliorations_Monte_Carlo_v4.md`.
