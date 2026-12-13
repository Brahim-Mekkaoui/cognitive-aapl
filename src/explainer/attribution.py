"""Étape 3 : MESURER le poids des causes.

Deux mesures complémentaires, à ne pas confondre :

A. Décomposition marché / Apple (sur ce qui s'est RÉELLEMENT passé)
   rendement_Apple = bêta × rendement_S&P500  +  part propre à Apple
   -> « X % de la baisse vient du marché, Y % est propre à Apple ».
   Le bêta est estimé sur la période d'entraînement seulement (voir evidence.py).

B. SHAP sur le modèle de risque Ridge_Vol (sur ce que le modèle avait PRÉVU la veille)
   SHAP (SHapley Additive exPlanations) répartit une prédiction entre les variables.
   Pour un modèle linéaire, la formule est exacte et très simple :
       contribution_j = coefficient_j × (valeur_j − moyenne_j_du_train) / écart_type_j
   prédiction = moyenne des prédictions du train + somme des contributions.
   -> « le modèle prévoyait une amplitude de 2,1 % surtout parce que le VIX était haut ».
   Le test tests/test_explainer.py vérifie que ce calcul est identique à shap.LinearExplainer.

Pourquoi ne pas utiliser SHAP pour (A) ? SHAP explique une PRÉDICTION, pas la réalité.
Le modèle de rendement prédit presque toujours ~0 (R² proche de 0) : ses valeurs SHAP ne
diraient rien de la chute. Le modèle de risque, lui, dit si la chute était « attendue ».
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from src.explainer import config
from src.explainer.facts import Evidence

# Libellés français des variables du modèle (pour les phrases)
LIBELLES_VARIABLES = {
    "Return": "rendement du jour",
    "RSI_14": "RSI 14 jours",
    "Volatility_20": "volatilité 20 jours",
    "High_Low_Range": "amplitude haut-bas",
    "Close_SMA20_Ratio": "écart à la moyenne 20 jours",
    "SMA7_SMA20_Ratio": "écart entre moyennes 7 et 20 jours",
    "Overnight_Gap": "écart d'ouverture",
    "GarmanKlass_Vol": "volatilité Garman-Klass",
    "Realized_Vol_5d": "volatilité réalisée 5 jours",
    "Momentum_20d": "tendance 20 jours",
    "Return_Lag1": "rendement de la veille",
    "Return_Lag2": "rendement à J-2",
    "Return_Lag3": "rendement à J-3",
    "Return_Lag5": "rendement à J-5",
    "Relative_Volume": "volume relatif",
    "Return_Squared": "rendement au carré",
    "MACD_Signal": "signal MACD",
    "BB_Width": "largeur des bandes de Bollinger",
    "VIX_Level": "niveau du VIX",
    "VIX_Change": "variation du VIX",
    "SPX_Return": "rendement du S&P 500",
    "Days_To_Earnings": "jours avant les résultats",
    "Earnings_Next_Session": "résultats à la séance suivante",
}


@dataclass
class PartsMarche:
    beta: float
    part_marche: float | None
    part_specifique: float | None
    poids_marche: float | None      # entre 0 et 1
    poids_specifique: float | None  # entre 0 et 1


def decomposer(ev: Evidence, beta: float) -> PartsMarche:
    """Transforme part_marche / part_specifique en poids (0 à 100 %) de la baisse."""
    r, pm, ps = ev.valeur("rendement"), ev.valeur("part_marche"), ev.valeur("part_specifique")
    if r is None or pm is None or r >= 0:
        return PartsMarche(beta, pm, ps, None, None)
    # Part du marché dans la baisse, bornée entre 0 % (marché en hausse) et 100 % (marché explique tout)
    w = float(np.clip(pm / r, 0.0, 1.0))
    return PartsMarche(beta, pm, ps, w, 1.0 - w)


@dataclass
class ExplicationModele:
    """Ce que le modèle de risque avait prévu la veille, et pourquoi (SHAP)."""

    date_prevision: str            # veille de la chute (date des variables)
    prediction: float              # amplitude |rendement| prévue
    valeur_de_base: float          # moyenne des prédictions sur le train
    contributions: list[dict]      # [{variable, libelle, valeur, shap}], triées par |shap|


class ExpliqueurRisque:
    """SHAP exact pour le modèle linéaire Ridge_Vol (StandardScaler + Ridge)."""

    def __init__(self, seances: pd.DataFrame):
        self.seances = seances

    @cached_property
    def modele(self):
        with open(config.RISK_MODEL_PKL, "rb") as f:
            return pickle.load(f)

    @cached_property
    def variables(self) -> list[str]:
        return json.loads(config.SUMMARY_JSON.read_text(encoding="utf-8"))["features"]

    @cached_property
    def valeur_de_base(self) -> float:
        train = self.seances[self.seances["Date"] <= config.TRAIN_END_DATE]
        return float(np.mean(self.modele.predict(train[self.variables].to_numpy())))

    def expliquer(self, date_chute: str) -> ExplicationModele | None:
        """Explique la prévision faite à la clôture de la VEILLE de `date_chute`."""
        s = self.seances
        idx = s.index[s["Date"] == date_chute]
        if len(idx) == 0 or int(idx[0]) == 0:
            return None
        veille = s.iloc[int(idx[0]) - 1]
        x = veille[self.variables].to_numpy(dtype=float).reshape(1, -1)
        if np.isnan(x).any():
            return None
        scaler, ridge = self.modele.named_steps["scaler"], self.modele.named_steps["model"]
        z = scaler.transform(x)[0]
        # Le scaler est ajusté sur le train : la moyenne de z sur le train vaut 0,
        # donc la contribution SHAP vaut simplement coefficient × z.
        shap_vals = ridge.coef_ * z
        contribs = [
            {
                "variable": v,
                "libelle": LIBELLES_VARIABLES.get(v, v),
                "valeur": float(x[0, j]),
                "shap": float(shap_vals[j]),
            }
            for j, v in enumerate(self.variables)
        ]
        contribs.sort(key=lambda c: abs(c["shap"]), reverse=True)
        return ExplicationModele(
            date_prevision=str(veille["Date"]),
            prediction=float(self.modele.predict(x)[0]),
            valeur_de_base=self.valeur_de_base,
            contributions=contribs,
        )
