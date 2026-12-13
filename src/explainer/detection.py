"""Étape 1 : DÉTECTER les chutes anormales.

Deux critères simples et indépendants :
  * critère « seuil »  : rendement <= -3 % (même seuil que la requête Cypher R3) ;
  * critère « VaR »    : la perte dépasse la VaR à 95 % que le modèle Monte Carlo
                          avait prévue la veille (disponible sur les 450 dernières séances).
Une séance est retenue si au moins un critère est vrai ; on garde la raison.
"""

from __future__ import annotations

import pandas as pd

from src.explainer import config


def detecter_chutes(
    seances: pd.DataFrame,
    var_df: pd.DataFrame | None = None,
    seuil: float = config.DROP_THRESHOLD,
    var_col: str = config.VAR_COLUMN,
) -> pd.DataFrame:
    """Retourne les séances anormales : Date, Return, VaR95 prévue, critères déclenchés."""
    df = seances[["Date", "Return"]].copy()
    df["Date"] = df["Date"].astype(str)
    df["VaR95_prevue"] = float("nan")
    if var_df is not None and var_col in var_df.columns:
        var_map = dict(zip(var_df["Target_Date"].astype(str), var_df[var_col]))
        df["VaR95_prevue"] = df["Date"].map(var_map)

    sous_seuil = df["Return"] <= seuil
    # La VaR est stockée comme une perte positive (0.023 = 2,3 %)
    var_depassee = df["VaR95_prevue"].notna() & (-df["Return"] > df["VaR95_prevue"])

    df["critere_seuil"] = sous_seuil
    df["critere_var"] = var_depassee
    anomalies = df[sous_seuil | var_depassee].copy()
    anomalies["raisons"] = [
        " + ".join(
            r
            for r, ok in ((f"rendement <= {seuil:.0%}", a), ("VaR 95 % dépassée", b))
            if ok
        )
        for a, b in zip(anomalies["critere_seuil"], anomalies["critere_var"])
    ]
    return anomalies.sort_values("Return").reset_index(drop=True)
