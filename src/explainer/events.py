"""Événements datés et sourcés (causes possibles venant du monde extérieur).

Deux sources sont fusionnées :
  * data/events_calendar.csv : fichier tenu à la main (Fed, inflation, droits de douane,
    actualités d'Apple...). Chaque ligne a une source. Enrichir ce fichier améliore directement les explications.
  * data/aapl_earnings_real.csv : dates de publication des résultats d'Apple
    (Yahoo Finance), ajoutées automatiquement dans la catégorie RESULTATS.

Point important : la « séance d'impact ». Un événement publié après la clôture
(ex. résultats d'Apple, vers 16 h 30 à New York) ou un week-end ne peut agir
que sur la séance SUIVANTE. La fonction `seance_impact` fait ce calcul.
"""

from __future__ import annotations

import bisect
from pathlib import Path

import pandas as pd

from src.explainer import config

# Catégories autorisées et classe OWL correspondante dans l'ontologie.
CATEGORIES = {
    "RESULTATS": "EarningsRelease",
    "FED": "MonetaryPolicyDecision",
    "POLITIQUE_COMMERCIALE": "TradePolicyAnnouncement",
    "DONNEE_MACRO": "MacroDataRelease",
    "ACTUALITE_APPLE": "CompanyNews",
    "CHOC_MONDIAL": "GlobalMarketShock",
}
# Moments possibles : avant_ouverture et pendant_seance -> même jour ;
# apres_cloture et hors_seance (week-end, jour férié) -> séance suivante.
MOMENTS_JOUR_MEME = {"avant_ouverture", "pendant_seance"}


def seance_impact(date: str, moment: str, dates_seances: list[str]) -> str | None:
    """Première séance de bourse sur laquelle l'événement peut avoir un effet."""
    if not dates_seances or date < dates_seances[0]:
        return None  # événement antérieur aux données : pas de séance à relier
    if moment in MOMENTS_JOUR_MEME:
        i = bisect.bisect_left(dates_seances, date)   # même jour, ou prochaine séance si jour fermé
    else:
        i = bisect.bisect_right(dates_seances, date)  # strictement après
    return dates_seances[i] if i < len(dates_seances) else None


def charger_evenements(
    dates_seances: list[str],
    events_csv: Path = config.EVENTS_CSV,
    earnings_csv: Path = config.EARNINGS_CSV,
) -> pd.DataFrame:
    """Retourne un tableau d'événements avec leur séance d'impact et un identifiant stable."""
    dates_seances = sorted(dates_seances)
    frames = []
    if events_csv.exists():
        frames.append(pd.read_csv(events_csv, dtype=str).fillna(""))
    if earnings_csv.exists():
        earn = pd.read_csv(earnings_csv)
        earn = earn[earn["Reported_EPS"].notna()]
        frames.append(
            pd.DataFrame(
                {
                    "date": earn["Date"].astype(str),
                    "moment": "apres_cloture",
                    "categorie": "RESULTATS",
                    "titre": [
                        f"Résultats trimestriels d'Apple (bénéfice par action {r:.2f} $, surprise {s:+.1f} % vs consensus)"
                        for r, s in zip(earn["Reported_EPS"], earn["Surprise_Pct"].fillna(0.0))
                    ],
                    "description": "Publication après la clôture ; effet visible à la séance suivante.",
                    "source": "Yahoo Finance (yfinance), historique des résultats d'Apple",
                    "url": "",
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["eventId", "date", "moment", "categorie", "titre", "description", "source", "url", "seance_impact"])

    ev = pd.concat(frames, ignore_index=True)
    # Une ligne écrite à la main remplace la ligne automatique de même date et catégorie.
    ev = ev.drop_duplicates(subset=["date", "categorie"], keep="first")
    inconnues = set(ev["categorie"]) - set(CATEGORIES)
    if inconnues:
        raise ValueError(f"Catégories d'événements inconnues : {inconnues}. Autorisées : {list(CATEGORIES)}")

    ev["seance_impact"] = [seance_impact(d, m, dates_seances) for d, m in zip(ev["date"], ev["moment"])]
    ev["eventId"] = "EV_" + ev["date"] + "_" + ev["categorie"]
    return ev.sort_values("date").reset_index(drop=True)
