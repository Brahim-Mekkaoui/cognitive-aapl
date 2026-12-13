"""Contrôle « aucun chiffre inventé ».

Tous les nombres de la réponse sont extraits puis comparés aux nombres réellement
renvoyés par les outils pendant la conversation (et à ceux de la question).
Un nombre est accepté s'il correspond à une valeur d'outil, à l'arrondi près
(au nombre de décimales affiché), éventuellement converti en pourcentage (×100).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_DATE_PATTERNS = [
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)?)?\b",
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    r"\b\d{1,2}(?:er)?\s+(?:janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre)\s+\d{4}\b",
    r"\b(?:janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre)\s+\d{4}\b",
    r"\b\d{1,2}\s?h\s?\d{0,2}\b",
]

# Nombre « isolé » (pas collé à une lettre ou un « _ » : on ignore SMA_20, VaR95, Ridge_Shrink_0.3...).
_NUM_ANSWER = re.compile(
    r"(?<![\w.,/])([-−–]?)(\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)(?![\w]|[.,]\d)"
)
# Côté outils : tout nombre, y compris dans les identifiants (VaR_95 -> 95).
_NUM_ANY = re.compile(r"\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


# Constantes conventionnelles toujours admises : seuils de significativité, niveaux de VaR, séances par an.
CONVENTIONS = frozenset({0.05, 0.01, 0.1, 90.0, 95.0, 99.0, 100.0, 252.0})


def _strip_dates(text: str) -> str:
    for p in _DATE_PATTERNS:
        text = re.sub(p, " ", text, flags=re.IGNORECASE)
    return text


def _to_float(raw: str) -> tuple[float, int] | None:
    s = re.sub(r"[   ]", "", raw).replace(",", ".")
    try:
        val = float(s)
    except ValueError:
        return None
    m = re.search(r"\.(\d+)", s.split("e")[0].split("E")[0])
    decimals = len(m.group(1)) if m else 0
    if "e" in s.lower():
        exp = int(re.search(r"[eE]([-+]?\d+)", s).group(1))
        decimals = max(0, decimals - exp)
    return val, decimals


def numbers_from_tool_text(text: str) -> set[float]:
    out: set[float] = set()
    for m in _NUM_ANY.finditer(text):
        conv = _to_float(m.group(0))
        if conv:
            out.add(abs(conv[0]))
    return out


@dataclass
class CitedNumber:
    texte: str
    valeur: float
    decimales: int


def numbers_from_answer(text: str) -> list[CitedNumber]:
    clean = _strip_dates(text)
    out = []
    for m in _NUM_ANSWER.finditer(clean):
        conv = _to_float(m.group(2))
        if conv is None:
            continue
        val, dec = conv
        # Ignorés : petits entiers (numérotation, « étape 3 », « 10 séances ») et années.
        if dec == 0 and (val <= 10 or 1990 <= val <= 2035) and "%" not in clean[m.end():m.end() + 3]:
            continue
        out.append(CitedNumber(m.group(0).strip(), val, dec))
    return out


def _matches(value: float, decimals: int, ledger: set[float]) -> bool:
    a = abs(value)
    tol = 10 ** (-decimals) + 1e-12
    for v in ledger:
        for cand in (v, v * 100, v / 100):
            if abs(cand - a) <= tol:
                return True
    return False


@dataclass
class VerificationReport:
    verifies: list[str] = field(default_factory=list)
    non_verifies: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.non_verifies

    @property
    def total(self) -> int:
        return len(self.verifies) + len(self.non_verifies)


def verify(answer: str, ledger: set[float]) -> VerificationReport:
    rep = VerificationReport()
    ledger = set(ledger) | CONVENTIONS
    for n in numbers_from_answer(answer):
        (rep.verifies if _matches(n.valeur, n.decimales, ledger) else rep.non_verifies).append(n.texte)
    return rep
