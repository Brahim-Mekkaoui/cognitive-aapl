"""Catalogue des faits chiffrés du projet.

Chaque fichier JSON de résultats est « aplati » en faits élémentaires :
    source="modelisation", chemin="metrics.Ridge.test.rmse", valeur=0.0166, fichier="models/modeling_summary.json"
La recherche par mots-clés (français ou anglais) retrouve les faits pertinents.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from src.copilot import sources as S

# Listes de nombres trop longues (trajectoires de prix...) : non aplaties, résumées.
MAX_LIST_FLATTEN = 30

# Synonymes français -> fragments présents dans les clés des fichiers.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "erreur": ("rmse", "mae"), "quadratique": ("rmse",), "absolue": ("mae",),
    "precision": ("directional", "accuracy"), "directionnelle": ("directional",), "direction": ("directional",),
    "exactitude": ("accuracy",), "correlation": ("rank", "correlation", "autocorr"),
    "rendement": ("return",), "rendements": ("return",), "volatilite": ("vol", "volatility"),
    "risque": ("var", "es", "vol"), "perte": ("var", "es", "loss"), "pertes": ("var", "es", "loss"),
    "valeur": ("var",), "exceptions": ("exceptions", "kupiec"), "depassements": ("exceptions",),
    "meilleur": ("selected", "best"), "choisi": ("selected",), "selectionne": ("selected",),
    "modele": ("model",), "modeles": ("model",), "entrainement": ("train",), "apprentissage": ("train",),
    "validation": ("validation",), "test": ("test",), "hyperparametres": ("hyperparameters", "params", "alpha"),
    "importance": ("importance", "shap"), "variables": ("features", "feature"), "variable": ("feature",),
    "coefficients": ("coefficients",), "surapprentissage": ("overfitting",), "decoupage": ("splits",),
    "lignes": ("rows",), "seances": ("rows", "seances"), "periode": ("start", "end", "date"),
    "debut": ("start",), "fin": ("end",), "stationnarite": ("adf",), "normalite": ("jarque", "bera"),
    "asymetrie": ("skewness",), "aplatissement": ("kurtosis",), "autocorrelation": ("autocorr", "ljung"),
    "strategie": ("economic", "long", "buy"), "economique": ("economic",), "couts": ("bps", "cost"),
    "sharpe": ("sharpe",), "horizon": ("horizon",), "garch": ("garch",), "har": ("har",),
    "exogenes": ("exogenous", "vix", "sp500", "earnings"), "resultats": ("earnings",),
    "trajectoires": ("trajectoires",), "prix": ("prix", "close"), "stress": ("stress",),
    "bootstrap": ("bootstrap",), "intervalle": ("intervalles", "ci"), "confiance": ("ci", "confidence", "niveau_preuve"), "preuve": ("niveau_preuve",),
    "triplets": ("triples",), "ontologie": ("triples", "shacl", "axioms"),
    "manquantes": ("missing",), "doublons": ("duplicate",), "aberrantes": ("outliers",), "outliers": ("outliers",),
    "annualise": ("annualized",), "moyen": ("mean", "moyenne"), "moyenne": ("mean", "moyenne"),
}

STOPWORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "ou", "en", "a", "au", "aux", "pour", "par",
    "sur", "dans", "est", "quel", "quelle", "quels", "quelles", "the", "of", "what", "is", "on", "avec",
    "qui", "que", "quoi", "ce", "cette", "ces", "son", "sa", "ses", "notre", "nos", "projet", "aapl", "apple",
}


@dataclass(frozen=True)
class Fact:
    source: str
    chemin: str
    valeur: object
    fichier: str

    def as_dict(self) -> dict:
        return {"chemin": self.chemin, "valeur": self.valeur, "source": f"{self.fichier} › {self.chemin}"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return text.lower()


def tokenize(text: str) -> list[str]:
    # Coupe aussi les clés en camelCase / snake_case / chemins pointés.
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return [t for t in re.split(r"[^a-z0-9+]+", normalize(text)) if t]


def flatten(obj: object, prefix: str = "") -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        scalars = all(not isinstance(x, (dict, list)) for x in obj)
        if scalars and len(obj) > MAX_LIST_FLATTEN:
            out.append((prefix, f"<liste de {len(obj)} valeurs : utiliser lire_resultat>"))
        elif scalars and all(isinstance(x, str) for x in obj):
            out.append((prefix, obj))
        else:
            for i, v in enumerate(obj):
                out.extend(flatten(v, f"{prefix}[{i}]"))
    else:
        out.append((prefix, obj))
    return out


class FactStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else S.ROOT
        self.facts: list[Fact] = []
        self.available: dict[str, Path] = {}
        self.missing: list[str] = []
        for src in S.JSON_SOURCES:
            path = S.resolve(self.root, src.candidates)
            if path is None:
                self.missing.append(src.key)
                continue
            self.available[src.key] = path
            fichier = S.rel(self.root, path)
            for chemin, valeur in flatten(S.load_json(path)):
                self.facts.append(Fact(src.key, chemin, valeur, fichier))
        self._tokens = [set(tokenize(f.chemin)) | set(tokenize(f.source)) for f in self.facts]

    # ------------------------------------------------------------------ lecture
    def data(self, source: str) -> object:
        if source not in self.available:
            raise KeyError(f"Source inconnue ou absente : {source}. Disponibles : {sorted(self.available)}")
        return S.load_json(self.available[source])

    def fichier(self, source: str) -> str:
        return S.rel(self.root, self.available[source])

    def get_path(self, source: str, chemin: str) -> object:
        """Lit un sous-arbre via un chemin pointé, ex. 'metrics.Ridge.test' ou 'rf_tuning_log[0].params'."""
        node = self.data(source)
        if not chemin:
            return node
        for part in re.findall(r"[^.\[\]]+|\[\d+\]", chemin):
            if part.startswith("["):
                node = node[int(part[1:-1])]
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                # tolérance : clé contenant des points (ex. "Ridge_Shrink_0.3")
                raise KeyError(part)
        return node

    def get_path_tolerant(self, source: str, chemin: str) -> object:
        try:
            return self.get_path(source, chemin)
        except (KeyError, IndexError, TypeError):
            pass
        # Clés qui contiennent elles-mêmes des points : on reconstruit à partir des faits aplatis.
        prefix = chemin.rstrip(".")
        sub = [f for f in self.facts if f.source == source and (f.chemin == prefix or f.chemin.startswith(prefix + ".") or f.chemin.startswith(prefix + "["))]
        if not sub:
            raise KeyError(f"Chemin introuvable dans {source} : {chemin}")
        if len(sub) == 1 and sub[0].chemin == prefix:
            return sub[0].valeur
        return {f.chemin[len(prefix):].lstrip("."): f.valeur for f in sub}

    # ---------------------------------------------------------------- recherche
    def search(self, query: str, source: str | None = None, limit: int = 25) -> list[Fact]:
        q_tokens = [t for t in tokenize(query) if t not in STOPWORDS]
        if not q_tokens:
            return []
        groups: list[set[str]] = []
        for t in q_tokens:
            g = {t}
            g.update(SYNONYMS.get(t, ()))
            if t.endswith("s") and len(t) > 3:
                g.add(t[:-1])
            groups.append(g)
        scored: list[tuple[float, int, Fact]] = []
        for i, (fact, toks) in enumerate(zip(self.facts, self._tokens)):
            if source and fact.source != source:
                continue
            score = 0.0
            for g in groups:
                if g & toks:
                    score += 1.0
                elif any(len(x) >= 4 and any(x in tok for tok in toks) for x in g):
                    score += 0.5
            if score > 0:
                # Les faits numériques et les chemins courts d'abord, à score égal.
                bonus = 0.1 if isinstance(fact.valeur, (int, float)) and not isinstance(fact.valeur, bool) else 0
                scored.append((score + bonus - 0.01 * fact.chemin.count("."), i, fact))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [f for _, _, f in scored[:limit]]
