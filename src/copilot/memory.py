"""Mémoire persistante du copilot (fichier JSON local).

Seules les réponses dont tous les chiffres ont été vérifiés sont mémorisées : la mémoire
ne peut donc pas réintroduire un chiffre inventé. Chaque entrée garde sa date et ses sources.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.copilot import sources as S
from src.copilot.facts import STOPWORDS, tokenize

DEFAULT_PATH = S.ROOT / "data" / "copilot_memory.json"
MAX_ENTRIES = 300


class MemoryStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or os.getenv("COPILOT_MEMORY_PATH") or DEFAULT_PATH)
        self.path_label = S.rel(S.ROOT, self.path)

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def add(self, question: str, reponse: str, sources: list[str]) -> None:
        items = self._load()
        items.append({
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": question,
            "reponse": reponse[:1500],
            "sources": sources[:10],
        })
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(items[-MAX_ENTRIES:], ensure_ascii=False, indent=1), encoding="utf-8")

    def search(self, query: str, limit: int = 4) -> list[dict]:
        q = {t for t in tokenize(query) if t not in STOPWORDS and len(t) > 2}
        scored = []
        for i, it in enumerate(self._load()):
            toks = set(tokenize(it["question"] + " " + it["reponse"]))
            score = len(q & toks)
            if score:
                scored.append((score, i, it))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [it for _, _, it in scored[:limit]]

    def recent(self, n: int = 10) -> list[dict]:
        return self._load()[-n:]

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
