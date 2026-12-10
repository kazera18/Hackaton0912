"""Поиск похожей задачи в открытом train.csv (RAG, разрешено ТЗ).

Используется для ВЕРНЫХ ответов ученика: эталон организаторов для той же темы
коротко подтверждает ответ и объясняет, почему он верен (формула, правило).
Если похожей темы нет (новые темы закрытого набора), ответ пишет модель.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_WORD = re.compile(r"[^\W\d_]+", re.U)
MIN_SIMILARITY = 0.55   # на check.csv та же тема даёт ≥ 0,71, другая — заметно меньше


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if len(w) > 2}


class CorrectAnswerIndex:
    def __init__(self, path: Path | None = None):
        path = path or ROOT / "data" / "train.csv"
        self.items: list[tuple[dict, set[str]]] = []
        if not path.exists():
            return
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                hints = [h.strip() for h in row.get("ref_hints", "").split("|") if h.strip()]
                if row.get("is_correct") == "true" and row.get("ref_diagnosis") and 2 <= len(hints) <= 4:
                    self.items.append((row, _tokens(row["task"])))

    def find(self, row: dict) -> tuple[dict | None, float]:
        query = _tokens(row["task"])
        best, best_sim = None, 0.0
        for ref, toks in self.items:
            if ref["language"] != row["language"] or ref["subject"] != row.get("subject"):
                continue
            sim = len(query & toks) / max(1, len(query | toks))
            if sim > best_sim:
                best, best_sim = ref, sim
        return (best, best_sim) if best_sim >= MIN_SIMILARITY else (None, best_sim)
