"""Retrieval and grounding metrics for RAG evaluation."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

_STOP = {"a", "an", "the", "of", "to", "and", "or", "is", "are", "was", "were", "in", "on", "for",
         "with", "by", "as", "at", "it", "this", "that", "be", "from"}


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    top = list(retrieved)[:k]
    return sum(d in relevant for d in top) / k if k else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(d in relevant for d in list(retrieved)[:k]) / len(relevant)


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return float(any(d in relevant for d in list(retrieved)[:k]))


def mrr(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, d in enumerate(retrieved, start=1):
        if d in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(list(retrieved)[:k]) if d in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def _content(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def grounding_score(answer: str, contexts: Sequence[str]) -> float:
    """Share of the answer's content words that appear in the retrieved context.

    A cheap faithfulness proxy: low scores flag answers that may contain
    claims the context does not support.
    """
    words = _content(answer)
    if not words:
        return 0.0
    ctx = set(_content(" ".join(contexts)))
    return sum(w in ctx for w in words) / len(words)
