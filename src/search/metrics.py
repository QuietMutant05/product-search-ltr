"""Graded IR metrics. Unjudged documents count as non-relevant (standard TREC practice)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def dcg(gains: Sequence[float]) -> float:
    g = np.asarray(gains, dtype=np.float64)
    return float(((2.0**g - 1) / np.log2(np.arange(2, len(g) + 2))).sum())


def ndcg_at_k(ranked: Sequence[int], qrel: dict[int, int], k: int = 10) -> float:
    gains = [qrel.get(int(d), 0) for d in ranked[:k]]
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[int], qrel: dict[int, int], k: int, min_gain: int = 1) -> float:
    rel = {d for d, g in qrel.items() if g >= min_gain}
    if not rel:
        return float("nan")
    return len(rel.intersection(int(d) for d in ranked[:k])) / len(rel)


def mrr_at_k(ranked: Sequence[int], qrel: dict[int, int], k: int = 10, min_gain: int = 2) -> float:
    for i, d in enumerate(ranked[:k]):
        if qrel.get(int(d), 0) >= min_gain:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(run: dict[int, Sequence[int]], qrels: dict[int, dict[int, int]]) -> dict[str, float]:
    """Mean metrics over queries in `run`."""
    rows = []
    for qid, ranked in run.items():
        q = qrels.get(qid, {})
        rows.append(
            {
                "NDCG@10": ndcg_at_k(ranked, q, 10),
                "MRR@10(exact)": mrr_at_k(ranked, q, 10),
                "Recall@100(exact)": recall_at_k(ranked, q, 100, 2),
                "Recall@100(exact+partial)": recall_at_k(ranked, q, 100, 1),
            }
        )
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
