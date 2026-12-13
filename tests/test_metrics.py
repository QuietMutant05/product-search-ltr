import math

import pytest

from search.metrics import dcg, mrr_at_k, ndcg_at_k, recall_at_k


def test_ndcg_perfect_and_worst():
    qrel = {1: 2, 2: 1, 3: 0}
    assert ndcg_at_k([1, 2, 3], qrel) == pytest.approx(1.0)
    assert ndcg_at_k([9, 8, 7], qrel) == 0.0
    assert 0 < ndcg_at_k([2, 1], qrel) < 1


def test_dcg_formula():
    assert dcg([2, 1]) == pytest.approx(3 / math.log2(2) + 1 / math.log2(3))


def test_recall_and_mrr():
    qrel = {1: 2, 2: 2, 3: 1}
    assert recall_at_k([1, 5, 3], qrel, k=3, min_gain=2) == 0.5
    assert recall_at_k([1, 5, 3], qrel, k=3, min_gain=1) == pytest.approx(2 / 3)
    assert mrr_at_k([5, 2], qrel) == 0.5
