import numpy as np

from search.bm25 import BM25
from search.text import clean_features, stem, tokenize


def test_tokenize_and_stem():
    assert tokenize("The Chairs and Benches!") == ["chair", "bench"]
    assert stem("glass") == "glass"
    assert stem("cabinetries") == "cabinetry"


def test_clean_features_drops_flags_and_numbers():
    raw = "color : caramel|legs : yes|weightcapacity:500|woodspecies : acacia"
    assert clean_features(raw) == "caramel acacia"


def test_bm25_prefers_matching_and_rarer_terms():
    docs = ["red chair", "red table", "blue chair chair", "lamp"]
    bm = BM25().fit(docs)
    s = bm.score("blue chair")
    assert s.argmax() == 2
    assert s[3] == 0.0
    # idf: 'blue' (1 doc) outweighs 'red' (2 docs)
    assert bm.score("blue")[2] > bm.score("red")[0]


def test_bm25_matches_reference_formula():
    docs = ["x b c", "b c d e", "c"]  # no stopwords, so lengths are 3, 4, 1
    bm = BM25(k1=1.2, b=0.75).fit(docs)
    n, avgdl = 3, (3 + 4 + 1) / 3
    # 'b' appears in 2 of 3 docs
    idf_b = np.log1p((n - 2 + 0.5) / (2 + 0.5))
    tf, dl = 1, 4
    expected = idf_b * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert np.isclose(bm.score("b")[1], expected, rtol=1e-5)
