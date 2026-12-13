import lightgbm as lgb
import numpy as np
from fastapi.testclient import TestClient

from search import api
from search.engine import SearchEngine


def _engine(catalog):
    return SearchEngine(k_bm25=5, k_char=5, k_dense=5, lsa_dim=4).fit(catalog)


def test_retrieval_finds_obvious_match(catalog):
    eng = _engine(catalog)
    res = eng.search("office chair", k=3)
    assert res.iloc[0]["product_name"] == "leather office chair"


def test_featurize_shapes_and_ranges(catalog):
    eng = _engine(catalog)
    df = eng.featurize("velvet chair", qid=7)
    assert (df["qid"] == 7).all()
    assert df["name_coverage"].between(0, 1).all()
    assert df["class_prob"].between(0, 1).all()
    assert df["doc"].is_unique


def test_api_with_trained_ranker(catalog, monkeypatch):
    eng = _engine(catalog)
    feats = eng.featurize("fire pit", qid=0)
    feats["label"] = (catalog.loc[feats["doc"], "product_class"].to_numpy() == "Outdoor Fireplaces").astype(int)
    cols = [c for c in feats.columns if c not in {"qid", "doc", "label"}]
    model = lgb.LGBMRanker(n_estimators=5, min_child_samples=1, verbose=-1).fit(
        feats[cols], feats["label"], group=[len(feats)])
    eng.set_ranker(model, cols)
    monkeypatch.setattr(api, "get_engine", lambda: eng)
    client = TestClient(api.app)
    r = client.get("/search", params={"q": "fire pit", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert len(body["hits"]) == 3
    assert body["hits"][0]["product_class"] == "Outdoor Fireplaces"
    assert np.all(np.diff([h["score"] for h in body["hits"]]) <= 1e-9)
    assert client.get("/search", params={"q": ""}).status_code == 422
