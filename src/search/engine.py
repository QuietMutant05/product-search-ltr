"""Search engine: multi-retriever candidate generation + feature extraction + re-ranking."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .bm25 import BM25
from .query_understanding import QueryClassifier
from .text import tokenize

log = logging.getLogger(__name__)

FIELDS = {
    "name": "product_name",
    "class": "product_class",
    "hierarchy": "hierarchy",
    "description": "product_description",
    "attributes": "features_text",
}
RRF_K = 60


def _all_text(p: pd.DataFrame) -> pd.Series:
    # Repeat high-signal fields: a cheap stand-in for BM25F field weights.
    return (
        (p["product_name"] + " ") * 3 + (p["product_class"] + " ") * 2 + p["hierarchy"] + " "
        + p["features_text"] + " " + p["product_description"]
    )


class SearchEngine:
    def __init__(self, k_bm25: int = 100, k_char: int = 100, k_dense: int = 50, lsa_dim: int = 256, seed: int = 42):
        self.k = {"bm25": k_bm25, "char": k_char, "dense": k_dense}
        self.lsa_dim, self.seed = lsa_dim, seed
        self.ranker = None
        self.features: list[str] = []

    # ------------------------------------------------------------------ indexing
    def fit(self, products: pd.DataFrame) -> "SearchEngine":
        t0 = time.time()
        self.products = products.reset_index(drop=True)
        p = self.products
        self.bm25_all = BM25().fit(_all_text(p).tolist())
        self.bm25_field = {f: BM25().fit(p[col].tolist()) for f, col in FIELDS.items()}
        # Character n-grams on the title: robust to typos, compounds ("nightstand" vs "night stand").
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
        title_cls = p["product_name"] + " " + p["product_class"]
        self.char_mat = self.char_vec.fit_transform(title_cls.tolist()).tocsr()
        # Latent semantic index (TF-IDF -> truncated SVD): a light-weight dense retriever that
        # captures co-occurrence semantics without any pretrained model.
        self.word_vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2),
                                        min_df=2, max_df=0.5, sublinear_tf=True)
        tfidf = self.word_vec.fit_transform(_all_text(p).tolist())
        self.svd = TruncatedSVD(self.lsa_dim, random_state=self.seed)
        self.dense = normalize(self.svd.fit_transform(tfidf)).astype(np.float32)
        self.qc = QueryClassifier(seed=self.seed).fit(p)
        self.doc_class_idx = np.array([self.qc.class_index.get(c, -1) for c in p["product_class"]])
        self.name_tokens = [set(tokenize(t)) for t in p["product_name"]]
        self.name_len = np.array([len(t) for t in self.name_tokens])
        self.rating = p["average_rating"].to_numpy(dtype=float)
        self.log_reviews = np.log1p(p["review_count"].fillna(0).to_numpy(dtype=float))
        log.info("indexed %d products in %.0fs", len(p), time.time() - t0)
        return self

    # ------------------------------------------------------------------ retrieval
    def retrieve_scores(self, query: str) -> dict[str, np.ndarray]:
        """Full-corpus scores from each first-stage retriever."""
        qv = normalize(self.svd.transform(self.word_vec.transform([query]))).astype(np.float32).ravel()
        return {
            "bm25": self.bm25_all.score(query),
            "char": np.asarray((self.char_mat @ self.char_vec.transform([query]).T).todense()).ravel(),
            "dense": self.dense @ qv,
        }

    @staticmethod
    def _ranks(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="stable")
        r = np.empty_like(order)
        r[order] = np.arange(len(order))
        return r

    def candidates(self, query: str) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        scores = self.retrieve_scores(query)
        ranks = {k: self._ranks(v) for k, v in scores.items()}
        mask = np.zeros(len(self.products), dtype=bool)
        for k, r in ranks.items():
            mask |= r < self.k[k]
        return np.flatnonzero(mask), scores, ranks

    # ------------------------------------------------------------------ features
    def featurize(self, query: str, qid: int | None = None) -> pd.DataFrame:
        cand, scores, ranks = self.candidates(query)
        f: dict[str, np.ndarray] = {"doc": cand}
        rrf = np.zeros(len(cand))
        for k in scores:
            f[f"{k}_score"] = scores[k][cand]
            f[f"{k}_rank"] = ranks[k][cand]
            rrf += 1.0 / (RRF_K + ranks[k][cand])
        f["rrf"] = rrf
        for name, idx in self.bm25_field.items():
            f[f"bm25_{name}"] = idx.score(query)[cand]
        q_tokens = set(tokenize(query))
        nq = max(len(q_tokens), 1)
        cov = np.array([len(q_tokens & self.name_tokens[d]) for d in cand])
        f["name_coverage"] = cov / nq
        f["name_all_terms"] = (cov == len(q_tokens)).astype(np.int8)
        f["name_extra_terms"] = self.name_len[cand] - cov
        f["query_len"] = np.full(len(cand), len(q_tokens))
        names = self.products["product_name"].to_numpy()[cand]
        ql = query.lower().strip()
        f["name_phrase_match"] = np.array([ql in n for n in names], dtype=np.int8)
        probs = self.qc.predict_proba([query])[0]
        cls = self.doc_class_idx[cand]
        f["class_prob"] = np.where(cls >= 0, probs[np.maximum(cls, 0)], 0.0)
        class_rank = self._ranks(probs)
        f["class_rank"] = np.where(cls >= 0, class_rank[np.maximum(cls, 0)], len(probs))
        f["rating"] = self.rating[cand]
        f["log_reviews"] = self.log_reviews[cand]
        df = pd.DataFrame(f)
        if qid is not None:
            df.insert(0, "qid", qid)
        return df

    # ------------------------------------------------------------------ serving
    def set_ranker(self, booster, features: list[str]) -> None:
        self.ranker, self.features = booster, features

    def search(self, query: str, k: int = 10) -> pd.DataFrame:
        df = self.featurize(query)
        if self.ranker is not None:
            df["score"] = self.ranker.predict(df[self.features])
        else:
            df["score"] = df["rrf"]
        top = df.nlargest(k, "score")
        out = self.products.loc[top["doc"], ["product_id", "product_name", "product_class"]].copy()
        out["score"] = top["score"].to_numpy()
        return out.reset_index(drop=True)
