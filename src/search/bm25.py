"""Sparse-matrix BM25 (Robertson et al.) that scores the whole corpus with one mat-vec."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from .text import tokenize


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: Sequence[str]) -> "BM25":
        self.vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean() if n_docs else 1.0
        norm = self.k1 * (1 - self.b + self.b * dl / max(avgdl, 1e-9))
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        w = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        self.weights = sp.csr_matrix((w * self.idf[tf.indices], tf.indices, tf.indptr), shape=tf.shape)
        self.weights_csc = self.weights.tocsc()
        return self

    def query_vector(self, query: str) -> sp.csr_matrix:
        return self.vec.transform([query]).astype(np.float32)

    def score(self, query: str) -> np.ndarray:
        """BM25 score of every document for `query` (repeated query terms count once each)."""
        q = self.query_vector(query)
        q.data[:] = 1.0
        return np.asarray(self.weights_csc @ q.T.toarray()).ravel()
