"""Query -> product-class classifier.

Trained *only on the catalogue* (product title -> product_class), never on queries,
so it can be evaluated honestly on the labelled query classes and used as a
ranking feature without leaking relevance labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB

from .text import tokenize


class QueryClassifier:
    def __init__(self, seed: int = 42):
        self.word = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2),
                                    min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
        # Complement Naive Bayes: fast with 800+ classes and strong on short text (Rennie et al., 2003).
        self.clf = ComplementNB(alpha=0.3)

    def _x(self, texts, fit=False):
        if fit:
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, products: pd.DataFrame) -> "QueryClassifier":
        # Titles look like queries; the last two levels of the category path add synonyms.
        leaf = products["hierarchy"].str.split("/").str[-2:].str.join(" ").fillna("")
        texts = pd.concat([products["product_name"], products["product_name"] + " " + leaf])
        labels = pd.concat([products["product_class"], products["product_class"]])
        keep = labels.str.len() > 0
        self.clf.fit(self._x(texts[keep].tolist(), fit=True), labels[keep].to_numpy())
        self.classes_ = self.clf.classes_
        self.class_index = {c: i for i, c in enumerate(self.classes_)}
        return self

    def predict_proba(self, queries: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self._x(queries))

    def top1(self, queries: list[str]) -> np.ndarray:
        return self.classes_[self.predict_proba(queries).argmax(1)]
