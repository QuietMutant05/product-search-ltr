"""Wayfair ANnotation DataSet (WANDS): 42,994 products, 480 queries, 233,448
human relevance judgements (Exact / Partial / Irrelevant). Chen et al., ECIR 2022."""
from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .text import clean_features

log = logging.getLogger(__name__)
BASE = "https://raw.githubusercontent.com/wayfair/WANDS/main/dataset/"
GAIN = {"Exact": 2, "Partial": 1, "Irrelevant": 0}


@dataclass
class Wands:
    products: pd.DataFrame
    queries: pd.DataFrame
    qrels: dict[int, dict[int, int]]  # query_id -> {product row index: gain}


def _fetch(data_dir: Path, name: str) -> Path:
    path = data_dir / f"{name}.csv"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        log.info("Downloading %s", name)
        urllib.request.urlretrieve(BASE + f"{name}.csv", path)  # noqa: S310 (fixed, trusted URL)
    return path


def load_wands(data_dir: str | Path) -> Wands:
    d = Path(data_dir)
    products = pd.read_csv(_fetch(d, "product"), sep="\t")
    queries = pd.read_csv(_fetch(d, "query"), sep="\t")
    labels = pd.read_csv(_fetch(d, "label"), sep="\t")
    products = products.rename(columns={"category hierarchy": "hierarchy"}).fillna(
        {"product_name": "", "product_class": "", "hierarchy": "", "product_description": "", "product_features": ""}
    )
    products["features_text"] = products["product_features"].map(clean_features)
    products = products.reset_index(drop=True)
    assert (products["product_id"].to_numpy() == products.index.to_numpy()).all(), "product_id must equal row index"
    qrels: dict[int, dict[int, int]] = {}
    for qid, pid, lab in labels[["query_id", "product_id", "label"]].itertuples(index=False):
        qrels.setdefault(int(qid), {})[int(pid)] = GAIN[lab]
    return Wands(products, queries, qrels)
