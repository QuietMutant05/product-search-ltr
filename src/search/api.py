"""FastAPI service: GET /search?q=...&k=10

Run after `make train`:  uvicorn search.api:app --app-dir src --port 8001
"""
from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

ARTIFACTS = Path(os.environ.get("SEARCH_ARTIFACTS", "artifacts"))
app = FastAPI(title="Product search", version="0.1.0")


class Hit(BaseModel):
    product_id: int
    product_name: str
    product_class: str
    score: float


class SearchResponse(BaseModel):
    query: str
    predicted_class: str
    hits: list[Hit]


@lru_cache(maxsize=1)
def engine():
    with open(ARTIFACTS / "engine.pkl", "rb") as f:
        return pickle.load(f)


def get_engine():
    return engine()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/search", response_model=SearchResponse)
def search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(10, ge=1, le=100)) -> SearchResponse:
    eng = get_engine()
    if not q.strip():
        raise HTTPException(422, "empty query")
    res = eng.search(q, k)
    return SearchResponse(
        query=q,
        predicted_class=str(eng.qc.top1([q])[0]),
        hits=[Hit(**r) for r in res.to_dict(orient="records")],
    )
