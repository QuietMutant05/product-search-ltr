"""Tokenisation shared by every component so queries and documents match consistently."""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("a an and the of for with in on to by or at from is it this that".split())


def stem(tok: str) -> str:
    """Very light plural folding (chairs -> chair, benches -> bench). Deliberately
    conservative: aggressive stemmers hurt precision on product titles."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("ches", "shes", "xes", "sses")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text: str | None) -> list[str]:
    if not text:
        return []
    return [stem(t) for t in _TOKEN.findall(str(text).lower()) if t not in STOPWORDS]


def clean_features(raw: str | None) -> str:
    """Product attributes look like 'color : caramel|woodspecies : acacia|legs : yes'.
    Keep only informative values (drop yes/no flags and numeric measurements)."""
    if not raw or not isinstance(raw, str):
        return ""
    keep = []
    for part in raw.split("|"):
        if ":" not in part:
            continue
        key, _, val = part.partition(":")
        val = val.strip()
        if val in {"yes", "no", ""} or re.fullmatch(r"[\d.\s-]+", val):
            continue
        keep.append(val)
    return " ".join(keep)
