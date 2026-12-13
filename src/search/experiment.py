"""Offline evaluation: first-stage retrievers vs. LambdaMART re-ranking with
query-level cross-validation (5 folds, every query is scored by a model that never saw it)."""
from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .data import load_wands
from .engine import SearchEngine
from .metrics import evaluate, ndcg_at_k

log = logging.getLogger(__name__)
NON_FEATURES = {"qid", "doc", "label"}


def _run_from_scores(df: pd.DataFrame, col: str, k: int = 100) -> dict[int, list[int]]:
    out = {}
    for qid, g in df.groupby("qid", sort=False):
        out[int(qid)] = g.nlargest(k, col)["doc"].tolist()
    return out


def run(cfg: dict, out_dir: str | Path) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = load_wands(cfg["data_dir"])
    eng = SearchEngine(**cfg.get("engine", {})).fit(w.products)

    # Query-class accuracy (classifier never trained on queries).
    q = w.queries.dropna(subset=["query_class"])
    q = q[q["query_class"].isin(set(eng.qc.classes_))]
    probs = eng.qc.predict_proba(q["query"].tolist())
    true_idx = np.array([eng.qc.class_index[c] for c in q["query_class"]])
    rank_of_true = (probs > probs[np.arange(len(probs)), true_idx][:, None]).sum(1)
    qc_metrics = {"queries": int(len(q)), "top1_acc": float((rank_of_true < 1).mean()),
                  "top5_acc": float((rank_of_true < 5).mean()), "n_classes": int(len(eng.qc.classes_))}

    # Full-corpus first-stage runs + candidate features.
    first_stage: dict[str, dict[int, list[int]]] = {"bm25": {}, "char": {}, "dense": {}, "bm25_name_only": {}}
    frames = []
    for qid, text in w.queries[["query_id", "query"]].itertuples(index=False):
        scores = eng.retrieve_scores(text)
        for k, v in scores.items():
            first_stage[k][int(qid)] = np.argsort(-v)[:100].tolist()
        first_stage["bm25_name_only"][int(qid)] = np.argsort(-eng.bm25_field["name"].score(text))[:100].tolist()
        frames.append(eng.featurize(text, int(qid)))
    feats = pd.concat(frames, ignore_index=True)
    feats["label"] = [w.qrels.get(int(qq), {}).get(int(d), 0) for qq, d in zip(feats["qid"], feats["doc"])]
    feature_cols = [c for c in feats.columns if c not in NON_FEATURES]
    log.info("candidates: %d rows for %d queries", len(feats), feats["qid"].nunique())

    results = {name: evaluate(run, w.qrels) for name, run in first_stage.items()}
    results["rrf_hybrid"] = evaluate(_run_from_scores(feats, "rrf"), w.qrels)

    # LambdaMART with query-level K-fold cross-validation.
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10], n_estimators=400, learning_rate=0.05,
                  num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  label_gain=[0, 1, 3], random_state=cfg["seed"], verbose=-1, n_jobs=cfg.get("n_jobs", 4))
    params.update(cfg.get("ranker", {}))
    qids = feats["qid"].unique()
    kf = KFold(n_splits=cfg.get("folds", 5), shuffle=True, random_state=cfg["seed"])
    feats["ltr"] = np.nan
    fold_ndcg = []
    importances = []
    for fold, (tr_idx, te_idx) in enumerate(kf.split(qids)):
        tr_q, te_q = set(qids[tr_idx]), set(qids[te_idx])
        tr = feats[feats["qid"].isin(tr_q)]
        te = feats[feats["qid"].isin(te_q)]
        model = lgb.LGBMRanker(**params)
        model.fit(tr[feature_cols], tr["label"], group=tr.groupby("qid", sort=False).size().to_numpy())
        feats.loc[te.index, "ltr"] = model.predict(te[feature_cols])
        fold_run = _run_from_scores(feats.loc[te.index], "ltr")
        fold_ndcg.append(evaluate(fold_run, w.qrels)["NDCG@10"])
        importances.append(pd.Series(model.booster_.feature_importance("gain"), index=feature_cols))
    results["lambdamart_rerank"] = evaluate(_run_from_scores(feats, "ltr"), w.qrels)
    results["lambdamart_rerank"]["NDCG@10_fold_std"] = float(np.std(fold_ndcg))

    # Ablations: drop one feature family at a time (same CV protocol, fewer trees for speed).
    groups = {
        "no_query_classifier": [c for c in feature_cols if c.startswith("class_")],
        "no_field_bm25": [c for c in feature_cols if c.startswith("bm25_") and c != "bm25_score" and c != "bm25_rank"],
        "no_title_match": ["name_coverage", "name_all_terms", "name_extra_terms", "name_phrase_match"],
        "no_popularity": ["rating", "log_reviews"],
    }
    ablation = {}
    for gname, drop in groups.items():
        cols = [c for c in feature_cols if c not in drop]
        pred = pd.Series(np.nan, index=feats.index)
        for tr_idx, te_idx in kf.split(qids):
            tr = feats[feats["qid"].isin(set(qids[tr_idx]))]
            te = feats[feats["qid"].isin(set(qids[te_idx]))]
            m = lgb.LGBMRanker(**params).fit(tr[cols], tr["label"], group=tr.groupby("qid", sort=False).size().to_numpy())
            pred.loc[te.index] = m.predict(te[cols])
        ablation[gname] = evaluate(_run_from_scores(feats.assign(ltr=pred), "ltr"), w.qrels)["NDCG@10"]

    # Per-query error analysis: biggest wins/losses of re-ranking vs. BM25.
    ltr_run = _run_from_scores(feats, "ltr")
    per_q = pd.DataFrame([
        {"query_id": qid, "query": text, "bm25": ndcg_at_k(first_stage["bm25"][int(qid)], w.qrels.get(int(qid), {})),
         "lambdamart": ndcg_at_k(ltr_run[int(qid)], w.qrels.get(int(qid), {}))}
        for qid, text in w.queries[["query_id", "query"]].itertuples(index=False)
    ])
    per_q["delta"] = per_q["lambdamart"] - per_q["bm25"]
    per_q.sort_values("delta").to_csv(out / "per_query_ndcg.csv", index=False)

    summary = {
        "dataset": {"products": int(len(w.products)), "queries": int(len(w.queries)),
                    "judgements": int(sum(len(v) for v in w.qrels.values()))},
        "protocol": "NDCG@10 with gains Exact=2, Partial=1 (2^g-1), unjudged=0; re-ranker scored with 5-fold query-level CV",
        "avg_candidates_per_query": float(len(feats) / feats["qid"].nunique()),
        "query_classifier": qc_metrics,
        "results": results,
        "ablation_ndcg@10": ablation,
        "queries_improved": int((per_q["delta"] > 0.001).sum()),
        "queries_hurt": int((per_q["delta"] < -0.001).sum()),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False).to_csv(out / "feature_importance.csv", header=["gain"])

    if cfg.get("save_artifacts", True):
        final = lgb.LGBMRanker(**params).fit(feats[feature_cols], feats["label"],
                                             group=feats.groupby("qid", sort=False).size().to_numpy())
        art = Path(cfg.get("artifact_dir", "artifacts"))
        art.mkdir(parents=True, exist_ok=True)
        final.booster_.save_model(str(art / "ranker.txt"))
        eng.set_ranker(final, feature_cols)
        with open(art / "engine.pkl", "wb") as f:
            pickle.dump(eng, f)
    return summary
