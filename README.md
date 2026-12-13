# Product Search with Learning-to-Rank

A product search engine for an online furniture and home store. It finds candidate products with three different retrievers, works out which product category the query is about, and re-ranks the candidates with a LambdaMART model. Everything is evaluated on real human relevance judgements.

**Result:** NDCG@10 goes from **0.707** (tuned BM25) to **0.760** (LambdaMART re-ranker), a 7.4% relative gain, measured with 5-fold cross-validation over queries.

## Why this project

Search ranking is a core ML problem at any e-commerce company (fashion, furniture, groceries, marketplaces). This repo shows the full pipeline a search team actually runs: sparse + fuzzy + semantic retrieval, query understanding, feature engineering, a learning-to-rank model, ablations, and per-query error analysis, with an API on top.

## Data

[WANDS](https://github.com/wayfair/WANDS) (Wayfair ANnotation DataSet), public, released by Wayfair:

| | |
|---|---|
| Products | 42,994 (name, class, category path, description, features, rating, review count) |
| Queries | 480 real search queries |
| Judgements | 231,873 human labels: Exact (2), Partial (1), Irrelevant (0) |

`make train` downloads it automatically into `data/` (not committed).

## Architecture

```
query ──► text normalisation (tokenise, light stemming, stopwords)
      │
      ├─► BM25 over a weighted product document ...... top 100   (own implementation, src/search/bm25.py)
      ├─► char 3-5 gram TF-IDF (typos, partial words) .. top 100
      ├─► LSA dense vectors (TF-IDF ➜ SVD 256-d) ....... top 50
      │        └─► union ≈ 173 candidates per query
      │
      ├─► query classifier: which of 860 product classes is this query about?
      │        (Complement Naive Bayes trained ONLY on the catalogue; it never sees a labelled query)
      │
      └─► features per (query, product): retriever scores and ranks, reciprocal-rank fusion,
          per-field BM25 (name / class / category path / features), title term coverage,
          phrase match, class probability, rating, review count, query length ...
                 └─► LightGBM LambdaMART (objective = lambdarank, graded labels) ──► final top 10
```

## Results

Evaluation: NDCG@10 with graded gains (Exact = 2, Partial = 1, gain 2^g − 1, unjudged = 0). The re-ranker is always scored on queries it was not trained on (5-fold CV split by query).

| Method | NDCG@10 | MRR@10 (exact) | Recall@100 (exact) |
|---|---|---|---|
| Dense only (LSA) | 0.561 | 0.333 | 0.459 |
| Char n-gram only | 0.640 | 0.494 | 0.581 |
| BM25 on product name only | 0.664 | 0.507 | 0.584 |
| BM25 multi-field | 0.707 | 0.593 | 0.674 |
| Hybrid (reciprocal rank fusion) | 0.712 | 0.501 | 0.675 |
| **LambdaMART re-ranker** | **0.760** (± 0.029 across folds) | 0.584 | 0.682 |

**Ablations** (drop one feature group, retrain, NDCG@10):

| Removed | NDCG@10 | Reading |
|---|---|---|
| nothing (full model) | 0.760 | |
| per-field BM25 | 0.751 | the most useful group |
| title-match features | 0.758 | small help |
| rating / review count | 0.758 | small help |
| query-classifier features | 0.761 | **no help on this data** (within noise) |

**Query classifier** on its own: top-1 accuracy 69.2%, top-5 accuracy 91.9% over 860 classes, with zero labelled queries.

**Per-query:** the re-ranker improved 214 queries and hurt 110 (the rest unchanged). See `results/per_query_ndcg.csv`.

## Honest notes

- The query classifier is accurate, but its features did not improve ranking, because per-field BM25 on the class name already carries most of that signal. I kept it because it is useful on its own (facets, category routing) and the ablation shows the cost is zero.
- MRR on exact matches is slightly lower for the re-ranker (0.584 vs 0.593). It was trained to optimise graded NDCG, so it sometimes lifts a strong "partial" match above an "exact" one.
- 480 queries is a small query set, so differences under about 0.01 NDCG are within noise (fold std is 0.029).
- No neural cross-encoder: the whole pipeline runs on a laptop CPU in about 14 minutes. A cross-encoder re-ranker is the obvious next step (see below).

## How to run

```bash
make install      # Python 3.10+
make test         # 10 unit tests (BM25 maths, metrics, engine + API)
make train        # downloads WANDS, builds indexes, runs all baselines, CV, ablations (~14 min on CPU)
make serve        # API on http://localhost:8001
curl "http://localhost:8001/search?q=grey+velvet+accent+chair&k=5"
```

The API returns the predicted product class and the top results with scores. It needs `make train` first, which saves `artifacts/engine.pkl`.

## Repository map

| Path | What it gives you |
|---|---|
| `src/search/text.py` | Tokeniser, light stemmer, stopwords |
| `src/search/bm25.py` | BM25 written from scratch (sparse matrix, vectorised) |
| `src/search/data.py` | Downloads and loads WANDS, builds the relevance labels |
| `src/search/query_understanding.py` | Query ➜ product class classifier |
| `src/search/engine.py` | The search engine: retrieval, candidate union, features, re-ranking |
| `src/search/metrics.py` | NDCG, MRR, recall |
| `src/search/experiment.py` | Full experiment: baselines, 5-fold LambdaMART, ablations, error analysis |
| `src/search/api.py` | FastAPI service |
| `configs/default.yaml` | All settings (candidate depths, LSA size, model params) |
| `results/metrics.json` | Every number in this README |
| `results/feature_importance.csv` | Which features the ranker relies on |
| `results/per_query_ndcg.csv` | BM25 vs re-ranker for each of the 480 queries |
| `tests/` | Unit tests, run by GitHub Actions on every push |

## Next steps

- Cross-encoder re-ranker (for example a small BERT) on the top 50, distilled back into a fast model.
- Learned sparse retrieval or a fine-tuned bi-encoder instead of LSA.
- Online evaluation: interleaving or an A/B test on click-through.

## License

MIT
