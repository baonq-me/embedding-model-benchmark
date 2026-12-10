# Reranking raw data

Everything behind [../rerankers.md](../rerankers.md) and [../combinations.md](../combinations.md). 39 of 39 rerankers, 11 first stages, 13 datasets, 3,370 sampled queries.

| File | One row / line per | Columns |
|---|---|---|
| `combos.csv` | first stage × reranker × depth × dataset | `first_stage`, `reranker` (`none` = first stage alone), `depth` (10 / 20 / 50 candidates reranked), `dataset` (13 datasets + the aggregates `native4`, `all13`), `task`, `n_queries`, `ndcg10`, `p1`, `mrr10`, `recall10`, `gain_*` (difference to the same first stage without a reranker), `n_missing_scores` |
| `combinations.csv` | first stage × reranker at depth 50 | `rank`, `ndcg10_native4` with `ci95_lo` / `ci95_hi` (bootstrap), `gain_ndcg10`, `p1_native4`, `ndcg10_all13`, `queries_per_s` (end to end), `combined_mem_peak_gib`, `mem_on_separate_machine`, `reranker_kind`, `listwise_approximate`, `uses_api` |
| `rerankers.csv` | reranker | `rank`, `reranker` (key), `name`, `model_id`, `url`, `params_b`, `kind` (open / api / nvfp4), `listwise`, `licence`, `ndcg10_native4` (mean of the 8 single first stages, depth 50) with interval, `gain_ndcg10`, `gain_k10/20/50`, `p1_native4`, `ndcg10_all13`, `pairs_per_s`, `mem_peak_gib`, `mem_weights_gib` |
| `rerank_speed.csv` | reranker with a speed or memory measurement | `engine`, `dtype`, `batch`, `n_pairs`, `max_len`, `pairs_per_s`, `queries_per_s_k50`, `pair_tok_per_s`, `tok_per_pair`, `frac_truncated`, `load_s`, `mem_weights_gib`, `mem_avg_gib`, `mem_peak_gib`, `speed_ratio_to_bf16_same_engine`, `note` |
| `prompt_check.csv` | reranker × prompt layout × dataset, for the two models of the [prompt layout check](../../docs/rerankers.md#prompt-layout-check) | `prompt_layout` (card = ranked row, tagged = extra row outside the ranking), `ndcg10` and `gain_ndcg10` (mean of the 8 single first stages, depth 50), `ndcg10_no_reranker` |
| `scores/<reranker>.jsonl.gz` | query | `dataset`, `qid`, `dids` (the union of the 8 first stages' top-50), `scores` (raw model score, higher = more relevant) |
| `per_query/<reranker>.csv.gz` | first stage × depth × query | `first_stage`, `dataset`, `depth`, `qid`, `ndcg10`, `p1`, `rr10`, `recall10` (0 to 1); `none.csv.gz` has depth 50 only |
| `top10/<reranker>.jsonl.gz` | first stage × query | `first_stage`, `dataset`, `qid`, `dids` (the 10 best document ids after reranking the top 50) |

- All scores are nDCG@10 × 100 unless the column says otherwise; aggregates are means of dataset means.
- Empty `pairs_per_s` / memory = not measured (API models; NVFP4 checkpoints have memory only).
- Throughput and memory: one NVIDIA GeForce RTX 4090 (24 GB), one model at a time.
- Ties inside a reranked list are ordered by document id.

```python
import pandas as pd
c = pd.read_csv("results/rerank/combos.csv")
best = c[(c.dataset == "native4") & (c.depth == 50)].sort_values("ndcg10", ascending=False)
print(best[["first_stage", "reranker", "ndcg10", "gain_ndcg10"]].head(10))

pq = pd.read_csv("results/rerank/per_query/bge-v2-m3.csv.gz", dtype={"qid": str})
print(pq[pq.depth == 50].groupby(["first_stage", "dataset"]).ndcg10.mean().unstack().round(3))

s = pd.read_json("results/rerank/scores/bge-v2-m3.jsonl.gz", lines=True, dtype={"qid": str})
print(s.dataset.value_counts())
```
