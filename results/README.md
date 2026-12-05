# Raw benchmark data

Raw results for the Vietnamese embedding benchmark: **1262 score rows**, **50 models**, **708 per-query files**. Both runs are merged into one schema (the `run` column records the source). Full column reference: [../docs/results.md](../docs/results.md).

| Path | What | Use it for |
|---|---|---|
| `scores.csv` / `scores.jsonl` | one row per model × dataset × configuration (window, precision, embedding size, BGE-M3 mode): nDCG@10, P@1, MRR@10, Recall@10/100, corpus size, tokens per word, share of truncated documents | leaderboards, plots, filtering by dataset group |
| `per_query/<model>/<dataset>__L<max_len>[-<precision>].csv.gz` | per-query nDCG@10, P@1, RR@10, Recall@10 | significance tests, paired wins/losses, error analysis |
| `top10/<model>/<dataset>__L<max_len>[-<precision>].jsonl.gz` | ranked top-10 document ids + cosine scores per query | inspecting failures, building rerank / fusion experiments |
| `speed/` | encode throughput on real Vietnamese text, sequence-length × batch sweep, query latency | relative speed between models (same file = same setup) |

## Quick start

```python
import pandas as pd

s = pd.read_csv("results/scores.csv")

# leaderboard: native Vietnamese sets, default 512-token window, full-size dense embeddings
main = s[(s.dataset_group == "vi-native") & (s["mode"] == "dense") & (s.max_len <= 512) & ~s.matryoshka_truncated]
core4 = ["zalo-legal", "tvpl", "table-markdown", "webfaq-vie"]
print(main[main.dataset.isin(core4)].groupby("model")[["ndcg10", "p1"]].mean().sort_values("ndcg10", ascending=False))

# long input window gain (512 -> 2048)
lw = s[(s["mode"] == "dense") & ~s.matryoshka_truncated & s.dataset.isin(["zalo-legal", "table-markdown", "tvpl"])]
print(lw.pivot_table(index=["model", "dataset"], columns="max_len", values="ndcg10"))
```

```python
# paired per-query comparison of two models on one dataset
a = pd.read_csv("results/per_query/qwen3-8b/zalo-legal__L512.csv.gz")
b = pd.read_csv("results/per_query/openembed-2b/zalo-legal__L512.csv.gz")
m = a.merge(b, on="qid", suffixes=("_qwen8b", "_openembed2b"))
print("Qwen3-8B better on", (m.ndcg10_qwen8b > m.ndcg10_openembed2b).mean(), "of queries, worse on", (m.ndcg10_qwen8b < m.ndcg10_openembed2b).mean())
```

```python
# look at what a model retrieved (join ids with the original texts via the mteb / HF datasets in docs/datasets.md)
import gzip, json
for line in gzip.open("results/top10/text-embedding-3-small/zalo-legal__L512-api.jsonl.gz", "rt"):
    print(json.loads(line)); break
```

## Notes

- `dataset_group`: `vi-native` (human-written Vietnamese), `vi-translated` (VN-MTEB machine translation), `en` (Qwen3-Embedding-4B, BGE-M3 and EmbeddingGemma 2 only).
- `precision`: `bf16` for most models, `fp16` / `fp32` for some Qwen3-Embedding-4B, BGE-M3 and EmbeddingGemma 2 rows, `api` for API models.
- `ranking`: how the top-100 was ranked. `fp32` = exact fp32 search over stored embeddings (API models, Qwen3-Embedding-8B, Nemotron-3.5, granite-311m, chunk-merged sets, re-ranked embeddings of Qwen3-Embedding-4B, BGE-M3 and EmbeddingGemma 2); `bf16` = ranked in bf16 during encoding (about ±0.5 nDCG@10 tie noise, see ../docs/methodology.md#ranking-precision); `fp16` = remaining rows of those three models, ranked in fp16.
- `matryoshka_truncated = true` rows use the first `dim` dimensions, re-normalised.
- BGE-M3 hybrid rows (`mode` ≠ `dense`) have no per-query / top-10 files, and neither do some BGE-M3 sets (its embeddings were not kept); BGE-M3 per-query data exists for the sets (`…__L512-fp16`).
- `ndcg10_per_query_check` recomputes nDCG@10 from the per-query files; small gaps come from score ties (see docs/results.md).
- Models without Vietnamese support were tested but are not included here (listed in ../docs/models.md).
