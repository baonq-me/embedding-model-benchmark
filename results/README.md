# Raw benchmark data

Everything behind the README charts and tables, in one schema. Column reference: [../docs/results.md](../docs/results.md).

- **1548 score rows**, **63 models** (including the BM25 keyword baseline), **877 per-query files**
- Vietnamese datasets only in the README; the few English rows (`dataset_group = en`) are kept for completeness

## Result pages

- [embedding.md](embedding.md): **full embedding results**: every model, scores per dataset, model size, long inputs, Matryoshka truncation, hybrid retrieval, NVFP4, speed and memory (figures in `figures/`)
- The [README](../README.md) shows only the top 5 by quality and the top 5 on the quality–throughput frontier

## Files

| Path | What | Use it for |
|---|---|---|
| `scores.csv` / `scores.jsonl` | one row per model × dataset × configuration (input window, precision, embedding size, BGE-M3 mode): nDCG@10, P@1, MRR@10, Recall@10/100, corpus size, tokens per word, share of truncated documents | leaderboards, plots, filtering |
| `per_query/<model>/<dataset>__L<max_len>[-<precision>].csv.gz` | per-query nDCG@10, P@1, RR@10, Recall@10 | significance tests, paired wins / losses, error analysis |
| `top10/<model>/<dataset>__L<max_len>[-<precision>].jsonl.gz` | top-10 document ids and scores per query (cosine; BM25 score for `bm25`) | inspecting failures, rerank / fusion experiments |
| `speed/speed_unified.csv` | documents/s, tokens/s, queries/s and peak memory, every open model on the same machine, same batch and workload | speed comparison |
| `speed/peak_memory.csv` | peak memory per open model (NVFP4 rows measured with native FP4 kernels, see `note`) | memory budgets |

## Quick start

```python
import pandas as pd

s = pd.read_csv("results/scores.csv")

# leaderboard: native-4 (Zalo Legal, TVPL, Table-Markdown, WebFAQ), 512-token window, full-size dense embeddings
main = s[(s.dataset_group == "vi-native") & (s["mode"] == "dense") & (s.max_len <= 512) & ~s.matryoshka_truncated]
core4 = ["zalo-legal", "tvpl", "table-markdown", "webfaq-vie"]
print(main[main.dataset.isin(core4)].groupby("model")[["ndcg10", "p1"]].mean().sort_values("ndcg10", ascending=False))

# same, leaving out datasets that a model's card lists in its training data
print(main[main.dataset.isin(core4) & ~main.train_overlap].groupby("model").ndcg10.mean().sort_values(ascending=False))

# how much each model beats keyword search, per dataset
bm25 = main[main.model == "bm25"].set_index("dataset").ndcg10
print((main.pivot_table(index="model", columns="dataset", values="ndcg10") - bm25).round(1))
```

```python
# paired per-query comparison of two models on one dataset
a = pd.read_csv("results/per_query/qwen3-8b/zalo-legal__L512.csv.gz")
b = pd.read_csv("results/per_query/openembed-2b/zalo-legal__L512.csv.gz")
m = a.merge(b, on="qid", suffixes=("_qwen8b", "_openembed2b"))
print("Qwen3-8B better on", (m.ndcg10_qwen8b > m.ndcg10_openembed2b).mean(), "of queries, worse on", (m.ndcg10_qwen8b < m.ndcg10_openembed2b).mean())
```

```python
# what a model retrieved (join ids with the texts via the datasets in docs/datasets.md)
import gzip, json
for line in gzip.open("results/top10/text-embedding-3-small/zalo-legal__L512-api.jsonl.gz", "rt"):
    print(json.loads(line)); break
```

## Column notes

- `dataset_group`: `vi-native` (human-written Vietnamese), `vi-translated` (VN-MTEB machine translation), `en` (Qwen3-Embedding-4B, BGE-M3 and EmbeddingGemma 2 only)
- `precision`: number format of the encoder
  - `bf16` for most models; `fp16` / `fp32` for some Qwen3-Embedding-4B, BGE-M3 and EmbeddingGemma 2 rows
  - `nvfp4` for the Nemotron-3.5 NVFP4 checkpoints; `api` for API models; `lexical` for BM25
- `ranking`: how the top-100 was ranked
  - `fp32`: exact search over stored embeddings
  - `bf16`: ranked in bf16 while encoding, about ±0.5 nDCG@10 tie noise ([methodology](../docs/methodology.md#ranking-precision))
  - `fp16`: remaining rows of Qwen3-Embedding-4B, BGE-M3 and EmbeddingGemma 2
- `matryoshka_truncated = true`: first `dim` dimensions only, re-normalised
- `train_overlap = true`: the model card lists this dataset's source in its training data; the score may be inflated (README, § mark)
- `max_len`: input window in tokens. PhoBERT models (`dvt-vn-emb`, `bkai-vn-bi`, `dek21-hcmute`, `simcse-phobert`) stop at 256; BM25 reads the whole document (listed as 512)
- BGE-M3 hybrid rows (`mode` ≠ `dense`) and some BGE-M3 sets have no per-query / top-10 files (embeddings not kept)
- `ndcg10_per_query_check`: nDCG@10 recomputed from the per-query files; small gaps come from score ties
- Models without Vietnamese support were tested but are left out (listed in ../docs/models.md)
