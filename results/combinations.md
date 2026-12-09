# Embedding + reranker combination results

- **Scope:** 11 first stages × 39 rerankers = 429 pairs, plus the 11 first stages alone (reranker "none") as the baseline.
- **Quality of a pair:** native-4 nDCG@10 after the reranker re-orders the first stage's top 50.
- **Sample, not the full sets:** up to 300 queries per dataset (3,370 queries over 13 datasets), top-50 candidates per first stage. These numbers are **not comparable** to the full-set embedding leaderboard.
- **See also:** [rerankers.md](rerankers.md) (rerankers on their own, sampling and truncation notes); full list of pairs in [rerank/combinations.csv](rerank/combinations.csv), every depth and dataset in [rerank/combos.csv](rerank/combos.csv).

## Every pair

![Figure 1: First stage × reranker, native-4 nDCG@10](figures/rr_heatmap.png)

*Figure 1. First stage × reranker, native-4 nDCG@10.*

## Leaderboard

![Figure 2: Top 20 combinations with 95% intervals](figures/rr_combo_leaderboard.png)

*Figure 2. Top 20 combinations with 95% intervals.*

| # | First stage | Reranker | native-4 nDCG@10 | Gain over first stage alone | P@1 | 13-dataset nDCG@10 | Queries/s | Combined memory (GiB) | vs #1 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | bm25+nemotron35-8b | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.8 ± 1.7 | +9.9 | 74.7 | 79.9 | 0.38 | 34.2 | — |
| 2 | bm25+nemotron35-8b | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | 83.2 ± 1.7 | +9.3 | 75.3 | 78.7 | — | — | tie |
| 3 | nemotron35-8b-nvfp4 | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.2 ± 1.7 | +5.3 | 74.3 | 79.9 | — | 23.1 ‡ | behind |
| 4 | nemotron35-8b | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.1 ± 1.8 | +5.1 | 74.2 | 79.9 | 0.38 | 34.2 | behind |
| 5 | bm25+nemotron35-8b | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | 83.0 ± 1.7 | +9.1 | 73.2 | 79.3 | — | 26.2 ‡ | behind |
| 6 | bm25+aiteamvn-vn-v2 | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 82.9 ± 1.8 | +10.1 | 74.2 | 78.1 | 0.38 | 18.8 | behind |
| 7 | bm25+bge-m3 | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 82.9 ± 1.8 | +12.0 | 74.2 | 78.0 | 0.38 | 18.8 | behind |
| 8 | nemotron35-8b-nvfp4 | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | 82.5 ± 1.8 | +4.6 | 72.9 | 79.3 | — | 15.2 ‡ | behind |
| 9 | nemotron35-8b | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | 82.4 ± 1.8 | +4.4 | 72.9 | 79.3 | — | 26.2 ‡ | behind |
| 10 | nemotron35-8b-nvfp4 | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | 82.4 ± 1.8 | +4.5 | 74.7 | 78.7 | — | — | behind |
| 11 | nemotron35-8b | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | 82.4 ± 1.8 | +4.4 | 74.6 | 78.8 | — | — | behind |
| 12 | bm25+bge-m3 | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | 82.3 ± 1.8 | +11.4 | 74.6 | 77.2 | — | — | behind |
| 13 | bm25+aiteamvn-vn-v2 | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | 82.2 ± 1.8 | +9.4 | 72.7 | 77.6 | — | 10.9 ‡ | behind |
| 14 | bm25+aiteamvn-vn-v2 | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | 82.2 ± 1.8 | +9.4 | 74.5 | 77.3 | — | — | behind |
| 15 | bm25+bge-m3 | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | 82.2 ± 1.8 | +11.3 | 72.8 | 77.6 | — | 10.9 ‡ | behind |
| 16 | jina-v5-small | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 82.1 ± 1.9 | +10.8 | 73.8 | 78.5 | 0.38 | 20.9 | behind |
| 17 | bm25+nemotron35-8b | [yuanbao-rr-8b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-8B) | 81.8 ± 1.7 | +7.9 | 71.9 | 78.2 | 0.32 | 36.0 | behind |
| 18 | bm25+nemotron35-8b | [mongodb-rerank-3-lite](https://docs.voyageai.com/docs/reranker) (API) | 81.7 ± 1.8 | +7.8 | 72.2 | 77.1 | — | — | behind |
| 19 | bm25+nemotron35-8b | [yuanbao-rr-4b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-4B) | 81.7 ± 1.8 | +7.8 | 71.8 | 77.7 | 0.53 | 26.9 | behind |
| 20 | pplx-embed-v2-context-0.6b (API) | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 81.7 ± 1.9 | +5.8 | 73.3 | 78.9 | — | — | behind |

- **Ties:** #1 and #2 are a tie (paired bootstrap, difference +0.6, 95% interval −0.3 to +1.4); 1 combination is not separated from #1.
- **vs #1:** "tie" = the paired 95% interval of the difference to #1 includes 0; "behind" = it does not.
- † listwise reranker: approximate (scored once on the union of all first stages' candidates).
- ‡ memory of an NVFP4 part was measured with native FP4 kernels on a separate machine.

## Best reranker for each first stage

| First stage | Alone | Best reranker | With it | Gain | Tied with the best (paired bootstrap) |
|---|---:|---|---:|---:|---|
| nemotron35-8b | 78.0 | nemo-rr-8b | 83.1 | +5.1 | mongodb-rerank-3 (API) |
| nemotron35-8b-nvfp4 | 77.9 | nemo-rr-8b | 83.2 | +5.3 | mongodb-rerank-3 (API) |
| pplx-embed-v2-context-0.6b (API) | 75.9 | nemo-rr-8b | 81.7 | +5.8 | none |
| jina-v5-small | 71.3 | nemo-rr-8b | 82.1 | +10.8 | none |
| aiteamvn-vn-v2 | 70.3 | nemo-rr-8b | 79.3 | +9.0 | mongodb-rerank-3 (API) |
| bge-m3 | 69.3 | nemo-rr-8b | 80.1 | +10.8 | mongodb-rerank-3 (API) |
| embeddinggemma-300m | 67.6 | nemo-rr-8b | 80.1 | +12.5 | mongodb-rerank-3 (API) |
| bm25 | 64.1 | nemo-rr-8b | 80.2 | +16.0 | mongodb-rerank-3 (API) |
| bm25+nemotron35-8b | 73.9 | nemo-rr-8b | 83.8 | +9.9 | mongodb-rerank-3 (API) |
| bm25+aiteamvn-vn-v2 | 72.8 | nemo-rr-8b | 82.9 | +10.1 | mongodb-rerank-3 (API) |
| bm25+bge-m3 | 70.9 | nemo-rr-8b | 82.9 | +12.0 | mongodb-rerank-3 (API) |

- Hybrids = BM25 and the embedding model fused by reciprocal rank (k = 60), top 50 kept.

## Quality vs throughput

| # | First stage | Reranker | native-4 nDCG@10 | Gain over first stage alone | Queries/s | Combined memory (GiB) |
|---:|---|---|---:|---:|---:|---:|
| 1 | bm25+nemotron35-8b | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.8 ± 1.7 | +9.9 | 0.38 | 34.2 |
| 2 | bm25+nemotron35-8b | [yuanbao-rr-4b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-4B) | 81.7 ± 1.8 | +7.8 | 0.53 | 26.9 |
| 3 | bm25+nemotron35-8b | [kalm-rr-large](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2) | 81.4 ± 1.8 | +7.5 | 0.53 | 33.4 |
| 4 | bm25+nemotron35-8b | [llama-nemo-rr-1b](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) | 80.6 ± 1.9 | +6.6 | 2.04 | 20.1 |
| 5 | bm25+nemotron35-8b | [jina-rr-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) † | 79.9 ± 1.8 | +6.0 | 3.19 | 18.8 |
| 6 | bm25+nemotron35-8b | [bge-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 79.2 ± 1.8 | +5.3 | 6.09 | 18.2 |
| 7 | bm25+aiteamvn-vn-v2 | [bge-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 78.6 ± 1.9 | +5.8 | 6.19 | 2.9 |
| 8 | bm25+bge-m3 | [bge-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 78.3 ± 1.9 | +7.4 | 6.20 | 2.9 |
| 9 | nemotron35-8b | none (first stage alone) | 78.0 ± 1.9 | — | 315 | 16.8 |
| 10 | bm25+aiteamvn-vn-v2 | none (first stage alone) | 72.8 ± 2.0 | — | 2,843 | 1.4 |
| 11 | bm25+bge-m3 | none (first stage alone) | 70.9 ± 2.0 | — | 3,056 | 1.4 |

- Every combination on the quality–throughput frontier (nothing else is both more accurate and faster), most accurate first; 305 combinations have a throughput figure.
- **Queries/s** = 1 / (1 / embedding queries per second + 50 / reranker pairs per second); both parts measured on one NVIDIA GeForce RTX 4090 (24 GB), one model at a time. The search over the index is not included.
- BM25 runs on CPU and is counted as no added time; a hybrid counts its embedding model only. First stages alone: the embedding model's queries/s (BM25 alone has no figure).
- No figure for pairs with an API part or an NVFP4 part.

## Quality vs combined memory

![Figure 3: Quality vs combined peak memory of the pair](figures/rr_memory.png)

*Figure 3. Quality vs combined peak memory of the pair.*

**Best pair per memory budget**

| Budget | Best pair | native-4 nDCG@10 | Combined memory (GiB) | Runner-up | Difference (95% interval) | Winner vs runner-up |
|---|---|---:|---:|---|---:|---|
| ≤ 2 GiB | bm25 → bge-v2-m3 | 76.5 ± 2.1 | 1.4 | bm25 → aiteamvn-rr (75.5) | +1.0 (−0.2 to +2.1) | tie (1 pair not separated) |
| ≤ 4 GiB | bm25+aiteamvn-vn-v2 → jina-rr-v3.5 † | 79.1 ± 1.8 | 3.5 | bm25+bge-m3 → jina-rr-v3.5 † (79.1) | 0.0 (−0.3 to +0.4) | tie (3 pairs not separated) |
| ≤ 8 GiB | bm25+aiteamvn-vn-v2 → llama-nemo-rr-1b | 79.8 ± 1.9 | 4.8 | bm25+aiteamvn-vn-v2 → mxbai-rr-large-v2 (79.5) | +0.2 (−0.8 to +1.3) | tie (9 pairs not separated) |
| ≤ 16 GiB | nemotron35-8b-nvfp4 → nemo-rr-8b-nvfp4 · NVFP4 | 82.5 ± 1.8 | 15.2 ‡ | bm25+aiteamvn-vn-v2 → nemo-rr-8b-nvfp4 · NVFP4 (82.2) | +0.2 (−0.6 to +1.0) | tie (2 pairs not separated) |
| ≤ 24 GiB | nemotron35-8b-nvfp4 → nemo-rr-8b | 83.2 ± 1.7 | 23.1 ‡ | bm25+aiteamvn-vn-v2 → nemo-rr-8b (82.9) | +0.3 (−0.6 to +1.1) | tie (2 pairs not separated) |
| any size | bm25+nemotron35-8b → nemo-rr-8b | 83.8 ± 1.7 | 34.2 | nemotron35-8b-nvfp4 → nemo-rr-8b (83.2) | +0.6 (+0.1 to +1.2) | separated |

- **Combined memory** = embedding model peak + reranker peak (GiB), each measured alone; BM25 counts as zero. A first stage alone is a candidate too.
- **Winner vs runner-up:** paired bootstrap, 2,000 resamples; "tie" = the 95% interval of the difference includes 0, with the number of pairs inside the budget that are not separated from the winner.
- 360 of 440 rows have a memory figure; pairs with an API part are left out, so "any size" means any locally run pair. ‡ = includes an NVFP4 part, measured with native FP4 kernels on a separate machine.

## Notes

- Sampling, listwise and truncation notes: [rerankers.md](rerankers.md#sampling-notes).
- **Candidates:** for each query, the top 50 documents of each first stage; the reranker re-orders them and nDCG@10 is computed on the new order. Depths 10 and 20 are also reported.
- **Queries:** up to 300 per dataset (fixed seed), 3,370 in total over 13 datasets; the reranker scored the union of the 8 first stages' top-50 (519,685 query–document pairs, 154 per query on average), once per reranker.
- **Recipes:** every model follows its model card (prompt, template, scoring head); BF16 weights for open models; nothing was tuned on test scores.
- **Ties:** equal scores are ordered by document id, so the order never depends on the first stage.
- **Intervals:** bootstrap, 2,000 resamples of the queries inside each dataset; differences are paired (same resampled queries for both sides). A difference whose 95% interval includes 0 is called a tie.
