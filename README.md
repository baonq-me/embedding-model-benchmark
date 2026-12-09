# Vietnamese embedding benchmark

Mirror of https://huggingface.co/quocbao747/embedding-model-benchmark

**64 embedding models** (52 open, 12 API) scored on **Vietnamese retrieval**: 9 human-written Vietnamese datasets plus 4 machine-translated ones (≈ 320k documents, 63k queries). **39 rerankers** and every embedding + reranker combination are scored on a sample of the same datasets.
**Interactive explorer:** [huggingface.co/spaces/quocbao747/embedding-model-benchmark](https://huggingface.co/spaces/quocbao747/embedding-model-benchmark): pick datasets and metric, filter by memory, compare models.
Updated 2026-12-06 00:54 GMT+7 · complete

## Key findings

- **Best overall:** nemotron35-8b (76.9 native-4 nDCG@10). Best API model: gemini-embedding-2 (75.9, #4).
- **Best small models:** bge-m3-all is the best open model under 5 GiB peak memory (72.5, 2.1 GiB); aiteamvn-vn-v2 is the best under 2 GiB (70.9, 1.4 GiB).
- **NVFP4 on native FP4 hardware** (memory measured on an NVIDIA GB10): nemotron35-8b-nvfp4 scores 76.8 at 5.7 GiB peak, within 0.15 of its bf16 version at 34% of the memory; every open model that scores higher needs at least 16.8 GiB. nemotron35-1b-nvfp4 fits under 2 GiB (67.9, 1.4 GiB) but scores below aiteamvn-vn-v2 (70.9).
- **Ties:** models marked † carry about ±0.5 nDCG@10 ranking noise, so smaller gaps are ties.
- Best reranker: nemo-rr-8b at 81.2 native-4 nDCG@10 (+9.4 over no reranking), a tie with mongodb-rerank-3 (39 rerankers).
- Best combination: bm25+nemotron35-8b → nemo-rr-8b at 83.8 ± 1.7, a tie with 1 other combination.
- 34 of 39 rerankers improve the average first stage; gains range from −13.4 (tyuanbao-rr-0.4b) to +9.4 points.
- Most accurate reranker with a measured throughput: nemo-rr-8b (81.2 at 18.8 pairs/s); fastest on the frontier: mmarco-minilm-l12 (70.5 at 1,060 pairs/s).

## Embedding models

- **This page shows 10 rows:** the 5 most accurate models and the 5 most accurate on the quality–throughput frontier.
- **All 64 models**, every chart and the full tables: [results/embedding.md](results/embedding.md).

![Figure 1: Top 5 embedding models by quality (native-4 nDCG@10)](assets/embed_top5.png)

*Figure 1. Top 5 embedding models by quality (native-4 nDCG@10).*

**Top 5 by quality**

| # | Model | Native-4 nDCG@10 | P@1 | Translated-4 | Docs/s | Queries/s | Peak memory (GiB) | Precision |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | [nemotron35-8b](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) | **76.9** | 66.6 | 55.8 | 29 | 315 | 16.8 | bf16 |
| 2 | [nemotron3-8b](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16) † | **76.9** | 66.5 | 55.7 | 26 | 254 | 16.8 | bf16 |
| 3 | [nemotron35-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4) | **76.8** | 66.3 | 55.7 | — | — | 5.7 | NVFP4 W4A4 ‡ |
| 4 | [gemini-embedding-2](https://openrouter.ai/google/gemini-embedding-2) | **75.9** | 66.0 | 59.2 | — | — | API | API |
| 5 | [pplx-embed-v2-context-0.6b](https://openrouter.ai/perplexity/pplx-embed-v2-context-0.6b) | **74.0** | 63.4 | 50.2 | — | — | API | API |

![Figure 2: Embedding quality vs throughput, with the frontier](assets/embed_tradeoff.png)

*Figure 2. Embedding quality vs throughput, with the frontier.*

**Top 5 on the quality–throughput frontier**

| # | Model | Native-4 nDCG@10 | P@1 | Translated-4 | Docs/s | Queries/s | Peak memory (GiB) | Precision |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | [nemotron35-8b](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) | **76.9** | 66.6 | 55.8 | 29 | 315 | 16.8 | bf16 |
| 11 | [bge-m3-all](https://huggingface.co/BAAI/bge-m3) † | **72.5** | 61.3 | 45.2 | 468 | 2,794 | 2.1 | fp16 |
| 18 | [aiteamvn-vn-v2](https://huggingface.co/AITeamVN/Vietnamese_Embedding_v2) † | **70.9** | 60.9 | 39.9 | 504 | 2,843 | 1.4 | bf16 |
| 27 | [bge-m3](https://huggingface.co/BAAI/bge-m3) † | **69.3** | 57.6 | 44.4 | 504 | 3,056 | 1.4 | fp16 |
| 43 | [granite-311m-multi-r2](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2) | **67.1** | 55.9 | 43.0 | 601 | 2,531 | 1.0 | bf16 |

![Figure 3: nDCG@10 per dataset for the models above](assets/embed_heatmap.png)

*Figure 3. nDCG@10 per dataset for the models above.*

- **#** = rank among all 64 models. **Native-4** = mean over **Zalo Legal, TVPL, Table-Markdown, WebFAQ** (the four large human-written sets). **Translated-4** = VN-MTEB SciFact / NFCorpus / ArguAna / FiQA. Metrics ×100.
- **Frontier** = models that no other model beats on both accuracy and documents per second. Models whose card lists training data from a benchmark dataset (§ in the full table) are left out of it.
- **Throughput** (docs/s, queries/s): measured on an NVIDIA GeForce RTX 4090 (24 GB), one model at a time, 2,048 Zalo Legal documents + 818 queries, batch 32, 512-token window. API models and NVFP4 checkpoints have no throughput figure.
- **Peak memory** = peak allocation while encoding the same documents (weights + activations).
- **‡ NVFP4 memory** was measured with native FP4 kernels on an NVIDIA GB10, not on the machine used for the other models.
- **†** ranked in bf16, about ±0.5 nDCG@10 tie noise: treat smaller gaps involving these models as ties ([docs/methodology.md](docs/methodology.md#ranking-precision)).

## Rerankers

- **What was measured:** 39 rerankers; each re-orders the top 50 candidates of 8 first stages (BM25 and 7 embedding models). Quality = native-4 nDCG@10 (Zalo Legal, TVPL, Tables, WebFAQ) after reranking, averaged over the 8 first stages; gain = points over the same first stages without a reranker.
- **Sample, not the full sets:** up to 300 queries per dataset (3,370 queries over 13 datasets), top-50 candidates per first stage. These numbers are **not comparable** to the full-set embedding leaderboard.
- **Details:** [results/rerankers.md](results/rerankers.md) (full leaderboard, 13 datasets, depth, speed and memory); raw data in [results/rerank/](results/rerank/).

![Figure 4: Top 5 rerankers by quality](assets/rerank_top5.png)

*Figure 4. Top 5 rerankers by quality.*

![Figure 5: Reranker quality vs throughput](assets/rerank_tradeoff.png)

*Figure 5. Reranker quality vs throughput.*

**Top 5 by quality**

| # | Reranker | native-4 nDCG@10 | Gain | Pairs/s | Peak memory (GiB) |
|---:|---|---:|---:|---:|---:|
| 1 | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 81.2 | +9.4 | 18.8 | 17.4 |
| 2 | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | 80.6 | +8.8 | — | — |
| 3 | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | 80.6 | +8.8 | — | 9.5 ‡ |
| 4 | [yuanbao-rr-8b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-8B) | 79.5 | +7.7 | 16.3 | 19.2 |
| 5 | [kalm-rr-large](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2) | 79.5 | +7.7 | 26.3 | 16.6 |

**Top 5 on the quality–throughput frontier** (no other reranker is both more accurate and faster; most accurate first)

| # | Reranker | native-4 nDCG@10 | Gain | Pairs/s | Peak memory (GiB) |
|---:|---|---:|---:|---:|---:|
| 1 | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 81.2 | +9.4 | 18.8 | 17.4 |
| 2 | [kalm-rr-large](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2) | 79.5 | +7.7 | 26.3 | 16.6 |
| 3 | [llama-nemo-rr-1b](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) | 78.5 | +6.6 | 103 | 3.3 |
| 4 | [jina-rr-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) † | 77.9 | +6.1 | 161 | 2.0 |
| 5 | [bge-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 77.2 | +5.4 | 310 | 1.4 |

- **Throughput and memory:** query–document pairs per second and peak memory on one NVIDIA GeForce RTX 4090 (24 GB), one model at a time. API models: not measured; NVFP4 checkpoints: memory only (‡ measured with native FP4 kernels on a separate machine).
- **Ties:** #1 and #2 are a tie (paired bootstrap, difference +0.6, 95% interval −0.1 to +1.3); 1 reranker is not separated from #1: mongodb-rerank-3.
- **Marks and method:** † listwise model: its score for a document depends on the other candidates, and it was scored once on the union of all first stages' candidates, so its numbers are approximate; every model follows its model-card recipe; nothing was tuned on test scores.

## Embedding + reranker combinations

- **What was measured:** every pair of 11 first stages (BM25, 7 embedding models, 3 BM25 + embedding hybrids fused by reciprocal rank, k = 60) and 39 rerankers: 429 pairs plus the 11 first stages alone as the baseline. Quality = native-4 nDCG@10 after the reranker re-orders the first stage's top 50; ± = 95% bootstrap interval.
- **Sample, not the full sets:** up to 300 queries per dataset (3,370 queries over 13 datasets), top-50 candidates per first stage. These numbers are **not comparable** to the full-set embedding leaderboard.
- **Details:** [results/combinations.md](results/combinations.md) (all pairs, best pair per memory budget); raw data in [results/rerank/](results/rerank/).

![Figure 6: Top 5 embedding + reranker combinations](assets/combo_top5.png)

*Figure 6. Top 5 embedding + reranker combinations.*

![Figure 7: Combination quality vs end-to-end throughput](assets/combo_tradeoff.png)

*Figure 7. Combination quality vs end-to-end throughput.*

![Figure 8: First stage × reranker quality for the models in the top-5 lists](assets/combo_heatmap.png)

*Figure 8. First stage × reranker quality for the models in the top-5 lists.*

**Top 5 by quality**

| # | First stage | Reranker | native-4 nDCG@10 | Gain over first stage alone | Queries/s | Combined memory (GiB) |
|---:|---|---|---:|---:|---:|---:|
| 1 | bm25+nemotron35-8b | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.8 ± 1.7 | +9.9 | 0.38 | 34.2 |
| 2 | bm25+nemotron35-8b | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | 83.2 ± 1.7 | +9.3 | — | — |
| 3 | nemotron35-8b-nvfp4 | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.2 ± 1.7 | +5.3 | — | 23.1 ‡ |
| 4 | nemotron35-8b | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.1 ± 1.8 | +5.1 | 0.38 | 34.2 |
| 5 | bm25+nemotron35-8b | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | 83.0 ± 1.7 | +9.1 | — | 26.2 ‡ |

**Top 5 on the quality–throughput frontier** (no other combination is both more accurate and faster; most accurate first)

| # | First stage | Reranker | native-4 nDCG@10 | Gain over first stage alone | Queries/s | Combined memory (GiB) |
|---:|---|---|---:|---:|---:|---:|
| 1 | bm25+nemotron35-8b | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 83.8 ± 1.7 | +9.9 | 0.38 | 34.2 |
| 2 | bm25+nemotron35-8b | [yuanbao-rr-4b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-4B) | 81.7 ± 1.8 | +7.8 | 0.53 | 26.9 |
| 3 | bm25+nemotron35-8b | [kalm-rr-large](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2) | 81.4 ± 1.8 | +7.5 | 0.53 | 33.4 |
| 4 | bm25+nemotron35-8b | [llama-nemo-rr-1b](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) | 80.6 ± 1.9 | +6.6 | 2.04 | 20.1 |
| 5 | bm25+nemotron35-8b | [jina-rr-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) † | 79.9 ± 1.8 | +6.0 | 3.19 | 18.8 |

- **Throughput and memory:** queries/s = 1 / (time to embed the query + time to rerank 50 pairs), both parts on one NVIDIA GeForce RTX 4090 (24 GB); combined memory = embedding peak + reranker peak. BM25 runs on CPU and counts as zero memory and no added time; pairs with an API part or an NVFP4 part have no throughput (‡ memory of an NVFP4 part: native FP4 kernels, separate machine).
- **Ties:** #1 and #2 are a tie (paired bootstrap, difference +0.6, 95% interval −0.3 to +1.4); 1 combination is not separated from #1.
- **Marks:** † listwise reranker, approximate (scored once on the union of all first stages' candidates).

## Datasets

| Dataset | Domain | Docs | Queries | Source |
|---|---|---:|---:|---|
| Zalo AI Legal  | Legal articles | 61,425 | 818 | [`GreenNode/zalo-ai-legal-text-retrieval-vn`](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn) |
| TVPL  | Legal Q&A (thuvienphapluat) | 10,576 | 9,985 | [`GreenNode/TVPL-Retrieval-VN`](https://huggingface.co/datasets/GreenNode/TVPL-Retrieval-VN) |
| Table-Markdown  | Tables (finance, encyclopedic) in Markdown | 44,678 | 35,791 | [`GreenNode/GreenNode-Table-Markdown-Retrieval-VN`](https://huggingface.co/datasets/GreenNode/GreenNode-Table-Markdown-Retrieval-VN) |
| WebFAQ (vie)  | Web FAQ | 123,972 | 10,000 | [`mteb/WebFAQRetrieval`](https://huggingface.co/datasets/mteb/WebFAQRetrieval) |
| UIT-ViQuAD 2.0  | Wikipedia QA | 2,490 | 2,048 | [`taidng/UIT-ViQuAD2.0`](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) |
| MLQA (vie-vie)  | Wikipedia QA | 451 | 511 | [`mteb/MLQARetrieval`](https://huggingface.co/datasets/mteb/MLQARetrieval) |
| XQuAD (vi)  | Wikipedia QA | 240 | 1,182 | [`mteb/XQuADRetrieval`](https://huggingface.co/datasets/mteb/XQuADRetrieval) |
| Belebele (vie)  | Reading comprehension | 488 | 900 | [`mteb/belebele`](https://huggingface.co/datasets/mteb/belebele) |
| PublicHealthQA (vi)  | Public health FAQ | 77 | 77 | [`xhluca/publichealth-qa`](https://huggingface.co/datasets/xhluca/publichealth-qa) |
| SciFact-VN (translated) | Scientific claims | 5,183 | 134 | [`GreenNode/scifact-vn`](https://huggingface.co/datasets/GreenNode/scifact-vn) |
| NFCorpus-VN (translated) | Medical | 3,618 | 166 | [`GreenNode/nfcorpus-vn`](https://huggingface.co/datasets/GreenNode/nfcorpus-vn) |
| ArguAna-VN (translated) | Counter-arguments | 8,674 | 1,295 | [`GreenNode/arguana-vn`](https://huggingface.co/datasets/GreenNode/arguana-vn) |
| FiQA-VN (translated) | Finance Q&A | 57,638 | 384 | [`GreenNode/fiqa-vn`](https://huggingface.co/datasets/GreenNode/fiqa-vn) |

## Documentation

- [results/embedding.md](results/embedding.md): **full embedding results**: all 64 models, scores per dataset, model size, long inputs, Matryoshka truncation, hybrid retrieval, NVFP4, speed and memory, what is not benchmarked yet
- [docs/rerankers.md](docs/rerankers.md): the benchmarked rerankers (links, licences, input recipes), how reranking was benchmarked, and candidates not benchmarked
- [docs/methodology.md](docs/methodology.md): how each model is benchmarked (input formats, pooling, precision, search, metrics, checks)
- [docs/datasets.md](docs/datasets.md): every dataset, its source, size, domain and license
- [docs/models.md](docs/models.md): every model, its size, input format and licence
- [docs/results.md](docs/results.md): raw-data formats
- [docs/rerankers.md](docs/rerankers.md): the benchmarked rerankers, their input recipes, and candidates not yet run
- [docs/openembed-kernels.md](docs/openembed-kernels.md): OpenEmbed's fast linear-attention kernels: what was slow, the `fla-core` gotcha, speed before/after, embedding check
- `results/`: **raw data for analysis**, one schema. `scores.csv` (every model × dataset × configuration), `per_query/` (per-query metrics), `top10/` (ranked document ids per query), `speed/`
- `code/`: the harness

## References

- Duc-Nhan Nguyen, [*The Data Leakage Challenge in Vietnamese Legal Information Retrieval*](https://github.com/Iambestfeed/law_search/blob/main/Report_Law_research%20(1).pdf) (May 2024; code: [Iambestfeed/law_search](https://github.com/Iambestfeed/law_search))
  - Compares BM25 with four Vietnamese embedding models (AITeamVN, BKAI, Halong, HCMUTE) on a clean hand-labelled legal set and on the Zalo AI legal set
  - BKAI and HCMUTE score far higher on the Zalo AI set than on the clean set, a sign that Zalo legal data reached their training data
  - Relevant here: Zalo Legal is one of our datasets, so scores of models trained on Zalo legal data can be inflated on it
