# Vietnamese embedding benchmark

Mirror of https://huggingface.co/quocbao747/embedding-model-benchmark

**64 embedding models** (52 open, 12 API) scored on **Vietnamese retrieval**: 9 human-written Vietnamese datasets plus 4 machine-translated ones (≈ 320k documents, 63k queries). Exact search, no reranker.
**Interactive explorer:** [huggingface.co/spaces/quocbao747/embedding-model-benchmark](https://huggingface.co/spaces/quocbao747/embedding-model-benchmark): pick datasets and metric, filter by memory, compare models.
Updated 2026-12-06 00:54 GMT+7 · run in progress

## Key findings

- **Best overall:** nemotron35-8b (76.9 native-4 nDCG@10). Best API model: gemini-embedding-2 (75.9, #4).
- **Best small models:** bge-m3-all is the best open model under 5 GiB peak memory (72.5, 2.1 GiB); aiteamvn-vn-v2 is the best under 2 GiB (70.9, 1.4 GiB).
- **NVFP4 on native FP4 hardware** (memory measured on an NVIDIA GB10): nemotron35-8b-nvfp4 scores 76.8 at 5.7 GiB peak, within 0.15 of its bf16 version at 34% of the memory; every open model that scores higher needs at least 16.8 GiB. nemotron35-1b-nvfp4 fits under 2 GiB (67.9, 1.4 GiB) but scores below aiteamvn-vn-v2 (70.9).
- **Ties:** models marked † carry about ±0.5 nDCG@10 ranking noise, so smaller gaps are ties.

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
- [docs/methodology.md](docs/methodology.md): how each model is benchmarked (input formats, pooling, precision, search, metrics, checks)
- [docs/datasets.md](docs/datasets.md): every dataset, its source, size, domain and license
- [docs/models.md](docs/models.md): every model, its size, input format and licence
- [docs/results.md](docs/results.md): raw-data formats
- [docs/rerankers.md](docs/rerankers.md): reranker candidates from the same model families (not yet benchmarked)
- [docs/openembed-kernels.md](docs/openembed-kernels.md): OpenEmbed's fast linear-attention kernels: what was slow, the `fla-core` gotcha, speed before/after, embedding check
- `results/`: **raw data for analysis**, one schema. `scores.csv` (every model × dataset × configuration), `per_query/` (per-query metrics), `top10/` (ranked document ids per query), `speed/`
- `code/`: the harness

## References

- Duc-Nhan Nguyen, [*The Data Leakage Challenge in Vietnamese Legal Information Retrieval*](https://github.com/Iambestfeed/law_search/blob/main/Report_Law_research%20(1).pdf) (May 2024; code: [Iambestfeed/law_search](https://github.com/Iambestfeed/law_search))
  - Compares BM25 with four Vietnamese embedding models (AITeamVN, BKAI, Halong, HCMUTE) on a clean hand-labelled legal set and on the Zalo AI legal set
  - BKAI and HCMUTE score far higher on the Zalo AI set than on the clean set, a sign that Zalo legal data reached their training data
  - Relevant here: Zalo Legal is one of our datasets, so scores of models trained on Zalo legal data can be inflated on it
