# Vietnamese embedding benchmark

Mirror of https://huggingface.co/quocbao747/embedding-model-benchmark

**24 open embedding models** scored on **Vietnamese retrieval**: 9 human-written Vietnamese datasets plus 4 machine-translated ones (≈ 340k documents, 80k queries). Exact search, no reranker.
Updated 2026-12-04 00:50 GMT+7 · run in progress

> ⏳ Still running: nemotron3-8b, openembed-9b. Charts and table update automatically when they finish.

![Vietnamese retrieval leaderboard](assets/leaderboard.png)

<sub>¹ Zalo Legal and translated-set scores for these models come from run 1; the other sets from run 2. Same harness and metrics.</sub>

## Scores per dataset

![nDCG@10 heatmap](assets/heatmap.png)

## Accuracy vs model size

![model size vs accuracy](assets/size_vs_accuracy.png)

## Leaderboard table

| # | Model | Native-4 nDCG@10 | P@1 | MRR@10 | Zalo Legal | Translated-4 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | [gemini-embedding-2](https://openrouter.ai/google/gemini-embedding-2) | **75.9** | 66.0 | 72.9 | 80.2 | 59.2 |
| 2 | [gemini-embedding-001](https://openrouter.ai/google/gemini-embedding-001) | **72.8** | 62.3 | 69.6 | 75.3 | 59.9 |
| 3 | [bge-m3-all](https://huggingface.co/BAAI/bge-m3) ¹ | **72.5** | 61.3 | 69.0 | 74.7 | 45.2 |
| 4 | [openembed-4b](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B) | **72.1** | 60.4 | 68.6 | 73.0 | 50.4 |
| 5 | [octen-8b](https://huggingface.co/Octen/Octen-Embedding-8B) | **71.2** | 60.2 | 67.8 | 73.8 | 56.8 |
| 6 | [qwen3-8b](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | **70.7** | 59.5 | 67.3 | 75.1 | 54.2 |
| 7 | [octen-4b](https://huggingface.co/Octen/Octen-Embedding-4B) | **70.1** | 58.9 | 66.8 | 73.6 | 54.2 |
| 8 | [pplx-embed-v1-0.6b](https://openrouter.ai/perplexity/pplx-embed-v1-0.6b) | **70.0** | 58.7 | 66.5 | 70.1 | 47.5 |
| 9 | [openembed-2b](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B) | **69.7** | 57.8 | 66.2 | 71.8 | 47.3 |
| 10 | [bge-m3](https://huggingface.co/BAAI/bge-m3) ¹ | **69.3** | 57.6 | 65.6 | 71.6 | 44.4 |
| 11 | [voyage-4-lite](https://openrouter.ai/mongodb/voyage-4-lite) | **69.1** | 57.5 | 65.6 | 68.2 | 50.8 |
| 12 | [qwen3-4b](https://huggingface.co/Qwen/Qwen3-Embedding-4B) ¹ | **68.4** | 57.3 | 65.1 | 76.7 | 52.8 |
| 13 | [skill-venus-0.6b](https://huggingface.co/inclusionAI/Skill-Venus-Embedding-0.6B) | **68.2** | 56.3 | 64.5 | 70.5 | 44.8 |
| 14 | [nemotron3-1b](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) | **68.1** | 56.1 | 64.3 | 70.5 | — |
| 15 | [embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) | **66.8** | 54.1 | 63.1 | 67.9 | 47.1 |
| 16 | [openembed-0.8b](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B) | **66.6** | 54.5 | 62.9 | 69.6 | 43.3 |
| 17 | [text-embedding-3-large](https://platform.openai.com/docs/guides/embeddings) | **66.5** | 53.7 | 62.6 | 65.3 | 46.4 |
| 18 | [octen-0.6b](https://huggingface.co/Octen/Octen-Embedding-0.6B) | **65.1** | 53.4 | 61.5 | 66.3 | 48.0 |
| 19 | [embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) ¹ | **65.1** | 53.2 | 61.5 | 69.6 | 45.9 |
| 20 | [qwen3-0.6b](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | **62.9** | 51.3 | 59.3 | 67.1 | 46.9 |
| 21 | [granite-97m-multi-r2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2) | **61.9** | 50.4 | 58.3 | 62.8 | 37.7 |
| 22 | [text-embedding-3-small](https://platform.openai.com/docs/guides/embeddings) | **58.4** | 46.2 | 54.4 | 56.5 | 35.8 |
| 23 | [mistral-embed-1b](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) | **39.9** | 27.6 | 35.8 | 35.2 | 28.2 |
| 24 | [para-multi-minilm-l12](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | **39.4** | 28.6 | 35.7 | 41.3 | 28.1 |

Native-4 = mean over **Zalo Legal, TVPL, Table-Markdown, WebFAQ** (the four large human-written sets). Translated-4 = VN-MTEB SciFact / NFCorpus / ArguAna / FiQA. Metrics ×100.

## More findings

![long-context gains](assets/long_context.png)

![Matryoshka truncation](assets/mrl.png)

![dense vs hybrid retrieval](assets/bge_m3_modes.png)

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

Run 1 also covered English BEIR (SciFact, NFCorpus, ArguAna, FiQA, TREC-COVID) and TREC-COVID-VN; see [docs/datasets.md](docs/datasets.md).

## Documentation

- [docs/methodology.md](docs/methodology.md): how each model is benchmarked (input formats, pooling, precision, search, metrics, checks)
- [docs/datasets.md](docs/datasets.md): every dataset, its source, size, domain and license
- [docs/models.md](docs/models.md): every model, its size, input format and licence
- [docs/results.md](docs/results.md): raw-data formats
- `results/`: **raw data for analysis**, both runs merged. `scores.csv` (every model × dataset × configuration), `per_query/` (per-query metrics), `top10/` (ranked document ids per query), `speed/`
- `reports/`: full HTML reports · `code/`: the harness
