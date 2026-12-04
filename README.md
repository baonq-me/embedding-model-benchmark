# Vietnamese embedding benchmark

Mirror of https://huggingface.co/quocbao747/embedding-model-benchmark

**31 open embedding models** scored on **Vietnamese retrieval**: 9 human-written Vietnamese datasets plus 4 machine-translated ones (≈ 340k documents, 80k queries). Exact search, no reranker.
Updated 2026-12-04 08:54 GMT+7 · run in progress

![Vietnamese retrieval leaderboard](assets/leaderboard.png)

<sub>¹ The Zalo Legal score for these models comes from run 1 (same harness and metrics, re-ranked in fp32); the other sets from run 2.</sub>

## Scores per dataset

![nDCG@10 heatmap](assets/heatmap.png)

## Accuracy vs model size

![model size vs accuracy](assets/size_vs_accuracy.png)

## Leaderboard table

| # | Model | Native-4 nDCG@10 | P@1 | MRR@10 | Zalo Legal | Translated-4 | Peak GPU memory (GiB) | Precision |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | [nemotron35-8b](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) | **76.9** | 66.6 | 73.8 | 80.2 | 55.8 | 16.8 | bf16 |
| 2 | [nemotron3-8b](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16) † | **76.9** | 66.5 | 73.7 | 80.2 | 55.7 | 18.7 | bf16 |
| 3 | [nemotron35-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4) | **76.8** | 66.3 | 73.6 | 79.6 | 55.7 | 17.2 | NVFP4 W4A4, emulated |
| 4 | [gemini-embedding-2](https://openrouter.ai/google/gemini-embedding-2) | **75.9** | 66.0 | 72.9 | 80.2 | 59.2 | API | API |
| 5 | [openembed-9b](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B) † | **73.4** | 62.1 | 70.1 | 74.5 | 51.4 | 19.6 | bf16 |
| 6 | [gemini-embedding-001](https://openrouter.ai/google/gemini-embedding-001) | **72.8** | 62.3 | 69.6 | 75.3 | 59.9 | API | API |
| 7 | [bge-m3-all](https://huggingface.co/BAAI/bge-m3) ¹ † | **72.5** | 61.3 | 69.0 | 74.7 | 45.2 | 3.3 | fp16 |
| 8 | [openembed-4b](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B) † | **72.1** | 60.4 | 68.6 | 73.0 | 50.4 | 12.3 | bf16 |
| 9 | [octen-8b](https://huggingface.co/Octen/Octen-Embedding-8B) † | **71.2** | 60.2 | 67.8 | 73.8 | 56.8 | 17.6 | bf16 |
| 10 | [qwen3-8b](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | **70.7** | 59.5 | 67.3 | 75.1 | 54.2 | 17.6 | bf16 |
| 11 | [octen-4b](https://huggingface.co/Octen/Octen-Embedding-4B) † | **70.1** | 58.9 | 66.8 | 73.6 | 54.2 | 10.1 | bf16 |
| 12 | [pplx-embed-v1-0.6b](https://openrouter.ai/perplexity/pplx-embed-v1-0.6b) | **70.0** | 58.7 | 66.5 | 70.1 | 47.5 | API | API |
| 13 | [openembed-2b](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B) † | **69.7** | 57.8 | 66.2 | 71.8 | 47.3 | 8.2 | bf16 |
| 14 | [bge-m3](https://huggingface.co/BAAI/bge-m3) ¹ † | **69.3** | 57.6 | 65.6 | 71.6 | 44.4 | 2.6 | fp16 |
| 15 | [voyage-4-lite](https://openrouter.ai/mongodb/voyage-4-lite) | **69.1** | 57.5 | 65.6 | 68.2 | 50.8 | API | API |
| 16 | [qwen3-4b](https://huggingface.co/Qwen/Qwen3-Embedding-4B) ¹ † | **68.3** | 57.2 | 65.0 | 76.5 | 52.8 | 10.1 | bf16 |
| 17 | [skill-venus-0.6b](https://huggingface.co/inclusionAI/Skill-Venus-Embedding-0.6B) † | **68.2** | 56.3 | 64.5 | 70.5 | 44.8 | 3.0 | bf16 |
| 18 | [nemotron35-1b](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16) | **68.1** | 56.2 | 64.2 | 70.7 | 45.1 | 3.9 | bf16 |
| 19 | [nemotron3-1b](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) † | **68.1** | 56.1 | 64.3 | 70.5 | 45.1 | 5.7 | bf16 |
| 20 | [nemotron35-1b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) | **67.9** | 56.0 | 64.2 | 70.6 | 45.0 | 4.2 | NVFP4 W4A4, emulated |
| 21 | [granite-311m-multi-r2](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2) | **67.1** | 55.9 | 63.6 | 68.8 | 43.0 | 3.7 | bf16 |
| 22 | [embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) † | **66.8** | 54.1 | 63.1 | 67.9 | 47.1 | 2.5 | bf16 |
| 23 | [openembed-0.8b](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B) † | **66.6** | 54.5 | 62.9 | 69.6 | 43.3 | 9.2 | bf16 |
| 24 | [text-embedding-3-large](https://platform.openai.com/docs/guides/embeddings) | **66.5** | 53.7 | 62.6 | 65.3 | 46.4 | API | API |
| 25 | [octen-0.6b](https://huggingface.co/Octen/Octen-Embedding-0.6B) † | **65.1** | 53.4 | 61.5 | 66.3 | 48.0 | 3.0 | bf16 |
| 26 | [embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) ¹ † | **65.1** | 53.2 | 61.4 | 69.6 | 45.9 | 8.2 | bf16 |
| 27 | [qwen3-0.6b](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) † | **62.9** | 51.3 | 59.3 | 67.1 | 46.9 | 3.0 | bf16 |
| 28 | [granite-97m-multi-r2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2) † | **61.9** | 50.4 | 58.3 | 62.8 | 37.7 | 4.6 | bf16 |
| 29 | [text-embedding-3-small](https://platform.openai.com/docs/guides/embeddings) | **58.4** | 46.2 | 54.4 | 56.5 | 35.8 | API | API |
| 30 | [mistral-embed-1b](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) † | **39.9** | 27.6 | 35.8 | 35.2 | 28.2 | 4.7 | bf16 |
| 31 | [para-multi-minilm-l12](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) † | **39.4** | 28.6 | 35.7 | 41.3 | 28.1 | 0.8 | bf16 |

Native-4 = mean over **Zalo Legal, TVPL, Table-Markdown, WebFAQ** (the four large human-written sets). Translated-4 = VN-MTEB SciFact / NFCorpus / ArguAna / FiQA. Metrics ×100.

¹ Run-1 scores (same harness and metrics): Zalo Legal and Translated-4 for qwen3-4b, embeddinggemma-2; Translated-4 for bge-m3-all, bge-m3. Run-1 dense scores were re-ranked in fp32 from the stored embeddings; the BGE-M3 hybrid scores (bge-m3-all) keep their original run-1 values. All other scores are from run 2.

**Peak GPU memory** = peak memory allocated by PyTorch while encoding 2,048 Zalo Legal documents at the model's benchmark settings (512-token window, batch size in the memory chart), i.e. weights + activations. **Precision** is the number format of the weights and activations during encoding: `bf16` (bfloat16) for almost all models, `fp16` for BGE-M3, and `NVFP4 W4A4, emulated` for the NVFP4 checkpoints, whose memory figure is the emulation's (it keeps a bf16 copy of the weights), not native NVFP4 memory. Raw data: [results/speed/peak_memory.csv](results/speed/peak_memory.csv).

† Native-4 includes bf16-ranked scores, which carry about ±0.5 nDCG@10 tie noise: treat smaller gaps involving these models as ties. Unmarked models are ranked by exact fp32 search. See [docs/methodology.md](docs/methodology.md#ranking-precision).

## More findings

![long-context gains](assets/long_context.png)

![Matryoshka truncation](assets/mrl.png)

![dense vs hybrid retrieval](assets/bge_m3_modes.png)

## Nemotron-3.5 and NVFP4

![NVFP4 vs BF16 per dataset](assets/nvfp4_vs_bf16.png)

**Nemotron-3.5 is Nemotron-3 plus a vision tower.** The text weights of Nemotron-3.5-Embed-8B are bit-identical to Nemotron-3-Embed-8B (all 308 text tensors), and the 1B differs only in its token-embedding table (by at most one bf16 step). Scores match accordingly: native-4 76.9 vs 76.9 (8B), 68.1 vs 68.1 (1B). For Vietnamese text retrieval, upgrade only if you need image inputs.

**NVFP4 costs little accuracy.** NVIDIA's NVFP4 checkpoints (4-bit weights and activations) were run as a faithful emulation: weights and each layer's inputs are quantised to FP4 exactly as the checkpoint specifies (using the `compressed-tensors` reference code), and the matrix multiply runs in bf16. NVFP4 minus BF16: native-4 -0.15 (8B), -0.15 (1B); all 13 sets -0.24 / -0.41. The largest drop is on the small PublicHealthQA set (77 queries). FP4 hardware may differ slightly in the order of the final accumulation.

## Speed and memory

![peak GPU memory, all models](assets/peak_memory.png)

![throughput and peak memory](assets/speed.png)

| Model | Native-4 nDCG@10 | Docs/s | Doc tokens/s | Queries/s | Peak memory (GiB) | Batch | Precision |
|---|---:|---:|---:|---:|---:|---:|---|
| para-multi-minilm-l12 | 39.4 | 6,548 | 752,473 | 27,166 | 0.8 | 512 | bf16 |
| granite-97m-multi-r2 | 61.9 | 2,196 | 626,434 | 19,498 | 4.6 | 512 | bf16 |
| bge-m3 | 69.3 | 1,107 | 291,489 | 9,136 | 2.6 | 128 | fp16 |
| bge-m3-all | 72.5 | 1,012 | 266,539 | 6,309 | 3.3 | 128 | fp16 |
| embeddinggemma-300m | 66.8 | 592 | 167,405 | 5,957 | 2.5 | 256 | bf16 |
| embeddinggemma-2 | 65.1 | 485 | 137,160 | 3,938 | 8.2 | 128 | bf16 |
| mistral-embed-1b | 39.9 | 482 | 137,823 | 4,650 | 4.7 | 128 | bf16 |
| octen-0.6b | 65.1 | 321 | 90,835 | 2,910 | 3.0 | 128 | bf16 |
| nemotron3-1b | 68.1 | 321 | 91,770 | 3,076 | 5.7 | 128 | bf16 |
| qwen3-0.6b | 62.9 | 320 | 90,859 | 2,892 | 3.0 | 128 | bf16 |
| skill-venus-0.6b | 68.2 | 319 | 90,741 | 2,864 | 3.0 | 128 | bf16 |
| openembed-0.8b | 66.6 | 134 | 36,669 | 1,009 | 9.2 | 128 | bf16 |
| openembed-2b | 69.7 | 112 | 30,703 | 874 | 8.2 | 64 | bf16 |
| octen-4b | 70.1 | 88 | 24,928 | 679 | 10.1 | 64 | bf16 |
| qwen3-4b | 68.3 | 88 | 24,993 | 679 | 10.1 | 64 | bf16 |
| nemotron3-8b | 76.9 | 58 | 16,616 | 570 | 18.7 | 64 | bf16 |
| octen-8b | 71.2 | 57 | 16,190 | 413 | 17.6 | 64 | bf16 |
| qwen3-8b | 70.7 | 57 | 16,216 | 413 | 17.6 | 64 | bf16 |
| openembed-4b | 72.1 | 49 | 13,428 | 370 | 12.3 | 32 | bf16 |
| openembed-9b | 73.4 | 38 | 10,286 | 286 | 19.6 | 32 | bf16 |

All open models measured one at a time on the same single GPU with nothing else running on it: 2,048 Zalo Legal documents and 818 queries, each model with its benchmark settings (512-token window, batch size above). Absolute numbers depend on the hardware; the ranking and ratios are what transfer. OpenEmbed models (Qwen3.5 base) ran their linear-attention layers on the reference PyTorch path (no `flash-linear-attention` kernels), so they are slower here than they can be. `bge-m3-all` computes dense + sparse + ColBERT outputs in one pass. Raw data: [results/speed/speed_benchmark.csv](results/speed/speed_benchmark.csv).

### Nemotron-3.5, NVFP4 emulation and granite-311m

Measured separately on one other GPU, with the same workload and method as above. Compare rows within this table only.

| Model | Native-4 nDCG@10 | Docs/s | Doc tokens/s | Queries/s | Peak memory (GiB) | Batch | Precision |
|---|---:|---:|---:|---:|---:|---:|---|
| granite-97m-multi-r2 | 61.9 | 937 | 267,279 | 10,454 | 4.6 | 512 | bf16 |
| granite-311m-multi-r2 | 67.1 | 500 | 138,969 | 5,291 | 3.7 | 256 | bf16 |
| nemotron35-1b | 68.1 | 177 | 50,720 | 1,685 | 3.9 | 32768 tokens | bf16 |
| nemotron3-1b | 68.1 | 155 | 44,441 | 1,606 | 5.7 | 128 | bf16 |
| nemotron35-1b-nvfp4 | 67.9 | 79 | 22,506 | 685 | 4.2 | 16384 tokens | nvfp4-emulated |
| nemotron35-8b | 76.9 | 29 | 8,212 | 260 | 16.8 | 16384 tokens | bf16 |
| nemotron3-8b | 76.9 | 25 | 7,278 | 253 | 18.7 | 64 | bf16 |
| nemotron35-8b-nvfp4 | 76.8 | 16 | 4,504 | 149 | 17.2 | 8192 tokens | nvfp4-emulated |

`nvfp4-emulated` speed is **not** NVFP4 speed: the emulation unpacks the 4-bit weights and quantises activations in software, then multiplies in bf16, so it is slower than bf16 here. On hardware with FP4 tensor cores the same checkpoint runs natively. The emulation also keeps a bf16 copy of the weights, so its memory is not NVFP4 memory either; the checkpoint files themselves are 5.5 GB vs 16.8 GB (8B) and 1.3 GB vs 3.1 GB (1B). Nemotron-3.5 rows use length-sorted batches with a token budget (batch column = tokens per batch); this, not the model, is why they run slightly faster than Nemotron-3 with the same text weights. Raw data: [results/speed/speed_nemotron35.csv](results/speed/speed_nemotron35.csv).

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
