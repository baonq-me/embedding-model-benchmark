# Rerankers

- 39 rerankers are in the benchmark.
- Results: [../results/rerankers.md](../results/rerankers.md) and [../results/combinations.md](../results/combinations.md).

## Benchmarked rerankers

| Key | Model | Params | Licence | Languages | Input recipe | Window | Status |
|---|---|---:|---|---|---|---|---|
| nemo-rr-8b | [Nemotron-3.5-Rerank-8B](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 8.38B | OpenMDW-1.1 | Vietnamese listed | card chat template (query / document roles), classifier logit | 512 tokens per pair | scored |
| mongodb-rerank-3 | [rerank-3 (Voyage AI, served as mongodb/rerank-3)](https://docs.voyageai.com/docs/reranker) | — | commercial API | not stated | rerank endpoint: query + document list | about 512 model tokens per pair (930 cl100k tokens) | scored |
| nemo-rr-8b-nvfp4 | [Nemotron-3.5-Rerank-8B (NVFP4)](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) | 8.38B | OpenMDW-1.1 | Vietnamese listed | card chat template (query / document roles), classifier logit; NVFP4 checkpoint, native FP4 kernels (vLLM) | 512 tokens per pair | scored |
| yuanbao-rr-8b | [Yuanbao-Reranker-8B](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-8B) | 8.19B | Apache-2.0 | multilingual | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| kalm-rr-large | [KaLM-Reranker-V1-Large-R2](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2) | 7.51B | Apache-2.0 | multilingual | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| yuanbao-rr-4b | [Yuanbao-Reranker-4B](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-4B) | 4.02B | Apache-2.0 | multilingual | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| qwen3-vl-rr-8b | [Qwen3-VL-Reranker-8B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) | 8.77B | Apache-2.0 | multilingual | the repo's reranker script (text path), default instruction | 512 tokens per pair | scored |
| mongodb-rerank-3-lite | [rerank-3-lite (Voyage AI, served as mongodb/rerank-3-lite)](https://docs.voyageai.com/docs/reranker) | — | commercial API | not stated | rerank endpoint: query + document list | about 512 model tokens per pair (930 cl100k tokens) | scored |
| llama-nemo-rr-1b | [llama-nemotron-rerank-1b-v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) | 1.24B | OpenMDW-1.1 | multilingual | card prompt question: / passage:, classifier logit | 512 tokens per pair | scored |
| cohere-rerank-5-pro | [Cohere Rerank 5.0 Pro](https://docs.cohere.com/docs/rerank) | — | commercial API | multilingual | rerank endpoint: query + document list | about 512 model tokens per pair (930 cl100k tokens) | scored |
| mxbai-rr-large-v2 | [mxbai-rerank-large-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2) | 1.54B | Apache-2.0 | Vietnamese listed | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| jina-rr-m0 | [jina-reranker-m0](https://huggingface.co/jinaai/jina-reranker-m0) | 2.44B | CC-BY-NC-4.0 | multilingual | compute_score, text mode | 512 tokens per pair | scored |
| jina-rr-v3.5 | [jina-reranker-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) † | 0.6B | CC-BY-NC-4.0 | multilingual | listwise model.rerank(query, documents), loaded with flash attention | 512 tokens per pair | scored |
| bge-v2-m3 | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 0.57B | Apache-2.0 | multilingual | query + document pair, classifier logit | 512 tokens per pair | scored |
| nemo-rr-1b | [Nemotron-3.5-Rerank-1B](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16) | 1.55B | OpenMDW-1.1 | Vietnamese listed | card chat template (query / document roles), classifier logit | 512 tokens per pair | scored |
| cohere-rerank-5-fast | [Cohere Rerank 5.0 Fast](https://docs.cohere.com/docs/rerank) | — | commercial API | multilingual | rerank endpoint: query + document list | about 512 model tokens per pair (930 cl100k tokens) | scored |
| nemo-rr-1b-nvfp4 | [Nemotron-3.5-Rerank-1B (NVFP4)](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4) | 1.55B | OpenMDW-1.1 | Vietnamese listed | card chat template (query / document roles), classifier logit; NVFP4 checkpoint, native FP4 kernels (vLLM) | 512 tokens per pair | scored |
| qwen3-vl-rr-2b | [Qwen3-VL-Reranker-2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) | 2.13B | Apache-2.0 | multilingual | the repo's reranker script (text path), default instruction | 512 tokens per pair | scored |
| bge-v2-gemma | [bge-reranker-v2-gemma](https://huggingface.co/BAAI/bge-reranker-v2-gemma) | 2.51B | Apache-2.0 | multilingual | card prompt A: / B:, 'Yes' logit | 512 tokens per pair | scored |
| kalm-rr-small | [KaLM-Reranker-V1-Small-R2](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Small-R2) | 2.12B | Apache-2.0 | multilingual | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| jina-rr-v3 | [jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3) † | 0.6B | CC-BY-NC-4.0 | multilingual | listwise model.rerank(query, documents) | 512 tokens per pair | scored |
| tyuanbao-rr-2b | [Tencent-Yuanbao-Reranker-v1.5-2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B) | 2.37B | Apache-2.0 (LICENSE file) | multilingual | card prompt with its default instruction, yes / no log-odds | 512 tokens per pair | scored |
| aiteamvn-rr | [Vietnamese_Reranker](https://huggingface.co/AITeamVN/Vietnamese_Reranker) | 0.57B | Apache-2.0 | Vietnamese listed | query + document pair, classifier logit | 512 tokens per pair | scored |
| yuanbao-rr-0.6b | [Yuanbao-Reranker-0.6B](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B) | 0.6B | Apache-2.0 | multilingual | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| zerank-2 | [zerank-2-reranker](https://huggingface.co/zeroentropy/zerank-2-reranker) | 4.02B | Apache-2.0 | English only | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| qwen3-rr-8b | [Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B) | 8.19B | Apache-2.0 | multilingual | card prompt with its default instruction, yes / no log-odds | 512 tokens per pair | scored |
| qwen3-rr-4b | [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) | 4.02B | Apache-2.0 | multilingual | card prompt with its default instruction, yes / no log-odds | 512 tokens per pair | scored |
| mxbai-rr-base-v2 | [mxbai-rerank-base-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v2) | 0.49B | Apache-2.0 | Vietnamese listed | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| horizon-rr-base | [multilingual-reranker-base](https://huggingface.co/Horizon-Labs/multilingual-reranker-base) | 0.31B | Apache-2.0 | multilingual | query + document pair, classifier logit | 512 tokens per pair | scored |
| qwen3-rr-0.6b | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 0.6B | Apache-2.0 | multilingual | card prompt with its default instruction, yes / no log-odds | 512 tokens per pair | scored |
| jina-rr-v2-ml | [jina-reranker-v2-base-multilingual](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) | 0.28B | CC-BY-NC-4.0 | multilingual | query + document pair, classifier logit | 512 tokens per pair | scored |
| lb-rr-0.5b | [lb-reranker-0.5B-v1.0](https://huggingface.co/lightblue/lb-reranker-0.5B-v1.0) | 0.49B | Apache-2.0 | multilingual | card chat prompt, expected value of the 1 to 7 relevance digits | 512 tokens per pair | scored |
| kalm-rr-nano | [KaLM-Reranker-V1-Nano-R2](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Nano-R2) | 0.79B | Apache-2.0 | multilingual | sentence-transformers CrossEncoder with the model's own prompt and default instruction, raw score | 512 tokens per pair | scored |
| viranker | [ViRanker](https://huggingface.co/namdp-ptit/ViRanker) | 0.57B | Apache-2.0 | Vietnamese listed | query + document pair, classifier logit | 512 tokens per pair | scored |
| mmarco-minilm-l12 | [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | 0.12B | Apache-2.0 | Vietnamese listed | query + document pair, classifier logit | 512 tokens per pair | scored |
| phoranker | [PhoRanker](https://huggingface.co/itdainb/PhoRanker) | 0.14B | Apache-2.0 | Vietnamese listed | VnCoreNLP word segmentation (card), then query + document pair, classifier logit | 256 tokens per pair (card) | scored |
| gte-ml-rr-base | [gte-multilingual-reranker-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base) | 0.31B | Apache-2.0 | Vietnamese listed | query + document pair, classifier logit | 512 tokens per pair | scored |
| bge-minicpm-lw | [bge-reranker-v2-minicpm-layerwise](https://huggingface.co/BAAI/bge-reranker-v2-minicpm-layerwise) | 2.72B | Apache-2.0 | multilingual | card prompt A: / B:, layer 28 (card example) | 512 tokens per pair | scored |
| tyuanbao-rr-0.4b | [Tencent-Yuanbao-Reranker-v1.5-0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B) | 0.41B | Apache-2.0 (LICENSE file) | multilingual | card prompt with its default instruction, yes / no log-odds | 512 tokens per pair | scored |

- † listwise: scores depend on the other candidates in the list.
- NVFP4 keys are the 4-bit checkpoints of the same models, served with native FP4 kernels.
- phoranker: inputs are word-segmented with VnCoreNLP first, as its card requires; its throughput figure includes the segmentation.
- tyuanbao keys: scored with the card's prompt (colon-prefixed fields, four newlines after the assistant header), checked against the raw card file and the authors' code; the card's example scores are reproduced. This layout differs from the tagged layout of the earlier Yuanbao-Reranker models; see [the prompt layout check](#prompt-layout-check) below.
- zerank-2: the card lists English only; it is included for comparison.
- Training data: phoranker's card lists mMARCO (MS MARCO translated to Vietnamese), which is not among the 13 datasets here; viranker's card names no training dataset.

## Prompt layout check

- The two Tencent-Yuanbao-Reranker-v1.5 models were scored a second time with the tagged layout that Qwen3-Reranker and the earlier Yuanbao-Reranker cards use: `<Instruct>:` / `<Query>:` / `<Document>:` fields and an empty think block. Same weights, same instruction, same yes / no read-out.
- These rows are **outside the ranking**: every model is ranked with the recipe of its own card, and this layout is not on the card of these two models. They appear in no leaderboard, chart or pair table, and they have no throughput figure.

| Model | Prompt layout | nDCG@10 (native-4, K = 50) | vs no reranker | nDCG@10 (13 datasets) | Ranked |
|---|---|---:|---:|---:|---|
| Tencent-Yuanbao-Reranker-v1.5-0.4B | card | 58.4 | -13.4 | 62.1 | yes |
| Tencent-Yuanbao-Reranker-v1.5-0.4B | tagged (not the card's) | 74.2 | +2.4 | 70.3 | no |
| Tencent-Yuanbao-Reranker-v1.5-2B | card | 75.9 | +4.1 | 70.5 | yes |
| Tencent-Yuanbao-Reranker-v1.5-2B | tagged (not the card's) | 77.4 | +5.6 | 73.3 | no |

- nDCG@10 is the mean of the 8 single first stages, as in the leaderboard; no reranker = 71.8.
- Per dataset: [../results/rerank/prompt_check.csv](../results/rerank/prompt_check.csv).

## How reranking was benchmarked

- **Candidates:** for each query, the top 50 documents of each first stage; the reranker re-orders them and nDCG@10 is computed on the new order. Depths 10 and 20 are also reported.
- **Queries:** up to 300 per dataset (fixed seed), 3,370 in total over 13 datasets; the reranker scored the union of the 8 first stages' top-50 (519,685 query–document pairs, 154 per query on average), once per reranker.
- **Headline metric:** native-4 nDCG@10 = mean over Zalo Legal, TVPL, Tables and WebFAQ of the dataset means.
- **Reranker quality:** native-4 nDCG@10 after reranking, averaged over the 8 single first stages (hybrids are not in this average); gain = the same average minus the first stages alone.
- **Recipes:** every model follows its model card (prompt, template, scoring head); BF16 weights for open models; nothing was tuned on test scores.
- **Ties:** equal scores are ordered by document id, so the order never depends on the first stage.
- **Intervals:** bootstrap, 2,000 resamples of the queries inside each dataset; differences are paired (same resampled queries for both sides). A difference whose 95% interval includes 0 is called a tie.
- **Window:** 512 tokens per query + document pair, queries capped at 256 tokens; API models get documents cut to about the same length.
- **Throughput and memory:** one NVIDIA GeForce RTX 4090 (24 GB), one model at a time; API models are not measured, NVFP4 checkpoints have memory only (separate machine with native FP4 kernels).

## Candidates not benchmarked

| Family | Reranker | Params | Languages | Licence |
|---|---|---:|---|---|
| BAAI BGE | [bge-reranker-v2.5-gemma2-lightweight](https://huggingface.co/BAAI/bge-reranker-v2.5-gemma2-lightweight) | 9.24B | multilingual | Gemma |
| IBM Granite | [granite-embedding-reranker-english-r2 (English only; no multilingual Granite reranker)](https://huggingface.co/ibm-granite/granite-embedding-reranker-english-r2) | 0.15B | English only | Apache-2.0 |
| intfloat E5 | [simlm-msmarco-reranker (English only; no multilingual E5 reranker)](https://huggingface.co/intfloat/simlm-msmarco-reranker) | — | English only | MIT |
| Cohere | [Rerank 4.0 Pro](https://docs.cohere.com/docs/rerank) | — | multilingual | API |
| Cohere | [Rerank 4.0 Fast](https://docs.cohere.com/docs/rerank) | — | multilingual | API |
| Cohere | [Rerank 3.5](https://docs.cohere.com/docs/rerank) | — | multilingual | API |
| Cohere | [Rerank Multilingual 3.0](https://docs.cohere.com/docs/rerank) | — | multilingual | API |
| Voyage AI | [Voyage rerank-2.5](https://docs.voyageai.com/docs/reranker) | — | multilingual | API |
| Voyage AI | [Voyage rerank-2.5-lite](https://docs.voyageai.com/docs/reranker) | — | multilingual | API |
| Google | [semantic-ranker-default-005](https://docs.cloud.google.com/generative-ai-app-builder/docs/ranking) | — | multilingual | API |
| Google | [semantic-ranker-fast-005](https://docs.cloud.google.com/generative-ai-app-builder/docs/ranking) | — | multilingual | API |
| Amazon Bedrock | [Amazon Rerank 1.0](https://docs.aws.amazon.com/bedrock/latest/userguide/rerank-supported.html) | — | not stated | API |

- English-only models were left out; the other API models were not run.
- No reranker has been released for harrier, F2LLM, OpenEmbed, Octen, Skill-Venus, Vintern, dvt, Mistral, OpenAI or Perplexity embeddings.
