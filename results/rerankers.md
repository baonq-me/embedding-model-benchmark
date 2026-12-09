# Reranker results

- **Scope:** 39 rerankers, 8 first stages, reranking depth K = 50.
- **Sample, not the full sets:** up to 300 queries per dataset (3,370 queries over 13 datasets), top-50 candidates per first stage. These numbers are **not comparable** to the full-set embedding leaderboard.
- **See also:** [combinations.md](combinations.md) for every embedding + reranker pair; [../docs/rerankers.md](../docs/rerankers.md) for model links, licences and recipes; raw data in [rerank/](rerank/).

## Leaderboard

![Figure 1: Reranker leaderboard, native-4 nDCG@10 at K = 50](figures/rr_leaderboard.png)

*Figure 1. Reranker leaderboard, native-4 nDCG@10 at K = 50.*

| # | Reranker | Kind | Params | native-4 nDCG@10 | 95% interval | Gain | P@1 | 13-dataset nDCG@10 | Pairs/s | Peak memory (GiB) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [nemo-rr-8b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | open | 8.38B | 81.2 | 79.5 to 82.9 | +9.4 | 72.9 | 77.8 | 18.8 | 17.4 |
| 2 | [mongodb-rerank-3](https://docs.voyageai.com/docs/reranker) (API) | API | — | 80.6 | 78.9 to 82.3 | +8.8 | 73.2 | 77.0 | — | — |
| 3 | [nemo-rr-8b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) · NVFP4 | open, NVFP4 | 8.38B | 80.6 | 78.8 to 82.3 | +8.8 | 71.5 | 77.3 | — | 9.5 ‡ |
| 4 | [yuanbao-rr-8b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-8B) | open | 8.19B | 79.5 | 77.8 to 81.4 | +7.7 | 70.5 | 76.4 | 16.3 | 19.2 |
| 5 | [kalm-rr-large](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2) | open | 7.51B | 79.5 | 77.8 to 81.3 | +7.7 | 70.0 | 75.5 | 26.3 | 16.6 |
| 6 | [yuanbao-rr-4b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-4B) | open | 4.02B | 79.4 | 77.6 to 81.3 | +7.6 | 70.2 | 76.0 | 26.3 | 10.1 |
| 7 | [qwen3-vl-rr-8b](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) | open | 8.77B | 79.2 | 77.4 to 81.0 | +7.4 | 69.4 | 74.6 | 16.0 | 16.8 |
| 8 | [mongodb-rerank-3-lite](https://docs.voyageai.com/docs/reranker) (API) | API | — | 79.0 | 77.3 to 80.9 | +7.2 | 70.2 | 75.3 | — | — |
| 9 | [llama-nemo-rr-1b](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) | open | 1.24B | 78.5 | 76.6 to 80.3 | +6.6 | 69.3 | 73.7 | 103 | 3.3 |
| 10 | [cohere-rerank-5-pro](https://docs.cohere.com/docs/rerank) (API) | API | — | 78.3 | 76.6 to 80.2 | +6.5 | 68.6 | 73.9 | — | — |
| 11 | [mxbai-rr-large-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2) | open | 1.54B | 78.1 | 76.3 to 80.0 | +6.3 | 68.6 | 73.6 | 70.4 | 4.8 |
| 12 | [jina-rr-m0](https://huggingface.co/jinaai/jina-reranker-m0) | open | 2.44B | 78.1 | 76.3 to 80.0 | +6.3 | 68.7 | 73.8 | 66.7 | 6.4 |
| 13 | [jina-rr-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) † | open | 0.6B | 77.9 | 76.1 to 79.7 | +6.1 | 67.9 | 74.5 | 161 | 2.0 |
| 14 | [bge-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | open | 0.57B | 77.2 | 75.4 to 79.1 | +5.4 | 67.3 | 71.0 | 310 | 1.4 |
| 15 | [nemo-rr-1b](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16) | open | 1.55B | 77.1 | 75.3 to 79.0 | +5.3 | 67.0 | 72.7 | 125 | 3.7 |
| 16 | [cohere-rerank-5-fast](https://docs.cohere.com/docs/rerank) (API) | API | — | 77.1 | 75.4 to 79.0 | +5.3 | 66.8 | 72.4 | — | — |
| 17 | [nemo-rr-1b-nvfp4](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4) · NVFP4 | open, NVFP4 | 1.55B | 77.0 | 75.2 to 78.9 | +5.2 | 67.1 | 72.8 | — | 3.6 ‡ |
| 18 | [qwen3-vl-rr-2b](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) | open | 2.13B | 76.9 | 75.1 to 78.8 | +5.1 | 66.5 | 72.2 | 57.8 | 4.8 |
| 19 | [bge-v2-gemma](https://huggingface.co/BAAI/bge-reranker-v2-gemma) | open | 2.51B | 76.8 | 74.9 to 78.6 | +5.0 | 66.8 | 73.2 | 53.0 | 6.9 |
| 20 | [kalm-rr-small](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Small-R2) | open | 2.12B | 76.5 | 74.7 to 78.4 | +4.7 | 65.8 | 72.8 | 88.0 | 5.8 |
| 21 | [jina-rr-v3](https://huggingface.co/jinaai/jina-reranker-v3) † | open | 0.6B | 76.3 | 74.5 to 78.2 | +4.5 | 66.0 | 73.4 | 136 | 2.0 |
| 22 | [tyuanbao-rr-2b](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B) | open | 2.37B | 75.9 | 74.1 to 77.9 | +4.1 | 64.7 | 70.5 | 48.6 | 5.5 |
| 23 | [aiteamvn-rr](https://huggingface.co/AITeamVN/Vietnamese_Reranker) | open | 0.57B | 75.8 | 74.0 to 77.8 | +4.0 | 66.8 | 67.8 | 311 | 1.4 |
| 24 | [yuanbao-rr-0.6b](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B) | open | 0.6B | 75.8 | 73.9 to 77.8 | +4.0 | 65.0 | 72.9 | 105 | 2.1 |
| 25 | [zerank-2](https://huggingface.co/zeroentropy/zerank-2-reranker) | open | 4.02B | 75.8 | 74.0 to 77.7 | +4.0 | 65.5 | 73.2 | 26.3 | 10.2 |
| 26 | [qwen3-rr-8b](https://huggingface.co/Qwen/Qwen3-Reranker-8B) | open | 8.19B | 75.8 | 74.0 to 77.6 | +4.0 | 64.4 | 73.8 | 16.3 | 19.1 |
| 27 | [qwen3-rr-4b](https://huggingface.co/Qwen/Qwen3-Reranker-4B) | open | 4.02B | 75.6 | 73.7 to 77.5 | +3.8 | 64.9 | 73.0 | 26.6 | 11.0 |
| 28 | [mxbai-rr-base-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v2) | open | 0.49B | 74.9 | 72.9 to 76.9 | +3.1 | 64.6 | 70.3 | 173 | 2.0 |
| 29 | [horizon-rr-base](https://huggingface.co/Horizon-Labs/multilingual-reranker-base) | open | 0.31B | 74.6 | 72.7 to 76.6 | +2.8 | 64.2 | 69.7 | 376 | 0.9 |
| 30 | [qwen3-rr-0.6b](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | open | 0.6B | 73.2 | 71.3 to 75.2 | +1.4 | 62.1 | 70.3 | 114 | 3.3 |
| 31 | [jina-rr-v2-ml](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) | open | 0.28B | 73.0 | 71.1 to 75.1 | +1.2 | 62.1 | 69.9 | 487 | 1.1 |
| 32 | [lb-rr-0.5b](https://huggingface.co/lightblue/lb-reranker-0.5B-v1.0) | open | 0.49B | 72.6 | 70.6 to 74.6 | +0.8 | 61.2 | 69.8 | 192 | 2.0 |
| 33 | [kalm-rr-nano](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Nano-R2) | open | 0.79B | 72.6 | 70.7 to 74.6 | +0.8 | 61.0 | 69.9 | 237 | 3.2 |
| 34 | [viranker](https://huggingface.co/namdp-ptit/ViRanker) | open | 0.57B | 72.2 | 70.3 to 74.1 | +0.3 | 59.3 | 67.9 | 315 | 1.4 |
| 35 | [mmarco-minilm-l12](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | open | 0.12B | 70.5 | 68.4 to 72.7 | −1.3 | 59.6 | 64.1 | 1,064 | 0.4 |
| 36 | [phoranker](https://huggingface.co/itdainb/PhoRanker) | open | 0.14B | 70.3 | 68.3 to 72.3 | −1.5 | 58.2 | 63.6 | 270 | 0.4 |
| 37 | [gte-ml-rr-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base) | open | 0.31B | 68.3 | 66.4 to 70.3 | −3.5 | 54.8 | 66.8 | 538 | 1.0 |
| 38 | [bge-minicpm-lw](https://huggingface.co/BAAI/bge-reranker-v2-minicpm-layerwise) | open | 2.72B | 67.2 | 65.1 to 69.3 | −4.6 | 54.1 | 63.6 | 45.2 | 6.5 |
| 39 | [tyuanbao-rr-0.4b](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B) | open | 0.41B | 58.4 | 56.3 to 60.5 | −13.4 | 41.8 | 62.1 | 183 | 1.2 |
|  | no reranker (first stages alone) |  |  | 71.8 | 70.1 to 73.6 |  | 60.3 | 68.9 |  |  |

- **Ties:** #1 and #2 are a tie (paired bootstrap, difference +0.6, 95% interval −0.1 to +1.3); 1 reranker is not separated from #1: mongodb-rerank-3.
- † listwise model, approximate (see the listwise note below).
- ‡ memory measured with native FP4 kernels on a separate machine.

## Gain over no reranking

![Figure 2: Gain of each reranker, mean and range over the 8 first stages](figures/rr_gain.png)

*Figure 2. Gain of each reranker, mean and range over the 8 first stages.*

![Figure 3: Gain by reranking depth K = 10, 20, 50](figures/rr_gain_depth.png)

*Figure 3. Gain by reranking depth K = 10, 20, 50.*

| Reranker | Gain K = 10 | Gain K = 20 | Gain K = 50 | Smallest gain (first stage) | Largest gain (first stage) |
|---|---:|---:|---:|---|---|
| nemo-rr-8b | +5.4 | +7.6 | +9.4 | +5.1 (nemotron35-8b) | +16.0 (bm25) |
| mongodb-rerank-3 (API) | +5.4 | +7.4 | +8.8 | +4.4 (nemotron35-8b) | +15.6 (bm25) |
| nemo-rr-8b-nvfp4 · NVFP4 | +5.0 | +7.1 | +8.8 | +4.4 (nemotron35-8b) | +15.4 (bm25) |
| yuanbao-rr-8b | +4.6 | +6.4 | +7.7 | +3.1 (nemotron35-8b) | +14.5 (bm25) |
| kalm-rr-large | +4.7 | +6.5 | +7.7 | +3.0 (nemotron35-8b) | +14.2 (bm25) |
| yuanbao-rr-4b | +4.6 | +6.4 | +7.6 | +3.0 (nemotron35-8b) | +14.5 (bm25) |
| qwen3-vl-rr-8b | +4.4 | +6.2 | +7.4 | +2.7 (nemotron35-8b) | +14.0 (bm25) |
| mongodb-rerank-3-lite (API) | +4.2 | +5.9 | +7.2 | +2.8 (nemotron35-8b) | +14.2 (bm25) |
| llama-nemo-rr-1b | +3.8 | +5.4 | +6.6 | +2.1 (nemotron35-8b) | +13.5 (bm25) |
| cohere-rerank-5-pro (API) | +4.0 | +5.5 | +6.5 | +1.7 (nemotron35-8b) | +13.5 (bm25) |
| mxbai-rr-large-v2 | +3.8 | +5.3 | +6.3 | +1.4 (nemotron35-8b) | +13.2 (bm25) |
| jina-rr-m0 | +3.5 | +5.0 | +6.3 | +1.5 (nemotron35-8b) | +13.3 (bm25) |
| jina-rr-v3.5 † | +3.6 | +5.1 | +6.1 | +1.3 (nemotron35-8b) | +12.8 (bm25) |
| bge-v2-m3 | +3.3 | +4.6 | +5.4 | +0.4 (nemotron35-8b) | +12.4 (bm25) |
| nemo-rr-1b | +3.0 | +4.4 | +5.3 | +0.4 (nemotron35-8b) | +12.6 (bm25) |
| cohere-rerank-5-fast (API) | +3.1 | +4.4 | +5.3 | +0.4 (nemotron35-8b) | +12.5 (bm25) |
| nemo-rr-1b-nvfp4 · NVFP4 | +2.9 | +4.3 | +5.2 | +0.3 (nemotron35-8b) | +12.5 (bm25) |
| qwen3-vl-rr-2b | +2.8 | +4.2 | +5.1 | +0.1 (nemotron35-8b) | +12.1 (bm25) |
| bge-v2-gemma | +3.0 | +4.2 | +5.0 | −0.3 (nemotron35-8b) | +12.3 (bm25) |
| kalm-rr-small | +2.7 | +3.9 | +4.7 | −0.4 (nemotron35-8b) | +11.6 (bm25) |
| jina-rr-v3 † | +2.7 | +3.9 | +4.5 | −0.4 (nemotron35-8b) | +11.5 (bm25) |
| tyuanbao-rr-2b | +2.4 | +3.6 | +4.1 | −1.1 (nemotron35-8b) | +11.4 (bm25) |
| aiteamvn-rr | +3.1 | +3.9 | +4.0 | −0.9 (nemotron35-8b-nvfp4) | +11.4 (bm25) |
| yuanbao-rr-0.6b | +2.2 | +3.3 | +4.0 | −1.0 (nemotron35-8b) | +11.4 (bm25) |
| zerank-2 | +2.8 | +3.8 | +4.0 | −1.5 (nemotron35-8b) | +12.0 (bm25) |
| qwen3-rr-8b | +2.4 | +3.4 | +4.0 | −1.1 (nemotron35-8b) | +11.3 (bm25) |
| qwen3-rr-4b | +2.3 | +3.3 | +3.8 | −1.3 (nemotron35-8b-nvfp4) | +11.2 (bm25) |
| mxbai-rr-base-v2 | +1.8 | +2.6 | +3.1 | −2.3 (nemotron35-8b) | +10.5 (bm25) |
| horizon-rr-base | +1.7 | +2.4 | +2.8 | −2.4 (nemotron35-8b) | +9.9 (bm25) |
| qwen3-rr-0.6b | +0.6 | +1.2 | +1.4 | −4.0 (nemotron35-8b) | +8.9 (bm25) |
| jina-rr-v2-ml | +1.0 | +1.4 | +1.2 | −4.2 (nemotron35-8b) | +8.7 (bm25) |
| lb-rr-0.5b | +0.9 | +1.1 | +0.8 | −4.8 (nemotron35-8b) | +8.0 (bm25) |
| kalm-rr-nano | +0.5 | +0.9 | +0.8 | −4.9 (nemotron35-8b) | +8.2 (bm25) |
| viranker | +0.3 | +0.6 | +0.3 | −5.0 (nemotron35-8b) | +8.6 (bm25) |
| mmarco-minilm-l12 | −0.2 | −0.4 | −1.3 | −6.8 (nemotron35-8b) | +6.3 (bm25) |
| phoranker | −0.3 | −0.5 | −1.5 | −7.1 (nemotron35-8b-nvfp4) | +6.8 (bm25) |
| gte-ml-rr-base | −1.9 | −2.4 | −3.5 | −9.2 (nemotron35-8b-nvfp4) | +5.0 (bm25) |
| bge-minicpm-lw | −2.8 | −3.7 | −4.6 | −10.2 (nemotron35-8b) | +2.9 (bm25) |
| tyuanbao-rr-0.4b | −8.7 | −10.9 | −13.4 | −19.4 (nemotron35-8b) | −6.2 (bm25) |

- Gain = native-4 nDCG@10 points over the same first stage without a reranker, averaged over the 8 first stages. A negative gain means the reranker makes the list worse.

## Per dataset

![Figure 4: nDCG@10 per dataset after reranking, mean of the 8 first stages](figures/rr_datasets.png)

*Figure 4. nDCG@10 per dataset after reranking, mean of the 8 first stages.*

| Reranker | Zalo Legal | TVPL | Tables | WebFAQ | ViQuAD | MLQA | XQuAD | Belebele | PublicHealthQA | SciFact-VN | NFCorpus-VN | ArguAna-VN | FiQA-VN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no reranker | 74.2 | 81.1 | 49.1 | 82.9 | 59.0 | 84.8 | 97.1 | 93.9 | 82.1 | 67.7 | 33.4 | 52.5 | 37.9 |
| nemo-rr-8b | 80.6 | 87.5 | 65.9 | 90.8 | 76.0 | 93.1 | 99.6 | 97.8 | 91.7 | 77.6 | 39.2 | 60.7 | 50.8 |
| mongodb-rerank-3 (API) | 79.6 | 87.7 | 64.7 | 90.3 | 75.9 | 92.7 | 99.4 | 98.4 | 91.6 | 77.2 | 37.9 | 58.5 | 46.6 |
| nemo-rr-8b-nvfp4 · NVFP4 | 80.3 | 86.6 | 64.9 | 90.5 | 74.9 | 92.6 | 99.3 | 97.9 | 92.0 | 77.6 | 39.0 | 58.8 | 50.4 |
| yuanbao-rr-8b | 79.2 | 87.2 | 62.2 | 89.6 | 73.9 | 92.3 | 99.4 | 97.1 | 88.8 | 76.9 | 38.2 | 63.0 | 45.9 |
| kalm-rr-large | 80.7 | 87.0 | 60.1 | 90.2 | 73.8 | 92.0 | 99.2 | 97.6 | 87.9 | 73.2 | 37.8 | 59.9 | 42.6 |
| yuanbao-rr-4b | 78.1 | 87.5 | 62.7 | 89.5 | 73.9 | 92.0 | 98.9 | 97.0 | 87.3 | 75.5 | 37.5 | 62.6 | 45.6 |
| qwen3-vl-rr-8b | 77.7 | 87.5 | 61.7 | 89.9 | 75.6 | 90.8 | 99.1 | 97.1 | 90.3 | 75.6 | 37.0 | 42.9 | 43.8 |
| mongodb-rerank-3-lite (API) | 75.5 | 85.9 | 65.1 | 89.5 | 73.8 | 92.4 | 99.2 | 98.1 | 89.9 | 74.1 | 35.6 | 54.5 | 45.7 |
| llama-nemo-rr-1b | 76.7 | 85.7 | 63.1 | 88.3 | 70.4 | 91.2 | 99.6 | 97.2 | 85.5 | 74.0 | 37.1 | 46.0 | 42.7 |
| cohere-rerank-5-pro (API) | 77.6 | 86.2 | 62.5 | 87.0 | 68.7 | 91.7 | 99.3 | 97.7 | 84.9 | 76.7 | 38.1 | 48.8 | 41.5 |
| mxbai-rr-large-v2 | 77.3 | 85.5 | 60.4 | 89.3 | 67.2 | 87.1 | 98.4 | 96.6 | 88.2 | 75.5 | 35.0 | 55.7 | 40.6 |
| jina-rr-m0 | 75.5 | 84.5 | 64.9 | 87.5 | 71.2 | 91.3 | 99.3 | 97.6 | 85.7 | 74.5 | 35.9 | 52.0 | 39.6 |
| jina-rr-v3.5 † | 77.1 | 86.0 | 60.9 | 87.5 | 73.5 | 89.4 | 98.6 | 96.9 | 87.5 | 72.3 | 35.7 | 62.9 | 40.9 |
| bge-v2-m3 | 76.4 | 86.3 | 58.2 | 87.8 | 68.0 | 90.5 | 99.1 | 97.1 | 81.1 | 71.4 | 33.6 | 36.4 | 37.1 |
| nemo-rr-1b | 76.7 | 85.5 | 61.6 | 84.8 | 68.0 | 89.2 | 99.1 | 96.2 | 84.9 | 72.3 | 33.6 | 55.0 | 38.8 |
| cohere-rerank-5-fast (API) | 75.0 | 84.0 | 63.1 | 86.4 | 68.1 | 89.4 | 99.0 | 96.8 | 77.6 | 76.1 | 35.6 | 50.2 | 39.9 |
| nemo-rr-1b-nvfp4 · NVFP4 | 76.5 | 85.2 | 61.3 | 85.0 | 68.3 | 89.0 | 99.1 | 96.7 | 84.4 | 72.1 | 34.1 | 55.8 | 38.3 |
| qwen3-vl-rr-2b | 74.0 | 86.0 | 60.0 | 87.5 | 72.9 | 90.6 | 99.0 | 96.7 | 83.7 | 71.7 | 35.7 | 43.0 | 38.3 |
| bge-v2-gemma | 76.5 | 85.0 | 59.2 | 86.3 | 72.2 | 90.8 | 98.8 | 96.7 | 82.5 | 72.2 | 34.8 | 58.2 | 38.1 |
| kalm-rr-small | 74.5 | 84.7 | 57.5 | 89.3 | 68.8 | 89.6 | 98.9 | 96.9 | 82.9 | 72.3 | 35.2 | 56.3 | 39.0 |
| jina-rr-v3 † | 75.6 | 84.5 | 58.0 | 87.1 | 72.8 | 89.1 | 98.4 | 96.2 | 84.7 | 70.7 | 35.6 | 61.8 | 39.9 |
| tyuanbao-rr-2b | 74.7 | 84.6 | 58.2 | 86.2 | 69.8 | 90.7 | 98.8 | 96.1 | 82.9 | 72.9 | 33.5 | 28.4 | 39.0 |
| aiteamvn-rr | 84.6 | 79.8 | 56.2 | 82.7 | 65.6 | 86.4 | 98.0 | 92.7 | 78.8 | 66.9 | 31.8 | 23.1 | 34.8 |
| yuanbao-rr-0.6b | 71.9 | 85.0 | 60.0 | 86.4 | 68.5 | 90.9 | 98.8 | 97.1 | 83.0 | 72.4 | 35.3 | 60.0 | 38.5 |
| zerank-2 | 73.9 | 87.4 | 57.0 | 84.9 | 71.5 | 90.7 | 98.7 | 96.3 | 88.6 | 76.5 | 38.3 | 47.1 | 41.2 |
| qwen3-rr-8b | 75.8 | 85.3 | 54.7 | 87.3 | 73.4 | 92.2 | 99.1 | 97.1 | 86.0 | 74.1 | 37.5 | 55.9 | 40.8 |
| qwen3-rr-4b | 74.5 | 84.7 | 55.5 | 87.9 | 72.6 | 91.0 | 99.0 | 97.3 | 85.1 | 74.4 | 37.3 | 50.2 | 39.3 |
| mxbai-rr-base-v2 | 72.4 | 83.6 | 58.1 | 85.3 | 64.4 | 86.7 | 97.9 | 95.2 | 80.1 | 69.9 | 33.6 | 51.3 | 35.6 |
| horizon-rr-base | 71.8 | 83.9 | 55.4 | 87.4 | 69.6 | 89.5 | 99.2 | 96.9 | 83.6 | 70.9 | 34.0 | 29.4 | 35.0 |
| qwen3-rr-0.6b | 65.8 | 84.8 | 57.4 | 84.9 | 66.0 | 90.1 | 98.7 | 96.6 | 81.9 | 70.5 | 34.4 | 47.1 | 35.0 |
| jina-rr-v2-ml | 68.4 | 82.9 | 56.6 | 84.1 | 68.5 | 86.8 | 98.4 | 94.8 | 76.9 | 71.8 | 31.7 | 50.5 | 37.4 |
| lb-rr-0.5b | 68.4 | 82.4 | 55.8 | 83.7 | 70.3 | 90.0 | 99.0 | 96.4 | 75.6 | 69.6 | 33.3 | 49.6 | 33.2 |
| kalm-rr-nano | 70.1 | 82.1 | 53.9 | 84.2 | 65.4 | 86.5 | 98.5 | 95.5 | 81.2 | 70.0 | 32.8 | 53.5 | 35.2 |
| viranker | 74.0 | 82.2 | 50.6 | 81.7 | 65.3 | 86.6 | 98.0 | 93.7 | 80.8 | 70.4 | 31.9 | 33.5 | 33.6 |
| mmarco-minilm-l12 | 67.5 | 79.2 | 53.2 | 82.2 | 65.0 | 81.6 | 96.7 | 92.5 | 71.6 | 62.4 | 27.5 | 21.6 | 32.5 |
| phoranker | 72.6 | 83.6 | 43.8 | 81.2 | 63.0 | 75.0 | 93.1 | 90.0 | 76.3 | 64.4 | 26.7 | 24.3 | 32.3 |
| gte-ml-rr-base | 65.5 | 80.7 | 48.5 | 78.6 | 65.2 | 88.1 | 98.2 | 89.9 | 75.0 | 68.8 | 31.8 | 46.8 | 31.5 |
| bge-minicpm-lw | 60.1 | 74.8 | 53.7 | 80.1 | 59.5 | 80.7 | 95.1 | 93.9 | 72.3 | 63.9 | 31.0 | 36.4 | 25.8 |
| tyuanbao-rr-0.4b | 41.4 | 65.6 | 51.7 | 75.0 | 60.8 | 86.8 | 97.1 | 95.5 | 70.8 | 66.3 | 29.5 | 35.7 | 31.7 |

- nDCG@10 at K = 50, mean of the 8 first stages; first 9 datasets are native Vietnamese, last 4 machine-translated.

## Speed and memory

| Reranker | Pairs/s | Queries/s at K = 50 | Weights (GiB) | Peak memory (GiB) | Batch | Tokens per pair | Pairs cut at the window |
|---|---:|---:|---:|---:|---:|---:|---:|
| nemo-rr-8b | 18.8 | 0.38 | 15.6 | 17.4 | 32 | 297 | 22% |
| mongodb-rerank-3 (API) | — | — | — | — | — | 299 | 14% |
| nemo-rr-8b-nvfp4 · NVFP4 | — | — | 5.9 ‡ | 9.5 ‡ | 32 | 299 | 22% |
| yuanbao-rr-8b | 16.3 | 0.33 | 17.6 | 19.2 | 32 | 345 | 28% |
| kalm-rr-large | 26.3 | 0.53 | 14.0 | 16.6 | 32 | 332 | 26% |
| yuanbao-rr-4b | 26.3 | 0.53 | 8.9 | 10.1 | 32 | 345 | 28% |
| qwen3-vl-rr-8b | 16.0 | 0.32 | 15.2 | 16.8 | 32 | 344 | 28% |
| mongodb-rerank-3-lite (API) | — | — | — | — | — | 299 | 14% |
| llama-nemo-rr-1b | 103 | 2.05 | 2.3 | 3.3 | 32 | 286 | 19% |
| cohere-rerank-5-pro (API) | — | — | — | — | — | 272 | 14% |
| mxbai-rr-large-v2 | 70.4 | 1.41 | 3.7 | 4.8 | 32 | 353 | 30% |
| jina-rr-m0 | 66.7 | 1.33 | 4.1 | 6.4 | 32 | 292 | 20% |
| jina-rr-v3.5 † | 161 | 3.22 | 1.1 | 2.0 | 32 | 295 | 22% |
| bge-v2-m3 | 310 | 6.21 | 1.1 | 1.4 | 32 | 278 | 17% |
| nemo-rr-1b | 125 | 2.51 | 2.9 | 3.7 | 32 | 297 | 22% |
| cohere-rerank-5-fast (API) | — | — | — | — | — | 308 | 14% |
| nemo-rr-1b-nvfp4 · NVFP4 | — | — | 2.1 ‡ | 3.6 ‡ | 32 | 299 | 22% |
| qwen3-vl-rr-2b | 57.8 | 1.16 | 4.0 | 4.8 | 32 | 344 | 28% |
| bge-v2-gemma | 53.0 | 1.06 | 4.7 | 6.9 | 32 | 292 | 21% |
| kalm-rr-small | 88.0 | 1.76 | 3.9 | 5.8 | 32 | 332 | 26% |
| jina-rr-v3 † | 136 | 2.73 | 1.1 | 2.0 | 32 | 295 | 22% |
| tyuanbao-rr-2b | 48.6 | 0.97 | 4.4 | 5.5 | 32 | 338 | 28% |
| aiteamvn-rr | 311 | 6.23 | 1.1 | 1.4 | 32 | 278 | 17% |
| yuanbao-rr-0.6b | 105 | 2.10 | 1.7 | 2.1 | 32 | 345 | 28% |
| zerank-2 | 26.3 | 0.53 | 8.9 | 10.2 | 32 | 303 | 22% |
| qwen3-rr-8b | 16.3 | 0.33 | 15.3 | 19.1 | 32 | 346 | 29% |
| qwen3-rr-4b | 26.6 | 0.53 | 7.5 | 11.0 | 32 | 346 | 29% |
| mxbai-rr-base-v2 | 173 | 3.47 | 1.4 | 2.0 | 32 | 353 | 30% |
| horizon-rr-base | 376 | 7.52 | 0.6 | 0.9 | 32 | 291 | 22% |
| qwen3-rr-0.6b | 114 | 2.27 | 1.1 | 3.3 | 32 | 346 | 29% |
| jina-rr-v2-ml | 487 | 9.75 | 0.5 | 1.1 | 32 | 278 | 17% |
| lb-rr-0.5b | 192 | 3.84 | 1.4 | 2.0 | 32 | 339 | 27% |
| kalm-rr-nano | 237 | 4.74 | 1.5 | 3.2 | 32 | 332 | 26% |
| viranker | 315 | 6.29 | 1.1 | 1.4 | 32 | 278 | 17% |
| mmarco-minilm-l12 | 1,064 | 21.3 | 0.2 | 0.4 | 32 | 278 | 17% |
| phoranker | 270 | 5.40 | 0.3 | 0.4 | 32 | 177 | 38% |
| gte-ml-rr-base | 538 | 10.8 | 0.6 | 1.0 | 32 | 278 | 17% |
| bge-minicpm-lw | 45.2 | 0.90 | 5.1 | 6.5 | 32 | 434 | 66% |
| tyuanbao-rr-0.4b | 183 | 3.66 | 0.8 | 1.2 | 32 | 338 | 28% |

- **Machine:** one NVIDIA GeForce RTX 4090 (24 GB), one model at a time, BF16 weights, 2,048 Zalo Legal query–document pairs, 512-token window; memory sampled every 0.1 s.
- **Queries/s at K = 50** = pairs/s ÷ 50: the reranking step alone, without the first stage.
- **Tokens per pair / pairs cut:** over the whole benchmark (all 13 datasets), by each model's own tokenizer (API models: estimated from the cut text).
- **API models:** no throughput and no memory figure (served remotely).
- **‡ nemo-rr-8b-nvfp4:** memory measured with native FP4 kernels on a separate machine; no throughput figure is published. Under the same engine on that machine it scored 2.6× the pairs/s of the BF16 model and peaked at 9.5 GiB against 19.2 GiB.
- **‡ nemo-rr-1b-nvfp4:** memory measured with native FP4 kernels on a separate machine; no throughput figure is published. Under the same engine on that machine it scored 1.5× the pairs/s of the BF16 model and peaked at 3.6 GiB against 4.6 GiB.

## Sampling notes

- **NFCorpus-VN:** only 26% of the relevant documents are inside the candidate union (many relevant documents per query, 50 candidates per first stage), so every score on it is low and reranking can add little.
- **Other datasets with relevant documents outside the union:** FiQA-VN (79% inside), Tables (89% inside), ViQuAD (94% inside); all others ≥ 98%.
- **Tables is easier on the sample:** the 8 first stages score 2.0 to 4.6 nDCG@10 points higher on the 300 sampled queries than on the full set.
- **First stages reproduce the published scores:** on the datasets used in full (NFCorpus-VN, PublicHealthQA, SciFact-VN) the first-stage nDCG@10 is within 0.55 points of the published value (median difference 0.00).
- **Consequence:** compare rerankers and pairs with each other inside this page, not with the full-set leaderboard.

## Listwise rerankers

- jina-reranker-v3 and v3.5 (marked †) are listwise: the score of a document depends on the other documents in the list.
- jina-reranker-v3.5 is loaded with flash attention: its own code packs up to a full context window of documents into one pass, and the default attention path then runs out of memory on long documents. It is the same computation; on a check set the two paths gave the same top document for every query and scores within rounding noise. Its throughput is measured in the same configuration.
- They were scored once per query on the union of all first stages' candidates (about 150 documents), not on each first stage's own top 50.
- A deployment that reranks 50 candidates of one retriever would see different scores, so their numbers here are approximate.

## Truncation

- **Window:** 512 tokens per query + document pair for every open model, by its own tokenizer; the document is cut to fit.
- **Queries:** capped at 256 tokens (matters only for ArguAna-VN, whose queries are whole arguments).
- **API models:** documents cut to 930 cl100k tokens per pair, about 512 model tokens.
- The share of pairs that hit the window is in the speed and memory table.

## Method

- **Candidates:** for each query, the top 50 documents of each first stage; the reranker re-orders them and nDCG@10 is computed on the new order. Depths 10 and 20 are also reported.
- **Queries:** up to 300 per dataset (fixed seed), 3,370 in total over 13 datasets; the reranker scored the union of the 8 first stages' top-50 (519,685 query–document pairs, 154 per query on average), once per reranker.
- **Headline metric:** native-4 nDCG@10 = mean over Zalo Legal, TVPL, Tables and WebFAQ of the dataset means.
- **Reranker quality:** native-4 nDCG@10 after reranking, averaged over the 8 single first stages (hybrids are not in this average); gain = the same average minus the first stages alone.
- **Recipes:** every model follows its model card (prompt, template, scoring head); BF16 weights for open models; nothing was tuned on test scores.
- **Ties:** equal scores are ordered by document id, so the order never depends on the first stage.
- **Intervals:** bootstrap, 2,000 resamples of the queries inside each dataset; differences are paired (same resampled queries for both sides). A difference whose 95% interval includes 0 is called a tie.
