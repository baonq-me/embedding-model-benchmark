# Reranker candidates

Rerankers released by the same teams as the benchmarked embedding models. None has been benchmarked yet; every score in this benchmark is first-stage retrieval.

| Family | Reranker | Params | Languages | Licence | For embedding models |
|---|---|---:|---|---|---|
| Nemotron | [Nemotron-3.5-Rerank-8B (BF16)](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16) | 8.38B | Vietnamese listed | OpenMDW-1.1 | nemotron3-8b, nemotron35-8b, nemotron35-8b-nvfp4, nemotron3-1b, nemotron35-1b, nemotron35-1b-nvfp4 |
| Nemotron | [Nemotron-3.5-Rerank-8B (NVFP4)](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-NVFP4) | 8.38B | Vietnamese listed | OpenMDW-1.1 | nemotron3-8b, nemotron35-8b, nemotron35-8b-nvfp4, nemotron3-1b, nemotron35-1b, nemotron35-1b-nvfp4 |
| Nemotron | [Nemotron-3.5-Rerank-1B (BF16)](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16) | 1.55B | Vietnamese listed | OpenMDW-1.1 | nemotron3-8b, nemotron35-8b, nemotron35-8b-nvfp4, nemotron3-1b, nemotron35-1b, nemotron35-1b-nvfp4 |
| Nemotron | [Nemotron-3.5-Rerank-1B (NVFP4)](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4) | 1.55B | Vietnamese listed | OpenMDW-1.1 | nemotron3-8b, nemotron35-8b, nemotron35-8b-nvfp4, nemotron3-1b, nemotron35-1b, nemotron35-1b-nvfp4 |
| Nemotron | [llama-nemotron-rerank-1b-v2 (older)](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) | 1.24B | multilingual | OpenMDW-1.1 | nemotron3-8b, nemotron35-8b, nemotron35-8b-nvfp4, nemotron3-1b, nemotron35-1b, nemotron35-1b-nvfp4 |
| Qwen3 Embedding | [Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B) | 8.19B | multilingual | Apache-2.0 | qwen3-8b, qwen3-4b, qwen3-0.6b |
| Qwen3 Embedding | [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) | 4.02B | multilingual | Apache-2.0 | qwen3-8b, qwen3-4b, qwen3-0.6b |
| Qwen3 Embedding | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 0.6B | multilingual | Apache-2.0 | qwen3-8b, qwen3-4b, qwen3-0.6b |
| Qwen3 Embedding | [Qwen3-VL-Reranker-8B (multimodal)](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) | 8.77B | multilingual | Apache-2.0 | qwen3-8b, qwen3-4b, qwen3-0.6b |
| Qwen3 Embedding | [Qwen3-VL-Reranker-2B (multimodal)](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) | 2.13B | multilingual | Apache-2.0 | qwen3-8b, qwen3-4b, qwen3-0.6b |
| BAAI BGE | [bge-reranker-v2-m3 (official pair of bge-m3)](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 0.57B | multilingual | Apache-2.0 | bge-m3, bge-m3-all |
| BAAI BGE | [bge-reranker-v2-gemma](https://huggingface.co/BAAI/bge-reranker-v2-gemma) | 2.51B | multilingual | Apache-2.0 | bge-m3, bge-m3-all |
| BAAI BGE | [bge-reranker-v2-minicpm-layerwise](https://huggingface.co/BAAI/bge-reranker-v2-minicpm-layerwise) | 2.72B | multilingual | Apache-2.0 | bge-m3, bge-m3-all |
| BAAI BGE | [bge-reranker-v2.5-gemma2-lightweight](https://huggingface.co/BAAI/bge-reranker-v2.5-gemma2-lightweight) | 9.24B | multilingual | Gemma | bge-m3, bge-m3-all |
| Jina AI | [jina-reranker-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) | 0.6B | multilingual | CC-BY-NC-4.0 | jina-v3, jina-v4, jina-v5-small, jina-v5-nano |
| Jina AI | [jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3) | 0.6B | multilingual | CC-BY-NC-4.0 | jina-v3, jina-v4, jina-v5-small, jina-v5-nano |
| Jina AI | [jina-reranker-m0 (multimodal)](https://huggingface.co/jinaai/jina-reranker-m0) | 2.44B | multilingual | CC-BY-NC-4.0 | jina-v3, jina-v4, jina-v5-small, jina-v5-nano |
| Jina AI | [jina-reranker-v2-base-multilingual](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) | 0.28B | multilingual | CC-BY-NC-4.0 | jina-v3, jina-v4, jina-v5-small, jina-v5-nano |
| IBM Granite | [granite-embedding-reranker-english-r2 (English only; no multilingual Granite reranker)](https://huggingface.co/ibm-granite/granite-embedding-reranker-english-r2) | 0.15B | English only | Apache-2.0 | granite-311m-multi-r2, granite-97m-multi-r2 |
| AITeamVN | [Vietnamese_Reranker (fine-tuned from bge-reranker-v2-m3)](https://huggingface.co/AITeamVN/Vietnamese_Reranker) | 0.57B | Vietnamese listed | Apache-2.0 | aiteamvn-vn, aiteamvn-vn-v2 |
| intfloat E5 | [simlm-msmarco-reranker (English only; no multilingual E5 reranker)](https://huggingface.co/intfloat/simlm-msmarco-reranker) | — | English only | MIT | me5-small, me5-large |
| sentence-transformers / cross-encoder | [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | 0.12B | Vietnamese listed | Apache-2.0 | para-multi-minilm-l12 |
| Cohere | [Rerank 5.0 Pro](https://docs.cohere.com/docs/rerank) | — | multilingual | API | cohere-embed-multilingual-v3, cohere-embed-5-fast, cohere-embed-5-pro |
| Cohere | [Rerank 5.0 Fast](https://docs.cohere.com/docs/rerank) | — | multilingual | API | cohere-embed-multilingual-v3, cohere-embed-5-fast, cohere-embed-5-pro |
| Cohere | [Rerank 4.0 Pro](https://docs.cohere.com/docs/rerank) | — | multilingual | API | cohere-embed-multilingual-v3, cohere-embed-5-fast, cohere-embed-5-pro |
| Cohere | [Rerank 4.0 Fast](https://docs.cohere.com/docs/rerank) | — | multilingual | API | cohere-embed-multilingual-v3, cohere-embed-5-fast, cohere-embed-5-pro |
| Cohere | [Rerank 3.5](https://docs.cohere.com/docs/rerank) | — | multilingual | API | cohere-embed-multilingual-v3, cohere-embed-5-fast, cohere-embed-5-pro |
| Cohere | [Rerank Multilingual 3.0](https://docs.cohere.com/docs/rerank) | — | multilingual | API | cohere-embed-multilingual-v3, cohere-embed-5-fast, cohere-embed-5-pro |
| Voyage AI | [Voyage rerank-3](https://docs.voyageai.com/docs/reranker) | — | not stated | API | voyage-4-lite |
| Voyage AI | [Voyage rerank-3-lite](https://docs.voyageai.com/docs/reranker) | — | not stated | API | voyage-4-lite |
| Voyage AI | [Voyage rerank-2.5](https://docs.voyageai.com/docs/reranker) | — | multilingual | API | voyage-4-lite |
| Voyage AI | [Voyage rerank-2.5-lite](https://docs.voyageai.com/docs/reranker) | — | multilingual | API | voyage-4-lite |
| Google | [semantic-ranker-default-005](https://docs.cloud.google.com/generative-ai-app-builder/docs/ranking) | — | multilingual | API | gemini-embedding-2, gemini-embedding-001, embeddinggemma-300m, embeddinggemma-2 |
| Google | [semantic-ranker-fast-005](https://docs.cloud.google.com/generative-ai-app-builder/docs/ranking) | — | multilingual | API | gemini-embedding-2, gemini-embedding-001, embeddinggemma-300m, embeddinggemma-2 |
| Amazon Bedrock | [Amazon Rerank 1.0](https://docs.aws.amazon.com/bedrock/latest/userguide/rerank-supported.html) | — | not stated | API | titan-embed-text-v2 |

No reranker has been released for harrier, F2LLM, OpenEmbed, Octen, Skill-Venus, Vintern, dvt, Mistral, OpenAI or Perplexity embeddings.
