# Models

Each model is run with its own recommended input format. Max input = min(model default, 512 tokens); some models also get a 2,048-token run on the long-document sets.

| Model key | Hugging Face | Params | Vietnamese in model card | Input format | License |
|---|---|---:|---|---|---|
| `nemotron3-8b` | [`nvidia/Nemotron-3-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16) | 7.95B | yes (34 languages incl. vi) | query: / passage: prefixes · bidirectional Ministral3 · mean pooling | OpenMDW-1.1 |
| `nemotron35-8b` | [`nvidia/Nemotron-3.5-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) | 8.38B | yes (vi listed) | query: / passage: prefixes (chat template) · text path only · mean pooling · text weights identical to nemotron3-8b (3.5 adds a vision tower) | OpenMDW-1.1 |
| `nemotron35-8b-nvfp4` | [`nvidia/Nemotron-3.5-Embed-8B-NVFP4`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4) | 8.38B | yes (vi listed) | as nemotron35-8b · NVFP4 W4A4 checkpoint (FP4 weights and activations) | OpenMDW-1.1 |
| `openembed-9b` | [`UCSC-VLAA/OpenEmbed-9B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B) | 8.39B | EN card, multilingual base | query: 'Find a passage that answers the given query.' (assumed) · Qwen3.5 base | CC-BY-NC-4.0 |
| `openembed-4b` | [`UCSC-VLAA/OpenEmbed-4B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B) | 4.54B | EN card, multilingual base | query: 'Find a passage that answers the given query.' (assumed) · Qwen3.5 base | CC-BY-NC-4.0 |
| `nemotron3-1b` | [`nvidia/Nemotron-3-Embed-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) | 1.14B | yes (34 languages incl. vi) | query: / passage: prefixes · bidirectional Ministral3 · mean pooling | OpenMDW-1.1 |
| `nemotron35-1b` | [`nvidia/Nemotron-3.5-Embed-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16) | 1.56B | yes (vi listed) | as nemotron35-8b · text weights identical to nemotron3-1b except the token embedding table (≤ 1 bf16 step) | OpenMDW-1.1 |
| `nemotron35-1b-nvfp4` | [`nvidia/Nemotron-3.5-Embed-1B-NVFP4`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) | 1.56B | yes (vi listed) | as nemotron35-1b · NVFP4 W4A4 checkpoint | OpenMDW-1.1 |
| `qwen3-8b` | [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | 7.57B | yes | instruction on queries · last-token pooling · left padding | Apache-2.0 |
| `octen-8b` | [`Octen/Octen-Embedding-8B`](https://huggingface.co/Octen/Octen-Embedding-8B) | 7.57B | multilingual | Qwen3 format (LoRA fine-tune) · doc prompt ' ' | Apache-2.0 |
| `qwen3-4b` | [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | 4.02B | yes | instruction on queries · last-token pooling · left padding | Apache-2.0 |
| `octen-4b` | [`Octen/Octen-Embedding-4B`](https://huggingface.co/Octen/Octen-Embedding-4B) | 4.02B | multilingual | Qwen3 format (LoRA fine-tune) · doc prompt ' ' | Apache-2.0 |
| `openembed-2b` | [`UCSC-VLAA/OpenEmbed-2B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B) | 2.21B | EN card, multilingual base | query: 'Find a passage that answers the given query.' (assumed) | CC-BY-NC-4.0 |
| `mistral-embed-1b` | [`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) | 1.24B | multilingual text tower | plain text | Apache-2.0 |
| `openembed-0.8b` | [`UCSC-VLAA/OpenEmbed-0.8B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B) | 0.85B | EN card, multilingual base | as OpenEmbed-2B | CC-BY-NC-4.0 |
| `qwen3-0.6b` | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 0.6B | yes | instruction on queries · last-token pooling | Apache-2.0 |
| `octen-0.6b` | [`Octen/Octen-Embedding-0.6B`](https://huggingface.co/Octen/Octen-Embedding-0.6B) | 0.6B | multilingual | Qwen3 format (LoRA fine-tune) · doc prompt ' ' | Apache-2.0 |
| `skill-venus-0.6b` | [`inclusionAI/Skill-Venus-Embedding-0.6B`](https://huggingface.co/inclusionAI/Skill-Venus-Embedding-0.6B) | 0.6B | via Qwen3 | Qwen3 format (skill-search fine-tune) | Apache-2.0 |
| `bge-m3` | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | 0.568B | yes | plain text · CLS dense | MIT |
| `bge-m3-all` | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | 0.568B | yes | weights (1, 0.3, 1) re-scoring dense∪sparse top-100 | MIT |
| `embeddinggemma-300m` | [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) | 0.3B | yes | task: … | query: / title: … | text: | Gemma |
| `embeddinggemma-2` | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) | 0.271B | yes | task: … | query: / title: … | text: (text-only path) | Apache-2.0 |
| `para-multi-minilm-l12` | [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | 0.118B | yes | plain text · 128 tokens | Apache-2.0 |
| `granite-311m-multi-r2` | [`ibm-granite/granite-embedding-311m-multilingual-r2`](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2) | 0.312B | yes | plain text · CLS pooling | Apache-2.0 |
| `granite-97m-multi-r2` | [`ibm-granite/granite-embedding-97m-multilingual-r2`](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2) | 0.097B | yes | plain text | Apache-2.0 |
| `harrier-0.6b` | [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) | 0.596B | yes (vi listed) | Instruct: <task>
Query: on queries · last-token pooling · Qwen3 base | MIT |
| `harrier-270m` | [`microsoft/harrier-oss-v1-270m`](https://huggingface.co/microsoft/harrier-oss-v1-270m) | 0.268B | yes (vi listed) | Instruct: <task>
Query: on queries · last-token pooling · Gemma3 base | MIT |
| `f2llm-v2-8b` | [`codefuse-ai/F2LLM-v2-8B`](https://huggingface.co/codefuse-ai/F2LLM-v2-8B) | 7.57B | yes (vi listed) | Instruct: <task>
Query: on queries · last-token pooling · Qwen3 base | Apache-2.0 |
| `f2llm-v2-4b` | [`codefuse-ai/F2LLM-v2-4B`](https://huggingface.co/codefuse-ai/F2LLM-v2-4B) | 4.02B | yes (vi listed) | as F2LLM-v2-8B | Apache-2.0 |
| `f2llm-v2-1.7b` | [`codefuse-ai/F2LLM-v2-1.7B`](https://huggingface.co/codefuse-ai/F2LLM-v2-1.7B) | 1.72B | yes (vi listed) | as F2LLM-v2-8B | Apache-2.0 |
| `f2llm-v2-0.6b` | [`codefuse-ai/F2LLM-v2-0.6B`](https://huggingface.co/codefuse-ai/F2LLM-v2-0.6B) | 0.596B | yes (vi listed) | as F2LLM-v2-8B | Apache-2.0 |
| `f2llm-v2-330m` | [`codefuse-ai/F2LLM-v2-330M`](https://huggingface.co/codefuse-ai/F2LLM-v2-330M) | 0.334B | yes (vi listed) | as F2LLM-v2-8B · pruned from 0.6B | Apache-2.0 |
| `f2llm-v2-160m` | [`codefuse-ai/F2LLM-v2-160M`](https://huggingface.co/codefuse-ai/F2LLM-v2-160M) | 0.159B | yes (vi listed) | as F2LLM-v2-8B · pruned from 0.6B | Apache-2.0 |
| `f2llm-v2-80m` | [`codefuse-ai/F2LLM-v2-80M`](https://huggingface.co/codefuse-ai/F2LLM-v2-80M) | 0.08B | yes (vi listed) | as F2LLM-v2-8B · pruned from 0.6B | Apache-2.0 |
| `jina-v3` | [`jinaai/jina-embeddings-v3`](https://huggingface.co/jinaai/jina-embeddings-v3) | 0.572B | yes (vi listed) | retrieval.query / retrieval.passage LoRA adapters and prompts · mean pooling | CC-BY-NC-4.0 |
| `jina-v4` | [`jinaai/jina-embeddings-v4`](https://huggingface.co/jinaai/jina-embeddings-v4) | 3.75B | multilingual | task=retrieval · Query: / Passage: · single-vector, text path of a Qwen2.5-VL-3B model | Qwen Research License (card) |
| `jina-v5-small` | [`jinaai/jina-embeddings-v5-text-small`](https://huggingface.co/jinaai/jina-embeddings-v5-text-small) | 0.596B | multilingual | task=retrieval · Query: / Document: · Qwen3-0.6B base | CC-BY-NC-4.0 |
| `jina-v5-nano` | [`jinaai/jina-embeddings-v5-text-nano`](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano) | 0.212B | multilingual | task=retrieval · Query: / Document: · EuroBERT-210m base | CC-BY-NC-4.0 |
| `aiteamvn-vn` | [`AITeamVN/Vietnamese_Embedding`](https://huggingface.co/AITeamVN/Vietnamese_Embedding) | 0.568B | yes (Vietnamese model) | plain text · CLS pooling · BGE-M3 fine-tuned on Vietnamese | Apache-2.0 |
| `aiteamvn-vn-v2` | [`AITeamVN/Vietnamese_Embedding_v2`](https://huggingface.co/AITeamVN/Vietnamese_Embedding_v2) | 0.568B | yes (Vietnamese model) | plain text · CLS pooling · BGE-M3 fine-tuned on Vietnamese | Apache-2.0 |
| `vintern-emb-1b` | [`5CD-AI/Vintern-Embedding-1B`](https://huggingface.co/5CD-AI/Vintern-Embedding-1B) | 0.938B | yes (Vietnamese model) | Query: / Document: … Describe the document. in the chat template · multi-vector (128-dim per token), MaxSim | not stated |
| `dvt-vn-emb` | [`dangvantuan/vietnamese-embedding`](https://huggingface.co/dangvantuan/vietnamese-embedding) | 0.135B | yes (Vietnamese model) | pyvi word segmentation · mean pooling · PhoBERT, 256 tokens | Apache-2.0 |
| `dvt-vn-doc-emb` | [`dangvantuan/vietnamese-document-embedding`](https://huggingface.co/dangvantuan/vietnamese-document-embedding) | 0.305B | yes (Vietnamese model) | plain text · CLS pooling | Apache-2.0 |
| `me5-small` | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) | 0.118B | yes | query: / passage: prefixes · mean pooling | MIT |
| `me5-large` | [`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large) | 0.56B | yes | query: / passage: prefixes · mean pooling | MIT |
| `text-embedding-3-small` | [OpenAI text-embedding-3-small (API)](https://platform.openai.com/docs/guides/embeddings) | n/a | multilingual | plain text · first 512 cl100k tokens · OpenAI Batch API | commercial API |
| `text-embedding-3-large` | [OpenAI text-embedding-3-large (API)](https://platform.openai.com/docs/guides/embeddings) | n/a | multilingual | plain text · first 512 cl100k tokens · OpenAI Batch API | commercial API |
| `gemini-embedding-2` | [google/gemini-embedding-2 (API via OpenRouter)](https://openrouter.ai/google/gemini-embedding-2) | n/a | multilingual | task: search result | query: … / title: … | text: … · first 512 cl100k tokens | commercial API |
| `gemini-embedding-001` | [google/gemini-embedding-001 (API via OpenRouter)](https://openrouter.ai/google/gemini-embedding-001) | n/a | multilingual | input_type query / document (provider pinned to Google Vertex, where document mode takes effect) · first 512 cl100k tokens | commercial API |
| `voyage-4-lite` | [mongodb/voyage-4-lite (API via OpenRouter)](https://openrouter.ai/mongodb/voyage-4-lite) | n/a | multilingual | input_type query / document · first 512 cl100k tokens | commercial API |
| `pplx-embed-v1-0.6b` | [perplexity/pplx-embed-v1-0.6b (API via OpenRouter)](https://openrouter.ai/perplexity/pplx-embed-v1-0.6b) | 0.6B | multilingual | plain text (input_type has no effect) · first 512 cl100k tokens | commercial API |
| `pplx-embed-v1-4b` | [perplexity/pplx-embed-v1-4b (API via OpenRouter)](https://openrouter.ai/perplexity/pplx-embed-v1-4b) | 4.02B | multilingual | plain text (input_type has no effect) · first 512 cl100k tokens | commercial API |
| `pplx-embed-v2-context-0.6b` | [perplexity/pplx-embed-v2-context-0.6b (API via OpenRouter)](https://openrouter.ai/perplexity/pplx-embed-v2-context-0.6b) | 0.6B | multilingual | input_type query / document (required) · each document embedded on its own (no multi-chunk context) · first 512 cl100k tokens | commercial API |
| `cohere-embed-multilingual-v3` | [cohere/embed-multilingual-v3.0 (API via OpenRouter)](https://openrouter.ai/cohere/embed-multilingual-v3.0) | n/a | multilingual | input_type search_query / search_document · first 512 cl100k tokens, max 2,048 characters | commercial API |
| `cohere-embed-5-fast` | [cohere/embed-5-fast (API via OpenRouter)](https://openrouter.ai/cohere/embed-5-fast) | n/a | multilingual | input_type search_query / search_document · first 512 cl100k tokens | commercial API |
| `cohere-embed-5-pro` | [cohere/embed-5-pro (API via OpenRouter)](https://openrouter.ai/cohere/embed-5-pro) | n/a | multilingual | input_type search_query / search_document · first 512 cl100k tokens | commercial API |
| `titan-embed-text-v2` | [amazon/titan-embed-text-v2 (API via OpenRouter)](https://openrouter.ai/amazon/titan-embed-text-v2) | n/a | multilingual | plain text (input_type has no effect) · first 512 cl100k tokens | commercial API |
| `halong` | [`contextboxai/halong_embedding`](https://huggingface.co/contextboxai/halong_embedding) | 0.278B | yes (Vietnamese model) | plain text · mean pooling · multilingual-e5-base fine-tune (= hiieu/halong_embedding) | Apache-2.0 |
| `bkai-vn-bi` | [`bkai-foundation-models/vietnamese-bi-encoder`](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder) | 0.135B | yes (Vietnamese model) | pyvi word segmentation · mean pooling · PhoBERT-base-v2, 256 tokens | Apache-2.0 |
| `dek21-hcmute` | [`huyydangg/huydang-dek21-embedding`](https://huggingface.co/huyydangg/huydang-dek21-embedding) | 0.135B | yes (Vietnamese model) | pyvi word segmentation · mean pooling · fine-tune of bkai-vn-bi, 256 tokens (= huyydangg/DEk21_hcmute_embedding) | Apache-2.0 |
| `simcse-phobert` | [`VoVanPhuc/sup-SimCSE-VietNamese-phobert-base`](https://huggingface.co/VoVanPhuc/sup-SimCSE-VietNamese-phobert-base) | 0.135B | yes (Vietnamese model) | pyvi word segmentation · mean pooling (the card's sentence-transformers recipe) · PhoBERT-base, 256 tokens | not specified |
| `greennode-e5-large-vn` | [`GreenNode/GreenNode-Embedding-E5-Large-VN-V1`](https://huggingface.co/GreenNode/GreenNode-Embedding-E5-Large-VN-V1) | 0.56B | yes (Vietnamese model) | plain text (card prompts are empty) · CLS pooling · XLM-R large | not specified |
| `greennode-large-vn` | [`GreenNode/GreenNode-Embedding-Large-VN-V1`](https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-V1) | 0.568B | yes (Vietnamese model) | plain text · CLS pooling · XLM-R large, 8,192-token model scored at 512 | CC-BY-4.0 |
| `bm25` | [BM25 keyword search (bm25s)](https://github.com/xhluca/bm25s) | n/a | n/a | pyvi word segmentation · lower-case · k1 = 1.5, b = 0.75 (law_search defaults) · no embeddings | n/a |

## Excluded

- **No Vietnamese support** (tested, then removed from this benchmark): [`sentence-transformers/all-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2), [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5), [`FrontiersMind/EmbeddingNandi-150M`](https://huggingface.co/FrontiersMind/EmbeddingNandi-150M), [`FrontiersMind/EmbeddingNandi-450M`](https://huggingface.co/FrontiersMind/EmbeddingNandi-450M).
- `knowledgator/EdgeCoder-31M` and `knowledgator/EdgeCoder-Multilingual-61M`: pre-trained backbones for fine-tuning, not embedding models (EdgeCoder-31M failed the sanity check; the 61M model was not run).
- `tencent/OmniEVIE-4B`: removed before any result.
