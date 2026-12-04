# Models

Each model is run with its own recommended input format. Max input = min(model default, 512 tokens); some models also get a 2,048-token run on the long-document sets.

| Model key | Hugging Face | Params | Vietnamese in model card | Input format | License | Run |
|---|---|---:|---|---|---|---|
| `nemotron3-8b` | [`nvidia/Nemotron-3-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16) | 7.95B | yes (34 languages incl. vi) | query: / passage: prefixes · bidirectional Ministral3 · mean pooling | OpenMDW-1.1 | 2 |
| `nemotron35-8b` | [`nvidia/Nemotron-3.5-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) | 8.38B | yes (vi listed) | query: / passage: prefixes (chat template) · text path only · mean pooling · text weights identical to nemotron3-8b (3.5 adds a vision tower) | OpenMDW-1.1 | 2 |
| `nemotron35-8b-nvfp4` | [`nvidia/Nemotron-3.5-Embed-8B-NVFP4`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4) | 8.38B | yes (vi listed) | as nemotron35-8b · NVFP4 W4A4 checkpoint, emulated (FP4 weights and activations quantised exactly, matmul in bf16) | OpenMDW-1.1 | 2 |
| `openembed-9b` | [`UCSC-VLAA/OpenEmbed-9B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B) | 8.39B | EN card, multilingual base | query: 'Find a passage that answers the given query.' (assumed) · Qwen3.5 base | CC-BY-NC-4.0 | 2 |
| `openembed-4b` | [`UCSC-VLAA/OpenEmbed-4B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B) | 4.54B | EN card, multilingual base | query: 'Find a passage that answers the given query.' (assumed) · Qwen3.5 base | CC-BY-NC-4.0 | 2 |
| `nemotron3-1b` | [`nvidia/Nemotron-3-Embed-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) | 1.14B | yes (34 languages incl. vi) | query: / passage: prefixes · bidirectional Ministral3 · mean pooling | OpenMDW-1.1 | 2 |
| `nemotron35-1b` | [`nvidia/Nemotron-3.5-Embed-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16) | 1.56B | yes (vi listed) | as nemotron35-8b · text weights identical to nemotron3-1b except the token embedding table (≤ 1 bf16 step) | OpenMDW-1.1 | 2 |
| `nemotron35-1b-nvfp4` | [`nvidia/Nemotron-3.5-Embed-1B-NVFP4`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) | 1.56B | yes (vi listed) | as nemotron35-1b · NVFP4 W4A4 checkpoint, emulated | OpenMDW-1.1 | 2 |
| `qwen3-8b` | [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | 7.57B | yes | instruction on queries · last-token pooling · left padding | Apache-2.0 | 2 |
| `octen-8b` | [`Octen/Octen-Embedding-8B`](https://huggingface.co/Octen/Octen-Embedding-8B) | 7.57B | multilingual | Qwen3 format (LoRA fine-tune) · doc prompt ' ' | Apache-2.0 | 2 |
| `qwen3-4b` | [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | 4.02B | yes | instruction on queries · last-token pooling · left padding | Apache-2.0 | 1 + 2 |
| `octen-4b` | [`Octen/Octen-Embedding-4B`](https://huggingface.co/Octen/Octen-Embedding-4B) | 4.02B | multilingual | Qwen3 format (LoRA fine-tune) · doc prompt ' ' | Apache-2.0 | 2 |
| `openembed-2b` | [`UCSC-VLAA/OpenEmbed-2B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B) | 2.21B | EN card, multilingual base | query: 'Find a passage that answers the given query.' (assumed) | CC-BY-NC-4.0 | 2 |
| `mistral-embed-1b` | [`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) | 1.24B | multilingual text tower | plain text | Apache-2.0 | 2 |
| `openembed-0.8b` | [`UCSC-VLAA/OpenEmbed-0.8B`](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B) | 0.85B | EN card, multilingual base | as OpenEmbed-2B | CC-BY-NC-4.0 | 2 |
| `qwen3-0.6b` | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 0.6B | yes | instruction on queries · last-token pooling | Apache-2.0 | 2 |
| `octen-0.6b` | [`Octen/Octen-Embedding-0.6B`](https://huggingface.co/Octen/Octen-Embedding-0.6B) | 0.6B | multilingual | Qwen3 format (LoRA fine-tune) · doc prompt ' ' | Apache-2.0 | 2 |
| `skill-venus-0.6b` | [`inclusionAI/Skill-Venus-Embedding-0.6B`](https://huggingface.co/inclusionAI/Skill-Venus-Embedding-0.6B) | 0.6B | via Qwen3 | Qwen3 format (skill-search fine-tune) | Apache-2.0 | 2 |
| `bge-m3` | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | 0.568B | yes | plain text · CLS dense | MIT | 1 + 2 |
| `bge-m3-all` | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | 0.568B | yes | weights (1, 0.3, 1) re-scoring dense∪sparse top-100 | MIT | 1 + 2 |
| `embeddinggemma-300m` | [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) | 0.3B | yes | task: … | query: / title: … | text: | Gemma | 2 |
| `embeddinggemma-2` | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) | 0.271B | yes | task: … | query: / title: … | text: (text-only path) | Apache-2.0 | 1 + 2 |
| `para-multi-minilm-l12` | [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | 0.118B | yes | plain text · 128 tokens | Apache-2.0 | 2 |
| `granite-311m-multi-r2` | [`ibm-granite/granite-embedding-311m-multilingual-r2`](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2) | 0.312B | yes | plain text · CLS pooling | Apache-2.0 | 2 |
| `granite-97m-multi-r2` | [`ibm-granite/granite-embedding-97m-multilingual-r2`](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2) | 0.097B | yes | plain text | Apache-2.0 | 2 |
| `text-embedding-3-small` | [OpenAI text-embedding-3-small (API)](https://platform.openai.com/docs/guides/embeddings) | n/a | multilingual | plain text · first 512 cl100k tokens · OpenAI Batch API | commercial API | 2 |
| `text-embedding-3-large` | [OpenAI text-embedding-3-large (API)](https://platform.openai.com/docs/guides/embeddings) | n/a | multilingual | plain text · first 512 cl100k tokens · OpenAI Batch API | commercial API | 2 |
| `gemini-embedding-2` | [google/gemini-embedding-2 (API via OpenRouter)](https://openrouter.ai/google/gemini-embedding-2) | n/a | multilingual | task: search result | query: … / title: … | text: … · first 512 cl100k tokens | commercial API | 2 |
| `gemini-embedding-001` | [google/gemini-embedding-001 (API via OpenRouter)](https://openrouter.ai/google/gemini-embedding-001) | n/a | multilingual | input_type query / document (provider pinned to Google Vertex, where document mode takes effect) · first 512 cl100k tokens | commercial API | 2 |
| `voyage-4-lite` | [mongodb/voyage-4-lite (API via OpenRouter)](https://openrouter.ai/mongodb/voyage-4-lite) | n/a | multilingual | input_type query / document · first 512 cl100k tokens | commercial API | 2 |
| `pplx-embed-v1-0.6b` | [perplexity/pplx-embed-v1-0.6b (API via OpenRouter)](https://openrouter.ai/perplexity/pplx-embed-v1-0.6b) | 0.6B | multilingual | plain text (input_type has no effect) · first 512 cl100k tokens | commercial API | 2 |

## Excluded

- **No Vietnamese support** (tested, then removed from this benchmark): [`sentence-transformers/all-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2), [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5), [`FrontiersMind/EmbeddingNandi-150M`](https://huggingface.co/FrontiersMind/EmbeddingNandi-150M), [`FrontiersMind/EmbeddingNandi-450M`](https://huggingface.co/FrontiersMind/EmbeddingNandi-450M).
- `knowledgator/EdgeCoder-31M` and `knowledgator/EdgeCoder-Multilingual-61M`: pre-trained backbones for fine-tuning, not embedding models (EdgeCoder-31M failed the sanity check; the 61M model was not run).
- `tencent/OmniEVIE-4B`: removed before any result.
