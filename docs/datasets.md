# Datasets

All datasets are loaded through [`mteb`](https://github.com/embeddings-benchmark/mteb) (v2.27) using each task's evaluation split. Queries without relevance judgements are dropped; documents are `title + " " + text` when a title exists.

## Native Vietnamese (human-written)

| Dataset | mteb task | Hugging Face source | Domain | Docs | Queries | License |
|---|---|---|---|---:|---:|---|
| Zalo AI Legal | `ZacLegalTextRetrieval` | [`GreenNode/zalo-ai-legal-text-retrieval-vn`](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn) | Legal articles | 61,425 | 818 | MIT |
| TVPL | `TVPLRetrieval` | [`GreenNode/TVPL-Retrieval-VN`](https://huggingface.co/datasets/GreenNode/TVPL-Retrieval-VN) | Legal Q&A (thuvienphapluat) | 10,576 | 9,985 | CC-BY-SA-4.0 |
| Table-Markdown | `GreenNodeTableMarkdownRetrieval` | [`GreenNode/GreenNode-Table-Markdown-Retrieval-VN`](https://huggingface.co/datasets/GreenNode/GreenNode-Table-Markdown-Retrieval-VN) | Tables (finance, encyclopedic) in Markdown | 44,678 | 35,791 | MIT |
| WebFAQ (vie) | `WebFAQRetrieval` | [`mteb/WebFAQRetrieval`](https://huggingface.co/datasets/mteb/WebFAQRetrieval) | Web FAQ | 123,972 | 10,000 | CC-BY-4.0 |
| UIT-ViQuAD 2.0 | `VieQuADRetrieval` | [`taidng/UIT-ViQuAD2.0`](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) | Wikipedia QA | 2,490 | 2,048 | MIT |
| MLQA (vie-vie) | `MLQARetrieval` | [`mteb/MLQARetrieval`](https://huggingface.co/datasets/mteb/MLQARetrieval) | Wikipedia QA | 451 | 511 | CC-BY-SA-3.0 |
| XQuAD (vi) | `XQuADRetrieval` | [`mteb/XQuADRetrieval`](https://huggingface.co/datasets/mteb/XQuADRetrieval) | Wikipedia QA | 240 | 1,182 | CC-BY-SA-4.0 |
| Belebele (vie) | `BelebeleRetrieval` | [`mteb/belebele`](https://huggingface.co/datasets/mteb/belebele) | Reading comprehension | 488 | 900 | CC-BY-SA-4.0 |
| PublicHealthQA (vi) | `PublicHealthQA` | [`xhluca/publichealth-qa`](https://huggingface.co/datasets/xhluca/publichealth-qa) | Public health FAQ | 77 | 77 | CC-BY-NC-SA-3.0 |

The **native-4** average used on the leaderboard covers the four large sets (Zalo Legal, TVPL, Table-Markdown, WebFAQ). The five smaller sets (mostly Wikipedia QA) are reported per dataset and in the "all 9" average; most multilingual models are near the ceiling on them.

## Machine-translated Vietnamese (VN-MTEB)

VN-MTEB (GreenNode, EACL 2026 Findings) translates English MTEB tasks with LLMs. Useful for continuity with English benchmarks, but it carries translation artifacts, and models that have seen the English originals can look better than they are. Queries are the VN-MTEB subset, whose relevance labels are identical to the English originals.

| Dataset | mteb task | Hugging Face source | Domain | Docs | Queries | License |
|---|---|---|---|---:|---:|---|
| SciFact-VN | `SciFact-VN` | [`GreenNode/scifact-vn`](https://huggingface.co/datasets/GreenNode/scifact-vn) | Scientific claims | 5,183 | 134 | CC-BY-SA-4.0 |
| NFCorpus-VN | `NFCorpus-VN` | [`GreenNode/nfcorpus-vn`](https://huggingface.co/datasets/GreenNode/nfcorpus-vn) | Medical | 3,618 | 166 | CC-BY-SA-4.0 |
| ArguAna-VN | `ArguAna-VN` | [`GreenNode/arguana-vn`](https://huggingface.co/datasets/GreenNode/arguana-vn) | Counter-arguments | 8,674 | 1,295 | CC-BY-SA-4.0 |
| FiQA-VN | `FiQA2018-VN` | [`GreenNode/fiqa-vn`](https://huggingface.co/datasets/GreenNode/fiqa-vn) | Finance Q&A | 57,638 | 384 | CC-BY-SA-4.0 |
| TREC-COVID-VN | `TRECCOVID-VN` | [`GreenNode/trec-covid-vn`](https://huggingface.co/datasets/GreenNode/trec-covid-vn) | Biomedical (3 models only) | 171,332 | 44 | CC-BY-SA-4.0 |

## English (Qwen3-Embedding-4B, BGE-M3 and EmbeddingGemma 2 only)

| Dataset | Hugging Face source | Docs | Queries | License |
|---|---|---:|---:|---|
| SciFact | [`mteb/scifact`](https://huggingface.co/datasets/mteb/scifact) | 5,183 | 300 | CC-BY-NC-4.0 |
| NFCorpus | [`mteb/nfcorpus`](https://huggingface.co/datasets/mteb/nfcorpus) | 3,633 | 323 | not specified |
| ArguAna | [`mteb/arguana`](https://huggingface.co/datasets/mteb/arguana) | 8,674 | 1,406 | CC-BY-SA-4.0 |
| FiQA-2018 | [`mteb/fiqa`](https://huggingface.co/datasets/mteb/fiqa) | 57,638 | 648 | not specified |
| TREC-COVID | [`mteb/trec-covid`](https://huggingface.co/datasets/mteb/trec-covid) | 171,332 | 50 | not specified |

Dataset licenses are those listed in the mteb task metadata; check each source before reusing the data.
