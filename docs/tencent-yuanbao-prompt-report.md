# Report to the authors: prompt layout of Tencent-Yuanbao-Reranker-v1.5

- **Models:** [tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B) (revision `2eea5fed`) and [tencent/Tencent-Yuanbao-Reranker-v1.5-2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B) (revision `424f9685`).
- **Summary:** on Vietnamese retrieval, both checkpoints rank clearly better with the Qwen3-Reranker prompt layout than with the layout printed on their model card. The card says the opposite, so the card prompt may not be the one the checkpoints were trained with.
- **Status:** an observation from this benchmark, offered for the authors to confirm or correct. The benchmark keeps ranking both models with the card layout.

## What the card says

- The user turn is `: {instruction}\n: {query}\n: {document}`: three fields with a bare colon prefix and no field names.
- The assistant turn ends with four newlines, and the yes / no logits are read at the last position.
- The card warns that the Qwen3 layout (`<think>\n\n</think>\n\n`) "silently changes the token sequence and therefore the score".
- The authors' code (`src/yuanbao_reranker/prompts.py` in the GitHub repository) and its unit test use the same layout as the card.

## What we ran

| | Card layout | Tagged layout |
|---|---|---|
| User turn | `: {instruction}\n: {query}\n: {document}` | `<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}` |
| After `<\|im_start\|>assistant\n` | four newlines | `<think>\n\n</think>\n\n` |

- Everything else is identical: system prompt, default instruction, token ids (yes = 9693, no = 2152), score = logit(yes) − logit(no), left padding, bf16, 512 tokens per pair.
- Our card-layout implementation reproduces the card's example scores: 0.9940 against 0.9936 (0.4B) and 0.9902 against 0.9908 (2B).
- Data: 13 Vietnamese retrieval datasets, 3,370 queries, 519,685 query–document pairs per model and layout. Each query's top 50 candidates from 8 first-stage retrievers are reranked; figures are the mean over the 8 retrievers.
- Code: both layouts are in [code/rerank/rr_zoo.py](../code/rerank/rr_zoo.py) (classes `TYuanbao` and `TYuanbaoTag`).

## Results

nDCG@10 × 100, reranking depth 50.

| Dataset | No reranker | 0.4B card | 0.4B tagged | 2B card | 2B tagged |
|---|---:|---:|---:|---:|---:|
| **4 native datasets** | 71.8 | 58.4 | 74.2 | 75.9 | 77.4 |
| **All 13 datasets** | 68.9 | 62.1 | 70.3 | 70.5 | 73.3 |
| ZacLegalTextRetrieval | 74.2 | 41.4 | 71.7 | 74.7 | 75.6 |
| TVPLRetrieval | 81.1 | 65.6 | 82.2 | 84.6 | 86.5 |
| GreenNodeTableMarkdownRetrieval | 49.1 | 51.7 | 58.6 | 58.2 | 59.4 |
| WebFAQRetrieval | 82.9 | 75.0 | 84.3 | 86.2 | 88.2 |
| VieQuADRetrieval | 59.0 | 60.8 | 66.9 | 69.8 | 71.3 |
| MLQARetrieval | 84.8 | 86.8 | 90.0 | 90.7 | 91.6 |
| XQuADRetrieval | 97.1 | 97.1 | 98.4 | 98.8 | 99.2 |
| BelebeleRetrieval | 93.9 | 95.5 | 96.5 | 96.2 | 96.5 |
| PublicHealthQA | 82.1 | 70.8 | 77.4 | 82.9 | 84.8 |
| SciFact-VN | 67.7 | 66.3 | 71.1 | 72.9 | 74.0 |
| NFCorpus-VN | 33.4 | 29.5 | 33.6 | 33.5 | 35.7 |
| ArguAna-VN | 52.5 | 35.7 | 47.0 | 28.4 | 48.2 |
| FiQA2018-VN | 38.0 | 31.7 | 35.9 | 39.0 | 41.6 |

- The tagged layout is better on all 13 datasets for both models.
- **0.4B:** with the card layout it ranks more than 1 point below no reranking on 8 of 13 datasets (for example ZacLegalTextRetrieval 41.4 against 74.2); with the tagged layout the 4-dataset mean rises from 58.4 to 74.2.
- **2B:** the gap is smaller (75.9 to 77.4), and largest on ArguAna-VN (28.4 to 48.2).
- Per-dataset file: [results/rerank/prompt_check.csv](../results/rerank/prompt_check.csv).

## A possible cause

- The earlier Yuanbao-Reranker cards use `<Instruct>:` / `<Query>:` / `<Document>:` fields. Removing the three angle-bracket tags from that layout gives exactly the bare-colon user turn printed on the v1.5 cards.
- This would fit the tags being lost at some step, for example by markup stripping, before the layout reached the card and `prompts.py`. We cannot verify this from outside.
- A small check on the 0.4B (30 queries of one dataset, indicative only) suggests the ending of the assistant turn matters more than the field tags: nDCG@10 was 62.8 with the card layout, 66.0 with tags + four newlines, 79.5 with bare colons + think block and 85.4 with tags + think block.

## Questions for the authors

- Which exact token sequence were the released v1.5 checkpoints trained and evaluated with?
- Is the bare-colon user turn intended, or were field tags removed by mistake?
- Were the released weights trained with the four-newline cue as a generated target, or with the think block as part of the prompt?
- Can the card's benchmark figures be reproduced from the released checkpoints with the card's own prompt?

## Limits of this observation

- Vietnamese data only; we did not test English or Chinese.
- We only used the default instruction.
- We have not reproduced the card's own benchmark table.
