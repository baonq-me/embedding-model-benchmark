"""Reranker recipes (one per local reranker key). Every recipe follows its model card; nothing is tuned on scores.

Common rules (SPEC.md): bf16 weights, at most 512 tokens per query + document pair, scores returned as fp32.
Interface: rr = load(key, device) ->
    rr.score(pairs)            pointwise models: list of (query, doc) -> np.float32 [n]   (one batch; caller batches)
    rr.score_list(query, docs) listwise models (rr.listwise = True): np.float32 [len(docs)]
    rr.stats                   {"pairs", "tokens", "truncated"} accumulated over calls ("truncated" = pair hit the limit)
Higher score = more relevant. Scores of one reranker are comparable across queries only as far as the card says;
the benchmark only sorts within a query.

Input formats (from the cards, checked 2026-12-06):
- seqcls            tokenizer(pairs, truncation=True, max_length=512) -> logits            (bge-reranker-v2-m3,
                    AITeamVN/Vietnamese_Reranker, gte-multilingual-reranker-base, mmarco-mMiniLMv2, jina-reranker-v2:
                    its compute_score() is the same call followed by a sigmoid, which doesn't change the order)
- qwen              Qwen3-Reranker card: system prompt + "<Instruct>: ..\n<Query>: ..\n<Document>: ..", left padding,
                    P(yes) from the yes / no logits at the last position; default instruction of the card
- qwen-vl           the repo's scripts/qwen3_vl_reranker.py (text path), default instruction of the script
- bge-gemma         card's get_inputs(): "A: {query}" \n "B: {passage}" \n prompt, 'Yes' logit at the last position
- bge-layerwise     same inputs, model(cutoff_layers=[28]) (the card's example layer)
- bge-lightweight   card's code: cutoff_layers=[28], compress_ratio=2, compress_layer=[24, 40]
- jina-list         model.rerank(query, documents): listwise; the model's own code splits a long candidate list into
                    blocks (<= 125 documents or one context window), embeds query + documents per block and scores every
                    document against one block-weighted query embedding, so scores of all blocks share one scale.
                    Documents are cut to 512 tokens (query included) before the call. NOTE: a listwise score depends on
                    the other candidates in the list (here: the union of all first stages).
- jina-m0           model.compute_score(pairs, max_length=512, doc_type="text")
- nemo              Nemotron-3.5-Rerank card, Transformers path: processor chat template with roles query / document,
                    AutoModelForSequenceClassification logit. Batched: the template is rendered to text, the document
                    is cut so the pair fits 512 tokens, then tokenized with padding (checked equal to the card's
                    one-pair path in the smoke test)
- llama-nemo        card: "question:{q} \n \n passage:{p}", left padding, max_length 512, logit
"""
import os, sys, json, importlib.util
from pathlib import Path
import numpy as np, torch

ML = 512
BF16 = torch.bfloat16
HERE = Path(__file__).resolve().parent

# key: (repo, kind, env, batch on a — card, batch on a — card)
REG = {
    "nemo-rr-8b":        ("nvidia/Nemotron-3.5-Rerank-8B-BF16", "nemo", "main", 64, 16),
    "nemo-rr-1b":        ("nvidia/Nemotron-3.5-Rerank-1B-BF16", "nemo", "main", 128, 64),
    "qwen3-rr-8b":       ("Qwen/Qwen3-Reranker-8B", "qwen", "main", 64, 16),
    "qwen3-rr-4b":       ("Qwen/Qwen3-Reranker-4B", "qwen", "main", 96, 32),
    "qwen3-rr-0.6b":     ("Qwen/Qwen3-Reranker-0.6B", "qwen", "main", 256, 128),
    "qwen3-vl-rr-8b":    ("Qwen/Qwen3-VL-Reranker-8B", "qwen-vl", "main", 64, 16),
    "qwen3-vl-rr-2b":    ("Qwen/Qwen3-VL-Reranker-2B", "qwen-vl", "main", 128, 48),
    "bge-gemma2-lw":     ("BAAI/bge-reranker-v2.5-gemma2-lightweight", "bge-lightweight", "tf4", 48, 12),
    "bge-minicpm-lw":    ("BAAI/bge-reranker-v2-minicpm-layerwise", "bge-layerwise", "tf4", 96, 48),
    "bge-v2-gemma":      ("BAAI/bge-reranker-v2-gemma", "bge-gemma", "main", 96, 48),
    "bge-v2-m3":         ("BAAI/bge-reranker-v2-m3", "seqcls", "main", 256, 128),
    "aiteamvn-rr":       ("AITeamVN/Vietnamese_Reranker", "seqcls", "main", 256, 128),
    "gte-ml-rr-base":    ("Alibaba-NLP/gte-multilingual-reranker-base", "seqcls", "main", 256, 128),
    "mmarco-minilm-l12": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "seqcls", "main", 512, 256),
    "jina-rr-v2-ml":     ("jinaai/jina-reranker-v2-base-multilingual", "seqcls", "main", 256, 128),
    "jina-rr-v3":        ("jinaai/jina-reranker-v3", "jina-list", "main", 1, 1),
    "jina-rr-v3.5":      ("jinaai/jina-reranker-v3.5", "jina-list", "main", 1, 1),
    "jina-rr-m0":        ("jinaai/jina-reranker-m0", "jina-m0", "main", 96, 32),
    "llama-nemo-rr-1b":  ("nvidia/llama-nemotron-rerank-1b-v2", "llama-nemo", "main", 128, 64),
}
if (HERE / "zoo_env.json").exists():  # per-key env overrides found by the smoke tests: {key: env}
    for _k, _e in json.load(open(HERE / "zoo_env.json")).items():
        REG[_k] = (REG[_k][0], REG[_k][1], _e) + REG[_k][3:]


def revision(key):
    return json.load(open(HERE / "revisions.json"))[key]["sha"]


def local_path(key):
    """Snapshot directory of the pinned revision in the local HF cache (downloads skip onnx / image files, so the hub's
    own completeness check is not used)."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    p = os.path.join(hub, "models--" + REG[key][0].replace("/", "--"), "snapshots", revision(key))
    if not os.path.isdir(p):
        raise FileNotFoundError(f"{key}: no snapshot at {p}")
    return p


def batch_size(key, dev=0):
    big = torch.cuda.get_device_properties(dev).total_memory > 60 * 2**30
    return int(REG[key][3 if big else 4] * float(os.environ.get("RR_BS_SCALE", 1)))


class Base:
    listwise = False

    def __init__(self, key, device):
        self.key, self.dev, self.path = key, device, local_path(key)
        self.stats = {"pairs": 0, "tokens": 0, "truncated": 0}
        self.build()

    def note(self, lengths, limit=ML):
        lengths = [int(x) for x in lengths]
        self.stats["pairs"] += len(lengths); self.stats["tokens"] += sum(lengths)
        self.stats["truncated"] += sum(x >= limit for x in lengths)

    @staticmethod
    def out(t):
        return t.detach().float().view(-1).cpu().numpy().astype(np.float32)


def cut_doc(tok, doc, budget):
    """Cut doc so it has at most `budget` tokens (by character offset of token budget + 1). Returns (text, was_cut)."""
    if budget <= 0:
        return "", True
    if len(doc) <= budget:  # every tokenizer here yields <= 1 token per character
        return doc, False
    off = tok(doc, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=budget + 1)["offset_mapping"]
    if len(off) <= budget:
        return doc, False
    return doc[: off[budget][0]], True


def fp32_head(m):
    """Run the final scoring layer in fp32 on the bf16 features, so bf16's 8-bit mantissa doesn't tie close documents
    (same idea as the exact fp32 search of the embedding benchmark). Returns the name of the head, or None (scores then
    come out of the model in bf16 and are only cast)."""
    for name in ("classifier", "score"):
        h = getattr(m, name, None)
        if isinstance(h, torch.nn.Module) and len(list(h.parameters())) > 0:
            h.float()
            h.register_forward_pre_hook(lambda mod, a, k: (tuple(x.float() if torch.is_tensor(x) else x for x in a),
                                                           {n: (v.float() if torch.is_tensor(v) else v) for n, v in k.items()}), with_kwargs=True)
            return name
    return None


def last_pool(logits, mask):
    """Value at the last real token of every row, for left or right padding."""
    if bool(mask[:, -1].all()):
        return logits[:, -1]
    idx = mask.sum(1) - 1
    return logits[torch.arange(logits.shape[0], device=logits.device), idx]


# ------------------------------------------------------------------------------------------------ cross-encoders
class SeqCls(Base):
    def build(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.m = AutoModelForSequenceClassification.from_pretrained(self.path, trust_remote_code=True, torch_dtype=BF16).to(self.dev).eval()
        self.head = fp32_head(self.m)

    @torch.inference_mode()
    def score(self, pairs):
        x = self.tok([list(p) for p in pairs], padding=True, truncation=True, return_tensors="pt", max_length=ML).to(self.dev)
        self.note(x["attention_mask"].sum(1).tolist())
        return self.out(self.m(**x, return_dict=True).logits)


class LlamaNemo(Base):
    def build(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForSequenceClassification.from_pretrained(self.path, trust_remote_code=True, torch_dtype=BF16).eval()
        if self.m.config.pad_token_id is None:
            self.m.config.pad_token_id = self.tok.eos_token_id
        self.m.to(self.dev)
        self.head = fp32_head(self.m)

    @torch.inference_mode()
    def score(self, pairs):
        x = self.tok([f"question:{q} \n \n passage:{p}" for q, p in pairs], padding=True, truncation=True, return_tensors="pt", max_length=ML).to(self.dev)
        self.note(x["attention_mask"].sum(1).tolist())
        return self.out(self.m(**x).logits)


# ------------------------------------------------------------------------------------------------ Qwen3-Reranker
class Qwen(Base):
    TASK = "Given a web search query, retrieve relevant passages that answer the query"
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
              "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def build(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.path, padding_side="left")
        self.m = AutoModelForCausalLM.from_pretrained(self.path, torch_dtype=BF16).to(self.dev).eval()
        self.no, self.yes = self.tok.convert_tokens_to_ids("no"), self.tok.convert_tokens_to_ids("yes")
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        W = self.m.lm_head.weight
        self.w = (W[self.yes].float() - W[self.no].float())
        assert getattr(self.m.lm_head, "bias", None) is None

    @torch.inference_mode()
    def score(self, pairs):
        texts = [f"<Instruct>: {self.TASK}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
        room = ML - len(self.pre) - len(self.suf)
        x = self.tok(texts, padding=False, truncation="longest_first", return_attention_mask=False, max_length=room)
        self.note([len(e) + len(self.pre) + len(self.suf) for e in x["input_ids"]])
        x["input_ids"] = [self.pre + e + self.suf for e in x["input_ids"]]
        x = self.tok.pad(x, padding=True, return_tensors="pt").to(self.dev)
        # card: P(yes) = softmax over the (no, yes) logits at the last position. Returned here as the log-odds
        # logit(yes) - logit(no): the same order, without P(yes) saturating at 1.0; the two lm_head rows are applied
        # in fp32 to the bf16 hidden state.
        h = self.m.model(**x).last_hidden_state[:, -1].float()
        return self.out(h @ self.w)


class QwenVL(Base):
    """Text path of the repo's own scripts/qwen3_vl_reranker.py (class Qwen3VLReranker), max_length 512."""

    def build(self):
        spec = importlib.util.spec_from_file_location("qwen3_vl_reranker", os.path.join(self.path, "scripts", "qwen3_vl_reranker.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        self.r = mod.Qwen3VLReranker(model_name_or_path=self.path, max_length=ML, torch_dtype=BF16)
        self.r.model.to(self.dev); self.r.device = self.dev
        self.lin = self.r.score_linear.float().to(self.dev)

    @torch.inference_mode()
    def score(self, pairs):
        r = self.r
        msgs = [r.format_mm_instruction(q, None, None, d, None, None, instruction=r.default_instruction) for q, d in pairs]
        x = r.tokenize(msgs)
        x = {k: x[k].to(self.dev) for k in ("input_ids", "attention_mask")}  # text only: no pixel inputs
        self.note(x["attention_mask"].sum(1).tolist(), ML)
        # script: sigmoid(score_linear(h)); returned before the sigmoid (same order, no saturation), linear layer in fp32
        h = r.model(**x).last_hidden_state[:, -1].float()
        return self.out(self.lin(h))


# ------------------------------------------------------------------------------------------------ BGE LLM rerankers
class BgeGemma(Base):
    PROMPT = "Given a query A and a passage B, determine whether the passage contains an answer to the query by providing a prediction of either 'Yes' or 'No'."
    REMOTE = False

    def build(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=self.REMOTE)
        self.m = AutoModelForCausalLM.from_pretrained(self.path, trust_remote_code=self.REMOTE, torch_dtype=BF16).to(self.dev).eval()
        self.yes = self.tok("Yes", add_special_tokens=False)["input_ids"][0]
        self.p_ids = self.tok(self.PROMPT, return_tensors=None, add_special_tokens=False)["input_ids"]
        self.s_ids = self.tok("\n", return_tensors=None, add_special_tokens=False)["input_ids"]

    def inputs(self, pairs):
        tok, items, ql, pl = self.tok, [], [], []
        for q, p in pairs:
            qi = tok(f"A: {q}", return_tensors=None, add_special_tokens=False, max_length=ML * 3 // 4, truncation=True)["input_ids"]
            pi = tok(f"B: {p}", return_tensors=None, add_special_tokens=False, max_length=ML, truncation=True)["input_ids"]
            # card: tokenizer.prepare_for_model(first, second, truncation="only_second", max_length) = first + second cut to fit
            # (written out because prepare_for_model no longer exists in transformers 5)
            first = [tok.bos_token_id] + qi; second = (self.s_ids + pi)[: max(0, ML - len(first))]
            n = len(first) + len(second)
            ids = first + second + self.s_ids + self.p_ids
            it = {"input_ids": ids, "attention_mask": [1] * len(ids)}
            items.append(it); ql.append(len([tok.bos_token_id] + qi + self.s_ids)); pl.append(len(self.s_ids + self.p_ids))
            self.note([n])
        x = tok.pad(items, padding=True, max_length=ML + len(self.s_ids) + len(self.p_ids), pad_to_multiple_of=8, return_tensors="pt")
        return x.to(self.dev), ql, pl

    @torch.inference_mode()
    def score(self, pairs):
        x, _, _ = self.inputs(pairs)
        # card: logits[:, -1, yes]; computed as fp32 lm_head row on the bf16 last hidden state (same value, finer steps)
        h = last_pool(self.m.model(**x).last_hidden_state, x["attention_mask"]).float()
        return self.out(h @ self.m.lm_head.weight[self.yes].float())


class BgeLayerwise(BgeGemma):
    REMOTE = True

    @torch.inference_mode()
    def score(self, pairs):
        x, _, _ = self.inputs(pairs)
        o = self.m(**x, return_dict=True, cutoff_layers=[28])
        return self.out(last_pool(o[0][0], x["attention_mask"]))  # card: [s[:, -1].view(-1) for s in all_scores[0]], one layer


class BgeLightweight(Base):
    """Card's FlagEmbedding path: LightWeightFlagLLMReranker(...).compute_score(pairs, cutoff_layers=[28], compress_ratio=2,
    compress_layer=[24, 40]) (the card's example values), bf16, max_length 512. The repo's own model code does not import
    under current transformers, so this needs the FlagEmbedding copy of the model class (transformers 4.47 env)."""

    def build(self):
        from FlagEmbedding import LightWeightFlagLLMReranker
        self.r = LightWeightFlagLLMReranker(self.path, use_bf16=True, trust_remote_code=True, devices=self.dev, cutoff_layers=[28],
                                            compress_layers=[24, 40], compress_ratio=2, max_length=ML, normalize=False)
        self.tok = self.r.tokenizer
        # FlagEmbedding moves the weights to the GPU on the first call: do it now, so "weights loaded, idle" memory is real
        self.r.compute_score([["a", "b"]], batch_size=1, max_length=ML, cutoff_layers=[28], compress_ratio=2, compress_layers=[24, 40], normalize=False)
        torch.cuda.empty_cache()

    def score(self, pairs):
        nq = self.tok(["A: " + q for q, _ in pairs], add_special_tokens=False)["input_ids"]
        nd = self.tok(["B: " + d for _, d in pairs], add_special_tokens=False, truncation=True, max_length=ML)["input_ids"]
        self.note([min(ML, 2 + min(len(a), ML * 3 // 4) + len(b)) for a, b in zip(nq, nd)])
        s = self.r.compute_score([list(p) for p in pairs], batch_size=len(pairs), max_length=ML, cutoff_layers=[28], compress_ratio=2,
                                 compress_layers=[24, 40], normalize=False)
        return np.asarray(s, np.float32).reshape(-1)


# ------------------------------------------------------------------------------------------------ jina
JINA_FLASH = {"jina-rr-v3.5"}


class JinaList(Base):
    listwise = True

    def build(self):
        from transformers import AutoModel, AutoTokenizer
        # jina-reranker-v3.5 packs up to a full context window of documents into one pass; the default attention path
        # then needs more than — on long documents. The flash-attention path is the same computation without the
        # full token-by-token matrix (checked: scores differ by rounding noise only, see attn_test/).
        kw = {"attn_implementation": "flash_attention_2"} if self.key in JINA_FLASH else {}
        self.m = AutoModel.from_pretrained(self.path, dtype=BF16, trust_remote_code=True, **kw).to(self.dev).eval()
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)

    @torch.inference_mode()
    def score_list(self, query, docs):
        nq = len(self.tok(query, add_special_tokens=False)["input_ids"])
        cut, lens = [], []
        for d in docs:
            t, c = cut_doc(self.tok, d, ML - min(nq, ML // 2))
            cut.append(t if t else " "); lens.append(ML if c else nq + len(self.tok(t, add_special_tokens=False)["input_ids"]))
        self.note(lens)
        res = self.m.rerank(query, cut)
        s = np.zeros(len(docs), np.float32)
        for r in res:
            s[int(r["index"])] = float(r["relevance_score"])
        return s


class JinaM0(Base):
    def build(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(self.path, torch_dtype=BF16, trust_remote_code=True).to(self.dev).eval()
        self.tok = None

    @torch.inference_mode()
    def score(self, pairs):
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        # compute_score() cuts query and document separately (max_query_length, max_doc_length). To keep each pair within
        # 512 tokens whatever else is in the batch, the document is cut here (512 - query tokens, query capped at 256)
        # and compute_score gets limits it will not hit.
        cut, lens = [], []
        for q, d in pairs:
            nq = min(len(self.tok(q, add_special_tokens=False)["input_ids"]), ML // 2)
            t, c = cut_doc(self.tok, d, ML - nq)
            cut.append([q, t if t else " "]); lens.append(ML if c else nq + len(self.tok(t, add_special_tokens=False)["input_ids"]))
        self.note(lens)
        s = self.m.compute_score(cut, batch_size=len(cut), max_length=1024, max_query_length=ML // 2, max_doc_length=1024 - ML // 2,
                                 doc_type="text", normalize_scores=False, show_progress=False)
        return np.asarray(s, np.float32).reshape(-1)


# ------------------------------------------------------------------------------------------------ Nemotron-3.5-Rerank
class Nemo(Base):
    def build(self):
        from transformers import AutoModelForSequenceClassification, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(self.path)
        self.tok = self.proc.tokenizer
        kw = {}
        if os.environ.get("RR_FLASH", "1") == "1":
            kw["attn_implementation"] = "flash_attention_2"
        try:
            self.m = AutoModelForSequenceClassification.from_pretrained(self.path, trust_remote_code=True, dtype=BF16, device_map={"": self.dev}, **kw).eval()
        except Exception as e:  # no FlashAttention 2 kernel on this host: default attention (same maths)
            print("nemo: flash_attention_2 unavailable, default attention:", repr(e)[:200], flush=True)
            self.m = AutoModelForSequenceClassification.from_pretrained(self.path, trust_remote_code=True, dtype=BF16, device_map={"": self.dev}).eval()
        self.head = fp32_head(self.m)
        self.over = len(self.card_ids("", ""))

    def msg(self, q, d):
        return [{"role": "query", "content": [{"type": "text", "text": q}]}, {"role": "document", "content": [{"type": "text", "text": d}]}]

    def card_ids(self, q, d):
        return self.proc.apply_chat_template(self.msg(q, d), tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")["input_ids"][0].tolist()

    def render(self, q, d):
        return self.proc.apply_chat_template(self.msg(q, d), tokenize=False, add_generation_prompt=False)

    @torch.inference_mode()
    def score(self, pairs):
        texts, cuts = [], []
        for q, d in pairs:
            q, _ = cut_doc(self.tok, q, ML // 2)  # same rule as the other recipes: query capped at 256 tokens (ArguAna queries are longer)
            nq = len(self.tok(q, add_special_tokens=False)["input_ids"])
            d2, c = cut_doc(self.tok, d, ML - self.over - min(nq, ML // 2) - 2)
            texts.append(self.render(q, d2)); cuts.append(c)
        x = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.dev)
        n = x["attention_mask"].sum(1).tolist()
        assert max(n) <= ML + 8, max(n)
        self.stats["pairs"] += len(n); self.stats["tokens"] += int(sum(n)); self.stats["truncated"] += sum(cuts)
        return self.out(self.m(**x).logits)

    @torch.inference_mode()
    def score_card(self, q, d):
        x = self.proc.apply_chat_template(self.msg(q, d), tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt").to(self.dev)
        return float(self.m(**x).logits.squeeze().float())


KINDS = {"seqcls": SeqCls, "qwen": Qwen, "qwen-vl": QwenVL, "bge-gemma": BgeGemma, "bge-layerwise": BgeLayerwise,
         "bge-lightweight": BgeLightweight, "jina-list": JinaList, "jina-m0": JinaM0, "nemo": Nemo, "llama-nemo": LlamaNemo}


def load(key, device="cuda:0"):
    return KINDS[REG[key][1]](key, device)
