"""Per-model encoder wrappers: prompts, pooling, precision handled explicitly."""
import numpy as np, torch
from huggingface_hub import snapshot_download

EG2 = "google/embeddinggemma-2"
QWEN = "Qwen/Qwen3-Embedding-4B"
BGE = "BAAI/bge-m3"

# Qwen3: query-only instruction (English, also for VI tasks, as recommended by Qwen)
QWEN_INST = {
    "SciFact": "Given a scientific claim, retrieve documents that support or refute the claim",
    "NFCorpus": "Given a question, retrieve relevant documents that best answer the question",
    "ArguAna": "Given a claim, find documents that refute the claim",
    "FiQA2018": "Given a financial question, retrieve user replies that best answer the question",
    "TRECCOVID": "Given a query on COVID-19, retrieve documents that answer the query",
    "ZacLegalTextRetrieval": "Given a legal question, retrieve relevant legal articles that answer the question",
}
# EmbeddingGemma 2: task prefix per model-card use-case table
EG2_TASK = {
    "SciFact": "fact checking",
    "FiQA2018": "question answering",
    "ZacLegalTextRetrieval": "question answering",
}


def base_task(task):
    return task[:-3] if task.endswith("-VN") else task


def doc_plain(d):
    t = (d.get("title") or "").strip()
    return (t + " " + d["text"]).strip() if t else d["text"]


class STEncoder:
    """sentence-transformers backed (EmbeddingGemma 2, Qwen3-Embedding-4B)."""

    def __init__(self, kind, dtype="fp32", max_len=512, batch_size=32):
        from sentence_transformers import SentenceTransformer
        self.kind, self.dtype_name, self.max_len, self.bs = kind, dtype, max_len, batch_size
        dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        mk = {"torch_dtype": dt, "attn_implementation": "sdpa"}
        if kind == "eg2":
            self.m = SentenceTransformer(EG2, device="cuda", model_kwargs=mk,
                                         config_kwargs={"vision_config": None, "audio_config": None})
        else:
            self.m = SentenceTransformer(QWEN, device="cuda", model_kwargs=mk,
                                         tokenizer_kwargs={"padding_side": "left"})
            assert self.m.tokenizer.padding_side == "left", "Qwen3 needs left padding"
        self.m.max_seq_length = max_len
        self.tok = self.m.tokenizer
        self.name = f"{kind}-{dtype}-L{max_len}"

    def query_prefix(self, task):
        bt = base_task(task)
        if self.kind == "eg2":
            return f"task: {EG2_TASK.get(bt, 'search result')} | query: "
        return f"Instruct: {QWEN_INST.get(bt, 'Given a web search query, retrieve relevant passages that answer the query')}\nQuery:"

    def doc_text(self, d):
        if self.kind == "eg2":
            t = (d.get("title") or "").strip() or "none"
            return f"title: {t} | text: {d['text']}"
        return doc_plain(d)

    def encode_texts(self, texts, batch_size=None):
        return self.m.encode(texts, batch_size=batch_size or self.bs, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def encode_queries(self, texts, task):
        p = self.query_prefix(task)
        return self.encode_texts([p + t for t in texts])

    def encode_docs(self, docs, **kw):
        return {"dense": self.encode_texts([self.doc_text(d) for d in docs])}


class BGEM3Encoder:
    """BGE-M3 dense (CLS) + sparse (relu(linear)) + ColBERT heads, reimplemented from
    FlagEmbedding's BGEM3 inference (FlagEmbedding is incompatible with transformers 5)."""

    def __init__(self, dtype="fp16", max_len=512, batch_size=64):
        from transformers import AutoModel, AutoTokenizer
        path = snapshot_download(BGE)
        dt = {"fp32": torch.float32, "fp16": torch.float16}[dtype]
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, torch_dtype=dt, attn_implementation="sdpa").cuda().eval()
        self.colbert = torch.nn.Linear(1024, 1024)
        self.colbert.load_state_dict(torch.load(f"{path}/colbert_linear.pt", map_location="cpu"))
        self.sparse = torch.nn.Linear(1024, 1)
        self.sparse.load_state_dict(torch.load(f"{path}/sparse_linear.pt", map_location="cpu"))
        self.colbert = self.colbert.to("cuda", dt).eval()
        self.sparse = self.sparse.to("cuda", dt).eval()
        self.unused = {self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id, self.tok.unk_token_id}
        self.max_len, self.bs, self.dtype_name = max_len, batch_size, dtype
        self.name = f"bgem3-{dtype}-L{max_len}"

    @torch.inference_mode()
    def _encode(self, texts, want_sparse=True, want_colbert=False, batch_size=None):
        bs = batch_size or self.bs
        order = np.argsort([-len(t) for t in texts])
        dense = np.zeros((len(texts), 1024), np.float32)
        sparse = [None] * len(texts)
        colb = [None] * len(texts)
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = self.tok([texts[j] for j in idx], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt").to("cuda")
            h = self.model(**enc).last_hidden_state
            d = torch.nn.functional.normalize(h[:, 0].float(), dim=-1)
            dense[idx] = d.cpu().numpy()
            if want_sparse:
                w = torch.relu(self.sparse(h)).squeeze(-1).float().cpu().numpy()
                ids = enc["input_ids"].cpu().numpy()
                for r, j in enumerate(idx):
                    sw = {}
                    for t, v in zip(ids[r], w[r]):
                        if t in self.unused or v <= 0:
                            continue
                        if v > sw.get(t, 0):
                            sw[int(t)] = float(v)
                    sparse[j] = sw
            if want_colbert:
                c = self.colbert(h[:, 1:]) * enc["attention_mask"][:, 1:, None]
                c = torch.nn.functional.normalize(c.float(), dim=-1)
                lens = enc["attention_mask"][:, 1:].sum(1).tolist()
                for r, j in enumerate(idx):
                    colb[j] = c[r, :lens[r]].half().cpu().numpy()
        return dense, sparse, colb

    def encode_texts(self, texts, batch_size=None):
        return self._encode(texts, want_sparse=False, batch_size=batch_size)[0]

    def encode_queries(self, texts, task, colbert=False):
        d, s, c = self._encode(texts, True, colbert)
        return d, s, c

    def encode_docs(self, docs, colbert=False):
        d, s, c = self._encode([doc_plain(x) for x in docs], True, colbert)
        return {"dense": d, "sparse": s, "colbert": c}


def load(spec):
    """spec: 'eg2-fp32', 'eg2-fp16', 'qwen-fp16', 'qwen-fp16-L2048', 'bgem3-fp16'"""
    parts = spec.split("-")
    kind, dtype = parts[0], parts[1]
    max_len = int(parts[2][1:]) if len(parts) > 2 else 512
    if kind == "bgem3":
        return BGEM3Encoder(dtype, max_len)
    bs = {"eg2": 32, "qwen": 16}[kind]
    if max_len > 1024:
        bs = max(2, bs * 512 // max_len)
    return STEncoder(kind, dtype, max_len, bs)
