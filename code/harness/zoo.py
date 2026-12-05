"""Model recipes for the GPU run (bf16; each model's own input format; max_len = min(model default, 512))."""
import os
import numpy as np, torch
try:
    from sentence_transformers import SentenceTransformer
except Exception:  # the transformers-4.48 venv (Vintern only) has no compatible sentence-transformers
    SentenceTransformer = None

BF16 = torch.bfloat16
QWEN_INST = {
    "ZacLegalTextRetrieval": "Given a legal question, retrieve relevant legal articles that answer the question",
    "TVPLRetrieval": "Given a legal question, retrieve relevant legal documents that answer the question",
    "GreenNodeTableMarkdownRetrieval": "Given a question, retrieve the table that contains the answer",
    "WebFAQRetrieval": "Given a question, retrieve the FAQ answer that answers it",
    "SciFact-VN": "Given a scientific claim, retrieve documents that support or refute the claim",
    "NFCorpus-VN": "Given a question, retrieve relevant documents that best answer the question",
    "ArguAna-VN": "Given a claim, find documents that refute the claim",
    "FiQA2018-VN": "Given a financial question, retrieve user replies that best answer the question",
}
QWEN_DEFAULT = "Given a question, retrieve passages that answer the question"
EG_TASK = {"SciFact-VN": "fact checking", "FiQA2018-VN": "question answering", "ZacLegalTextRetrieval": "question answering",
           "TVPLRetrieval": "question answering", "WebFAQRetrieval": "question answering", "VieQuADRetrieval": "question answering",
           "MLQARetrieval": "question answering", "XQuADRetrieval": "question answering", "BelebeleRetrieval": "question answering",
           "PublicHealthQA": "question answering"}
OPENEMBED_Q = "Find a passage that answers the given query."  # README gives no text-to-text instruction; assumption, see plan
BGE_Q = "Represent this sentence for searching relevant passages: "
NEMO_Q, NEMO_D = "query: ", "passage: "  # Nemotron-3-Embed card + config_sentence_transformers.json prompts

# key: (hf id, kind, max_len, batch)
MODELS = {
    "nemotron3-1b": ("nvidia/Nemotron-3-Embed-1B-BF16", "nemotron", 512, 128),
    "nemotron3-8b": ("nvidia/Nemotron-3-Embed-8B-BF16", "nemotron", 512, 64),
    "openembed-4b": ("UCSC-VLAA/OpenEmbed-4B", "openembed", 512, 32),
    "openembed-9b": ("UCSC-VLAA/OpenEmbed-9B", "openembed", 512, 32),
    "omnievie-4b": ("tencent/OmniEVIE-4B", "multivec", 512, 32),
    "openembed-2b": ("UCSC-VLAA/OpenEmbed-2B", "openembed", 512, 64),
    "mistral-embed-1b": ("mistralai/Mistral-Multimodal-Embed-1B", "plain_trc", 512, 128),
    "openembed-0.8b": ("UCSC-VLAA/OpenEmbed-0.8B", "openembed", 512, 128),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "qwen", 512, 128),
    "qwen3-8b": ("Qwen/Qwen3-Embedding-8B", "qwen", 512, 64),
    "qwen3-4b": ("Qwen/Qwen3-Embedding-4B", "qwen", 512, 64),          # run-1 model, re-run on the missing native sets
    "octen-8b": ("Octen/Octen-Embedding-8B", "octen", 512, 64),        # LoRA fine-tunes of Qwen3-Embedding
    "octen-4b": ("Octen/Octen-Embedding-4B", "octen", 512, 64),
    "octen-0.6b": ("Octen/Octen-Embedding-0.6B", "octen", 512, 128),
    "embeddinggemma-2": ("google/embeddinggemma-2", "eg2", 512, 128),  # run-1 model (text-only path)
    "skill-venus-0.6b": ("inclusionAI/Skill-Venus-Embedding-0.6B", "qwen", 512, 128),
    "nandi-450m": ("FrontiersMind/EmbeddingNandi-450M", "eg_trc", 512, 256),
    "embeddinggemma-300m": ("google/embeddinggemma-300m", "eg", 512, 256),
    "nandi-150m": ("FrontiersMind/EmbeddingNandi-150M", "eg_trc", 512, 256),
    "para-multi-minilm-l12": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "plain", 128, 512),
    "all-mpnet-base": ("sentence-transformers/all-mpnet-base-v2", "plain", 384, 512),
    "bge-base-en-v1.5": ("BAAI/bge-base-en-v1.5", "bge", 512, 512),
    "granite-97m-multi-r2": ("ibm-granite/granite-embedding-97m-multilingual-r2", "plain", 512, 512),
    "all-minilm-l12": ("sentence-transformers/all-MiniLM-L12-v2", "plain", 128, 512),
    "edgecoder-31m": ("knowledgator/EdgeCoder-31M", "plain", 512, 512),
    "all-minilm-l6": ("sentence-transformers/all-MiniLM-L6-v2", "plain", 256, 512),
    # Nemotron-3.5 (card Transformers path via n35.py: chat-template text format, mean pooling); batch = token budget / 512
    "nemotron35-8b": ("nvidia/Nemotron-3.5-Embed-8B-BF16", "nemo35", 512, 32),
    "nemotron35-1b": ("nvidia/Nemotron-3.5-Embed-1B-BF16", "nemo35", 512, 64),
    "nemotron35-8b-nvfp4": ("nvidia/Nemotron-3.5-Embed-8B-NVFP4", "nemo35_fp4", 512, 16),  # W4A4 emulated (n35.EmuLinear)
    "nemotron35-1b-nvfp4": ("nvidia/Nemotron-3.5-Embed-1B-NVFP4", "nemo35_fp4", 512, 32),
    "granite-311m-multi-r2": ("ibm-granite/granite-embedding-311m-multilingual-r2", "plain", 512, 256),  # CLS pooling, no prompts (ST config)
    # 2026-12 batch of 19 (<server-b>). "inst" = "Instruct: <task>\nQuery: " + last-token pooling (format from each ST config)
    "harrier-0.6b": ("microsoft/harrier-oss-v1-0.6b", "inst", 512, 128),
    "harrier-270m": ("microsoft/harrier-oss-v1-270m", "inst", 512, 256),
    "f2llm-v2-80m": ("codefuse-ai/F2LLM-v2-80M", "inst", 512, 256),
    "f2llm-v2-160m": ("codefuse-ai/F2LLM-v2-160M", "inst", 512, 256),
    "f2llm-v2-330m": ("codefuse-ai/F2LLM-v2-330M", "inst", 512, 256),
    "f2llm-v2-0.6b": ("codefuse-ai/F2LLM-v2-0.6B", "inst", 512, 128),
    "f2llm-v2-1.7b": ("codefuse-ai/F2LLM-v2-1.7B", "inst", 512, 64),
    "f2llm-v2-4b": ("codefuse-ai/F2LLM-v2-4B", "inst", 512, 64),
    "f2llm-v2-8b": ("codefuse-ai/F2LLM-v2-8B", "inst", 512, 64),
    "jina-v3": ("jinaai/jina-embeddings-v3", "jina3", 512, 128),           # transformers-4 venv; retrieval.query / retrieval.passage adapters
    "jina-v4": ("jinaai/jina-embeddings-v4", "jina4", 512, 32),            # transformers-4 venv; task=retrieval, single-vector, text only
    "jina-v5-small": ("jinaai/jina-embeddings-v5-text-small", "jina5", 512, 64),
    "jina-v5-nano": ("jinaai/jina-embeddings-v5-text-nano", "jina5", 512, 128),
    "aiteamvn-vn": ("AITeamVN/Vietnamese_Embedding", "plain", 512, 128),   # BGE-M3 fine-tunes, CLS pooling, no prompts
    "aiteamvn-vn-v2": ("AITeamVN/Vietnamese_Embedding_v2", "plain", 512, 128),
    "vintern-emb-1b": ("5CD-AI/Vintern-Embedding-1B", "vintern", 512, 32),  # multi-vector (ColPali style), MaxSim scoring
    "dvt-vn-emb": ("dangvantuan/vietnamese-embedding", "pyvi", 256, 512),   # PhoBERT: 258 positions; pyvi word segmentation (card)
    "dvt-vn-doc-emb": ("dangvantuan/vietnamese-document-embedding", "plain_trc", 512, 128),
    "me5-small": ("intfloat/multilingual-e5-small", "e5", 512, 512),
    "me5-large": ("intfloat/multilingual-e5-large", "e5", 512, 128),
    # 2026-12-06: law_search models (Iambestfeed/law_search), Halong and GreenNode. Formats from each card / ST config.
    "halong": ("contextboxai/halong_embedding", "plain", 512, 256),                          # me5-base fine-tune, mean pooling, no prefixes
    "bkai-vn-bi": ("bkai-foundation-models/vietnamese-bi-encoder", "pyvi", 256, 512),          # PhoBERT-base-v2, pyvi, mean pooling
    "dek21-hcmute": ("huyydangg/huydang-dek21-embedding", "pyvi", 256, 512),                  # = DEk21_hcmute_embedding (renamed); bkai fine-tune
    "simcse-phobert": ("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base", "pyvi", 256, 512),     # card's sentence-transformers recipe (mean pooling)
    "greennode-e5-large-vn": ("GreenNode/GreenNode-Embedding-E5-Large-VN-V1", "plain", 512, 128),  # CLS; card prompts are empty
    "greennode-large-vn": ("GreenNode/GreenNode-Embedding-Large-VN-V1", "plain", 512, 128),        # CLS, 8k model scored at 512
    "greennode-large-vn-mixed": ("GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1", "plain", 512, 128),  # gated
}
def _jina4_text_only(mod):
    """jina-v4's custom_st.tokenize treats any string starting with "http" as an image URL (downloads it) and any string
    that is an existing file path as an image. Corpus documents can start with a URL, so route every input through the
    model's own text path (processor.process_texts), which is what it does for ordinary text anyway."""
    def tokenize(texts, padding=True):
        f = mod.processor.process_texts(list(texts), max_length=mod.max_seq_length)
        enc = {f"text_{k}": v for k, v in f.items()}
        enc["text_indices"] = list(range(len(texts)))
        return enc
    mod.tokenize = tokenize


TF4_KINDS = ("jina3", "jina4", "jina5", "vintern")  # + dvt-vn-doc-emb: run in a separate venv with an older transformers (see docs/methodology.md)
JINA_TASK = {"jina3": (("retrieval.query", "retrieval.query"), ("retrieval.passage", "retrieval.passage")),
             "jina4": (("retrieval", "query"), ("retrieval", "passage")),
             "jina5": (("retrieval", "query"), ("retrieval", "document"))}  # (task, prompt_name) for query, document


def _seg(t):
    from pyvi.ViTokenizer import tokenize
    return tokenize(" ".join(t.split()[:400]))  # window is 256 tokens, so later words never reach the model


def base(task):
    return task.split(":")[0]


class Enc:
    def __init__(self, key, dtype="bf16", max_len=None):
        if dtype == "bf16" and os.environ.get("EMBED_DTYPE"):  # e.g. fp16 on GPUs without native bf16 (GPU)
            dtype = os.environ["EMBED_DTYPE"]
        self.key, self.dtype_name = key, dtype
        self.hf, self.kind, self.max_len, self.bs = MODELS[key]
        override = max_len
        if os.environ.get("EMBED_BS"):
            self.bs = int(os.environ["EMBED_BS"])
        mk = {"dtype": {"bf16": BF16, "fp16": torch.float16, "fp32": torch.float32}[dtype]}
        trc = self.kind in ("plain_trc", "eg_trc")
        if self.kind in ("nemo35", "nemo35_fp4"):
            import n35
            fp4 = self.kind == "nemo35_fp4"
            # NVFP4: "cache" = weights dequantized once (needs ~16 GB for 8B); "packed" = unpacked per layer per forward
            mode = os.environ.get("NVFP4_MODE") or ("packed" if fp4 and torch.cuda.get_device_properties(0).total_memory < 20 * 2**30 and "8B" in self.hf else "cache")
            self.m = n35.Nemo35(self.hf, fp4=fp4, mode=mode, max_len=512, tok_budget=self.bs * 512)
            self.dtype_name = "nvfp4-emulated" if fp4 else dtype
            self.nvfp4_mode = mode if fp4 else None
        elif self.kind == "multivec":
            from sentence_transformers import MultiVectorEncoder
            self.m = MultiVectorEncoder(self.hf, device="cuda", model_kwargs=mk)
        elif self.kind == "nemotron":  # bidirectional Ministral3 encoder, mean pooling + normalize from its ST config
            self.m = SentenceTransformer(self.hf, device="cuda", model_kwargs={**mk, "attn_implementation": "sdpa"})
        elif self.kind in ("jina3", "jina4", "jina5"):
            self.m = SentenceTransformer(self.hf, device="cuda", trust_remote_code=True, model_kwargs={"torch_dtype": mk["dtype"]})
            if self.kind == "jina4":
                _jina4_text_only(self.m[0])
        elif self.kind == "vintern":
            import vintern
            self.m = vintern.Vintern(self.hf, max_len=self.max_len, bs=self.bs)
        elif self.kind in ("qwen", "octen", "inst"):
            self.m = SentenceTransformer(self.hf, device="cuda", model_kwargs={**mk, "attn_implementation": "sdpa"},
                                         processor_kwargs={"padding_side": "left"})
        elif self.kind == "eg2":
            self.m = SentenceTransformer(self.hf, device="cuda", model_kwargs=mk,
                                         config_kwargs={"vision_config": None, "audio_config": None})
        else:
            self.m = SentenceTransformer(self.hf, device="cuda", model_kwargs=mk, trust_remote_code=trc)
        cfg_max = getattr(self.m, "max_seq_length", None) if self.kind not in ("nemo35", "nemo35_fp4", "vintern") else None
        if override:  # long-context extra runs (E): explicit window, smaller batch
            self.max_len = override  # only queued for models whose context is >= 2048
            self.bs = max(4, self.bs * 512 // self.max_len)
        elif cfg_max and cfg_max < self.max_len:
            self.max_len = cfg_max  # D3: never exceed the model's own default
        try:
            self.m.max_seq_length = self.max_len
        except Exception:
            pass
        self.tok = getattr(self.m, "tokenizer", None)
        if self.tok is not None and hasattr(self.tok, "tokenizer"):
            self.tok = self.tok.tokenizer
        if self.kind in ("nemo35", "nemo35_fp4", "vintern"):
            self.tok = self.m.tok
        self.pretrunc = self.kind in ("multivec", "plain_trc", "openembed")  # these repos disable truncation

    def _cap(self, texts):
        if not self.pretrunc or self.tok is None:
            return texts
        enc = self.tok(texts, add_special_tokens=False, truncation=True, max_length=self.max_len - 16)["input_ids"]
        return self.tok.batch_decode(enc)

    def qprefix(self, task):
        b = base(task)
        if self.kind in ("qwen", "octen"):
            return f"Instruct: {QWEN_INST.get(b, QWEN_DEFAULT)}\nQuery:"
        if self.kind in ("eg", "eg_trc", "eg2"):
            return f"task: {EG_TASK.get(b, 'search result')} | query: "
        if self.kind == "openembed":
            return OPENEMBED_Q + " "
        if self.kind == "bge":
            return BGE_Q
        if self.kind == "nemotron":
            return NEMO_Q
        if self.kind == "inst":
            return f"Instruct: {QWEN_INST.get(b, QWEN_DEFAULT)}\nQuery: "
        if self.kind == "e5":
            return "query: "
        return ""

    def dtext(self, d):
        if self.kind in ("eg", "eg_trc", "eg2"):
            return f"title: {(d.get('title') or '').strip() or 'none'} | text: {d['text']}"
        t = (d.get("title") or "").strip()
        txt = (t + " " + d["text"]).strip() if t else d["text"]
        if self.kind == "nemotron":
            return NEMO_D + txt
        if self.kind == "e5":
            return "passage: " + txt
        if self.kind in ("nemo35", "nemo35_fp4"):
            import n35
            return n35.render("passage:", txt)
        return " " + txt if self.kind == "octen" else txt  # Octen's configured document prompt is a single space

    @torch.inference_mode()
    def _encode(self, texts, query):
        texts = self._cap(texts)
        if self.kind in ("nemo35", "nemo35_fp4"):  # texts are already rendered with the chat-template prefix
            return self.m.encode_ids(self.m.ids(texts))
        if self.kind == "vintern":
            return self.m.encode(texts, query)
        if self.kind in JINA_TASK:
            task, pn = JINA_TASK[self.kind][0 if query else 1]
            e = self.m.encode(texts, task=task, prompt_name=pn, batch_size=self.bs, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
            return np.asarray(e, dtype=np.float32)
        if self.kind == "pyvi":
            from multiprocessing import get_context
            with get_context("fork").Pool(min(32, os.cpu_count())) as pool:
                texts = pool.map(_seg, texts, chunksize=256)
        if self.kind == "multivec":
            f = self.m.encode_query if query else self.m.encode_document
            out = f(texts, batch_size=self.bs, truncate_dim=128, show_progress_bar=False)
            return [o.to(torch.bfloat16).cpu() for o in out]
        e = self.m.encode(texts, batch_size=self.bs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return e.astype(np.float32)

    def encode_queries(self, qs, task):
        if self.kind in ("nemo35", "nemo35_fp4"):
            import n35
            return self._encode([n35.render("query:", q) for q in qs], True)
        p = self.qprefix(task)
        return self._encode([p + q for q in qs], True)

    def encode_docs(self, docs):
        return self._encode([self.dtext(d) for d in docs], False)

    def count_tokens(self, texts):
        if self.tok is None:
            return None
        if self.kind in ("nemo35", "nemo35_fp4"):
            return np.array([len(x) for x in self.m.ids(texts)])
        ids = self.tok(texts, add_special_tokens=True, truncation=True, max_length=self.max_len)["input_ids"]
        return np.array([len(x) for x in ids])
