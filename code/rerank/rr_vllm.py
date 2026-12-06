#!/usr/bin/env python
"""Nemotron-3.5-Rerank under vLLM (NVFP4 checkpoints and their BF16 originals, same engine).

  rr_vllm.py <key>                 quality (all datasets in in/) then speed + memory, each in its own process
  rr_vllm.py <key> --phase quality|speed
  env: RR_DIR (default: this file's dir), RR_IN (default in), RR_OUT (default RR_DIR), RR_GPU (default 0), RR_SEQS (quality batch, default 64)

Recipe = the model cards' vLLM section (vllm 0.34.0, transformers 5.19.0):
  LLM(runner="pooling", dtype="bfloat16", pooler_config={"seq_pooling_type": "MEAN", "use_activation": False})
  prompt = chat template of a (query, document) message pair = "query: {q}\n\npassage: {d}" with '[' and '<'
  escaped, no BOS/EOS; encode(..., pooling_task="classify") -> one relevance logit per pair.
Our protocol adds: 512 tokens per pair (the document is cut, the query is kept), fp32 scores.
Outputs follow SPEC.md: cache/<key>/<ds>.jsonl + .meta.json, speed/<key>.json (engine "vllm").
"""
import json, os, re, subprocess, sys, threading, time
from pathlib import Path

KEYS = {  # key: (hf id, pinned revision, is_nvfp4)
    "nemo-rr-8b-nvfp4": ("nvidia/Nemotron-3.5-Rerank-8B-NVFP4", "040753c7c0c52f381b351b746356c3a8ec9f8537", True),
    "nemo-rr-1b-nvfp4": ("nvidia/Nemotron-3.5-Rerank-1B-NVFP4", "b56246c433eae46cefef65609a5c45a404108b8a", True),
    "nemo-rr-8b-vllm": ("nvidia/Nemotron-3.5-Rerank-8B-BF16", "e2684c329fd107cdab06804bca918286de4722e8", False),
    "nemo-rr-1b-vllm": ("nvidia/Nemotron-3.5-Rerank-1B-BF16", "3beced21c39e9b7749480654af0a73fa9b343d4d", False),
}
# W4A4 kernels that run packed FP4 weights and FP4 activations natively (vLLM's preference order on CUDA).
NATIVE_FP4 = ("FlashInferCuteDslNvFp4LinearKernel", "FlashInferCutlassNvFp4LinearKernel",
              "FlashInferB12xNvFp4LinearKernel", "CutlassNvFp4LinearKernel")
MAX_LEN, SPEED_BATCH, SPEED_PAIRS = 512, 32, 2048
RR = Path(os.environ.get("RR_DIR", Path(__file__).resolve().parent))
IN = RR / os.environ.get("RR_IN", "in")
GPU = os.environ.get("RR_GPU", "0")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")  # ninja for kernel JIT
OUT = Path(os.environ.get("RR_OUT", RR))  # cache/, speed/, logs/ go here (smoke tests use a scratch dir)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def datasets():
    have = sorted(p.name[: -len(".pairs.jsonl")] for p in IN.glob("*.pairs.jsonl"))
    f = RR / "datasets.json"
    if IN == RR / "in" and f.exists():  # the real run: the spec's dataset list, in its order
        return [d["ds"] for d in json.load(open(f))]
    return have


class Nvml:
    """GPU memory used on one device, sampled every 0.1 s."""

    def __init__(self, idx):
        import pynvml
        pynvml.nvmlInit()
        self.n, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(idx)
        self.samples, self.on = [], False

    def used(self):
        return self.n.nvmlDeviceGetMemoryInfo(self.h).used / 2**30

    def start(self):
        self.samples, self.on = [], True
        def run():
            while self.on:
                self.samples.append(self.used()); time.sleep(0.1)
        self.t = threading.Thread(target=run, daemon=True); self.t.start()

    def stop(self):
        self.on = False; self.t.join()
        s = self.samples or [self.used()]
        return sum(s) / len(s), max(s)


class Scorer:
    def __init__(self, key, max_seqs):
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU
        os.environ.setdefault("HF_HOME", str(RR / "hf"))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("VLLM_CACHE_ROOT", str(RR / "vllm-cache"))
        self.hf_id, self.rev, self.fp4 = KEYS[key]
        self.nv = Nvml(0 if os.environ["CUDA_VISIBLE_DEVICES"] != GPU else int(GPU))
        self.base = self.nv.used()
        from vllm import LLM
        t = time.time()
        kw = dict(model=self.hf_id, revision=self.rev, runner="pooling", dtype="bfloat16",
                  max_model_len=MAX_LEN, max_num_seqs=max_seqs,
                  pooler_config={"seq_pooling_type": "MEAN", "use_activation": False},
                  limit_mm_per_prompt={"image": 0})  # text-only run: the vision tower is loaded but never called
        if os.environ.get("RR_KV_BYTES"):
            kw["kv_cache_memory_bytes"] = int(os.environ["RR_KV_BYTES"])
        elif os.environ.get("RR_GPU_UTIL"):
            kw["gpu_memory_utilization"] = float(os.environ["RR_GPU_UTIL"])
        self.llm = LLM(**kw)
        self.load_s = time.time() - t
        self.tok = self.llm.get_tokenizer()
        self.pre = {}

    def ids(self, q, d):
        """Token ids of the card's template for one pair, document cut so the pair is <= 512 tokens."""
        msgs = [{"role": "query", "content": [{"type": "text", "text": q}]},
                {"role": "document", "content": [{"type": "text", "text": d}]}]
        # query capped at 256 tokens, as in rr_zoo.py (ArguAna queries are longer than the whole window)
        qi = self.tok(q, add_special_tokens=False, return_offsets_mapping=True)
        if len(qi["input_ids"]) > MAX_LEN // 2:
            q = q[: qi["offset_mapping"][MAX_LEN // 2][0]]; msgs[0]["content"][0]["text"] = q
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        x = self.tok(text, add_special_tokens=False)["input_ids"]
        return x[:MAX_LEN], len(x)

    def score(self, pairs):
        """pairs: [(query, doc)] -> scores, token stats. One encode() call; vLLM batches up to max_num_seqs."""
        ins, full = [], []
        for q, d in pairs:
            x, n = self.ids(q, d); ins.append({"prompt_token_ids": x}); full.append(n)
        outs = self.llm.encode(ins, pooling_task="classify", tokenization_kwargs={"add_special_tokens": False},
                               use_tqdm=False)
        sc = [float(o.outputs.data.float().reshape(-1)[0]) for o in outs]
        ntok = sum(min(n, MAX_LEN) for n in full)
        return sc, ntok, sum(n > MAX_LEN for n in full)


def phase_quality(key):
    s = Scorer(key, int(os.environ.get("RR_SEQS", "64")))
    out = OUT / "cache" / key; out.mkdir(parents=True, exist_ok=True)
    for ds in datasets():
        dst = out / f"{ds}.jsonl"
        if dst.exists():
            log("skip", ds); continue
        Q = {x["qid"]: x["text"] for x in jl(IN / f"{ds}.queries.jsonl")}
        D = {x["did"]: x["text"] for x in jl(IN / f"{ds}.docs.jsonl")}
        P = jl(IN / f"{ds}.pairs.jsonl")
        flat = [(Q[p["qid"]], D[d]) for p in P for d in p["dids"]]
        t = time.time(); sc, ntok, ntr = s.score(flat); dt = time.time() - t
        nan = sum(1 for v in sc if v != v)
        tmp = out / f"{ds}.jsonl.tmp"; i = 0
        with open(tmp, "w") as f:
            for p in P:
                k = len(p["dids"])
                f.write(json.dumps({"qid": p["qid"], "dids": p["dids"], "scores": [round(v, 6) for v in sc[i:i + k]]}) + "\n")
                i += k
        meta = {"n_pairs": len(flat), "seconds": round(dt, 2), "pairs_per_s": round(len(flat) / dt, 1),
                "tok_per_pair": round(ntok / max(len(flat), 1), 1), "frac_truncated": round(ntr / max(len(flat), 1), 4),
                "n_nan": nan, "host": os.uname().nodename, "gpu": gpu_name(), "revision": s.rev, "engine": "vllm",
                "vllm": vllm_version(), "max_num_seqs": int(os.environ.get("RR_SEQS", "64")), "hf_id": s.hf_id}
        json.dump(meta, open(out / f"{ds}.meta.json", "w"), indent=1)
        os.replace(tmp, dst)
        log("done", ds, meta["n_pairs"], "pairs", meta["pairs_per_s"], "pairs/s", "tok/pair", meta["tok_per_pair"])


def speed_pairs():
    """2,048 Zalo Legal pairs. speed_in/pairs.jsonl ({"query","doc"}) if the coordinator provides one, else the
    first 2,048 (query, candidate) pairs of the Zalo Legal rerank input."""
    f = RR / "speed_in" / "pairs.jsonl"
    if f.exists():
        return [(x["query"], x["doc"]) for x in jl(f)][:SPEED_PAIRS], str(f)
    dss = datasets()
    ds = next((d for d in dss if "zac" in d.lower() or "zalo" in d.lower()), dss[-1])  # smoke inputs have no Zalo set
    Q = {x["qid"]: x["text"] for x in jl(IN / f"{ds}.queries.jsonl")}
    D = {x["did"]: x["text"] for x in jl(IN / f"{ds}.docs.jsonl")}
    flat = [(Q[p["qid"]], D[d]) for p in jl(IN / f"{ds}.pairs.jsonl") for d in p["dids"]]
    return flat[:SPEED_PAIRS], f"{IN.name}/{ds} first {SPEED_PAIRS} pairs"


def phase_speed(key):
    pairs, src = speed_pairs()
    s = Scorer(key, SPEED_BATCH)
    time.sleep(3)
    idle = s.nv.used()
    s.score(pairs[:64])  # warm-up: kernels, allocator
    s.nv.start(); t = time.time()
    sc, ntok, ntr = s.score(pairs)
    dt = time.time() - t
    avg, peak = s.nv.stop()
    nq = max(len(pairs) / 50, 1)  # one query = its top-50 reranked
    res = {"reranker": key, "hf_id": s.hf_id, "revision": s.rev, "engine": "vllm", "vllm": vllm_version(),
           "n_pairs": len(pairs), "batch": SPEED_BATCH, "source": src,
           "pairs_per_s": round(len(pairs) / dt, 1), "queries_per_s": round(len(pairs) / dt / 50, 2),
           "pair_tok_per_s": round(ntok / dt), "tok_per_pair": round(ntok / len(pairs), 1), "load_s": round(s.load_s, 1),
           "mem_weights_gib": round(idle - s.base, 2), "mem_avg_gib": round(avg - s.base, 2),
           "mem_peak_gib": round(peak - s.base, 2),
           # vLLM runs the model in its own EngineCore process, so memory is read from NVML (whole GPU, minus what
           # was in use before the load). Pooling models get no KV cache, so nothing is reserved up front.
           "mem_method": "NVML used on the GPU, 0.1 s samples, minus the pre-load baseline", "kv_cache": "none (pooling model)",
           "gpu_base_gib": round(s.base, 2),
           "host": os.uname().nodename, "gpu": gpu_name(), "n_nan": sum(1 for v in sc if v != v)}
    (OUT / "speed").mkdir(exist_ok=True)
    json.dump(res, open(OUT / "speed" / f"{key}.json.tmp", "w"), indent=1)
    os.replace(OUT / "speed" / f"{key}.json.tmp", OUT / "speed" / f"{key}.json")
    log("speed", json.dumps(res))


def gpu_name():
    import torch
    return torch.cuda.get_device_name(0)


def vllm_version():
    import vllm
    return vllm.__version__


def kernel_evidence(logf):
    """Lines of the vLLM startup log that name the NVFP4 GEMM kernel."""
    ev = [l.strip()[:300] for l in open(logf, errors="replace")
          if re.search(r"Using \w+ for NVFP4 GEMM|FlashInfer kernels are disabled|model has no KV cache", l)]
    used = sorted({m for l in ev for m in re.findall(r"Using (\w*NvFp4\w*Kernel)", l)})
    return ev[:6], used


def main():
    key = sys.argv[1]
    assert key in KEYS, f"unknown key {key}; one of {list(KEYS)}"
    if "--phase" in sys.argv:
        ph = sys.argv[sys.argv.index("--phase") + 1]
        return phase_quality(key) if ph == "quality" else phase_speed(key)
    (OUT / "logs").mkdir(exist_ok=True)
    for ph in os.environ.get("RR_PHASES", "quality,speed").split(","):
        logf = OUT / "logs" / f"{key}.{ph}.log"
        log("phase", ph, "->", logf)
        with open(logf, "a") as f:
            rc = subprocess.call([sys.executable, __file__, key, "--phase", ph], stdout=f, stderr=subprocess.STDOUT)
        ev, used = kernel_evidence(logf)
        m_ = re.findall(r"Model loading took ([\d.]+) GiB", open(logf, errors="replace").read())
        sp = OUT / "speed" / f"{key}.json"
        if ph == "speed" and m_ and sp.exists():  # vLLM's own figure for the weights alone (no CUDA context, no graphs)
            d_ = json.load(open(sp)); d_["mem_model_load_gib_vllm"] = float(m_[-1]); json.dump(d_, open(sp, "w"), indent=1)
        if KEYS[key][2]:
            native = bool(used) and all(u in NATIVE_FP4 for u in used)
            log("NVFP4 kernel:", used, "native" if native else "NOT NATIVE")
            note = {"nvfp4_kernel": used, "nvfp4_native": native, "nvfp4_kernel_log": ev}
            targets = list((OUT / "cache" / key).glob("*.meta.json")) if ph == "quality" else [OUT / "speed" / f"{key}.json"]
            for p in targets:
                if p.exists():
                    m = json.load(open(p)); m.update(note); json.dump(m, open(p, "w"), indent=1)
            if not native:
                log("STOP: no native FP4 kernel; results of this key must not be published as NVFP4"); sys.exit(3)
        if rc:
            log("phase", ph, "failed rc", rc, "see", logf); sys.exit(rc)
    log("ALL_DONE", key)


if __name__ == "__main__":
    main()
