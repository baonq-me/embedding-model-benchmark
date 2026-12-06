"""Speed + memory of one reranker, same protocol as the embedding speed table.
Workload: speed_in.jsonl (2,048 Zalo Legal query + document pairs), batch 32, file order, 512 tokens per pair, bf16, GPU otherwise idle.
Usage: python rr_speed.py <key>   -> speed/<key>.json
Memory: weights = allocator after load (model idle); average / peak while reranking, from the PyTorch allocator and from NVML
(whole-GPU used memory), both sampled every 0.1 s. Listwise models (jina v3 family) get 32 documents per call under one query.
queries_per_s = pairs_per_s / 50 (one query with its top-50 reranked)."""
import os, sys, json, time, threading, socket
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rr_zoo

BS, GiB = int(os.environ.get("RR_SPEED_BS", 32)), 2**30
key = sys.argv[1]
ROOT = Path(os.environ.get("RR_SPEED_ROOT", HERE))
pairs = [json.loads(l) for l in open(ROOT / "speed_in.jsonl")]
pairs = [(p["query"], p["doc"]) for p in pairs]

import pynvml
pynvml.nvmlInit()
uuid = torch.cuda.get_device_properties(0).uuid
h = None
for i in range(pynvml.nvmlDeviceGetCount()):
    hh = pynvml.nvmlDeviceGetHandleByIndex(i); u = pynvml.nvmlDeviceGetUUID(hh); u = u.decode() if isinstance(u, bytes) else u
    if str(uuid) in u:
        h = hh
nv = lambda: pynvml.nvmlDeviceGetMemoryInfo(h).used / GiB
nv0 = nv()
t0 = time.time(); rr = rr_zoo.load(key, "cuda:0"); torch.cuda.synchronize(); load_s = time.time() - t0
w_alloc, w_nv = torch.cuda.memory_allocated() / GiB, nv()


def run(ps):
    if rr.listwise:
        return rr.score_list(ps[0][0], [d for _, d in ps])
    return rr.score(ps)


run(pairs[:BS]); run(pairs[BS:2 * BS]); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
for k in rr.stats:
    rr.stats[k] = 0
samples, stop = [], threading.Event()


def sampler():
    while not stop.is_set():
        samples.append((torch.cuda.memory_allocated() / GiB, nv())); time.sleep(0.1)


th = threading.Thread(target=sampler, daemon=True); th.start()
t0 = time.time(); bs = BS; i = 0; n_nan = 0
while i < len(pairs):
    try:
        s = run(pairs[i:i + bs]); n_nan += int((~np.isfinite(s)).sum()); i += bs
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache(); bs //= 2
        if bs == 0:
            raise
torch.cuda.synchronize(); sec = time.time() - t0; stop.set(); th.join()
a = np.array(samples) if samples else np.zeros((1, 2))
st = rr.stats
rec = {"reranker": key, "repo": rr_zoo.REG[key][0], "revision": rr_zoo.revision(key), "n_pairs": len(pairs), "batch": bs, "batch_requested": BS,
       "seconds": sec, "pairs_per_s": len(pairs) / sec, "queries_per_s": len(pairs) / sec / 50, "queries_per_s_k": 50,
       "pair_tok_per_s": st["tokens"] / sec, "tok_per_pair": st["tokens"] / max(st["pairs"], 1), "frac_truncated": st["truncated"] / max(st["pairs"], 1),
       "load_s": load_s, "mem_weights_gib": w_alloc, "mem_avg_gib": float(a[:, 0].mean()), "mem_peak_gib": torch.cuda.max_memory_allocated() / GiB,
       "nvml_idle_before_load_gib": nv0, "nvml_weights_gib": w_nv, "nvml_avg_gib": float(a[:, 1].mean()), "nvml_peak_gib": float(a[:, 1].max()),
       "n_mem_samples": len(samples), "n_nan": n_nan, "listwise": bool(rr.listwise), "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname(),
       "dtype": "bf16", "max_len": rr_zoo.ML, "engine": "transformers", "torch": torch.__version__, "transformers": __import__("transformers").__version__}
(ROOT / "speed").mkdir(exist_ok=True)
json.dump(rec, open(ROOT / "speed" / f"{key}.json", "w"), indent=1)
print("SPEED", json.dumps(rec), flush=True)
