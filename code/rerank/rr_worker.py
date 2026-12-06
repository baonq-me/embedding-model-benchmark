"""Fill the score cache: every reranker scores every (query, candidate) pair once.

Usage:
  python rr_worker.py <lane-name> <key1,key2,...>   driver: runs the keys in order, one subprocess per key (each key in the
                                                    Python env its recipe needs, see envs.json), retries failed keys once
  python rr_worker.py --one <key>                   one reranker, all datasets of datasets.json (smallest first), resumable

Env: RR_ROOT (default: this directory; holds datasets.json, in/, cache/, logs/), CUDA_VISIBLE_DEVICES picks the GPU,
     RR_BS_SCALE scales the batch sizes of rr_zoo.REG.
Outputs per SPEC.md: cache/<key>/<ds>.jsonl (+ .meta.json), written to .tmp and renamed, so an existing file = job done.
"""
import os, sys, json, time, socket, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RR_ROOT", HERE))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def datasets():
    ds = json.load(open(ROOT / "datasets.json"))
    def npairs(d):
        try:
            return sum(len(json.loads(l)["dids"]) for l in open(ROOT / "in" / f"{d['ds']}.pairs.jsonl"))
        except FileNotFoundError:
            return 1 << 60
    return sorted(ds, key=npairs)


def read_ds(ds):
    Q = {}
    for l in open(ROOT / "in" / f"{ds}.queries.jsonl"):
        r = json.loads(l); Q[r["qid"]] = r["text"]
    D = {}
    for l in open(ROOT / "in" / f"{ds}.docs.jsonl"):
        r = json.loads(l); D[r["did"]] = r["text"]
    P = [json.loads(l) for l in open(ROOT / "in" / f"{ds}.pairs.jsonl")]
    return Q, D, P


def score_pointwise(rr, flat, bs):
    """flat: list of (query, doc). Longest first, so an out-of-memory error shows up in the first batch; OOM -> halve."""
    import numpy as np, torch
    order = sorted(range(len(flat)), key=lambda i: -(len(flat[i][0]) + len(flat[i][1])))
    out = np.zeros(len(flat), np.float32); i = 0; t_last = time.time()
    while i < len(order):
        idx = order[i:i + bs]
        try:
            out[idx] = rr.score([flat[j] for j in idx])
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2); log(f"OOM -> batch {bs}"); continue
        i += len(idx)
        if time.time() - t_last > 120:
            log(f"  {i}/{len(order)} pairs"); t_last = time.time()
    return out, bs


def run_one(key):
    import numpy as np, torch
    import rr_zoo
    dev = "cuda:0"
    t0 = time.time(); rr = rr_zoo.load(key, dev); load_s = time.time() - t0
    bs = rr_zoo.batch_size(key)
    gpu = torch.cuda.get_device_name(0)
    log(f"loaded {key} in {load_s:.0f}s on {gpu}, batch {bs}")
    (ROOT / "cache" / key).mkdir(parents=True, exist_ok=True)
    for d in datasets():
        ds = d["ds"]; out = ROOT / "cache" / key / f"{ds}.jsonl"
        if out.exists():
            continue
        Q, D, P = read_ds(ds)
        for k in rr.stats:
            rr.stats[k] = 0
        torch.cuda.synchronize(); t0 = time.time()
        if rr.listwise:
            scores = [rr.score_list(Q[p["qid"]], [D[x] for x in p["dids"]]) for p in P]
        else:
            flat = [(Q[p["qid"]], D[x]) for p in P for x in p["dids"]]
            s, bs = score_pointwise(rr, flat, bs)
            scores, o = [], 0
            for p in P:
                scores.append(s[o:o + len(p["dids"])]); o += len(p["dids"])
        torch.cuda.synchronize(); sec = time.time() - t0
        n = sum(len(p["dids"]) for p in P); allv = np.concatenate(scores) if scores else np.zeros(0)
        n_nan = int((~np.isfinite(allv)).sum())
        n_const = sum(1 for x in scores if len(x) > 1 and float(np.ptp(x)) == 0.0)
        n_tied = sum(len(x) - len(np.unique(x)) for x in scores)
        tmp = out.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as f:
            for p, x in zip(P, scores):
                f.write(json.dumps({"qid": p["qid"], "dids": p["dids"], "scores": [float("%.8g" % v) for v in x]}) + "\n")
        st = rr.stats
        meta = {"n_pairs": n, "n_queries": len(P), "seconds": sec, "pairs_per_s": n / max(sec, 1e-9),
                "tok_per_pair": st["tokens"] / max(st["pairs"], 1), "frac_truncated": st["truncated"] / max(st["pairs"], 1),
                "n_nan": n_nan, "n_const_queries": n_const, "frac_tied": n_tied / max(n, 1), "fp32_head": getattr(rr, "head", None), "host": socket.gethostname(), "gpu": gpu, "revision": rr_zoo.revision(key),
                "repo": rr_zoo.REG[key][0], "engine": "transformers", "batch": bs, "max_len": rr_zoo.ML, "dtype": "bf16", "load_s": load_s,
                "listwise": bool(rr.listwise), "torch": torch.__version__, "transformers": __import__("transformers").__version__}
        json.dump(meta, open(out.with_suffix(".meta.json"), "w"))
        os.replace(tmp, out)
        log(f"DONE {key} {ds}: {n} pairs in {sec:.0f}s = {n / max(sec, 1e-9):.0f} pairs/s, {meta['tok_per_pair']:.0f} tok/pair, "
            f"{100 * meta['frac_truncated']:.1f}% truncated, nan {n_nan}, const {n_const}, tied {100 * n_tied / max(n, 1):.1f}%")
    log(f"KEY_DONE {key}")


def py_for(key):
    import rr_zoo
    envs = json.load(open(HERE / "envs.json")) if (HERE / "envs.json").exists() else {}
    return os.path.expanduser(envs.get(rr_zoo.REG[key][2], sys.executable))


def complete(key):
    return all((ROOT / "cache" / key / f"{d['ds']}.jsonl").exists() for d in json.load(open(ROOT / "datasets.json")))


def drive(lane, keys):
    (ROOT / "logs").mkdir(exist_ok=True)
    failed = []
    for rnd in (1, 2):
        for k in (keys if rnd == 1 else failed[:]):
            if complete(k):
                log(f"[{lane}] {k} already complete"); continue
            log(f"[{lane}] start {k} (round {rnd})")
            with open(ROOT / "logs" / f"{lane}__{k}.log", "a") as lf:
                rc = subprocess.call([py_for(k), str(HERE / "rr_worker.py"), "--one", k], stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE))
            if rc == 0 and complete(k):
                log(f"[{lane}] ok {k}")
                if k in failed:
                    failed.remove(k)
            else:
                log(f"[{lane}] FAILED {k} rc={rc} (see logs/{lane}__{k}.log)")
                if k not in failed:
                    failed.append(k)
        if not failed:
            break
    log(f"[{lane}] LANE_DONE failed={failed}")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    if sys.argv[1] == "--one":
        run_one(sys.argv[2])
    else:
        drive(sys.argv[1], [k for k in sys.argv[2].split(",") if k])
