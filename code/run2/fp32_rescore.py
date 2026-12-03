"""fp32 exact-search re-check / re-score on CPU (no GPU). Reuses gen_score.py's evaluate/search/norm/row_stats.
Usage: python fp32_rescore.py <items.json> <out_dir> [n_procs]
Each item is one (model, task):
  common : model, task, docs (list of .npy, concatenated in order) or npz (with D, Q, qids, dids), queries (.npy, unless npz)
  verify : metrics = existing metrics jsonl. Every line is recomputed (same dim / MRL dim) and compared; the output file is the
           old file with the bad-row counts recomputed on the raw arrays + "ranking": "fp32-cpu" (metric values kept; diffs reported).
           norm_full=false reproduces score8b.py (plain dot product at full dim, re-normalised only for MRL dims).
  new    : base = record fields to write, dims = MRL dims -> writes a fresh gen_score-format metrics file + top-10 jsonl.gz.
Writes <out_dir>/metrics/<model>__<task>.jsonl, <out_dir>/top10/<model>/<task>.jsonl.gz (new only), <out_dir>/report/<model>__<task>.json."""
import os, sys, json, gzip, time
from pathlib import Path
from multiprocessing import get_context

METRICS = ("ndcg10", "p1", "mrr10", "recall10", "recall100")


def run_item(it):
    import numpy as np
    from gen_score import evaluate, search, norm, row_stats
    import data
    t0 = time.time()
    out = Path(it["out"]); tk = it["task"].replace(":", "_")
    rep_f = out / "report" / f"{it['model']}__{tk}.json"
    if rep_f.exists():
        return json.loads(rep_f.read_text())
    corpus, queries, qrels = data.load_task(it["task"])
    if "npz" in it:
        z = np.load(it["npz"])
        D, Q = z["D"].astype(np.float32), z["Q"].astype(np.float32)
        qids, dids = [str(x) for x in z["qids"]], [str(x) for x in z["dids"]]
        assert set(dids) == {d["id"] for d in corpus} and len(dids) == len(corpus), "doc ids differ from this host's data"
        assert set(qids) == {q["id"] for q in queries} and len(qids) == len(queries), "query ids differ from this host's data"
    else:
        D = np.concatenate([np.load(f) for f in it["docs"]]).astype(np.float32)
        Q = np.load(it["queries"]).astype(np.float32)
        qids, dids = [q["id"] for q in queries], [d["id"] for d in corpus]
        if "ids_npz" in it:  # row order of an older cache (run 1): take its ids, but require the same id sets as this host's data
            z = np.load(it["ids_npz"])
            qids, dids = [str(x) for x in z["qids"]], [str(x) for x in z["dids"]]
            assert set(dids) == {d["id"] for d in corpus} and len(dids) == len(corpus), "doc ids differ from this host's data"
            assert set(qids) == {q["id"] for q in queries} and len(qids) == len(queries), "query ids differ from this host's data"
    assert len(D) == len(dids) and len(Q) == len(qids), (len(D), len(dids), len(Q), len(qids))
    stats = row_stats(D, Q)
    D, Q = np.nan_to_num(D), np.nan_to_num(Q)
    full = D.shape[1]
    nf = it.get("norm_full", True)
    rep = {"model": it["model"], "task": it["task"], **stats, "lines": []}
    if "metrics" in it:
        old = [json.loads(l) for l in Path(it["metrics"]).read_text().splitlines() if l.strip()]
        recs = []
        for r in old:
            d = r["dim"]
            if d == full and not r.get("mrl"):
                run = search(norm(Q), norm(D), qids, dids) if nf else search(Q, D, qids, dids)
            else:
                run = search(norm(Q, d), norm(D, d), qids, dids)
            new = evaluate(qrels, run)
            rep["lines"].append({"dim": d, "mrl": bool(r.get("mrl")), "old": {k: r.get(k) for k in METRICS}, "new": new,
                                 "max_abs_diff": max(abs(new[k] - r[k]) for k in METRICS if r.get(k) is not None)})
            recs.append({**r, **stats, "ranking": "fp32-cpu"})
    else:
        base = {**it["base"], "n_docs": len(dids), "n_queries": len(qids), **stats, "ranking": "fp32-cpu"}
        run = search(norm(Q), norm(D), qids, dids)
        recs = [{**base, "dim": full, **evaluate(qrels, run)}]
        for d in it.get("dims", []):
            recs.append({**base, "dim": d, "mrl": True, **evaluate(qrels, search(norm(Q, d), norm(D, d), qids, dids))})
        rep["lines"] = [{"dim": r["dim"], "mrl": bool(r.get("mrl")), "new": {k: r[k] for k in METRICS}} for r in recs]
        (out / "top10" / it["model"]).mkdir(parents=True, exist_ok=True)
        with gzip.open(out / "top10" / it["model"] / f"{tk}.jsonl.gz", "wt") as fo:
            for q, v in run.items():
                fo.write(json.dumps({"qid": q, "top10": [[d, round(s, 5)] for d, s in sorted(v.items(), key=lambda x: -x[1])[:10]]}) + "\n")
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / f"{it['model']}__{tk}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    rep["sec"] = time.time() - t0
    rep_f.parent.mkdir(parents=True, exist_ok=True); rep_f.write_text(json.dumps(rep))
    print(f"done {it['model']} {it['task']} n={len(dids)}x{full} bad={stats} "
          f"maxdiff={max((l.get('max_abs_diff', 0) for l in rep['lines']), default=0):.2e} {rep['sec']:.0f}s", flush=True)
    return rep


if __name__ == "__main__":
    items, out = json.load(open(sys.argv[1])), Path(sys.argv[2])
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    for it in items:
        it["out"] = str(out)
    items.sort(key=lambda it: -it.get("size", 0))
    # BLAS threads per worker: split the host's cores across worker processes (set before numpy loads in the children)
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(max(1, os.cpu_count() // nproc))
    with get_context("spawn").Pool(nproc) as p:
        reps = p.map(run_item, items, chunksize=1)
    (out / "summary.json").write_text(json.dumps(reps, indent=1))
    print("ALL_DONE", len(reps), flush=True)
