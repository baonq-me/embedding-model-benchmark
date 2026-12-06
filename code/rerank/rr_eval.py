"""Every embedding + reranker combination from the score cache (CPU only, re-runnable as rerankers finish).

usage: rr_eval.py [--root=.] [--boot=2000] [--only=<reranker>,...]
in:    datasets.json, in/<ds>.qrels.json, fs/<first_stage>/<ds>.json, cache/<reranker>/<ds>.jsonl
out:   out/combos.csv        one row per first stage x reranker x depth K x dataset (+ rows dataset = native4 / all13 when complete)
       out/per_query/<first_stage>__<reranker>.npz   per-query nDCG@10, P@1, RR@10, Recall@10 for K = 10 / 20 / 50
       out/top10/<first_stage>__<reranker>.json      {dataset: {qid: [top-10 doc ids]}} at K = 50
       out/summary.json      coverage, best combinations, paired bootstrap of the winner against the runner-up

First stages: the 8 in fs/ plus 3 hybrids (reciprocal rank fusion, k = 60, of two top-50 lists, top-50 kept).
Reranking: take the first stage's top-K, sort by the cached reranker score (highest first; equal scores by document id,
so the order never depends on the first stage or the evaluator); "none" = the first stage's own order.
Metrics as in worker.evaluate (pytrec_eval nDCG@10, P@1, Recall@10; MRR@10 = first relevant in the top 10), x100.
Headline: native-4 = mean over Zalo Legal, TVPL, Tables, WebFAQ of the per-dataset mean (as in the README).
"""
import sys, json, csv, os
from pathlib import Path
import numpy as np, pytrec_eval

args = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
R = Path(args.get("root", Path(__file__).resolve().parent)).resolve()
NBOOT = int(args.get("boot", 2000)); ONLY = set(args["only"].split(",")) if "only" in args else None
KS = (10, 20, 50); RRF_K = 60
HYBRIDS = {"bm25+aiteamvn-vn-v2": ("bm25", "aiteamvn-vn-v2"), "bm25+bge-m3": ("bm25", "bge-m3"), "bm25+nemotron35-8b": ("bm25", "nemotron35-8b")}
CORE4 = ("ZacLegalTextRetrieval", "TVPLRetrieval", "GreenNodeTableMarkdownRetrieval", "WebFAQRetrieval")
MET = ("ndcg10", "p1", "mrr10", "recall10")


def rrf(a, b):
    out = {}
    for q in a:
        s = {}
        for lst in (a[q], b.get(q, [])):
            for r, (d, _) in enumerate(lst):
                s[d] = s.get(d, 0.0) + 1.0 / (RRF_K + r + 1)
        out[q] = [[d, v] for d, v in sorted(s.items(), key=lambda x: (-x[1], x[0]))[:50]]
    return out


def per_query(qrels, run):
    """run: {qid: {did: score}} -> {qid: (ndcg10, p1, rr10, recall10)} in 0..1, for every qid in qrels (missing run = zeros)"""
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10", "P.1"})
    r = ev.evaluate(run); out = {}
    for q in qrels:
        if q not in r:
            out[q] = (0.0, 0.0, 0.0, 0.0); continue
        rel = {d for d, s in qrels[q].items() if s > 0}
        top = sorted(run[q].items(), key=lambda x: -x[1])[:10]
        rr = next((1 / (i + 1) for i, (d, _) in enumerate(top) if d in rel), 0.0)
        out[q] = (r[q]["ndcg_cut_10"], r[q]["P_1"], rr, r[q]["recall_10"])
    return out


def boot_diff(a, b, groups, n=NBOOT, seed=0):
    """paired bootstrap of (a - b) on the mean of per-dataset means; a, b: per-query arrays, groups: dataset index per query.
    Queries are resampled inside each dataset. Returns mean difference, 95% CI and the share of resamples where a > b."""
    rng = np.random.default_rng(seed); d = np.asarray(a) - np.asarray(b); g = np.asarray(groups); gs = np.unique(g)
    idx = [np.where(g == x)[0] for x in gs]; res = np.empty(n)
    for i in range(n):
        res[i] = np.mean([d[ix[rng.integers(0, len(ix), len(ix))]].mean() for ix in idx])
    return {"diff": float(np.mean([d[ix].mean() for ix in idx]) * 100), "ci95": [float(np.percentile(res, 2.5) * 100), float(np.percentile(res, 97.5) * 100)],
            "p_a_better": float((res > 0).mean())}


def boot_ci(a, groups, n=NBOOT, seed=0):
    rng = np.random.default_rng(seed); a = np.asarray(a); g = np.asarray(groups); idx = [np.where(g == x)[0] for x in np.unique(g)]
    res = [np.mean([a[ix[rng.integers(0, len(ix), len(ix))]].mean() for ix in idx]) for _ in range(n)]
    return [float(np.percentile(res, 2.5) * 100), float(np.percentile(res, 97.5) * 100)]


G = {}  # shared with the worker processes (fork)


def combo(job):
    """One first stage x one reranker: rows, per-query arrays, missing-score counts. Writes the per-query npz and the K = 50 top-10 lists.
    Order inside the top-K: reranker score, highest first; equal (or missing) scores are ordered by document id. "none" = the first stage's order."""
    f, r = job; DS, task, core, qrels, qorder = G["DS"], G["task"], G["core"], G["qrels"], G["qorder"]; lists = G["fs"][f]; rer = G["rer"]
    rows = []; missing = {}; arr = {}; top10 = {}
    for d in DS:
        if d not in lists or (r != "none" and d not in rer[r]):
            continue
        for K in KS:
            if r == "none" and K != KS[-1]:
                continue  # no reranker: the depth doesn't change the top 10
            run = {}; miss = 0; t10 = {}
            for q in qorder[d]:
                top = [di for di, _ in lists[d].get(q, [])[:K]]
                if r != "none":
                    sc = rer[r][d].get(q, {}); miss += sum(di not in sc for di in top)
                    top = sorted(top, key=lambda di: (-sc.get(di, float("-inf")), di))  # fixed tie-break: score, then document id
                run[q] = {di: float(len(top) - i) for i, di in enumerate(top)}  # ranks as scores: the evaluator sees no ties
                t10[q] = top[:10]
            if K == KS[-1]:
                top10[d] = t10
            if miss:
                missing[f"{f}|{r}|{d}|{K}"] = miss
            pqm = per_query(qrels[d], run); m = np.array([pqm[q] for q in qorder[d]])
            for K2 in (KS if r == "none" else (K,)):
                arr.setdefault((d, K2), m)
                rows.append({"first_stage": f, "reranker": r, "depth": K2, "dataset": d, "task": task[d], "n_queries": len(m),
                             **{k: round(float(m[:, i].mean() * 100), 3) for i, k in enumerate(MET)}, "n_missing_scores": miss})
    done = [d for d in DS if (d, KS[0]) in arr]
    if not done:
        return None
    qk = [f"{d}|{q}" for d in done for q in qorder[d]]; grp = np.array([DS.index(d) for d in done for q in qorder[d]])
    stack = {K: np.concatenate([arr[(d, K)] for d in done]) for K in KS}
    np.savez_compressed(R / "out" / "per_query" / f"{f}__{r}.npz", qkey=np.array(qk), dataset=grp, datasets=np.array(DS),
                        **{f"K{K}": stack[K].astype(np.float32) for K in KS}, metrics=np.array(MET))
    json.dump(top10, open(R / "out" / "top10" / f"{f}__{r}.json", "w"))
    for K in KS:
        for name, sel in (("native4", core), ("all13", DS)):
            if sel and all(d in done for d in sel):
                means = np.array([arr[(d, K)].mean(0) for d in sel]).mean(0) * 100
                rows.append({"first_stage": f, "reranker": r, "depth": K, "dataset": name, "task": name, "n_queries": int(sum(len(qorder[d]) for d in sel)),
                             **{k: round(float(means[i]), 3) for i, k in enumerate(MET)}, "n_missing_scores": 0})
    return rows, {"done": done, "grp": grp, **stack}, missing


def main():
    dsl = json.load(open(R / "datasets.json")); DS = [d["ds"] for d in dsl]; task = {d["ds"]: d["task"] for d in dsl}
    core = [d for d in DS if task[d].split(":")[0] in CORE4]
    qrels = {d: json.load(open(R / "in" / f"{d}.qrels.json")) for d in DS}
    qorder = {d: sorted(qrels[d]) for d in DS}
    # first stages
    fs = {}
    for p in sorted((R / "fs").iterdir()) if (R / "fs").exists() else []:
        got = {d: json.load(open(p / f"{d}.json")) for d in DS if (p / f"{d}.json").exists()}
        if got:
            fs[p.name] = got
    for h, (a, b) in HYBRIDS.items():
        if a in fs and b in fs:
            fs[h] = {d: rrf(fs[a][d], fs[b][d]) for d in DS if d in fs[a] and d in fs[b]}
    # reranker caches
    rer = {}
    for p in sorted((R / "cache").iterdir()) if (R / "cache").exists() else []:
        if ONLY and p.name not in ONLY:
            continue
        got = {}
        for d in DS:
            f = p / f"{d}.jsonl"
            if f.exists():
                sc = {}
                for line in open(f):
                    x = json.loads(line); sc[x["qid"]] = {di: (float(s) if s is not None and s == s else float("-inf")) for di, s in zip(x["dids"], x["scores"])}
                got[d] = sc
        if got:
            rer[p.name] = got
    print(f"{len(DS)} datasets ({len(core)} native-4), {len(fs)} first stages, {len(rer)} rerankers with a cache", flush=True)
    (R / "out" / "per_query").mkdir(parents=True, exist_ok=True); (R / "out" / "top10").mkdir(parents=True, exist_ok=True)
    G.update(DS=DS, task=task, core=core, qrels=qrels, qorder=qorder, fs=fs, rer=rer)
    jobs = [(f, r) for f in fs for r in ["none"] + list(rer)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        res = pool.map(combo, jobs, chunksize=1)
    rows = []; pq = {}; missing = {}
    for (f, r), out in zip(jobs, res):
        if out:
            rows += out[0]; pq[(f, r)] = out[1]; missing.update(out[2])
    # gain over the same first stage without a reranker
    base = {(x["first_stage"], x["dataset"]): x for x in rows if x["reranker"] == "none" and x["depth"] == KS[-1]}
    for x in rows:
        b = base.get((x["first_stage"], x["dataset"]))
        for k in MET:
            x["gain_" + k] = round(x[k] - b[k], 3) if b else ""
    cols = ["first_stage", "reranker", "depth", "dataset", "task", "n_queries", *MET, *["gain_" + k for k in MET], "n_missing_scores"]
    tmp = R / "out" / "combos.csv.tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace(tmp, R / "out" / "combos.csv")
    # summary
    summ = {"n_rows": len(rows), "first_stages": list(fs), "rerankers": list(rer), "datasets": DS, "native4": core, "depths": KS,
            "coverage": {r: sorted(rer[r]) for r in rer}, "complete_rerankers": [r for r in rer if all(d in rer[r] for d in DS)],
            "missing_scores": missing, "bootstrap_resamples": NBOOT}
    for name, sel in (("native4", core), ("all13", DS)):
        agg = sorted([x for x in rows if x["dataset"] == name], key=lambda x: -x["ndcg10"])
        if not agg:
            continue
        top = agg[:20]; summ[name] = {"top": [{k: x[k] for k in ("first_stage", "reranker", "depth", *MET, "gain_ndcg10")} for x in top]}
        seli = [DS.index(d) for d in sel]

        def vec(x):
            p = pq[(x["first_stage"], x["reranker"])]; m = np.isin(p["grp"], seli); return p[x["depth"]][m, 0], p["grp"][m]
        if len(agg) > 1:
            (a, g), (b, _) = vec(agg[0]), vec(agg[1])
            summ[name]["winner_vs_runner_up"] = {"winner": [agg[0][k] for k in ("first_stage", "reranker", "depth")], "runner_up": [agg[1][k] for k in ("first_stage", "reranker", "depth")],
                                                 **boot_diff(a, b, g)}
            summ[name]["winner_vs_runner_up"]["separated"] = bool(summ[name]["winner_vs_runner_up"]["ci95"][0] > 0)
            # every combination that the winner does not beat at 95% (listed as ties)
            ties = []
            for x in agg[1:40]:
                b, _ = vec(x); bd = boot_diff(a, b, g, n=min(NBOOT, 1000))
                if bd["ci95"][0] <= 0:
                    ties.append({"combo": [x[k] for k in ("first_stage", "reranker", "depth")], "ndcg10": x["ndcg10"], **bd})
            summ[name]["tied_with_winner"] = ties
        for x in summ[name]["top"][:10]:
            a, g = vec(x); x["ndcg10_ci95"] = boot_ci(a, g, n=min(NBOOT, 1000))
        # best reranker and depth behind each first stage, best first stage for each reranker
        summ[name]["best_per_first_stage"] = {f: next(({k: x[k] for k in ("reranker", "depth", "ndcg10", "gain_ndcg10")} for x in agg if x["first_stage"] == f), None) for f in fs}
        summ[name]["best_per_reranker"] = {r: next(({k: x[k] for k in ("first_stage", "depth", "ndcg10", "gain_ndcg10")} for x in agg if x["reranker"] == r), None) for r in ["none"] + list(rer)}
        # mean gain of each reranker over the first stages, per depth
        summ[name]["mean_gain_ndcg10"] = {r: {K: round(float(np.mean([x["gain_ndcg10"] for x in agg if x["reranker"] == r and x["depth"] == K])), 3)
                                              for K in KS if any(x["reranker"] == r and x["depth"] == K for x in agg)} for r in rer}
    json.dump(summ, open(R / "out" / "summary.json", "w"), indent=1)
    print(f"wrote {len(rows)} rows -> {R / 'out' / 'combos.csv'}; complete rerankers: {len(summ['complete_rerankers'])}/{len(rer)}", flush=True)
    for name in ("native4", "all13"):
        if name in summ:
            print(name, "top 5:"); [print("  ", x["first_stage"], "+", x["reranker"], f"K={x['depth']}", x["ndcg10"], f"(gain {x['gain_ndcg10']})") for x in summ[name]["top"][:5]]
            if "winner_vs_runner_up" in summ[name]:
                print("   winner vs runner-up:", summ[name]["winner_vs_runner_up"])


if __name__ == "__main__":
    main()
