"""Inputs for the reranker combination benchmark (see SPEC.md): query samples, first-stage top-50 lists, candidate union.

  rr_inputs.py sample                      fixed sample of up to 300 queries per dataset (seed 0) -> datasets.json, sample/<ds>.json
  rr_inputs.py stored <fs_key> <emb_dir>   exact fp32 cosine search over stored embeddings (<ds>__docs.npy / <ds>__queries.npy)
  rr_inputs.py encode <fs_key> <spec>      encode the corpus + the sampled queries with the harness recipe (zoo.py / m3.py), exact search
  rr_inputs.py bm25                        BM25 (pyvi tokens, bm25s, k1 = 1.5, b = 0.75), same recipe as bm25_run.py
  rr_inputs.py union                       union of all first stages -> in/<ds>.{queries,docs,pairs}.jsonl, in/<ds>.qrels.json, union_stats.json,
                                           sanity.json (nDCG@10 of each first stage on the sample)
Env: RR (output dir, default ~/embed4090/rr), EMBED_DATA (task pickles), PYTHONPATH with the harness (data.py, worker.py, zoo.py, m3.py).
"""
import os, sys, json, random, time
from pathlib import Path
import numpy as np

RR = Path(os.path.expanduser(os.environ.get("RR", "~/embed4090/rr")))
NQ, K = 300, 50
TASKS = ["ZacLegalTextRetrieval", "TVPLRetrieval", "GreenNodeTableMarkdownRetrieval", "WebFAQRetrieval:vie", "VieQuADRetrieval",
         "MLQARetrieval:vie-vie", "XQuADRetrieval:vi", "BelebeleRetrieval:vie_Latn-vie_Latn", "PublicHealthQA:vietnamese",
         "SciFact-VN", "NFCorpus-VN", "ArguAna-VN", "FiQA2018-VN"]
FIRST = ["bm25", "embeddinggemma-300m", "bge-m3", "aiteamvn-vn-v2", "jina-v5-small", "pplx-embed-v2-context-0.6b",
         "nemotron35-8b-nvfp4", "nemotron35-8b"]


def ds_key(task):
    return task.replace(":", "__")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(task):
    import data
    return data.load_task(task)


def sample_idx(task, n):
    """Indices (into the task's query list, in its stored order) of the sampled queries."""
    if n <= NQ:
        return list(range(n))
    return sorted(random.Random(0).sample(range(n), NQ))


def cmd_sample():
    (RR / "sample").mkdir(parents=True, exist_ok=True)
    out = []
    for t in TASKS:
        corpus, queries, qrels = load(t)
        idx = sample_idx(t, len(queries))
        json.dump({"task": t, "idx": idx, "qids": [queries[i]["id"] for i in idx]}, open(RR / "sample" / f"{ds_key(t)}.json", "w"))
        out.append({"ds": ds_key(t), "task": t, "n_queries": len(idx), "n_queries_full": len(queries), "n_docs": len(corpus)})
        log(t, len(idx), "of", len(queries), "queries;", len(corpus), "docs")
    json.dump(out, open(RR / "datasets.json", "w"), indent=1)
    log("total sampled queries", sum(o["n_queries"] for o in out))


def topk(Q, D, qids, dids):
    """Exact fp32 cosine search. Returns {qid: [[did, score], ...]} best first, top-K, self-hits dropped (mteb convention, as worker.to_run)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Q = torch.nn.functional.normalize(torch.from_numpy(np.nan_to_num(np.asarray(Q, dtype=np.float32))).to(dev), dim=-1)
    k = min(K + 1, len(dids))
    best_s = torch.full((len(Q), 0), 0.0, device=dev); best_i = torch.zeros((len(Q), 0), dtype=torch.long, device=dev)
    for s0 in range(0, len(dids), 65536):  # corpus in chunks: fp32 scores, running top-k
        Dc = torch.nn.functional.normalize(torch.from_numpy(np.nan_to_num(np.asarray(D[s0:s0 + 65536], dtype=np.float32))).to(dev), dim=-1)
        S = Q @ Dc.T
        S = torch.cat([best_s, S], 1); I = torch.cat([best_i, torch.arange(s0, s0 + Dc.shape[0], device=dev)[None].expand(len(Q), -1)], 1)
        v, ix = S.topk(min(k, S.shape[1]), dim=1)
        best_s, best_i = v, torch.gather(I, 1, ix)
    best_s, best_i = best_s.cpu().numpy(), best_i.cpu().numpy()
    run = {}
    for r, q in enumerate(qids):
        row = [[dids[j], float(s)] for j, s in zip(best_i[r], best_s[r]) if dids[j] != q][:K]
        run[q] = row
    return run


def save_fs(fs, task, run):
    d = RR / "fs" / fs; d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{ds_key(task)}.json.tmp"; json.dump(run, open(tmp, "w")); tmp.rename(d / f"{ds_key(task)}.json")


def sample_of(task):
    return json.load(open(RR / "sample" / f"{ds_key(task)}.json"))


def cmd_stored(fs, emb_dir):
    emb = Path(os.path.expanduser(emb_dir))
    for t in TASKS:
        corpus, queries, _ = load(t); s = sample_of(t)
        D = np.load(emb / f"{ds_key(t)}__docs.npy", mmap_mode="r"); Qa = np.load(emb / f"{ds_key(t)}__queries.npy", mmap_mode="r")
        assert D.shape[0] == len(corpus) and Qa.shape[0] == len(queries), (t, D.shape, len(corpus), Qa.shape, len(queries))
        run = topk(np.asarray(Qa[s["idx"]]), D, s["qids"], [d["id"] for d in corpus])
        save_fs(fs, t, run); log("FS", fs, t, "dim", D.shape[1], D.dtype)


def cmd_encode(fs, spec):
    os.environ.setdefault("RESULTS", os.path.expanduser("~/embed4090/nm/q"))
    _argv, sys.argv = sys.argv, [sys.argv[0], "rrfs"]  # worker.py reads its worker id from argv[1]
    import worker, data
    sys.argv = _argv
    enc = worker.make_enc(spec)
    for t in TASKS:
        if (RR / "fs" / fs / f"{ds_key(t)}.json").exists():
            continue
        corpus, queries, _ = load(t); s = sample_of(t)
        qtext = [queries[i]["text"] for i in s["idx"]]
        t0 = time.time()
        if spec.startswith("bge-m3"):  # dense head only (the leaderboard's bge-m3 row), same texts as m3.run_m3
            De = enc.encode([data.doc_plain(d) for d in corpus], sparse=False)[0]
            Qe = enc.encode(qtext, sparse=False)[0]
        else:
            De = enc.encode_docs(corpus); Qe = enc.encode_queries(qtext, t)
        nan = int(np.isnan(De).any(1).sum() + np.isnan(Qe).any(1).sum())
        save_fs(fs, t, topk(Qe, De, s["qids"], [d["id"] for d in corpus]))
        log("FS", fs, t, "docs", len(corpus), "nan", nan, f"{time.time() - t0:.0f}s")
    log("ENCODE_DONE", fs)


def cmd_bm25():
    import re
    from multiprocessing import Pool
    import bm25s
    import bm25_run  # same tokenizer (pyvi, lower-cased, punctuation-only tokens dropped)
    NP = int(os.environ.get("BM25_PROCS", 46))
    for t in TASKS:
        corpus, queries, _ = load(t); s = sample_of(t)
        import data
        with Pool(NP) as p:
            D = p.map(bm25_run.toks, [data.doc_plain(d) for d in corpus], chunksize=64)
            Q = p.map(bm25_run.toks, [queries[i]["text"] for i in s["idx"]], chunksize=64)
        vocab = {}
        Di = [[vocab.setdefault(w, len(vocab)) for w in x] for x in D]
        Qi = [[vocab[w] for w in x if w in vocab] or [0] for x in Q]
        m = bm25s.BM25(k1=1.5, b=0.75); m.index(bm25s.tokenization.Tokenized(ids=Di, vocab=vocab), show_progress=False)
        I, S = m.retrieve(bm25s.tokenization.Tokenized(ids=Qi, vocab=vocab), k=min(K + 1, len(corpus)), show_progress=False, n_threads=NP)
        dids = [d["id"] for d in corpus]
        run = {q: [[dids[j], float(sc)] for j, sc in zip(I[r], S[r]) if dids[j] != q][:K] for r, q in enumerate(s["qids"])}
        save_fs("bm25", t, run); log("FS bm25", t)


def cmd_union():
    import pytrec_eval
    (RR / "in").mkdir(parents=True, exist_ok=True)
    import data
    stats, sanity = {}, {}
    for t in TASKS:
        k = ds_key(t); corpus, queries, qrels = load(t); s = sample_of(t)
        runs = {fs: json.load(open(RR / "fs" / fs / f"{k}.json")) for fs in FIRST}
        for fs, r in runs.items():
            assert set(r) == set(s["qids"]), (fs, t, len(r))
            assert all(len(v) >= min(K, len(corpus) - 1) for v in r.values()), (fs, t)
        s["qids"] = list(dict.fromkeys(s["qids"]))  # unique ids, order kept
        qr = {q: qrels[q] for q in s["qids"]}
        ev = pytrec_eval.RelevanceEvaluator(qr, {"ndcg_cut.10", "recall.50"})
        for fs, r in runs.items():
            e = ev.evaluate({q: {d: sc for d, sc in v} for q, v in r.items()})
            sanity.setdefault(fs, {})[k] = {"ndcg10": float(np.mean([x["ndcg_cut_10"] for x in e.values()]) * 100),
                                            "recall50": float(np.mean([x["recall_50"] for x in e.values()]) * 100)}
        pairs = {q: sorted({d for r in runs.values() for d, _ in r[q]}) for q in s["qids"]}
        used = set().union(*pairs.values())
        sizes = np.array([len(v) for v in pairs.values()])
        # share of relevant documents that are inside the union (upper bound for every combination)
        rel_tot = sum(sum(1 for v in qr[q].values() if v > 0) for q in s["qids"])
        rel_in = sum(sum(1 for d, v in qr[q].items() if v > 0 and d in set(pairs[q])) for q in s["qids"])
        with open(RR / "in" / f"{k}.queries.jsonl", "w") as f:
            # a few datasets repeat a query id (Zalo Legal, FiQA-VN); runs are keyed by id, so the last occurrence is the one searched
            last = {queries[i]["id"]: queries[i]["text"] for i in s["idx"]}
            for q in pairs:
                f.write(json.dumps({"qid": q, "text": last[q]}, ensure_ascii=False) + "\n")
        with open(RR / "in" / f"{k}.docs.jsonl", "w") as f:
            for d in corpus:
                if d["id"] in used:
                    f.write(json.dumps({"did": d["id"], "text": data.doc_plain(d)}, ensure_ascii=False) + "\n")
        with open(RR / "in" / f"{k}.pairs.jsonl", "w") as f:
            for q in pairs:
                f.write(json.dumps({"qid": q, "dids": pairs[q]}) + "\n")
        json.dump(qr, open(RR / "in" / f"{k}.qrels.json", "w"))
        stats[k] = {"task": t, "n_queries": len(pairs), "pairs": int(sizes.sum()), "union_mean": float(sizes.mean()),
                    "union_median": float(np.median(sizes)), "union_max": int(sizes.max()), "union_min": int(sizes.min()),
                    "n_docs_union": len(used), "n_docs_corpus": len(corpus), "relevant_in_union_pct": 100 * rel_in / max(1, rel_tot)}
        log("UNION", k, stats[k])
    ds = json.load(open(RR / "datasets.json"))
    for d in ds:
        d["n_queries"] = stats[d["ds"]]["n_queries"]  # unique query ids
    json.dump(ds, open(RR / "datasets.json", "w"), indent=1)
    tot = sum(v["pairs"] for v in stats.values()); nq = sum(v["n_queries"] for v in stats.values())
    json.dump({"total_pairs": tot, "total_queries": nq, "union_mean_per_query": tot / nq, "first_stages": FIRST, "top_k": K,
               "datasets": stats}, open(RR / "union_stats.json", "w"), indent=1)
    json.dump(sanity, open(RR / "sanity.json", "w"), indent=1)
    log("TOTAL pairs", tot, "queries", nq, "mean union", round(tot / nq, 1))


if __name__ == "__main__":
    c = sys.argv[1]
    {"sample": cmd_sample, "stored": lambda: cmd_stored(sys.argv[2], sys.argv[3]), "encode": lambda: cmd_encode(sys.argv[2], sys.argv[3]),
     "bm25": cmd_bm25, "union": cmd_union}[c]()
