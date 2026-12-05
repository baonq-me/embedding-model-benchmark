"""Quality runs: encode (cached), dense retrieval, metrics, MRL ablation, BGE-M3 hybrid."""
import sys, time, json, pickle, gc
import numpy as np, torch, pytrec_eval
from common import RES, CACHE, append_jsonl, tg
import models, data

spec = sys.argv[1]
tasks = sys.argv[2].split(",")
OUT = RES / "quality" / f"{spec}.jsonl"
K = 100
MRL = {"qwen": [1024, 512, 256], "eg2": [512, 256, 128]}


def evaluate(qrels, run):
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"})
    r = ev.evaluate(run)
    nd = np.mean([v["ndcg_cut_10"] for v in r.values()])
    rc = np.mean([v["recall_100"] for v in r.values()])
    mrr = []
    for q, docs in run.items():
        rel = {d for d, s in qrels.get(q, {}).items() if s > 0}
        top = sorted(docs.items(), key=lambda x: -x[1])[:10]
        mrr.append(next((1 / (i + 1) for i, (d, _) in enumerate(top) if d in rel), 0.0))
    return {"ndcg10": float(nd * 100), "recall100": float(rc * 100), "mrr10": float(np.mean(mrr) * 100)}


def topk_dense(Q, D, qids, dids, k=K):
    Dt = torch.from_numpy(D).cuda().half()
    run, cand = {}, {}
    for i in range(0, len(Q), 256):
        q = torch.from_numpy(Q[i:i + 256]).cuda().half()
        s = (q @ Dt.T).float()
        v, ix = s.topk(min(k + 1, s.shape[1]), dim=1)
        v, ix = v.cpu().numpy(), ix.cpu().numpy()
        for r in range(len(q)):
            qid = qids[i + r]
            res = {dids[j]: float(x) for j, x in zip(ix[r], v[r]) if dids[j] != qid}  # mteb drops self-hits
            res = dict(list(res.items())[:k])
            run[qid] = res
            cand[qid] = [j for j in ix[r] if dids[j] != qid][:k]
    del Dt; torch.cuda.empty_cache()
    return run, cand


def renorm(X, d):
    X = X[:, :d]
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def sparse_matrix(sp, V=250002):
    from scipy.sparse import csr_matrix
    rows, cols, vals = [], [], []
    for i, s in enumerate(sp):
        rows += [i] * len(s); cols += list(s.keys()); vals += list(s.values())
    return csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(sp), V))


def run_task(m, task):
    corpus, queries, qrels = data.load_task(task)
    qids, dids = [q["id"] for q in queries], [d["id"] for d in corpus]
    cdir = CACHE / spec; cdir.mkdir(exist_ok=True)
    cf = cdir / f"{task}.pkl"
    info = {"spec": spec, "task": task, "n_docs": len(corpus), "n_queries": len(queries)}
    if cf.exists():
        C = pickle.load(open(cf, "rb"))
    else:
        doc_tok = m.tok([models.doc_plain(d) for d in corpus], add_special_tokens=False)["input_ids"]
        lens = np.array([len(x) for x in doc_tok])
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        enc = m.encode_docs(corpus)
        torch.cuda.synchronize(); td = time.time() - t
        t = time.time()
        qe = m.encode_queries([q["text"] for q in queries], task)
        tq = time.time() - t
        C = {"docs": enc, "q": qe, "enc_s": td, "q_s": tq, "tok_mean": float(lens.mean()),
             "tok_p95": float(np.percentile(lens, 95)), "frac_gt512": float((lens > 510).mean()),
             "tok_total": int(np.minimum(lens, 510).sum()), "peak_vram": torch.cuda.max_memory_allocated() / 2**30}
        pickle.dump(C, open(cf, "wb"), protocol=4)
    info.update({k: C[k] for k in ("enc_s", "q_s", "tok_mean", "tok_p95", "frac_gt512", "tok_total", "peak_vram")})
    info["docs_s"] = len(corpus) / C["enc_s"]
    D = C["docs"]["dense"]
    Q = C["q"][0] if isinstance(C["q"], tuple) else C["q"]
    info["nan_docs"] = int(np.isnan(D).any(1).sum()); info["nan_q"] = int(np.isnan(Q).any(1).sum())
    D = np.nan_to_num(D); Q = np.nan_to_num(Q)
    run, cand = topk_dense(Q, D, qids, dids)
    res = {**info, "mode": "dense", "dim": D.shape[1], **evaluate(qrels, run)}
    append_jsonl(OUT, res); print(json.dumps(res), flush=True)
    out = [res]
    for d in MRL.get(spec.split("-")[0], []):
        r2, _ = topk_dense(renorm(Q, d), renorm(D, d), qids, dids)
        rr = {"spec": spec, "task": task, "mode": "dense", "dim": d, **evaluate(qrels, r2)}
        append_jsonl(OUT, rr); out.append(rr)
    if spec.startswith("bgem3"):
        out += hybrid(m, task, corpus, queries, qrels, qids, dids, C, Q, D, cand)
    return out


def hybrid(m, task, corpus, queries, qrels, qids, dids, C, Q, D, dense_cand):
    t0 = time.time()
    Qs = sparse_matrix(C["q"][1]); Ds = sparse_matrix(C["docs"]["sparse"]).T.tocsc()
    S_sp = (Qs @ Ds).toarray() if len(qids) * len(dids) < 3e8 else None
    run_sp, cand = {}, {}
    for i, qid in enumerate(qids):
        s = S_sp[i] if S_sp is not None else (Qs[i] @ Ds).toarray()[0]
        ix = np.argpartition(-s, K + 1)[:K + 1]
        ix = ix[np.argsort(-s[ix])]
        ix = [j for j in ix if dids[j] != qid][:K]
        run_sp[qid] = {dids[j]: float(s[j]) for j in ix}
        cand[qid] = sorted(set(ix) | set(dense_cand[qid]))
    out = []
    res = {"spec": spec, "task": task, "mode": "sparse", **evaluate(qrels, run_sp)}
    append_jsonl(OUT, res); out.append(res)
    # candidate scores: dense, sparse, colbert for union(dense top100, sparse top100)
    pairs = {qid: np.array(cand[qid]) for qid in qids}
    dense_s = {qid: Q[i] @ D[pairs[qid]].T for i, qid in enumerate(qids)}
    sp_s = {}
    for i, qid in enumerate(qids):
        sp_s[qid] = S_sp[i][pairs[qid]] if S_sp is not None else (Qs[i] @ Ds[:, pairs[qid]]).toarray()[0]
    # ColBERT: re-encode queries + candidate docs with colbert head, chunked over docs
    _, _, qc = m._encode([q["text"] for q in queries], False, True)
    qc_t = [torch.from_numpy(x).cuda() for x in qc]
    need = {}
    for i, qid in enumerate(qids):
        for pos, j in enumerate(pairs[qid]):
            need.setdefault(int(j), []).append((i, pos))
    col_s = {qid: np.zeros(len(pairs[qid]), np.float32) for qid in qids}
    docs_needed = sorted(need)
    for c in range(0, len(docs_needed), 2048):
        chunk = docs_needed[c:c + 2048]
        _, _, dc = m._encode([models.doc_plain(corpus[j]) for j in chunk], False, True)
        for j, v in zip(chunk, dc):
            dv = torch.from_numpy(v).cuda()
            for i, pos in need[j]:
                s = (qc_t[i] @ dv.T).float().max(1).values.mean()
                col_s[qids[i]][pos] = s.item()
    info = {"colbert_docs": len(docs_needed), "hybrid_s": time.time() - t0}

    def fused(w):
        run = {}
        for qid in qids:
            s = w[0] * dense_s[qid] + w[1] * sp_s[qid] + w[2] * col_s[qid]
            o = np.argsort(-s)[:K]
            run[qid] = {dids[pairs[qid][j]]: float(s[j]) for j in o}
        return run

    combos = {"multivector": (0, 0, 1), "dense+sparse": (1, 0.3, 0), "all": (1, 0.3, 1),
              "dense+sparse(long)": (0.2, 0.8, 0), "all(long)": (0.15, 0.5, 0.35),
              "dense(rerank)": (1, 0, 0)}
    if task.startswith("ZacLegal"):
        for w2 in (0.1, 0.2, 0.5, 0.8, 1.0, 1.5):
            combos[f"grid d+s w2={w2}"] = (1, w2, 0)
            combos[f"grid all w2={w2}"] = (1, w2, 1)
    for name, w in combos.items():
        res = {"spec": spec, "task": task, "mode": name, "w": w, **evaluate(qrels, fused(w)), **info}
        append_jsonl(OUT, res); out.append(res)
    return out


if __name__ == "__main__":
    m = models.load(spec)
    allres = []
    for task in tasks:
        t = time.time()
        try:
            r = run_task(m, task)
        except Exception as e:
            import traceback; traceback.print_exc()
            tg(f"❌ {spec} on {task} failed: {type(e).__name__}: {str(e)[:300]}")
            continue
        allres += r
        d = r[0]
        extra = ""
        if spec.startswith("bgem3"):
            g = {x["mode"]: x for x in r}
            extra = (f"\n  sparse {g['sparse']['ndcg10']:.1f} · multivec {g['multivector']['ndcg10']:.1f} · "
                     f"d+s {g['dense+sparse']['ndcg10']:.1f} · all {g['all']['ndcg10']:.1f}")
        tg(f"📊 {spec} · {task}\n  nDCG@10 {d['ndcg10']:.2f} · R@100 {d['recall100']:.2f} · MRR@10 {d['mrr10']:.2f}"
           f"\n  {d['n_docs']} docs encoded in {d['enc_s']:.0f}s ({d['docs_s']:.0f} docs/s), NaN docs={d['nan_docs']}{extra}"
           f"\n  task wall time {time.time()-t:.0f}s")
        gc.collect(); torch.cuda.empty_cache()
