"""Generic CPU scorer (runs on <server-b>): per-set embeddings -> exact fp32 top-100 -> metrics (+ Matryoshka dims) -> metrics jsonl + top-10 jsonl.gz.
Usage: python gen_score.py <emb_dir> <model_key> <hf_label> <out_dir> [dims...]
Importable: evaluate / search / norm / row_stats are reused by rescore_run1.py."""
import os, sys, json, gzip
from pathlib import Path
import numpy as np, pytrec_eval

K = 100


def evaluate(qrels, run):
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10", "recall.100", "P.1"}).evaluate(run)
    m = lambda k: float(np.mean([v[k] for v in ev.values()]) * 100)
    mrr = []
    for q, docs in run.items():
        rel = {d for d, s in qrels.get(q, {}).items() if s > 0}
        top = sorted(docs.items(), key=lambda x: -x[1])[:10]
        mrr.append(next((1 / (i + 1) for i, (d, _) in enumerate(top) if d in rel), 0.0))
    return {"ndcg10": m("ndcg_cut_10"), "p1": m("P_1"), "mrr10": float(np.mean(mrr) * 100), "recall10": m("recall_10"), "recall100": m("recall_100")}


def search(Q, D, qids, dids):
    run = {}
    for i in range(0, len(Q), 1024):
        S = Q[i:i + 1024] @ D.T
        ix = np.argpartition(-S, min(K + 1, S.shape[1] - 1), axis=1)[:, :K + 1]
        for r in range(len(S)):
            o = ix[r][np.argsort(-S[r, ix[r]])]; qid = qids[i + r]
            run[qid] = {dids[j]: float(S[r, j]) for j in o if dids[j] != qid}
    return run


norm = lambda X, d=None: (X[:, :d] if d else X) / np.linalg.norm(X[:, :d] if d else X, axis=1, keepdims=True)


def row_stats(D, Q):
    """Count bad rows on the RAW arrays, i.e. BEFORE np.nan_to_num (counting after it always gave 0).
    nan_rows* = rows with any NaN/Inf; zero_rows = all-zero rows (their cosine is undefined)."""
    bad = lambda X: int((~np.isfinite(X)).any(1).sum())
    nd, nq = bad(D), bad(Q)
    return {"nan_rows": nd + nq, "nan_rows_docs": nd, "nan_rows_queries": nq,
            "zero_rows": int((D == 0).all(1).sum() + (Q == 0).all(1).sum())}


def main():
    import data
    emb, model, label, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    dims = [int(x) for x in sys.argv[5:]]
    (out / "metrics").mkdir(parents=True, exist_ok=True); (out / "top10" / model).mkdir(parents=True, exist_ok=True)
    for f in sorted(emb.glob("*__docs.npy")):
        key = f.name[:-len("__docs.npy")]; task = key.replace("__", ":")
        mf = out / "metrics" / f"{model}__{task.replace(':', '_')}.jsonl"
        if mf.exists():
            continue
        corpus, queries, qrels = data.load_task(task)
        D = np.load(f).astype(np.float32); Q = np.load(emb / f"{key}__queries.npy").astype(np.float32)
        stats = row_stats(D, Q)
        D, Q = np.nan_to_num(D), np.nan_to_num(Q)
        qids, dids = [q["id"] for q in queries], [d["id"] for d in corpus]
        base = {"model": model, "hf": label, "task": task, "dtype": os.environ.get("GEN_DTYPE", "api"), "max_len": 512, "n_docs": len(corpus), "n_queries": len(queries),
                **stats, "ranking": "fp32-cpu"}
        run = search(norm(Q), norm(D), qids, dids)
        recs = [{**base, "dim": D.shape[1], **evaluate(qrels, run)}]
        for d in dims:
            recs.append({**base, "dim": d, "mrl": True, **evaluate(qrels, search(norm(Q, d), norm(D, d), qids, dids))})
        with gzip.open(out / "top10" / model / f"{task.replace(':', '_')}.jsonl.gz", "wt") as fo:
            for q, v in run.items():
                fo.write(json.dumps({"qid": q, "top10": [[d, round(s, 5)] for d, s in sorted(v.items(), key=lambda x: -x[1])[:10]]}) + "\n")
        mf.write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"[tg] 📊 {model} · {task.split(':')[0]}\n  nDCG@10 {recs[0]['ndcg10']:.1f} · P@1 {recs[0]['p1']:.1f} · MRR@10 {recs[0]['mrr10']:.1f} · R@100 {recs[0]['recall100']:.1f}"
              + (f" · ⚠️ NaN/Inf rows {stats['nan_rows']}, zero rows {stats['zero_rows']}" if stats["nan_rows"] or stats["zero_rows"] else ""), flush=True)
    print("SCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
