"""Estimate the tie/rounding noise of the bf16 ranking used by worker.py (dense_topk) on sets whose embeddings we still have.
For each item (same items.json format as fp32_rescore.py): fp32 exact search vs a CPU emulation of dense_topk
(bf16 query/doc vectors, bf16 score matrix, top-101, worker.to_run), both scored with gen_score.evaluate at full dim.
CPU only (torch CPU bf16 matmul). Usage: python fp32_bf16_noise.py <items.json> <out.json> [n_procs]"""
import os, sys, json
from multiprocessing import get_context

K = 100


def one(it):
    import numpy as np, torch
    from gen_score import evaluate, search, norm
    import data
    corpus, queries, qrels = data.load_task(it["task"])
    if "npz" in it:
        z = np.load(it["npz"]); D, Q = z["D"], z["Q"]
    else:
        D = np.concatenate([np.load(f) for f in it["docs"]]); Q = np.load(it["queries"])
    D, Q = np.nan_to_num(D.astype(np.float32)), np.nan_to_num(Q.astype(np.float32))
    qids, dids = [q["id"] for q in queries], [d["id"] for d in corpus]
    if "ids_npz" in it:
        z = np.load(it["ids_npz"]); qids, dids = [str(x) for x in z["qids"]], [str(x) for x in z["dids"]]
    Q, D = norm(Q), norm(D)
    fp32 = evaluate(qrels, search(Q, D, qids, dids))
    Dt = torch.from_numpy(D).to(torch.bfloat16); run = {}
    for i in range(0, len(Q), 1024):
        s = (torch.from_numpy(Q[i:i + 1024]).to(torch.bfloat16) @ Dt.T).float()   # bf16 output, as on the GPU
        v, ix = s.topk(min(K + 1, s.shape[1]), dim=1)
        for r in range(len(v)):
            qid, res = qids[i + r], {}
            for j, sc in zip(ix[r].tolist(), v[r].tolist()):
                if dids[j] != qid:
                    res[dids[j]] = float(sc)
                if len(res) >= K:
                    break
            run[qid] = res
    bf16 = evaluate(qrels, run)
    out = {"model": it["model"], "task": it["task"], "n_docs": len(dids), "fp32": fp32, "bf16": bf16}
    print(it["model"], it["task"], "ndcg fp32 %.3f bf16 %.3f" % (fp32["ndcg10"], bf16["ndcg10"]), flush=True)
    return out


if __name__ == "__main__":
    items = json.load(open(sys.argv[1])); nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    seen, uniq = set(), []
    for it in items:  # one per (model, task)
        if (it["model"], it["task"]) not in seen:
            seen.add((it["model"], it["task"])); uniq.append(it)
    uniq.sort(key=lambda it: -it.get("size", 0))
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(max(1, os.cpu_count() // nproc))
    with get_context("spawn").Pool(nproc) as p:
        res = p.map(one, uniq, chunksize=1)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print("ALL_DONE", len(res), flush=True)
