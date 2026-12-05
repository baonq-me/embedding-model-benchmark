"""Local (CPU) merge + exact search + metrics for Qwen3-8B, per set as soon as all its shards are here.
Writes results/metrics/qwen3-8b__<task>.jsonl (and qwen3-8b#L2048__...) in the report's format; Telegram per set; final report at the end."""
import os, json, time, subprocess, urllib.request, urllib.parse
from pathlib import Path
import numpy as np, pytrec_eval
os.environ.setdefault("EMBED_DATA", "~/embed/run2/data_relay")
import data

ROOT = Path(os.path.expanduser(os.environ.get("SCORE_ROOT", "~/embed/run2"))); R8 = ROOT / "r8b"; MET = ROOT / "results" / "metrics"
MET.mkdir(parents=True, exist_ok=True)
STATE = R8 / "score_state.json"
st = json.loads(STATE.read_text()) if STATE.exists() else {"scored": [], "final": False, "start": time.time(), "hb": 0}
K = 100


def tg(msg):
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    print("[tg]", msg, flush=True)
    if tok and chat:
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage",
                                   urllib.parse.urlencode({"chat_id": chat, "text": msg[:4000]}).encode(), timeout=30).read()
        except Exception as e:
            print("tg fail", e)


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
    for i in range(0, len(Q), 512):
        S = Q[i:i + 512] @ D.T
        ix = np.argpartition(-S, min(K + 1, S.shape[1] - 1), axis=1)[:, :K + 1]
        for r in range(len(S)):
            o = ix[r][np.argsort(-S[r, ix[r]])]
            qid = qids[i + r]
            run[qid] = {dids[j]: float(S[r, j]) for j in o if dids[j] != qid}
    return run


def norm(X, d=None):
    X = X[:, :d] if d else X
    return X / np.linalg.norm(X, axis=1, keepdims=True)


jobs = json.load(open(R8 / "jobs.json"))
done = {p.stem for p in (R8 / "done").glob("*.done")}
failed = {p.stem for p in (R8 / "done").glob("*.failed")} - done
groups = {}
for j in jobs:
    groups.setdefault((j["L"], j["task"]), []).append(j)

for (L, task), js in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1])):
    key = f"L{L}__{task}"
    if key in st["scored"] or not all(j["id"] in done for j in js):
        continue
    if L == 2048 and f"L512__{task}" not in st["scored"] and not all(x["id"] in done for x in groups[(512, task)] if x["type"] == "queries"):
        continue
    t0 = time.time()
    corpus, queries, qrels = data.load_task(task)
    edir = R8 / "emb" / f"L{L}" / task.replace(":", "_")
    D = np.concatenate([np.load(edir / f"docs_{j['start']:07d}.npy") for j in sorted(js, key=lambda x: x["start"]) if j["type"] == "docs"]).astype(np.float32)
    Q = np.load(R8 / "emb" / "L512" / task.replace(":", "_") / "queries.npy").astype(np.float32)
    assert len(D) == len(corpus) and len(Q) == len(queries), (len(D), len(corpus), len(Q), len(queries))
    # bad-row counts on the RAW arrays, before nan_to_num (NaN or Inf; all-zero rows counted separately)
    nan_d, nan_q = int((~np.isfinite(D)).any(1).sum()), int((~np.isfinite(Q)).any(1).sum())
    nan, zero = nan_d + nan_q, int((D == 0).all(1).sum() + (Q == 0).all(1).sum())
    D, Q = np.nan_to_num(D), np.nan_to_num(Q)
    qids, dids = [q["id"] for q in queries], [d["id"] for d in corpus]
    stats = [json.loads((R8 / "done" / f"{j['id']}.done").read_text()) for j in js]
    enc_s = sum(s["s"] for s in stats)
    model = "qwen3-8b" if L == 512 else "qwen3-8b#L2048"
    base = {"model": model, "hf": "Qwen/Qwen3-Embedding-8B", "task": task, "dtype": "bf16", "max_len": L, "n_docs": len(corpus),
            "n_queries": len(queries), "enc_docs_s": enc_s, "docs_per_s": len(corpus) / max(enc_s, 1e-9), "nan_rows": nan,
            "nan_rows_docs": nan_d, "nan_rows_queries": nan_q, "zero_rows": zero, "ranking": "fp32-cpu",
            "peak_vram_gib": max(s.get("vram", 0) for s in stats), "gpus": sorted({s["gpu"] for s in stats})}
    recs = [{**base, "dim": D.shape[1], **evaluate(qrels, search(Q, D, qids, dids))}]
    if L == 512:
        for d in (1024, 512, 256):
            recs.append({**base, "dim": d, "mrl": True, **evaluate(qrels, search(norm(Q, d), norm(D, d), qids, dids))})
    with open(MET / f"{model}__{task.replace(':', '_')}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    st["scored"].append(key); STATE.write_text(json.dumps(st))
    r = recs[0]
    tg(f"📊 Qwen3-8B · {task.split(':')[0]} (L{L})\n  nDCG@10 {r['ndcg10']:.1f} · P@1 {r['p1']:.1f} · MRR@10 {r['mrr10']:.1f} · R@100 {r['recall100']:.1f}\n"
       f"  {len(js)} jobs on GPUs {','.join(base['gpus'])} · NaN {nan} · scored in {time.time()-t0:.0f}s")

for f in sorted(failed - set(st.get("failed_seen", []))):
    tg(f"⚠️ Qwen3-8B shard failed (re-queued for another GPU): {f}")
    st.setdefault("failed_seen", []).append(f)

now = time.time()
if now - st["hb"] > 1800 and not st["final"]:
    left = sum(j["sec"] for j in jobs if j["id"] not in done)
    tg(f"💓 Qwen3-8B: {len(done)}/{len(jobs)} shard jobs done · {len(st['scored'])}/{len(groups)} sets scored · ≈ {left/60/2.5:.0f} min of work left on 3 GPUs")
    st["hb"] = now

if len(st["scored"]) == len(groups) and not st["final"]:
    st["final"] = True; STATE.write_text(json.dumps(st))
    tg(f"🏁 Qwen3-8B finished: {len(groups)} sets scored in {(now - st['start'])/3600:.2f} h.")
STATE.write_text(json.dumps(st))
