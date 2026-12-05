"""Step-0 probe per OpenRouter embedding model: dim, norm, input_type effect, billed tokens vs cl100k, cost, latency."""
import os, sys, json, time, urllib.request, urllib.error
from pathlib import Path
import numpy as np, tiktoken
P = Path("~/embed/run2"); os.environ.setdefault("EMBED_DATA", str(P / "data_relay")); sys.path.insert(0, str(P)); import data
KEY = (Path.home() / ".config/embed-bench/openrouter_key").read_text().strip(); enc = tiktoken.get_encoding("cl100k_base")
c, q, _ = data.load_task("ZacLegalTextRetrieval")
docs = [enc.decode(enc.encode(data.doc_plain(d))[:512]) for d in c[:8]]; qs = [x["text"] for x in q[:8]]
ntok = sum(len(enc.encode(x)) for x in docs)
def call(m, inp, it=None):
    b = {"model": m, "input": inp, "encoding_format": "float"}
    if it: b["input_type"] = it
    r = urllib.request.Request("https://openrouter.ai/api/v1/embeddings", json.dumps(b).encode(), {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t = time.time()
    try: o = json.load(urllib.request.urlopen(r, timeout=120))
    except urllib.error.HTTPError as e: return None, {"err": f"HTTP {e.code} {e.read().decode(errors='replace')[:200]}"}, 0
    if "data" not in o: return None, {"err": str(o)[:200]}, 0
    return np.array([d["embedding"] for d in sorted(o["data"], key=lambda d: d["index"])], np.float32), {**o.get("usage", {}), "provider": o.get("provider")}, time.time() - t
for m in sys.argv[1:]:
    Dn, u, dt = call(m, docs)
    if Dn is None: print(json.dumps({"model": m, **u})); continue
    Dd, ud, _ = call(m, docs, "document"); Qq, _, _ = call(m, qs, "query"); Qn, _, _ = call(m, qs); Qs, _, _ = call(m, qs, "search_query")
    cos = lambda A, B: float(np.mean(np.sum(A * B, 1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1))) if A is not None and B is not None else None
    print(json.dumps({"model": m, "provider": u.get("provider"), "dim": Dn.shape[1], "norm": round(float(np.linalg.norm(Dn, axis=1).mean()), 3),
        "billed_tok": u.get("prompt_tokens"), "cl100k_tok": ntok, "ratio": round((u.get("prompt_tokens") or 0) / ntok, 2), "cost": u.get("cost"), "lat_s": round(dt, 2),
        "doc_none_vs_document": cos(Dn, Dd), "q_none_vs_query": cos(Qn, Qq), "q_query_vs_search_query": cos(Qq, Qs)}), flush=True)
