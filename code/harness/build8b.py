"""Build $R8/jobs.json: ~5,000-doc shards per set (512 tier = prio 0; 2,048 tier on Zalo/Tables/TVPL = prio 1) + one query job per set.
sec = Qwen-tokenizer tokens / assumed GPU throughput (tok/s from the smoke test, passed as argv[1])."""
import os, sys, json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
import data, zoo

R8 = Path(os.path.expanduser(os.environ.get("R8", "~/embed/r8b"))); R8.mkdir(parents=True, exist_ok=True)
TPS = float(sys.argv[1]) if len(sys.argv) > 1 else 6600.0
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-8B")
enc = zoo.MODELS["qwen3-8b"]
SH = 5000
jobs = []
for tier, L, tasks in ((0, 512, data.TIER1 + data.TIER2), (1, 2048, ["GreenNodeTableMarkdownRetrieval", "ZacLegalTextRetrieval", "TVPLRetrieval"])):
    for t in tasks:
        corpus, queries, _ = data.load_task(t)
        texts = [data.doc_plain(d) for d in corpus]
        lens = np.array([len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]])
        capped = np.minimum(lens + 1, L)
        speed = TPS if L == 512 else TPS * 0.8  # longer sequences: attention costs more
        for s in range(0, len(corpus), SH):
            e = min(len(corpus), s + SH)
            jobs.append({"id": f"L{L}__{t.replace(':', '_')}__d{s:07d}", "type": "docs", "task": t, "L": L, "start": s, "end": e,
                         "tokens": int(capped[s:e].sum()), "sec": float(capped[s:e].sum() / speed), "prio": tier})
        if L == 512:  # queries are short; the 2,048 tier reuses the 512 query embeddings
            jobs.append({"id": f"L512__{t.replace(':', '_')}__q", "type": "queries", "task": t, "L": 512, "start": 0, "end": len(queries),
                         "tokens": len(queries) * 40, "sec": len(queries) * 40 / TPS, "prio": 0})
json.dump(jobs, open(R8 / "jobs.json", "w"), indent=0)
for p in (0, 1):
    js = [j for j in jobs if j["prio"] == p]
    print(f"tier {p}: {len(js)} jobs, {sum(j['tokens'] for j in js)/1e6:.1f}M tokens, {sum(j['sec'] for j in js)/3600:.2f} PRO-GPU-h")
