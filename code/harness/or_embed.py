"""Embed the 13 Vietnamese retrieval sets through the OpenRouter embeddings API (resumable, budget-capped).

Usage:
  python or_embed.py <model_key> <openrouter_id> [--tasks=T1,T2|all] [--itype=query,document|none] [--qprefix=..] [--dprefix=..]
                     [--provider=Name] [--maxchars=N] [--batch=96] [--workers=4] [--budget=USD] [--smoke]
Output: or_emb/<model_key>/<task>__docs.npy / __queries.npy (row order = data.load_task order), ready for
        gen_score.py or_emb/<model_key> <model_key> <label> results
State:  or_emb/<model_key>/state.json  (billed tokens, cost in USD, per-chunk progress). Safe to re-run: done chunks are skipped.
Text:   documents = title + " " + text, queries = text; every input cut to the first 512 cl100k tokens (same window as every model).
Key:    ~/.config/embed-bench/openrouter_key (never printed)."""
import os, sys, json, time, threading, random, urllib.request, urllib.error
from pathlib import Path
import concurrent.futures as cf
import numpy as np, tiktoken

P = Path("~/embed/run2")
os.environ.setdefault("EMBED_DATA", str(P / "data_relay"))
sys.path.insert(0, str(P)); import data
TASKS = ["ZacLegalTextRetrieval", "TVPLRetrieval", "GreenNodeTableMarkdownRetrieval", "WebFAQRetrieval:vie", "VieQuADRetrieval", "MLQARetrieval:vie-vie",
         "XQuADRetrieval:vi", "BelebeleRetrieval:vie_Latn-vie_Latn", "PublicHealthQA:vietnamese", "SciFact-VN", "NFCorpus-VN", "ArguAna-VN", "FiQA2018-VN"]
KEY = (Path.home() / ".config/embed-bench/openrouter_key").read_text().strip()
enc = tiktoken.get_encoding("cl100k_base")
args = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[3:] if a.startswith("--"))
MK, ORID = sys.argv[1], sys.argv[2]
OUT = P / "or_emb" / MK; OUT.mkdir(parents=True, exist_ok=True); (OUT / "parts").mkdir(exist_ok=True)
BATCH, WORKERS, BUDGET = int(args.get("batch", 96)), int(args.get("workers", 4)), float(args.get("budget", 1e9))
ITYPE = None if args.get("itype", "none") == "none" else args["itype"].split(",")  # [query value, document value]
QP, DP = args.get("qprefix", ""), args.get("dprefix", "")
MAXCHARS = int(args.get("maxchars", 0))  # provider character cap per input (e.g. Cohere v3 on Bedrock: 2048), applied after the 512-token cut
SMOKE = "smoke" in args
tasks = TASKS if args.get("tasks", "all") == "all" else args["tasks"].split(",")
STATE = OUT / "state.json"
st = json.loads(STATE.read_text()) if STATE.exists() else {"tokens": 0, "cost": 0.0, "requests": 0, "chunks": 0}
lock = threading.Lock()
if st.setdefault("batch", BATCH) != BATCH:  # cache chunks are named by start row: a different batch size would mix boundaries
    sys.exit(f"--batch={BATCH} differs from this model's cached batch size {st['batch']}; keep it (or delete or_emb/{MK}/parts first)")


def save():
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE)


def trunc(texts):
    ids = enc.encode_batch([t if t.strip() else "." for t in texts], num_threads=16)
    return [enc.decode(x[:512]) for x in ids], sum(min(len(x), 512) for x in ids)


def call(inputs, itype):
    body = {"model": ORID, "input": inputs, "encoding_format": "float"}
    if itype: body["input_type"] = itype
    if "provider" in args: body["provider"] = {"order": [args["provider"]], "allow_fallbacks": False}
    req = urllib.request.Request("https://openrouter.ai/api/v1/embeddings", json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    for attempt in range(12):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=180))
            if "data" not in r or len(r["data"]) != len(inputs):
                raise RuntimeError(f"bad response: {str(r)[:300]}")
            v = np.array([d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])], dtype=np.float32)
            return v, r.get("usage", {})
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (400, 401, 402, 403, 404):
                raise RuntimeError(f"HTTP {e.code}: {msg}")
            wait = min(300, 5 * 2 ** attempt) * (0.5 + random.random())
            print(f"  HTTP {e.code} (attempt {attempt + 1}), retry in {wait:.0f}s: {msg[:120]}", flush=True)
        except Exception as e:
            wait = min(300, 5 * 2 ** attempt) * (0.5 + random.random())
            print(f"  {type(e).__name__} {str(e)[:150]} (attempt {attempt + 1}), retry in {wait:.0f}s", flush=True)
        time.sleep(wait)
    raise RuntimeError("giving up after 12 attempts")


def run_chunk(path, inputs, itype):
    if path.exists():
        return
    with lock:
        if st["cost"] >= BUDGET:
            raise SystemExit(f"budget ${BUDGET} reached (spent ${st['cost']:.4f}); stopping")
    v, u = call(inputs, itype)
    np.save(path, v)
    with lock:
        st["tokens"] += int(u.get("prompt_tokens") or u.get("total_tokens") or 0); st["cost"] += float(u.get("cost") or 0)
        st["requests"] += 1; st["chunks"] += 1
        if st["requests"] % 20 == 0: save()


def main():
    t0 = time.time()
    for t in tasks:
        key = t.replace(":", "__")
        corpus, queries, _ = data.load_task(t)
        if SMOKE: corpus, queries = corpus[:200], queries[:50]
        for kind, raw, itype, pre in (("docs", [data.doc_plain(d) for d in corpus], ITYPE and ITYPE[1], DP),
                                      ("queries", [q["text"] for q in queries], ITYPE and ITYPE[0], QP)):
            final = OUT / f"{key}__{kind}.npy"
            if final.exists():
                continue
            texts, ntok = trunc(raw)
            texts = [pre + x for x in texts]
            if MAXCHARS:
                ncut = sum(len(x) > MAXCHARS for x in texts); texts = [x[:MAXCHARS] for x in texts]
                print(f"  --maxchars={MAXCHARS}: {ncut} of {len(texts)} inputs shortened", flush=True)
            chunks = [(OUT / "parts" / f"{key}__{kind}__{i:06d}.npy", texts[i:i + BATCH]) for i in range(0, len(texts), BATCH)]
            todo = [c for c in chunks if not c[0].exists()]
            print(f"{t} {kind}: {len(texts)} texts, {ntok/1e6:.2f}M cl100k tokens, {len(todo)}/{len(chunks)} chunks to fetch", flush=True)
            with cf.ThreadPoolExecutor(WORKERS) as ex:
                futs = [ex.submit(run_chunk, p, x, itype) for p, x in todo]
                for i, f in enumerate(cf.as_completed(futs)):
                    f.result()
                    if (i + 1) % 50 == 0:
                        print(f"  {i + 1}/{len(todo)} · billed {st['tokens']/1e6:.2f}M tok · ${st['cost']:.3f} · {time.time() - t0:.0f}s", flush=True)
            save()
            arr = np.concatenate([np.load(p) for p, _ in chunks])
            if arr.shape[0] != len(texts):
                sys.exit(f"{t} {kind}: assembled {arr.shape[0]} rows, expected {len(texts)}; cache is inconsistent, not saving")
            np.save(final, arr)
            for p, _ in chunks: p.unlink()
    save()
    print(f"DONE {MK}: billed {st['tokens']/1e6:.2f}M tokens, ${st['cost']:.4f}, {st['requests']} requests, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
