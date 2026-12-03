"""Idempotent: add "ranking" to every metrics record that lacks one, changing no other field.
  fp32-cpu : exact search in fp32 on CPU (gen_score.py: chunk-merged sets + API models; score8b.py: Qwen3-8B; fp32_rescore.py: run-1 caches)
  bf16-gpu : everything else (worker.py dense_topk / m3.py rank on the GPU in half precision; only metrics + top-10 were kept)
A record that already has "ranking" is left as is. Files are rewritten atomically only when something changed, keeping their mtime
(so the rsync mirrors between hosts see identical files once both sides are tagged). Pure stdlib: runs with any python3.
Usage: python3 tag_ranking.py [metrics_dir ...]   (default: ./results/metrics next to this script, else ~/embed/results/metrics)"""
import json, os, sys
from pathlib import Path

FP32_MODELS = {"qwen3-8b", "qwen3-8b#L2048",  # score8b.py
               "text-embedding-3-small", "text-embedding-3-large", "gemini-embedding-2", "gemini-embedding-001",
               "voyage-4-lite", "pplx-embed-v1-0.6b"}  # API models, gen_score.py
FP32_MERGED = {("nemotron3-8b", "TVPLRetrieval"), ("nemotron3-8b", "FiQA2018-VN"), ("nemotron3-8b", "WebFAQRetrieval:vie"),
               ("openembed-9b", "ArguAna-VN"), ("openembed-9b", "TVPLRetrieval")}  # shard_merge.py -> gen_score.py
WORKER_KEYS = ("score_s", "enc_docs_s", "enc_s", "mode")  # present in worker.py / m3.py records, never in gen_score.py records


def merged_from_state():
    st = Path(__file__).resolve().parent / "shard_state.json"
    try:
        return {tuple(k.split("__", 1)) for k in json.loads(st.read_text())["merged"]}
    except Exception:
        return set()


def infer(r, merged):
    if r.get("source") == "run1-cache" or r.get("model") in FP32_MODELS or (r.get("model"), r.get("task")) in merged:
        return "fp32-cpu"
    if not any(k in r for k in WORKER_KEYS):  # gen_score.py output format
        return "fp32-cpu"
    return "bf16-gpu"


def tag_dir(d, merged):
    changed = 0
    for f in sorted(Path(d).glob("*.jsonl")):
        try:
            lines = [l for l in f.read_text().splitlines() if l.strip()]
            recs = [json.loads(l) for l in lines]
        except Exception as e:  # e.g. a file being written right now: retry next cycle
            print("skip", f.name, e, file=sys.stderr); continue
        if all("ranking" in r for r in recs):
            continue
        out = "".join(json.dumps(r if "ranking" in r else {**r, "ranking": infer(r, merged)}) + "\n" for r in recs)
        st = f.stat(); tmp = f.with_name(f.name + ".tagtmp")
        tmp.write_text(out); os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns)); os.replace(tmp, f)
        changed += 1
    return changed


if __name__ == "__main__":
    dirs = sys.argv[1:] or [p for p in (Path(__file__).resolve().parent / "results" / "metrics", Path.home() / "embed" / "results" / "metrics") if p.is_dir()][:1]
    m = FP32_MERGED | merged_from_state()
    for d in dirs:
        print(f"tag_ranking {d}: {tag_dir(d, m)} files tagged")
