"""Build results/jobs.json from smoke-test projections (sec per model x task)."""
import json, os
from pathlib import Path
import data
R = Path(os.path.expanduser("~/embed/results"))
proj = {}
for l in open(R / "smoke.jsonl"):
    r = json.loads(l)
    if not r.get("error"):
        proj[r["key"]] = r["proj"]
jobs = []
for m, p in proj.items():
    if m == "edgecoder-31m":  # D6: dropped
        continue
    for t in data.TIER1 + data.TIER2:
        j = {"model": m, "task": t, "sec": p[t]["sec"]}
        if m == "omnievie-4b" and t in ("ZacLegalTextRetrieval", "TVPLRetrieval"):
            j["dim512"] = True  # D8-C
        jobs.append(j)
for t in ("ZacLegalTextRetrieval", "SciFact-VN"):  # D2 fp16 spot-check
    jobs.append({"model": "qwen3-0.6b@fp16", "task": t, "sec": proj["qwen3-0.6b"][t]["sec"]})
json.dump(jobs, open(R / "jobs.json", "w"), indent=0)
print(len(jobs), "jobs, total %.2f GPU-h" % (sum(j["sec"] for j in jobs) / 3600))
