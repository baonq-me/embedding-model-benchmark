"""How does sup-SimCSE-VietNamese-phobert-base combine its token outputs? Compare 4 poolings on small Vietnamese sets.
mean = sentence-transformers default (the card's ST recipe: repo has no modules.json); cls = raw [CLS] hidden state;
pooler = roberta.pooler (dense+tanh on CLS, what AutoModel's pooler_output returns, the card's transformers recipe);
mlp = SimCSE's own training head (mlp.dense + tanh on CLS)."""
import sys, json, torch, numpy as np
sys.argv = [sys.argv[0], "simcse-pool"]
import worker, data, zoo
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer
from multiprocessing import get_context
from huggingface_hub import snapshot_download
D = snapshot_download("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base", local_files_only=True) + "/"
W = {k: safe_open(D + "model.safetensors", "pt").get_tensor(k) for k in ("mlp.dense.weight", "mlp.dense.bias", "roberta.pooler.dense.weight", "roberta.pooler.dense.bias")}
same = torch.equal(W["mlp.dense.weight"], W["roberta.pooler.dense.weight"])
diff = (W["mlp.dense.weight"].float() - W["roberta.pooler.dense.weight"].float()).abs().max().item()
print(json.dumps({"mlp_equals_pooler": same, "max_abs_diff": diff}), flush=True)
tok = AutoTokenizer.from_pretrained(D); m = AutoModel.from_pretrained(D, dtype=torch.bfloat16).cuda().eval()
mlp = torch.nn.Linear(768, 768).cuda().to(torch.bfloat16)
mlp.weight.data = W["mlp.dense.weight"].cuda().to(torch.bfloat16); mlp.bias.data = W["mlp.dense.bias"].cuda().to(torch.bfloat16)
POOLS = ("mean", "cls", "pooler", "mlp")


@torch.inference_mode()
def enc(texts, bs=256):
    with get_context("fork").Pool(32) as p:
        texts = p.map(zoo._seg, texts, chunksize=64)
    out = {k: [] for k in POOLS}
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        o = m(**b); h = o.last_hidden_state; a = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = {"mean": (h * a).sum(1) / a.sum(1), "cls": h[:, 0], "pooler": o.pooler_output, "mlp": torch.tanh(mlp(h[:, 0]))}
        for k in POOLS:
            out[k].append(torch.nn.functional.normalize(v[k].float(), dim=-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


res = {}
for task in ["PublicHealthQA:vietnamese", "XQuADRetrieval:vi", "MLQARetrieval:vie-vie", "BelebeleRetrieval:vie_Latn-vie_Latn", "SciFact-VN", "NFCorpus-VN"]:
    corpus, queries, qrels = data.load_task(task)
    De = enc([data.doc_plain(d) for d in corpus]); Qe = enc([q["text"] for q in queries])
    qids, dids = [q["id"] for q in queries], [d["id"] for d in corpus]
    row = {}
    for k in POOLS:
        S, I = worker.dense_topk(Qe[k], De[k]); row[k] = round(worker.evaluate(qrels, worker.to_run(S, I, qids, dids))["ndcg10"], 2)
    agree = {f"cos_{a}_vs_mean": round(float((De[a] * De["mean"]).sum(1).mean()), 3) for a in ("cls", "pooler", "mlp")}
    res[task] = row
    print(json.dumps({"task": task, **row, **agree}), flush=True)
print(json.dumps({"mean_ndcg10": {k: round(float(np.mean([r[k] for r in res.values()])), 2) for k in POOLS}}), flush=True)
