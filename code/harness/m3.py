"""BGE-M3 on the GPU: dense + sparse + ColBERT heads (same reimplementation as run 1, validated against the
BGE-M3 README), with the same hybrid modes: candidates = union(dense top-100, sparse top-100), then re-scored."""
import time
import numpy as np, torch
from huggingface_hub import snapshot_download

K = 100


class M3:
    def __init__(self, max_len=512, bs=128):
        from transformers import AutoModel, AutoTokenizer
        import os
        hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub", "models--BAAI--bge-m3")
        path = os.path.join(hub, "snapshots", open(os.path.join(hub, "refs", "main")).read().strip())  # local copy (onnx/imgs not downloaded)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
        self.colbert = torch.nn.Linear(1024, 1024); self.colbert.load_state_dict(torch.load(f"{path}/colbert_linear.pt", map_location="cpu"))
        self.sparse = torch.nn.Linear(1024, 1); self.sparse.load_state_dict(torch.load(f"{path}/sparse_linear.pt", map_location="cpu"))
        self.colbert = self.colbert.to("cuda", torch.float16).eval(); self.sparse = self.sparse.to("cuda", torch.float16).eval()
        self.unused = {self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id, self.tok.unk_token_id}
        self.max_len, self.bs = max_len, bs

    @torch.inference_mode()
    def encode(self, texts, sparse=True, colbert=False):
        order = np.argsort([-len(t) for t in texts])
        dense = np.zeros((len(texts), 1024), np.float32); sp = [None] * len(texts); cb = [None] * len(texts)
        for i in range(0, len(texts), self.bs):
            idx = order[i:i + self.bs]
            enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to("cuda")
            h = self.model(**enc).last_hidden_state
            dense[idx] = torch.nn.functional.normalize(h[:, 0].float(), dim=-1).cpu().numpy()
            if sparse:
                w = torch.relu(self.sparse(h)).squeeze(-1).float().cpu().numpy(); ids = enc["input_ids"].cpu().numpy()
                for r, j in enumerate(idx):
                    d = {}
                    for t, v in zip(ids[r], w[r]):
                        if t not in self.unused and v > 0 and v > d.get(int(t), 0):
                            d[int(t)] = float(v)
                    sp[j] = d
            if colbert:
                c = torch.nn.functional.normalize((self.colbert(h[:, 1:]) * enc["attention_mask"][:, 1:, None]).float(), dim=-1)
                lens = enc["attention_mask"][:, 1:].sum(1).tolist()
                for r, j in enumerate(idx):
                    cb[j] = c[r, :lens[r]].half()  # stays on GPU
        return dense, sp, cb


def _csr(sp, V=250002):
    from scipy.sparse import csr_matrix
    rows, cols, vals = [], [], []
    for i, s in enumerate(sp):
        rows += [i] * len(s); cols += list(s.keys()); vals += list(s.values())
    return csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(sp), V))


def run_m3(m3, corpus, queries, qrels, task, doc_text, evaluate, to_run):
    """Returns list of metric dicts (mode=dense/sparse/multivector/dense+sparse/all)."""
    qids, dids = [q["id"] for q in queries], [d["id"] for d in corpus]
    t0 = time.time()
    Dd, Ds, _ = m3.encode([doc_text(d) for d in corpus], True, False)
    Qd, Qs, Qc = m3.encode([q["text"] for q in queries], True, True)
    enc_s = time.time() - t0
    # dense top-100 (GPU)
    Dt = torch.from_numpy(Dd).cuda().half(); dense_ix, out = [], {}
    for i in range(0, len(Qd), 1024):
        v, ix = (torch.from_numpy(Qd[i:i + 1024]).cuda().half() @ Dt.T).float().topk(min(K + 1, len(dids)), dim=1)
        dense_ix.append(ix.cpu().numpy()); out.setdefault("dv", []).append(v.cpu().numpy())
    dense_ix = np.concatenate(dense_ix); dv = np.concatenate(out["dv"]); del Dt
    res = {"dense": to_run(dv, dense_ix, qids, dids)}
    # sparse full retrieval (CPU, chunked)
    QS, DS = _csr(Qs), _csr(Ds).T.tocsc()
    sp_ix, sp_v = [], []
    for i in range(0, len(qids), 2000):
        S = (QS[i:i + 2000] @ DS).toarray()
        ix = np.argpartition(-S, min(K + 1, S.shape[1] - 1), axis=1)[:, :K + 1]
        sv = np.take_along_axis(S, ix, 1); o = np.argsort(-sv, 1)
        sp_ix.append(np.take_along_axis(ix, o, 1)); sp_v.append(np.take_along_axis(sv, o, 1))
    sp_ix = np.concatenate(sp_ix); res["sparse"] = to_run(np.concatenate(sp_v), sp_ix, qids, dids)
    # candidate union per query; dense + sparse scores for every candidate
    cand = [np.unique(np.concatenate([dense_ix[i], sp_ix[i]])) for i in range(len(qids))]
    dsc = [Qd[i] @ Dd[c].T for i, c in enumerate(cand)]
    ssc = [np.asarray((QS[i] @ DS[:, c]).todense()).ravel() for i, c in enumerate(cand)]
    # ColBERT: per doc chunk, score each doc against all queries that have it as a candidate (doc vectors computed once)
    need = {}
    for i, c in enumerate(cand):
        for pos, j in enumerate(c):
            need.setdefault(int(j), []).append((i, pos))
    csc = [np.zeros(len(c), np.float32) for c in cand]
    Lq = max(x.shape[0] for x in Qc)
    QC = torch.zeros(len(Qc), Lq, 1024, dtype=torch.float16, device="cuda"); QM = torch.zeros(len(Qc), Lq, device="cuda")
    for i, x in enumerate(Qc):
        QC[i, :len(x)] = x; QM[i, :len(x)] = 1
    qlen = QM.sum(1)
    docs = sorted(need, key=lambda j: len(doc_text(corpus[j])))
    for c0 in range(0, len(docs), 256):
        chunk = docs[c0:c0 + 256]
        _, _, DC = m3.encode([doc_text(corpus[j]) for j in chunk], False, True)
        for j, dvec in zip(chunk, DC):
            pairs = need[j]; qi = torch.tensor([p[0] for p in pairs], device="cuda")
            for b in range(0, len(pairs), 4096):
                q = QC[qi[b:b + 4096]]  # [B, Lq, h]
                s = torch.einsum("bqh,lh->bql", q, dvec).float().amax(-1)  # [B, Lq]
                s = (s * QM[qi[b:b + 4096]]).sum(1) / qlen[qi[b:b + 4096]]
                for (i, pos), v in zip(pairs[b:b + 4096], s.tolist()):
                    csc[i][pos] = v
    recs = []
    for name, run in res.items():
        recs.append({"mode": name, **evaluate(qrels, run)})
    for name, w in {"multivector": (0, 0, 1), "dense+sparse": (1, 0.3, 0), "all": (1, 0.3, 1)}.items():
        run = {}
        for i, qid in enumerate(qids):
            s = w[0] * dsc[i] + w[1] * ssc[i] + w[2] * csc[i]
            o = np.argsort(-s)
            run[qid] = {dids[cand[i][k]]: float(s[k]) for k in o if dids[cand[i][k]] != qid}
            run[qid] = dict(list(run[qid].items())[:K])
        recs.append({"mode": name, "w": w, **evaluate(qrels, run)})
    for r in recs:
        r.update({"enc_s": enc_s, "total_s": time.time() - t0})
    return recs
