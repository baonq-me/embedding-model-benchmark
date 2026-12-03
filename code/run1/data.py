import mteb


def load_task(name):
    t = mteb.get_task(name)
    t.load_data()
    ds = t.dataset
    sub = ds[list(ds.keys())[0]]
    s = sub["test"] if "test" in sub else sub[list(sub.keys())[0]]
    corpus = [{"id": str(r["id"]), "title": r.get("title") or "", "text": r["text"] or ""} for r in s["corpus"]]
    queries = [{"id": str(r["id"]), "text": r["text"]} for r in s["queries"]]
    qrels = {str(q): {str(d): int(v) for d, v in docs.items()} for q, docs in s["relevant_docs"].items()}
    qids = set(qrels)
    queries = [q for q in queries if q["id"] in qids]
    return corpus, queries, qrels
