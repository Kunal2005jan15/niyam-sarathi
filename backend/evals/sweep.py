"""Tries combinations of retrieval settings and prints one table. No LLM, no key.
Run:  python -W ignore -m evals.sweep          (takes a few minutes the first time because of the reranker)
Pick the row with the best recall@5, then top-1, and put its values in .env."""
import itertools
import json
from pathlib import Path

from app import config
from app.retrieval import INDEX, retrieve

INDEX.load()
print("retrieval mode:", INDEX.mode)
rows = [json.loads(l) for l in (Path(__file__).parent / "golden.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
rows = [r for r in rows if not r.get("refuse")]


def score(r, hits, top1=False):
    pool = hits[:1] if top1 else hits
    return any(h["doc"] == e["doc"] and h["page"] in e["pages"] for h in pool for e in r["expect"])


def run():
    out = {"all": [0, 0], "top1": 0, "hindi": [0, 0], "wrong_standard": [0, 0]}
    for r in rows:
        hits = retrieve(r["question"], config.TOP_K)
        ok = score(r, hits)
        out["all"][0] += ok
        out["all"][1] += 1
        out["top1"] += score(r, hits, True)
        if r["kind"] in ("hindi", "wrong_standard"):
            out[r["kind"]][0] += ok
            out[r["kind"]][1] += 1
    return out


w_dense = [0.3, 0.6, 1.0] if INDEX.mode == "hybrid" else [1.0]
rerank = [False, True] if INDEX.mode == "hybrid" else [False]
print(f"{'W_DENSE':8}{'BOOST':6}{'RERANK':8}{'recall@5':10}{'top1':8}{'hindi':8}{'wrong_std':10}")
for rr, wd, bo in itertools.product(rerank, w_dense, [0, 3, 6]):
    config.RERANK, config.W_DENSE, config.SYS_BOOST = rr, wd, bo
    o = run()
    n = o["all"][1]
    print(f"{wd:<8}{bo:<6}{str(rr):8}{o['all'][0]}/{n:<7}{o['top1']}/{n:<5}{o['hindi'][0]}/{o['hindi'][1]:<5}{o['wrong_standard'][0]}/{o['wrong_standard'][1]}")