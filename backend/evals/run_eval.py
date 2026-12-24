"""Retrieval evaluation (no LLM, no API key, instant).  Run:  python -W ignore -m evals.run_eval
Reports recall@5 / top-1 by question kind, how the refusal gate behaves, and a threshold sweep so you can
pick MIN_OVERLAP (and MIN_DENSE) from data instead of guessing."""
import json
from collections import defaultdict
from pathlib import Path

from app import config
from app.config import MIN_OVERLAP, TOP_K
from app.retrieval import INDEX, best_confidence, passes_gate, retrieve

INDEX.load()
print(f"retrieval mode: {INDEX.mode}   chunks: {len(INDEX.rows)}   gate: MIN_OVERLAP={MIN_OVERLAP} MIN_DENSE={config.MIN_DENSE}\n")
rows = [json.loads(l) for l in (Path(__file__).parent / "golden.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

stat = defaultdict(lambda: [0, 0])  # name -> [good, total]
fails, ans_conf, ref_conf = [], [], []
for r in rows:
    hits = retrieve(r["question"], TOP_K)
    cov, dense = best_confidence(hits)
    gate_ok = passes_gate(hits)
    if r.get("refuse"):
        ref_conf.append((cov, dense))
        key = "gate_refused:" + r["type"]
        stat[key][1] += 1
        stat[key][0] += (not gate_ok)
        if gate_ok:
            fails.append(f"#{r['id']} [{r['type']}] passed the gate (cov {cov}, dense {dense}) -> LLM must say NOT_FOUND: {r['question']}")
        continue
    ans_conf.append((cov, dense))
    found = any(h["doc"] == e["doc"] and h["page"] in e["pages"] for h in hits for e in r["expect"])
    rank1 = bool(hits) and any(hits[0]["doc"] == e["doc"] and hits[0]["page"] in e["pages"] for e in r["expect"])
    for key in (f"recall@{TOP_K}:all", f"recall@{TOP_K}:{r['kind']}"):
        stat[key][1] += 1
        stat[key][0] += found
    stat["top1:all"][1] += 1
    stat["top1:all"][0] += rank1
    stat["not_wrongly_refused"][1] += 1
    stat["not_wrongly_refused"][0] += gate_ok
    if not found:
        fails.append(f"#{r['id']} [{r['kind']}] MISSED (cov {cov}, dense {dense}): {r['question']}\n"
                     f"      top3={[(h['doc'][:14], h['page']) for h in hits[:3]]} want={[(e['doc'][:14], e['pages']) for e in r['expect']]}")
    elif not gate_ok:
        fails.append(f"#{r['id']} WRONGLY REFUSED by gate (cov {cov}, dense {dense}): {r['question']}")

for k in sorted(stat):
    g, t = stat[k]
    print(f"{k:30s} {g}/{t}  ({100 * g // max(t, 1)}%)")

print("\n--- gate sweep on keyword coverage (answerable kept / refused-by-gate out of scope) ---")
for th in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
    kept = sum(c >= th for c, _ in ans_conf)
    blocked = sum(c < th for c, _ in ref_conf)
    print(f"MIN_OVERLAP={th:<5} answerable kept {kept}/{len(ans_conf)}   out-of-scope blocked {blocked}/{len(ref_conf)}")
if INDEX.mode == "hybrid":
    print("\n--- gate sweep on semantic similarity ---")
    a = sorted(d for _, d in ans_conf if d is not None)
    rf = sorted(d for _, d in ref_conf if d is not None)
    print(f"answerable: min {a[0]} median {a[len(a) // 2]}   out-of-scope: median {rf[len(rf) // 2]} max {rf[-1]}")
    for th in [round(x, 2) for x in sorted(set(a[:1] + [a[len(a) // 10], a[len(a) // 4]]))]:
        print(f"MIN_DENSE={th:<5} answerable kept {sum(d >= th for d in a)}/{len(a)}   out-of-scope blocked {sum(d < th for d in rf)}/{len(rf)}")
    print("Rule: pick the highest threshold that keeps ALL answerable questions. The LLM catches the rest.")

print("\n" + ("\n".join(fails) or "no failures"))