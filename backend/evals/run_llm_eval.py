"""End-to-end check with the real LLM. Needs GEMINI_API_KEY in .env.
Run:  python -W ignore -m evals.run_llm_eval            (all questions, ~5 s each)
      python -W ignore -m evals.run_llm_eval 3 5 9      (only these ids)
Writes evals/llm_report.txt. Reports: wrong-NOT_FOUND, numeric match, wrong-answer rate, citation correctness,
uncited sentences (faithfulness proxy), Hindi answered in Hindi, and refusals."""
import json
import re
import sys
import time
from pathlib import Path

from app import config
from app.config import TOP_K
from app.llm import generate
from app.main import label_sentences
from app.retrieval import INDEX, passes_gate, retrieve

INDEX.load()
HERE = Path(__file__).parent
rows = [json.loads(l) for l in (HERE / "golden.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
only = {int(a) for a in sys.argv[1:] if a.isdigit()}
if only:
    rows = [r for r in rows if r["id"] in only]
SLEEP = 5  # seconds between calls, keeps free-tier rate limits happy
DEVA = re.compile(r"[\u0900-\u097F]")
DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

ONES = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORD2NUM = {w: i + 1 for i, w in enumerate(ONES)}
for ti, t in enumerate(TENS):
    WORD2NUM[t] = (ti + 2) * 10
    for oi, o in enumerate(ONES[:9]):
        WORD2NUM[f"{t}-{o}"] = (ti + 2) * 10 + oi + 1
NUM2WORD = {v: k for k, v in WORD2NUM.items()}


def expected_numbers(text: str) -> list[float]:
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
    for w in re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower()):
        if w in WORD2NUM:
            nums.append(float(WORD2NUM[w]))
    return nums


def number_present(n: float, ans: str) -> bool:
    low = ans.lower()
    forms = {str(int(n)) if n == int(n) else str(n)}
    if n == int(n) and int(n) in NUM2WORD:
        forms.add(NUM2WORD[int(n)])
    return any(re.search(r"(?<![\d.])" + re.escape(f) + r"(?![\d])", low) for f in forms)


report, c = [], dict(refuse_ok=0, refuse_tot=0, ans_tot=0, wrong_nf=0, num_ok=0, num_tot=0, forbid_hit=0,
                     cite_ok=0, cite_tot=0, sent=0, uncited=0, hi_ok=0, hi_tot=0, manual=0, llm_err=0)
for r in rows:
    hits = retrieve(r["question"], TOP_K)
    if not passes_gate(hits):
        ans, passages = "NOT_FOUND (gate)", []
    else:
        passages = [dict(h, kind="official") for h in hits]
        ans = generate(r["question"], passages, "official")
        if config.LLM_BACKEND != "none":
            time.sleep(SLEEP)
        ans = ans or "LLM_ERROR"
    ans = ans.replace("**", "").translate(DEVA_DIGITS)
    if ans == "LLM_ERROR":
        report.append(f"#{r['id']} [LLM ERROR - rerun this id] {r['question']}")
        print(report[-1])
        c["llm_err"] += 1
        continue

    said_nf = ans.upper().startswith("NOT_FOUND")
    if r.get("refuse"):
        c["refuse_tot"] += 1
        c["refuse_ok"] += said_nf
        report.append(f"#{r['id']} [{r['type']}] {'OK  ' if said_nf else 'BAD '} {r['question']}\n      -> {ans[:160]!r}")
    else:
        c["ans_tot"] += 1
        if said_nf:
            verdict = "WRONGLY NOT_FOUND"
            c["wrong_nf"] += 1
        else:
            nums = expected_numbers(r["answer"])
            low = ans.lower()
            forbidden = [f for f in r.get("forbid", []) if f.lower() in low]
            if nums:
                c["num_tot"] += 1
                ok = all(number_present(n, ans) for n in nums)
                c["num_ok"] += ok
                verdict = "numbers match" if ok else "CHECK: expected numbers missing"
            else:
                c["manual"] += 1
                verdict = "READ MANUALLY"
            if forbidden:
                c["forbid_hit"] += 1
                verdict += f" | WRONG-STANDARD? mentions {forbidden} (fine only if labelled as another document's value)"
            sents = label_sentences(ans, passages)
            c["sent"] += len(sents)
            c["uncited"] += sum(s["source"] == "uncited" for s in sents)
            cited = {int(n) for m in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", ans) for n in re.split(r"\s*,\s*", m)}
            c["cite_tot"] += 1
            good = any(1 <= n <= len(passages) and any(passages[n - 1]["doc"] == e["doc"] and passages[n - 1]["page"] in e["pages"] for e in r["expect"]) for n in cited)
            c["cite_ok"] += good
            if not good:
                verdict += " | CITES WRONG PAGE"
            if r.get("kind") == "hindi":
                c["hi_tot"] += 1
                hi = bool(DEVA.search(ans))
                c["hi_ok"] += hi
                if not hi:
                    verdict += " | NOT IN HINDI"
        report.append(f"#{r['id']} [{verdict}] {r['question']}\n      expected: {r['answer']}\n      got: {ans[:300]!r}\n      retrieved: {[(p['doc'][:12], p['page']) for p in passages]}")
    first = report[-1].split("\n")[0]
    bad = any(k in first for k in ("CHECK", "WRONG", "BAD", "CITES", "NOT IN HINDI"))
    print(report[-1] if bad else first)

answered = c["ans_tot"] - c["wrong_nf"]
summary = (
    f"retrieval: {INDEX.mode}   llm: {config.LLM_BACKEND}/{config.GEMINI_MODEL}\n"
    f"Out-of-scope/trap questions correctly NOT_FOUND: {c['refuse_ok']}/{c['refuse_tot']}\n"
    f"Answerable questions wrongly NOT_FOUND:          {c['wrong_nf']}/{c['ans_tot']}\n"
    f"Answerable with numeric answer, numbers match:   {c['num_ok']}/{c['num_tot']}\n"
    f"Wrong-answer rate (numeric mismatch among answered): {c['num_tot'] - c['num_ok']}/{max(answered, 1)}\n"
    f"Citation points at an expected page:             {c['cite_ok']}/{answered}\n"
    f"Sentences without a citation:                    {c['uncited']}/{c['sent']}\n"
    f"Possible wrong-standard value shown:             {c['forbid_hit']}\n"
    f"Hindi questions answered in Hindi:               {c['hi_ok']}/{c['hi_tot']}\n"
    f"LLM errors (rerun those ids):                   {c['llm_err']}\n"
    f"Answerable to read manually:                     {c['manual']}\n"
)
(HERE / "llm_report.txt").write_text(summary + "\n" + "\n".join(report), encoding="utf-8")
print("\n" + summary + "Full details: evals/llm_report.txt")