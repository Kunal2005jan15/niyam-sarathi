import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from . import config, db, learn, voice, watcher
from . import ingest as ingest_mod
from . import web
from .config import DATA_PUBLIC, TOP_K
from .llm import complete, generate
from .retrieval import INDEX, best_confidence, passes_gate, retrieve


@asynccontextmanager
async def lifespan(_app):
    sched = None
    if config.ENABLE_WATCHER:
        from apscheduler.schedulers.background import BackgroundScheduler

        sched = BackgroundScheduler()
        sched.add_job(watcher.check_all, "cron", hour=2, minute=0)
        sched.start()
    yield
    if sched:
        sched.shutdown(wait=False)


app = FastAPI(title="Niyam Sarathi", lifespan=lifespan)
db.ensure_tables()
watcher.ensure_tables()
INDEX.load()
STATIC = Path(__file__).parent / "static"
NOT_FOUND = "Not found in the official documents. Please verify with the source documents."
NOT_FOUND_WEB = "No usable web results were found for this question."


class ChatRequest(BaseModel):
    question: str
    mode: Literal["official", "official_web", "web"] = "official"
    style: Literal["normal", "simple"] = "normal"


class FeedbackRequest(BaseModel):
    audit_id: int
    rating: Literal["up", "down", "wrong_source"]
    comment: str = ""


CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
SPLIT = re.compile(r"(?<=[.!?।])\s+")


def label_sentences(answer: str, passages: list[dict], uncited_as: str = "uncited") -> list[dict]:
    """Split the answer into sentences and label each by the source type of the passages it cites."""
    out = []
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        for s in SPLIT.split(line):
            nums = [int(n) for m in CITE.findall(s) for n in re.split(r"\s*,\s*", m)]
            kinds = {passages[n - 1].get("kind", "official") for n in nums if 1 <= n <= len(passages)}
            label = uncited_as if not kinds else ("mixed" if len(kinds) > 1 else kinds.pop())
            out.append({"text": s, "source": label})
    return out


def clean(text: str) -> str:
    return text.replace("**", "")


CONFLICT = re.compile(r"^\s*CONFLICT:\s*(.+)$", re.M)


def split_conflict(answer: str) -> tuple[str, str | None]:
    """The model may end an Official+Web answer with 'CONFLICT: ...'. Pull it out so the UI can flag it."""
    m = CONFLICT.search(answer)
    if not m:
        return answer, None
    return CONFLICT.sub("", answer).strip(), m.group(1).strip()


def respond(rid, answer, passages, conf, dense, note=None, refused=False, mode="official", conflict=None):
    cites = []
    for i, p in enumerate(passages, 1):
        if p.get("kind") == "web":
            cites.append({"n": i, "kind": "web", "doc": p["title"], "page": None, "snippet": p["text"][:200], "url": p["url"]})
        else:
            cites.append({"n": i, "kind": "official", "doc": p["doc"], "page": p["page"], "snippet": p["text"][:200],
                          "url": f"/pdf/{p['doc']}#page={p['page']}"})
    return {
        "id": rid, "answer": answer, "sentences": label_sentences(answer, passages, "web" if mode == "web" else "uncited") if not refused else [],
        "citations": [] if refused else cites, "confidence": conf, "dense": dense, "refused": refused,
        "note": note, "retrieval": INDEX.mode, "conflict": conflict,
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(INDEX.rows), "retrieval": INDEX.mode, "llm": config.LLM_BACKEND}


@app.post("/chat")
def chat(req: ChatRequest):
    q, mode = req.question.strip(), req.mode
    note, passages, official, conf, dense = None, [], [], 0.0, None

    if mode in ("official", "official_web"):
        official = retrieve(q, TOP_K)
        conf, dense = best_confidence(official)
        if passes_gate(official):
            passages += [dict(h, kind="official") for h in official]
        else:
            official = []
    if mode in ("official_web", "web"):
        for r in web.search(q):
            passages.append(dict(r, kind="web"))
        if mode == "official_web" and not official:
            note = "Nothing relevant found in the official documents; this answer uses web results only."

    def refuse(msg):
        rid = db.log_question(q, mode, True, conf, [], msg)
        return respond(rid, msg, [], conf, dense, note, refused=True, mode=mode)

    if not passages:
        return refuse(NOT_FOUND_WEB if mode == "web" else NOT_FOUND)

    answer = generate(q, passages, mode, req.style)
    if answer and answer.strip().upper().startswith("NOT_FOUND"):
        return refuse(NOT_FOUND_WEB if mode == "web" else NOT_FOUND)
    if answer is None:  # no LLM (or it failed): show the best passage itself
        p = passages[0]
        answer = "(LLM unavailable - best matching passage)\n" + p["text"][:700] + " [1]"
    answer, conflict = split_conflict(clean(answer))
    if mode == "web":
        note = "Web results are generic background. Never use them for compliance decisions."
    docs = [f"{p['doc']}#{p['page']}" if p["kind"] == "official" else p["url"] for p in passages]
    rid = db.log_question(q, mode, False, conf, docs, answer)
    return respond(rid, answer, passages, conf, dense, note, mode=mode, conflict=conflict)


@app.post("/feedback")
def feedback(fb: FeedbackRequest):
    db.add_feedback(fb.audit_id, fb.rating, fb.comment[:500])
    return {"ok": True}


@app.get("/pdf/{name}")
def pdf(name: str):
    path = DATA_PUBLIC / Path(name).name  # strip any path parts
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="application/pdf")


def require_admin(request: Request):
    if config.ADMIN_TOKEN:
        if request.headers.get("x-admin-token") != config.ADMIN_TOKEN:
            raise HTTPException(401, "Admin token required (header X-Admin-Token)")
    elif not request.client or request.client.host not in ("127.0.0.1", "::1", "testclient"):
        raise HTTPException(403, "Admin endpoints are localhost-only until ADMIN_TOKEN is set")


@app.post("/admin/ingest")
def admin_ingest(request: Request):
    require_admin(request)
    report = ingest_mod.ingest_all()
    INDEX.load()
    return {"report": report, "chunks": len(INDEX.rows), "retrieval": INDEX.mode}


@app.get("/admin/stats")
def admin_stats(request: Request):
    require_admin(request)
    c = db.conn()
    total = c.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
    refused = c.execute("SELECT COUNT(*) FROM audit WHERE refused=1").fetchone()[0]
    fb = c.execute("SELECT rating, COUNT(*) n FROM feedback GROUP BY rating").fetchall()
    per_day = c.execute("SELECT date(ts,'unixepoch') d, COUNT(*) n, SUM(refused) r FROM audit GROUP BY d ORDER BY d DESC LIMIT 14").fetchall()
    c.close()
    return {"questions": total, "refused": refused, "feedback": {r["rating"]: r["n"] for r in fb},
            "per_day": [dict(r) for r in per_day]}


@app.get("/admin/failed")
def admin_failed(request: Request, limit: int = 100):
    """Refused or down-rated questions: review these and promote good ones into evals/golden.jsonl."""
    require_admin(request)
    c = db.conn()
    rows = c.execute(
        "SELECT a.id, a.ts, a.question, a.mode, a.refused, a.confidence, a.docs, f.rating, f.comment "
        "FROM audit a LEFT JOIN feedback f ON f.audit_id=a.id "
        "WHERE a.refused=1 OR f.rating IN ('down','wrong_source') ORDER BY a.id DESC LIMIT ?", (limit,)
    ).fetchall()
    c.close()
    return [dict(r) for r in rows]


# ---------- update alerts ----------
@app.get("/updates")
def updates(limit: int = 20):
    return watcher.latest(max(1, min(limit, 100)))


@app.post("/admin/check-updates")
def admin_check_updates(request: Request):
    require_admin(request)
    return watcher.check_all()


# ---------- learn mode ----------
@app.get("/learn/glossary")
def learn_glossary():
    return learn.GLOSSARY


@app.get("/learn/paths")
def learn_paths():
    return learn.PATHS


@app.get("/learn/quiz")
def learn_quiz(n: int = 5, seed: int | None = None):
    return learn.quiz(n, seed)


# ---------- document list and compare mode ----------
@app.get("/sources")
def sources():
    return sorted({r[0] for r in INDEX.rows})


class CompareRequest(BaseModel):
    question: str
    doc_a: str
    doc_b: str


def _answer_from_doc(q: str, doc: str) -> dict:
    hits = retrieve(q, 3, only_doc=doc)
    if not hits or not passes_gate(hits):
        return {"doc": doc, "answer": "Nothing relevant found in this document.", "refused": True, "sentences": [], "citations": []}
    passages = [dict(h, kind="official") for h in hits]
    ans = generate(q, passages, "official")
    if ans and ans.strip().upper().startswith("NOT_FOUND"):
        return {"doc": doc, "answer": "This document does not answer the question.", "refused": True, "sentences": [], "citations": []}
    if ans is None:
        ans = "(LLM unavailable - best matching passage)\n" + passages[0]["text"][:600] + " [1]"
    ans = clean(ans)
    r = respond(0, ans, passages, 0, None)
    return {"doc": doc, "answer": ans, "refused": False, "sentences": r["sentences"], "citations": r["citations"]}


@app.post("/compare")
def compare(req: CompareRequest):
    q = req.question.strip()
    known = {r[0] for r in INDEX.rows}
    if req.doc_a not in known or req.doc_b not in known:
        raise HTTPException(400, "Unknown document")
    if req.doc_a == req.doc_b:
        raise HTTPException(400, "Choose two different documents")
    a, b = _answer_from_doc(q, req.doc_a), _answer_from_doc(q, req.doc_b)
    summary = None
    if not a["refused"] and not b["refused"]:
        out = complete(
            "Two documents were asked the same question. Using ONLY the two answers below, say in one or two sentences "
            "whether they agree or differ. Begin with exactly one of: SAME:, DIFFERENT:, UNCLEAR:. Do not add facts.\n\n"
            f"Question: {q}\n\nAnswer from {req.doc_a}: {a['answer']}\n\nAnswer from {req.doc_b}: {b['answer']}"
        )
        summary = out.replace("**", "") if out else None
    rid = db.log_question(q, "compare", a["refused"] and b["refused"], 0.0, [req.doc_a, req.doc_b], summary or "")
    return {"id": rid, "question": q, "a": a, "b": b, "summary": summary}


# ---------- voice (offline) ----------
class SpeakRequest(BaseModel):
    text: str
    lang: Literal["auto", "en", "hi"] = "auto"


@app.get("/voice/status")
def voice_status():
    return voice.status()


@app.post("/voice/transcribe")
def voice_transcribe(audio: UploadFile = File(...), lang: str = Form("auto")):
    if lang not in ("auto", "en", "hi"):
        raise HTTPException(400, "lang must be auto, en or hi")
    data = audio.file.read(config.VOICE_MAX_MB * 1024 * 1024 + 1)
    if len(data) > config.VOICE_MAX_MB * 1024 * 1024:
        raise HTTPException(413, "Recording too large")
    try:
        return voice.transcribe(data, lang)
    except voice.VoiceUnavailable as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, f"Could not transcribe: {e}")


@app.post("/voice/speak")
def voice_speak(req: SpeakRequest):
    try:
        return Response(content=voice.speak(req.text, req.lang), media_type="audio/wav")
    except voice.VoiceUnavailable as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, f"Could not synthesise speech: {e}")