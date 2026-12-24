"""Regulation-update watcher. Reads data/sources.csv (name,url,type), fetches each source, detects changes.
  type=pdf   : hash the file; if it changed, diff the text against the stored snapshot and summarise the diff
  type=page  : an index page; report PDF links that were not there last time ("new file")
Fetch failures are reported too. Nothing is ingested automatically: an admin reviews and re-ingests.
Run once:  python -m app.watcher        Scheduled: set ENABLE_WATCHER=1 (nightly at 02:00)."""
import csv
import difflib
import hashlib
import re
import time
from urllib.parse import urljoin

import httpx
import pymupdf

from . import config, db
from .llm import complete

SOURCES_CSV = config.BASE / "data" / "sources.csv"
UA = {"User-Agent": "NiyamSarathi-update-watcher/1.0 (internal compliance tool)"}
PDF_LINK = re.compile(r"""href\s*=\s*["']([^"'#]+?\.pdf)(?:\?[^"']*)?["']""", re.I)


def ensure_tables():
    c = db.conn()
    c.execute("CREATE TABLE IF NOT EXISTS source_state(url TEXT PRIMARY KEY, sha TEXT, links TEXT, last_checked REAL, last_changed REAL)")
    c.execute("CREATE TABLE IF NOT EXISTS snapshots(url TEXT PRIMARY KEY, text TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS updates(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, name TEXT, url TEXT, kind TEXT, summary TEXT)")
    c.commit()
    c.close()


def read_sources() -> list[dict]:
    if not SOURCES_CSV.exists():
        return []
    with open(SOURCES_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("url") or "").strip() and not r["name"].startswith("#")]
    return [{"name": r["name"].strip(), "url": r["url"].strip(), "type": (r.get("type") or "pdf").strip().lower(),"local": (r.get("local") or "").strip()} for r in rows]


def _add_update(name, url, kind, summary):
    c = db.conn()
    c.execute("INSERT INTO updates(ts,name,url,kind,summary) VALUES(?,?,?,?,?)", (time.time(), name, url, kind, summary))
    c.commit()
    c.close()


def _pdf_text(data: bytes) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as d:
        return "\n".join(f"[page {i}]\n" + p.get_text() for i, p in enumerate(d, 1))


def summarise_change(name: str, old: str, new: str) -> str:
    a = [l.strip() for l in old.splitlines() if l.strip()]
    b = [l.strip() for l in new.splitlines() if l.strip()]
    diff = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    added = sum(l.startswith("+") for l in diff)
    removed = sum(l.startswith("-") for l in diff)
    basic = f"Document content changed: {added} lines added, {removed} lines removed."
    if not diff:
        return "File changed (different bytes) but the text is identical; likely re-formatting."
    excerpt = "\n".join(diff)[:6000]
    out = complete(
        "Below is a line diff (+ added, - removed) between two versions of the regulatory document "
        f"'{name}'. Summarise in at most 4 short bullet points what changed, in plain language for an engineer. "
        "Describe only what the diff shows; do not guess. If the diff looks like formatting noise, say so.\n\n" + excerpt
    )
    return (out or basic).replace("**", "")


def _fetch(url: str) -> httpx.Response:
    r = httpx.get(url, follow_redirects=True, timeout=60, headers=UA)
    r.raise_for_status()
    return r


def check_one(src: dict) -> list[dict]:
    name, url, typ = src["name"], src["url"], src["type"]
    found = []
    c = db.conn()
    state = c.execute("SELECT * FROM source_state WHERE url=?", (url,)).fetchone()
    last = c.execute("SELECT kind FROM updates WHERE url=? ORDER BY id DESC LIMIT 1", (url,)).fetchone()
    c.close()
    try:
        r = _fetch(url)
    except Exception as e:
        if not last or last["kind"] != "fetch_failed":  # one alert per outage
            msg = f"Could not fetch this source ({type(e).__name__}). The site may be down, have moved, or block automated access."
            _add_update(name, url, "fetch_failed", msg)
            found.append({"name": name, "kind": "fetch_failed"})
        return found
    if typ != "page" and r.content[:5] != b"%PDF-":
        if not last or last["kind"] != "fetch_failed":
            _add_update(name, url, "fetch_failed", "The link returned a web page, not a PDF (often a download page, a login or an expired link). "
                        "Use the direct file address from the official site.")
            found.append({"name": name, "kind": "fetch_failed"})
        return found
    now = time.time()
    c = db.conn()
    if typ == "page":
        links = sorted({urljoin(url, m) for m in PDF_LINK.findall(r.text)})
        if state is None:
            pass  # first run = baseline, nothing to report
        else:
            old = set((state["links"] or "").split("\n"))
            for l in links:
                if l not in old:
                    _add_update(name, l, "new_file", f"New PDF listed on {name}: {l.rsplit('/', 1)[-1]}")
                    found.append({"name": name, "kind": "new_file", "url": l})
        c.execute("INSERT OR REPLACE INTO source_state VALUES(?,?,?,?,?)",
                  (url, "", "\n".join(links), now, now if found else (state["last_changed"] if state else now)))
    else:
        sha = hashlib.sha256(r.content).hexdigest()
        text = _pdf_text(r.content)
        if state is None:
            c.execute("INSERT OR REPLACE INTO source_state VALUES(?,?,?,?,?)", (url, sha, "", now, now))
            c.execute("INSERT OR REPLACE INTO snapshots VALUES(?,?)", (url, text[:400000]))
            c.commit()  # release the write lock before _add_update opens its own connection
            # first run: is the copy we ingested the same as the live file?
            local = config.DATA_PUBLIC / src["local"] if src.get("local") else None
            if local and local.is_file():
                local_text = _pdf_text(local.read_bytes())
                if " ".join(local_text.split()) != " ".join(text.split()):  # compare text, not bytes
                    summary = summarise_change(name, local_text, text)
                    _add_update(name, url, "changed", f"The live file differs from your ingested copy ({src['local']}). " + summary)
                    found.append({"name": name, "kind": "changed"})
        elif state["sha"] != sha:
            old = c.execute("SELECT text FROM snapshots WHERE url=?", (url,)).fetchone()
            summary = summarise_change(name, old["text"] if old else "", text)
            _add_update(name, url, "changed", summary)
            found.append({"name": name, "kind": "changed"})
            c.execute("INSERT OR REPLACE INTO source_state VALUES(?,?,?,?,?)", (url, sha, "", now, now))
            c.execute("INSERT OR REPLACE INTO snapshots VALUES(?,?)", (url, text[:400000]))
        else:
            c.execute("UPDATE source_state SET last_checked=? WHERE url=?", (now, url))
    c.commit()
    c.close()
    return found


def check_all() -> dict:
    ensure_tables()
    srcs = read_sources()
    found = []
    for s in srcs:
        try:
            found += check_one(s)
        except Exception as e:  # never let one bad source stop the nightly job
            print("watcher error on", s["url"], e)
    return {"checked": len(srcs), "updates": found}


def latest(limit: int = 20) -> list[dict]:
    ensure_tables()
    c = db.conn()
    rows = c.execute("SELECT id, ts, name, url, kind, summary FROM updates ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    c.close()
    return [dict(r) for r in rows]


def validate():
    """Check every row of sources.csv: does it download, and is it a PDF (for type=pdf)?"""
    srcs = read_sources()
    if not srcs:
        print("No usable rows in", SOURCES_CSV)
    for s in srcs:
        try:
            r = _fetch(s["url"])
            is_pdf = r.content[:5] == b"%PDF-"
            ok = is_pdf if s["type"] == "pdf" else ("text/html" in r.headers.get("content-type", ""))
            print(("OK   " if ok else "WARN ") + f"{s['name']}: {r.status_code} {r.headers.get('content-type', '')} {len(r.content) // 1024} KB"
                  + ("" if ok else f"  (expected {'a PDF file' if s['type'] == 'pdf' else 'an HTML page'})"))
        except Exception as e:
            print(f"FAIL {s['name']}: {type(e).__name__}: {e}")


def reset():
    """Forget all watcher state (baselines, snapshots, alerts). The next run records fresh baselines."""
    ensure_tables()
    c = db.conn()
    for t in ("source_state", "snapshots", "updates"):
        c.execute(f"DELETE FROM {t}")
    c.commit()
    c.close()
    print("Watcher state cleared.")


if __name__ == "__main__":
    import sys

    if "--reset" in sys.argv:
        reset()
    elif "--validate" in sys.argv:
        validate()
    else:
        print(check_all())