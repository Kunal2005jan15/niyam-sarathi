"""Read PDFs in data/public, split into chunks (page kept for citations), embed, store in SQLite.
Run:   python -m app.ingest             (full rebuild; embeddings are cached so re-runs are fast)
       python -m app.ingest --no-embed  (keyword search only)
Pages with no text layer are OCR'd with Tesseract if it is installed.
"""
import hashlib
import io
import sqlite3
import sys

import pymupdf  # PyMuPDF

from . import config
from .config import CHUNK_OVERLAP, CHUNK_WORDS, DATA_PUBLIC, DB_PATH


def init_db(conn):
    conn.execute("DROP TABLE IF EXISTS chunks")  # rebuilt every run; the embedding cache below keeps it cheap
    conn.execute(
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, doc TEXT, page INTEGER, text TEXT, "
        "tier TEXT DEFAULT 'public', embedding BLOB)"
    )
    conn.execute("CREATE TABLE IF NOT EXISTS sources(doc TEXT PRIMARY KEY, sha256 TEXT, pages INTEGER)")
    conn.execute("CREATE TABLE IF NOT EXISTS emb_cache(key TEXT PRIMARY KEY, embedding BLOB)")


def chunk_words(text):
    words = text.split()
    step = max(1, CHUNK_WORDS - CHUNK_OVERLAP)
    for i in range(0, len(words), step):
        yield " ".join(words[i : i + CHUNK_WORDS])
        if i + CHUNK_WORDS >= len(words):
            break


_ocr_state = {"checked": False, "ok": False, "lang": "eng"}


def ocr_page(page) -> str:
    """OCR one page. Returns '' if Tesseract/pytesseract are not available."""
    if not _ocr_state["checked"]:
        _ocr_state["checked"] = True
        try:
            import pytesseract

            if config.TESSERACT_CMD:
                pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
            langs = pytesseract.get_languages()
            wanted = [l for l in config.OCR_LANG.split("+") if l in langs]
            _ocr_state["lang"] = "+".join(wanted) or "eng"
            _ocr_state["ok"] = True
        except Exception as e:
            print("OCR unavailable (install Tesseract + pytesseract, or set TESSERACT_CMD):", e)
    if not _ocr_state["ok"]:
        return ""
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=250)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img, lang=_ocr_state["lang"]).strip()


def _embed_all(conn, rows):
    """rows: list of (chunk_id, text). Fills chunks.embedding, using emb_cache when possible."""
    from .retrieval import EMBEDDER

    if not EMBEDDER.ok():
        print("Embeddings skipped (sentence-transformers not available). Search will be keyword-only.")
        return False
    keyed = [(cid, text, hashlib.sha256((config.EMBED_MODEL + text).encode("utf-8")).hexdigest()) for cid, text in rows]
    cached = dict(conn.execute("SELECT key, embedding FROM emb_cache").fetchall())
    todo = [(cid, t, k) for cid, t, k in keyed if k not in cached]
    print(f"Embedding {len(todo)} new chunks ({len(keyed) - len(todo)} cached)...")
    for i in range(0, len(todo), 64):
        batch = todo[i : i + 64]
        vecs = EMBEDDER.encode([t for _, t, _ in batch], "passage")
        for (_, _, k), v in zip(batch, vecs):
            cached[k] = v.tobytes()
            conn.execute("INSERT OR REPLACE INTO emb_cache VALUES(?,?)", (k, cached[k]))
        conn.commit()
        print(f"  {min(i + 64, len(todo))}/{len(todo)}")
    for cid, _, k in keyed:
        conn.execute("UPDATE chunks SET embedding=? WHERE id=?", (cached[k], cid))
    return True


def ingest_all(embed: bool = True):
    DATA_PUBLIC.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    conn.execute("DELETE FROM sources")
    report, rows = [], []
    for pdf in sorted(DATA_PUBLIC.glob("*.pdf")):
        sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
        n_chunks = ocr_pages = empty = 0
        with pymupdf.open(pdf) as d:
            pages = d.page_count
            for pno, page in enumerate(d, start=1):
                text = page.get_text().strip()
                if len(text) < config.OCR_MIN_CHARS:
                    text = ocr_page(page) or text
                    if len(text) >= config.OCR_MIN_CHARS:
                        ocr_pages += 1
                if not text.strip():
                    empty += 1
                    continue
                for c in chunk_words(text):
                    cur = conn.execute("INSERT INTO chunks(doc,page,text) VALUES(?,?,?)", (pdf.name, pno, c))
                    rows.append((cur.lastrowid, c))
                    n_chunks += 1
        conn.execute("INSERT INTO sources VALUES(?,?,?)", (pdf.name, sha, pages))
        report.append({"doc": pdf.name, "pages": pages, "chunks": n_chunks, "ocr_pages": ocr_pages, "empty_pages": empty})
    conn.commit()
    embedded = _embed_all(conn, rows) if (embed and config.RETRIEVAL == "hybrid" and rows) else False
    conn.commit()
    conn.close()
    for r in report:
        r["embedded"] = embedded
    return report


if __name__ == "__main__":
    for r in ingest_all(embed="--no-embed" not in sys.argv):
        print(r)