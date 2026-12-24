"""Small SQLite helpers shared by the API and the evals: audit log + feedback."""
import json
import sqlite3
import time

from .config import DB_PATH


def conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def ensure_tables():
    c = conn()
    c.execute(
        "CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, question TEXT, mode TEXT, "
        "refused INTEGER, confidence REAL, docs TEXT, answer TEXT)"
    )
    c.execute(
        "CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, audit_id INTEGER, "
        "rating TEXT, comment TEXT)"
    )
    c.commit()
    c.close()


def log_question(question, mode, refused, confidence, docs, answer) -> int:
    c = conn()
    cur = c.execute(
        "INSERT INTO audit(ts,question,mode,refused,confidence,docs,answer) VALUES(?,?,?,?,?,?,?)",
        (time.time(), question, mode, int(refused), confidence, json.dumps(docs), answer),
    )
    c.commit()
    rid = cur.lastrowid
    c.close()
    return rid


def add_feedback(audit_id: int, rating: str, comment: str = ""):
    c = conn()
    c.execute("INSERT INTO feedback(ts,audit_id,rating,comment) VALUES(?,?,?,?)", (time.time(), audit_id, rating, comment))
    c.commit()
    c.close()