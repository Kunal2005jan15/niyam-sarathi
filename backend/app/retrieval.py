"""Hybrid retrieval: BM25 (stemmed keywords) + dense embeddings, fused with reciprocal rank fusion.
Falls back to BM25 only if embeddings are not available. Optional cross-encoder rerank."""
import re
import sqlite3

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi

from . import config
from .config import DB_PATH

TOKEN = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
STOP = set(
    "a an the of to in on for and or is are was were be what which who how when where do does can i my "
    "me we it this that with by as at from under about shall should must much many long often "
    "क्या है हैं का की के में से को और पर कौन कब कहाँ कैसे कितना कितनी कितने".split()
)
_stem = snowballstemmer.stemmer("english")

# Generic legal/engineering wording differences (query word -> words the documents use instead).
# Keep it small and domain-level. The embedding model covers the rest.
SYNONYMS = {
    "jail": ["imprisonment"], "prison": ["imprisonment"], "punishment": ["imprisonment", "fine", "penalty"],
    "penalty": ["fine", "imprisonment"], "sanction": ["penalty", "fine"], "fine": ["penalty"],
    "archive": ["backup", "retain", "store"], "archived": ["backup", "retain"],
    "close": ["distance", "separation"], "gap": ["clearance", "separation", "distance"],
    "patrol": ["surveillance", "patrolling", "inspection"], "walk": ["patrolling", "inspection"],
    "confidential": ["confidentiality"], "secret": ["confidentiality"],
    "warn": ["notice"], "warning": ["notice"], "damage": ["damaging"],
    "depth": ["cover"], "burial": ["cover"], "buried": ["cover"],
    "regulator": ["board"], "tribunal": ["appellate"],
    "hydrotest": ["hydrostatic", "pressure", "testing"], "hydrotesting": ["hydrostatic", "pressure", "testing"],
}


# Which system each document covers. Questions that name a system pull their own documents up and push the
# other systems' documents down (soft, not a filter). This is the retrieval half of the wrong-standard guard.
DOC_SYSTEMS = {
    "a4 cgd": {"cgd"}, "b6 ngpl": {"ngpl"}, "b8 ngpl": {"ngpl"},
    "oisd-std-214": {"lpg"}, "oisd-std-141": {"liquid"}, "oisd-std-226": {"ngpl", "cgd"},
}
SYSTEM_TRIGGERS = {
    "lpg": ["lpg", "liquefied petroleum"],
    "cgd": ["city gas", "cgd", "city gate", "service line", "gas distribution"],
    "ngpl": ["natural gas", "ngpl", "gas transmission"],
    "liquid": ["liquid hydrocarbon", "crude", "petroleum product", "cross country hydrocarbon"],
}


def doc_systems(doc: str) -> set[str]:
    d = doc.lower()
    for prefix, tags in DOC_SYSTEMS.items():
        if d.startswith(prefix):
            return tags
    return set()


def query_systems(question: str) -> set[str]:
    q = question.lower()
    return {tag for tag, words in SYSTEM_TRIGGERS.items() if any(w in q for w in words)}


def tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text.lower()):
        if t in STOP:
            continue
        out.append(t if DEVANAGARI.search(t) else _stem.stemWord(t))
    return out


def expand_query(question: str) -> list[str]:
    q = tokens(question)
    extra = []
    for raw in TOKEN.findall(question.lower()):
        for syn in SYNONYMS.get(raw, []):
            extra.extend(tokens(syn))
    return q + extra


class Embedder:
    """Lazy-loaded sentence-transformers model. e5 models need 'query: ' / 'passage: ' prefixes."""

    def __init__(self):
        self.model = None
        self.failed = False

    def ok(self) -> bool:
        if self.model is not None:
            return True
        if self.failed:
            return False
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
            return True
        except Exception as e:  # not installed, offline first run, etc.
            print("Embeddings unavailable, using BM25 only:", e)
            self.failed = True
            return False

    def encode(self, texts: list[str], kind: str, batch_size: int = 16) -> np.ndarray:
        pre = "query: " if kind == "query" else "passage: "
        v = self.model.encode([pre + t for t in texts], batch_size=batch_size,
                              normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


EMBEDDER = Embedder()


class Index:
    def __init__(self):
        self.rows, self.toks, self.sets, self.bm25, self.emb = [], [], [], None, None
        self.doc_names = np.array([])
        self.reranker = None
        self._qcache, self._rrcache = {}, {}

    def load(self):
        self.rows, self.toks, self.sets, self.bm25, self.emb = [], [], [], None, None
        try:
            conn = sqlite3.connect(DB_PATH)
            data = conn.execute("SELECT doc, page, text, embedding FROM chunks ORDER BY id").fetchall()
            conn.close()
        except sqlite3.OperationalError:
            return
        self.rows = [(d, p, t) for d, p, t, _ in data]
        self.doc_names = np.array([r[0] for r in self.rows])
        self.toks = [tokens(r[2]) for r in self.rows]
        self.sets = [set(t) for t in self.toks]
        if self.toks:
            self.bm25 = BM25Okapi(self.toks)
        blobs = [e for *_, e in data]
        if config.RETRIEVAL == "hybrid" and blobs and all(b is not None for b in blobs):
            self.emb = np.vstack([np.frombuffer(b, dtype=np.float32) for b in blobs])

    @property
    def mode(self) -> str:
        return "hybrid" if self.emb is not None else "bm25"

    def _coverage(self, qset, idf, top):
        w = {t: max(idf.get(t, top), 0.01) for t in qset}
        return w, sum(w.values())

    def search(self, question: str, k: int = 5, only_doc: str | None = None):
        q = expand_query(question)
        if not self.bm25 or not q:
            return []
        qset = set(tokens(question)) or set(q)  # coverage counts the user's own words, not synonyms
        idf = self.bm25.idf
        w, total = self._coverage(qset, idf, max(idf.values()))
        bm = self.bm25.get_scores(q)
        mask = (self.doc_names == only_doc) if only_doc else None
        if mask is not None:
            bm = np.where(mask, bm, 0.0)
        n = len(self.rows)
        bm_rank = np.argsort(-bm)[: max(50, k * 10)]

        dense_sim = None
        if self.emb is not None and EMBEDDER.ok():
            if question not in self._qcache:
                self._qcache[question] = EMBEDDER.encode([question], "query")[0]
            dense_sim = self.emb @ self._qcache[question]
            if mask is not None:
                dense_sim = np.where(mask, dense_sim, -1.0)
            de_rank = np.argsort(-dense_sim)[: max(50, k * 10)]
            fused: dict[int, float] = {}
            for rank, i in enumerate(bm_rank):
                if bm[i] > 0:
                    fused[int(i)] = fused.get(int(i), 0) + config.W_BM25 / (60 + rank)
            for rank, i in enumerate(de_rank):
                if mask is not None and not mask[i]:
                    continue
                fused[int(i)] = fused.get(int(i), 0) + config.W_DENSE / (60 + rank)
            order = sorted(fused, key=fused.get, reverse=True)
        else:
            order = [int(i) for i in bm_rank if bm[i] > 0]

        systems = query_systems(question)
        if systems and order:
            def adj(pos_i):
                pos, i = pos_i
                tags = doc_systems(self.rows[i][0])
                if not tags:
                    return pos
                return pos - config.SYS_BOOST if tags & systems else pos + config.SYS_PENALTY
            order = [i for _, i in sorted(enumerate(order), key=adj)]

        if config.RERANK and order:
            order = self._rerank(question, order[: config.RERANK_POOL]) + order[config.RERANK_POOL:]

        hits = []
        for i in order[: k * 3]:
            doc, page, text = self.rows[i]
            matched = qset & self.sets[i]
            cov = sum(w[t] for t in matched) / total if total else 0.0
            hits.append({
                "doc": doc, "page": page, "text": text, "score": float(bm[i]),
                "confidence": round(cov, 2),
                "dense": round(float(dense_sim[i]), 3) if dense_sim is not None else None,
            })
        return hits[:k * 2] if len(hits) > k else hits

    def _rerank(self, question, idxs):
        if self.reranker is None:
            try:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(config.RERANK_MODEL, device="cpu")
            except Exception as e:
                print("Reranker unavailable:", e)
                self.reranker = False
        if not self.reranker:
            return idxs
        todo = [i for i in idxs if (question, i) not in self._rrcache]
        if todo:
            for i, sc in zip(todo, self.reranker.predict([(question, self.rows[i][2]) for i in todo])):
                self._rrcache[(question, i)] = float(sc)
        return sorted(idxs, key=lambda i: -self._rrcache[(question, i)])


INDEX = Index()


def best_confidence(hits) -> tuple[float, float | None]:
    """(keyword coverage, best dense similarity) over the top hits."""
    if not hits:
        return 0.0, None
    cov = max(h["confidence"] for h in hits)
    dens = [h["dense"] for h in hits if h["dense"] is not None]
    return cov, (max(dens) if dens else None)


def passes_gate(hits) -> bool:
    """Cheap pre-filter before the LLM. With embeddings, keyword overlap is meaningless for Hindi questions
    (Devanagari words never match English text), so the gate uses semantic similarity only (MIN_DENSE, default 0
    = always pass). Keyword-only mode uses MIN_OVERLAP."""
    if not hits:
        return False
    cov, dense = best_confidence(hits)
    if dense is not None:
        return dense >= config.MIN_DENSE
    return cov >= config.MIN_OVERLAP


def retrieve(question: str, k: int | None = None, only_doc: str | None = None) -> list[dict]:
    """Top-k hits, one per (document, page). Shared by the API and the evals."""
    k = k or config.TOP_K
    seen, uniq = set(), []
    for h in INDEX.search(question, k * 2, only_doc):
        key = (h["doc"], h["page"])
        if key not in seen:
            seen.add(key)
            uniq.append(h)
    return uniq[:k]