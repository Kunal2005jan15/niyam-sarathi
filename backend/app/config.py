import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE = Path(__file__).resolve().parent.parent
DATA_PUBLIC = BASE / "data" / "public"
DB_PATH = BASE / "data" / "niyam.db"

# ---- LLM ----
LLM_BACKEND = os.getenv("LLM_BACKEND", "none")  # gemini | ollama | none
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

# ---- chunking ----
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# ---- retrieval ----
TOP_K = int(os.getenv("TOP_K", "5"))
# "hybrid" = BM25 + embeddings (needs sentence-transformers). "bm25" = keyword only.
RETRIEVAL = os.getenv("RETRIEVAL", "hybrid")
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
RERANK = os.getenv("RERANK", "0") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
RERANK_POOL = int(os.getenv("RERANK_POOL", "20"))

# ---- refusal gate ----
# The gate only stops hopeless questions before the LLM is called. The LLM itself is the main
# refusal mechanism (it replies NOT_FOUND). Keep these LOW; tune with: python -m evals.run_eval
MIN_OVERLAP = float(os.getenv("MIN_OVERLAP", "0.15"))   # share of question keywords found in best chunk
MIN_DENSE = float(os.getenv("MIN_DENSE", "0.0"))        # best embedding similarity; 0 = off until calibrated

# ---- web modes ----
WEB_RESULTS = int(os.getenv("WEB_RESULTS", "5"))

# ---- OCR (only pages with no text layer are OCR'd) ----
OCR_LANG = os.getenv("OCR_LANG", "eng+hin")      # falls back to eng if hin pack is missing
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")   # e.g. C:\Program Files\Tesseract-OCR\tesseract.exe
OCR_MIN_CHARS = int(os.getenv("OCR_MIN_CHARS", "40"))

# ---- admin ----
# If empty, admin endpoints work only from localhost. Set a long random value before any shared deployment.
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")


# ---- fusion tuning (see evals/sweep.py) ----
W_BM25 = float(os.getenv("W_BM25", "1.0"))        # weight of keyword ranking in the fusion
W_DENSE = float(os.getenv("W_DENSE", "1.0"))      # weight of embedding ranking in the fusion
SYS_BOOST = int(os.getenv("SYS_BOOST", "6"))      # rank positions gained by docs of the system named in the question
SYS_PENALTY = int(os.getenv("SYS_PENALTY", "10")) # rank positions lost by docs of other systems 


# ---- update watcher ----
ENABLE_WATCHER = os.getenv("ENABLE_WATCHER", "0") == "1"   # nightly check at 02:00 while the app is running


# ---- voice (offline) ----
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")            # base is fast; "small" is more accurate for Hindi but slower
PIPER_VOICE_EN = os.getenv("PIPER_VOICE_EN", "en_US-lessac-medium")
PIPER_VOICE_HI = os.getenv("PIPER_VOICE_HI", "hi_IN-pratham-medium")
VOICE_MAX_MB = int(os.getenv("VOICE_MAX_MB", "10"))