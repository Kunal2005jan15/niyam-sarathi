"""Offline voice: faster-whisper (speech to text) and Piper (text to speech). Nothing leaves the machine
after the models are downloaded once.  Setup:  python -m app.voice --setup
Test speech:  python -m app.voice --say "How often must pigging be done" en   (writes data/voices/test.wav)"""
import importlib.util
import io
import os
import re
import sys
import tempfile
import wave

from . import config

VOICE_DIR = config.BASE / "data" / "voices"
DEVA = re.compile(r"[\u0900-\u097F]")
DOMAIN_PROMPT = "PNGRB, OISD, PESO, MAOP, pigging, hydrotest, cathodic protection, city gate station, CGD, NGPL, ERDMP, SCADA."
_stt = None
_tts: dict = {}


class VoiceUnavailable(Exception):
    pass


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _piper_module() -> str | None:
    return "piper_tts" if _has("piper_tts") else ("piper" if _has("piper") else None)


def voice_name(lang: str) -> str:
    return config.PIPER_VOICE_HI if lang == "hi" else config.PIPER_VOICE_EN


def voice_path(lang: str):
    return VOICE_DIR / f"{voice_name(lang)}.onnx"


def status() -> dict:
    return {
        "stt": {"available": _has("faster_whisper"), "model": config.WHISPER_MODEL,
                "hint": None if _has("faster_whisper") else "pip install faster-whisper"},
        "tts": {
            "engine": _piper_module() is not None,
            "en": _piper_module() is not None and voice_path("en").exists(),
            "hi": _piper_module() is not None and voice_path("hi").exists(),
            "hint": None if _piper_module() else "pip install piper-tts",
        },
    }


def detect_lang(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    return "hi" if letters and sum(bool(DEVA.match(c)) for c in letters) / len(letters) > 0.3 else "en"


def clean_for_speech(text: str) -> str:
    t = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", text)             # citation markers
    t = re.sub(r"\(LLM unavailable[^)]*\)", "", t)
    t = t.replace("**", "").replace("*", "").replace("#", "")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([.,;:।])", r"\1", t)
    return t[:1200]


def _stt_model():
    global _stt
    if _stt is None:
        if not _has("faster_whisper"):
            raise VoiceUnavailable("Speech-to-text is not installed (pip install faster-whisper).")
        from faster_whisper import WhisperModel

        VOICE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            _stt = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8", download_root=str(VOICE_DIR / "whisper"))
        except Exception as e:
            raise VoiceUnavailable(f"Could not load speech model '{config.WHISPER_MODEL}' ({e}). Run once with internet: python -m app.voice --setup")
    return _stt


def _wav_to_array(data: bytes):
    """Read a PCM WAV (any rate/channels) into mono float32 at 16 kHz using only numpy and the stdlib."""
    import numpy as np

    with wave.open(io.BytesIO(data), "rb") as wf:
        ch, width, rate, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(n)
    if width != 2:
        raise VoiceUnavailable("Please send 16-bit WAV audio.")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != 16000 and len(x):
        t_new = np.arange(0, len(x) / rate, 1 / 16000)
        x = np.interp(t_new, np.arange(len(x)) / rate, x).astype(np.float32)
    return x


def transcribe(data: bytes, lang: str = "auto") -> dict:
    model = _stt_model()
    kw = dict(language=None if lang == "auto" else lang, vad_filter=True, beam_size=1,
              initial_prompt=None if lang == "hi" else DOMAIN_PROMPT)
    if data[:4] == b"RIFF":  # preferred: the browser sends 16 kHz WAV, no audio decoder library needed
        audio = _wav_to_array(data)
        segs, info = model.transcribe(audio, **kw)
        text = " ".join(s.text.strip() for s in segs).strip()
        return {"text": text, "language": info.language, "duration": round(len(audio) / 16000, 1)}
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:  # fallback: needs a working PyAV
        f.write(data)
        path = f.name
    try:
        segs, info = model.transcribe(path, **kw)
        text = " ".join(s.text.strip() for s in segs).strip()
    finally:
        os.unlink(path)
    return {"text": text, "language": info.language, "duration": round(info.duration, 1)}


def _tts_voice(lang: str):
    if lang in _tts:
        return _tts[lang]
    mod = _piper_module()
    if not mod:
        raise VoiceUnavailable("Text-to-speech is not installed (pip install piper-tts).")
    path = voice_path(lang)
    if not path.exists():
        raise VoiceUnavailable(f"Voice '{voice_name(lang)}' is not downloaded. Run: python -m app.voice --setup")
    PiperVoice = __import__(mod, fromlist=["PiperVoice"]).PiperVoice
    _tts[lang] = PiperVoice.load(str(path))
    return _tts[lang]


def speak(text: str, lang: str = "auto") -> bytes:
    text = clean_for_speech(text)
    if not text:
        raise VoiceUnavailable("Nothing to speak.")
    lang = detect_lang(text) if lang == "auto" else lang
    voice = _tts_voice(lang)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf)
    return buf.getvalue()


def _download_voice(name: str):
    from huggingface_hub import hf_hub_download

    fam, rest = name.split("_", 1)
    region = name.split("-")[0]
    _, speaker, quality = name.split("-")
    base = f"{fam}/{region}/{speaker}/{quality}/{name}"
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    for ext in (".onnx", ".onnx.json"):
        hf_hub_download("rhasspy/piper-voices", base + ext, local_dir=str(VOICE_DIR / "_hf"))
        src = VOICE_DIR / "_hf" / (base + ext)
        (VOICE_DIR / f"{name}{ext}").write_bytes(src.read_bytes())
    print("downloaded", name)


def setup():
    print("Downloading speech-to-text model:", config.WHISPER_MODEL)
    try:
        _stt_model()
        print("  ok")
    except Exception as e:
        print("  FAILED:", e)
    for lang in ("en", "hi"):
        name = voice_name(lang)
        if voice_path(lang).exists():
            print(name, "already present")
            continue
        try:
            _download_voice(name)
        except Exception as e:
            print(f"  could not download {name}: {e}\n  Browse voices at https://huggingface.co/rhasspy/piper-voices and set PIPER_VOICE_{lang.upper()} in .env")
    print(status())


if __name__ == "__main__":
    if "--setup" in sys.argv:
        setup()
    elif "--say" in sys.argv:
        i = sys.argv.index("--say")
        text = sys.argv[i + 1]
        lang = sys.argv[i + 2] if len(sys.argv) > i + 2 else "auto"
        out = VOICE_DIR / "test.wav"
        out.write_bytes(speak(text, lang))
        print("wrote", out)
    else:
        print(status())