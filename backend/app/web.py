"""Web search connector for the two web modes. Only the user's question text is ever sent out.
Providers, tried in order: DuckDuckGo (ddgs package), then Wikipedia's search API as a fallback.
Both are free and need no key. To add a provider, write a function returning [{title,url,text}] and add it to PROVIDERS."""
import httpx

from . import config

UA = {"User-Agent": "NiyamSarathi/1.0 (internal compliance assistant prototype)"}


def _ddgs(question: str, n: int) -> list[dict]:
    from ddgs import DDGS

    with DDGS() as d:
        res = list(d.text(question, max_results=n))
    out = []
    for r in res:
        url = r.get("href") or r.get("url") or ""
        if url.startswith("http"):
            out.append({"title": r.get("title", "")[:120], "url": url, "text": (r.get("body") or "")[:600]})
    return out


def _wikipedia(question: str, n: int) -> list[dict]:
    r = httpx.get(
        "https://en.wikipedia.org/w/api.php", headers=UA, timeout=15,
        params={"action": "query", "generator": "search", "gsrsearch": question, "gsrlimit": n, "prop": "extracts",
                "exintro": 1, "explaintext": 1, "exlimit": "max", "format": "json", "redirects": 1},
    )
    r.raise_for_status()
    pages = sorted((r.json().get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    out = []
    for p in pages:
        text = (p.get("extract") or "").strip()
        if text:
            title = p["title"]
            out.append({"title": f"{title} (Wikipedia)", "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                        "text": text[:600]})
    return out


PROVIDERS = [("DuckDuckGo", _ddgs), ("Wikipedia", _wikipedia)]


def search(question: str, n: int | None = None) -> list[dict]:
    n = n or config.WEB_RESULTS
    for name, fn in PROVIDERS:
        try:
            out = fn(question, n)
            if out:
                return out
            print(f"Web search: {name} returned no results, trying next provider")
        except Exception as e:
            print(f"Web search: {name} failed ({type(e).__name__}: {e}), trying next provider")
    print("Web search: all providers failed. Check the internet connection or proxy settings.")
    return []