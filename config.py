"""Central configuration + environment readiness check.

All tunables are read from the environment (optionally from a local `.env`),
with defaults chosen for an 8 GB M2 MacBook Air running everything locally.

Run a readiness report with:

    python -m config --check
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env loader (no dependency). Does not override real env vars."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


_load_dotenv()


def _get(name: str, default: str) -> str:
    return os.getenv(name, default)


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


# ── Models ──────────────────────────────────────────────────────────────────
OLLAMA_MODEL = _get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_FALLBACK_MODEL = "llama3.2:3b"
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = _get("EMBED_MODEL", "nomic-embed-text")
WHISPER_MODEL = _get("WHISPER_MODEL", "base")
# nomic-embed-text was trained with task prefixes; using them lifts asymmetric
# retrieval. Override per model (e.g. mxbai uses a query instruction prefix and
# no document prefix). Empty strings disable prefixing.
EMBED_DOCUMENT_PREFIX = _get("EMBED_DOCUMENT_PREFIX", "search_document: ")
EMBED_QUERY_PREFIX = _get("EMBED_QUERY_PREFIX", "search_query: ")

# ── Retrieval ───────────────────────────────────────────────────────────────
USE_RERANKER = _get_bool("USE_RERANKER", True)
RERANKER_MODEL = _get("RERANKER_MODEL", "BAAI/bge-reranker-base")
RETRIEVAL_K = _get_int("RETRIEVAL_K", 4)
RETRIEVAL_POOL = _get_int("RETRIEVAL_POOL", 20)
# Transcripts/frames are split into many short segments, so a few top-k segments
# can't represent a long recording. When results are segment-heavy, pull more.
SEGMENT_K = _get_int("SEGMENT_K", 8)
BM25_WEIGHT = _get_float("BM25_WEIGHT", 0.5)

# ── Sufficiency thresholds ──────────────────────────────────────────────────
SUFFICIENCY_TAU_HIGH = _get_float("SUFFICIENCY_TAU_HIGH", 0.55)
SUFFICIENCY_TAU_LOW = _get_float("SUFFICIENCY_TAU_LOW", 0.30)
SUFFICIENCY_MIN_SUPPORT = _get_int("SUFFICIENCY_MIN_SUPPORT", 2)

# ── Confidence calibration thresholds (top retrieval score) ───────────────────
# Raised High bar so "High" is reserved for strong, multi-chunk, KB-only matches —
# improves calibration vs the answer being correct.
CONFIDENCE_TAU_HIGH = _get_float("CONFIDENCE_TAU_HIGH", 0.70)
CONFIDENCE_TAU_MED = _get_float("CONFIDENCE_TAU_MED", 0.45)
# Groundedness = max cosine(answer, retrieved evidence). Below MIN, a strong
# retrieval score no longer earns "High"; below LOW, the answer looks ungrounded
# (model drifted) and confidence is forced to Low.
GROUNDEDNESS_MIN = _get_float("GROUNDEDNESS_MIN", 0.50)
GROUNDEDNESS_LOW = _get_float("GROUNDEDNESS_LOW", 0.35)
# A KB answer this firmly grounded in its evidence earns High on its own — more
# reliable than the cross-encoder score, which under-rates short facts (table
# rows, OCR, transcripts) into the Medium band even when they're exactly right.
CONFIDENCE_GROUNDED_HIGH = _get_float("CONFIDENCE_GROUNDED_HIGH", 0.65)

# ── Agent LLM usage (latency vs quality) ──────────────────────────────────────
# Each adds one local-LLM call per query. Off by default: the regex query
# heuristic and raw top-N web results are good enough, and skipping them roughly
# halves per-query latency on a local 3B model. Turn on for a quality lift.
LLM_QUERY_ANALYSIS = _get_bool("LLM_QUERY_ANALYSIS", False)
LLM_WEB_DISTILL = _get_bool("LLM_WEB_DISTILL", False)

# ── Web fallback (Tavily) ───────────────────────────────────────────────────
TAVILY_API_KEY = _get("TAVILY_API_KEY", "")
TAVILY_MAX_CALLS_PER_SESSION = _get_int("TAVILY_MAX_CALLS_PER_SESSION", 20)
TAVILY_MAX_RESULTS = _get_int("TAVILY_MAX_RESULTS", 5)
ENABLE_WEB_SEARCH = _get_bool("ENABLE_WEB_SEARCH", True)

# ── Storage ─────────────────────────────────────────────────────────────────
CHROMA_DIR = str(PROJECT_ROOT / _get("CHROMA_DIR", "chroma_db"))
WEB_CACHE_DIR = str(PROJECT_ROOT / _get("WEB_CACHE_DIR", ".web_cache"))
COLLECTION_NAME = _get("COLLECTION_NAME", "knowledge_base")

# ── Chunking ────────────────────────────────────────────────────────────────
CHUNK_SIZE = _get_int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _get_int("CHUNK_OVERLAP", 150)

# Canonical refusal string (must match across prompt, synthesis, and eval).
REFUSAL_STRING = "Insufficient information available to answer confidently."

# Supported upload extensions per modality.
SUPPORTED_EXTENSIONS = {
    "pdf": {".pdf"},
    "text": {".txt", ".md"},
    "image": {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"},
    "audio": {".mp3", ".wav", ".m4a", ".flac", ".ogg"},
    "video": {".mp4", ".mov", ".mkv", ".avi", ".webm"},
}


def modality_for(ext: str) -> str | None:
    """Map a file extension (with dot, lowercased) to a modality, or None."""
    ext = ext.lower()
    for modality, exts in SUPPORTED_EXTENSIONS.items():
        if ext in exts:
            return modality
    return None


# ── Readiness check ─────────────────────────────────────────────────────────

def _check_binary(name: str) -> tuple[bool, str]:
    path = shutil.which(name)
    if path:
        return True, path
    return False, f"`{name}` not found on PATH (install via `brew install {name}`)"


def _check_ollama() -> list[tuple[str, bool, str]]:
    """Verify Ollama is reachable and the required models are pulled."""
    import json
    import urllib.error
    import urllib.request

    results: list[tuple[str, bool, str]] = []
    tags_url = OLLAMA_BASE_URL.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=3.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        results.append((f"Ollama @ {OLLAMA_BASE_URL}", False,
                        f"unreachable ({exc}); start it with `ollama serve`"))
        return results

    results.append((f"Ollama @ {OLLAMA_BASE_URL}", True, "reachable"))
    installed = {m.get("name", "") for m in payload.get("models", [])}
    installed |= {n.split(":")[0] for n in installed}
    for model in (OLLAMA_MODEL, EMBED_MODEL):
        ok = model in installed or model.split(":")[0] in installed
        msg = "pulled" if ok else f"missing — run `ollama pull {model}`"
        results.append((f"model {model}", ok, msg))
    return results


def check(verbose: bool = True) -> bool:
    """Print a readiness report. Returns True iff all hard requirements pass."""
    rows: list[tuple[str, bool, str]] = []

    for binary in ("ffmpeg", "tesseract"):
        ok, msg = _check_binary(binary)
        rows.append((f"binary {binary}", ok, msg))

    rows.extend(_check_ollama())

    tavily_ok = bool(TAVILY_API_KEY and TAVILY_API_KEY.startswith("tvly-"))
    rows.append(("Tavily API key", tavily_ok,
                 "present" if tavily_ok else "missing/placeholder (web fallback disabled)"))

    # Tavily is a soft requirement — only it being absent does not fail the check.
    hard_ok = all(ok for label, ok, _ in rows if not label.startswith("Tavily"))

    if verbose:
        print("\n=== Environment readiness ===")
        for label, ok, msg in rows:
            mark = "✅" if ok else "❌"
            print(f"  {mark}  {label:28s} {msg}")
        print(f"\n  LLM (generation): {OLLAMA_MODEL}   embeddings: {EMBED_MODEL}   whisper: {WHISPER_MODEL}")
        print(f"  reranker: {'on' if USE_RERANKER else 'off'} ({RERANKER_MODEL})   web search: {'on' if ENABLE_WEB_SEARCH else 'off'}")
        print("\n" + ("All hard requirements met. ✅" if hard_ok
                      else "Some hard requirements are missing. ❌  See above."))
    return hard_ok


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    print(__doc__)
