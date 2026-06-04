# Agentic Multimodal RAG

[![CI](https://github.com/Ilan-07/agentic-multimodal-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Ilan-07/agentic-multimodal-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](#prerequisites)

A **local-first, agentic** Retrieval-Augmented Generation system that ingests **PDFs,
images, audio, and video** into one knowledge base and answers questions with
**grounded, citation-backed** answers — falling back to **web search only when the
knowledge base is insufficient**. Orchestrated with **LangGraph**; generation and
embeddings run **fully locally on Ollama**. The only external API is Tavily (web
fallback). Tuned to run on an **8 GB MacBook Air**.

Every answer ends with its **Sources**, a **Source Type** (Knowledge Base / Internet /
Both), and a **Confidence** level — and **citations are produced deterministically from
real retrieval metadata, never invented by the model.**

```
Answer: The SR-7 has a maximum payload of 85 kilograms.

Sources:
 * aurora_handbook.txt
 * aurora_demo.mp4 (00:04 – 00:07)

Source Type: Knowledge Base
Confidence: High
```

---

## Highlights

- **Four modalities, one knowledge base** — PDFs (layout + tables), images (OCR), audio
  (speech-to-text with timestamps), and video (transcript + sampled-frame OCR), all
  retrievable together with per-chunk source metadata.
- **Agentic, not just a pipeline** — a LangGraph state machine that *understands* the
  query, *evaluates* whether the knowledge base can answer, and *decides* whether to
  fall back to the web — then fuses, answers, cites, and reports confidence.
- **Hybrid retrieval that scales** — lexical BM25 (SQLite **FTS5**, persistent &
  incremental) + dense vectors (Chroma), RRF-fused, then a cross-encoder reranker.
- **Anti-hallucination by construction** — the LLM writes only the answer body;
  Sources / Source Type / Confidence are computed in code from real metadata, so
  citations, page numbers, and timestamps **cannot be fabricated**.
- **Calibrated confidence** — confidence is gated by an answer-vs-evidence
  *groundedness* check, not just retrieval score.
- **Fully local & cheap** — Ollama for generation (`qwen2.5:3b`) and embeddings
  (`nomic-embed-text`); no API keys required except optional Tavily for web fallback.
- **Measured, not asserted** — a deterministic evaluation harness reporting five metric
  families, a retrieval A/B sweep, and a 100k-chunk scale test.

---

## Architecture

```
                  ┌──────────────── INGESTION (deterministic tools) ────────────────┐
 PDF / TXT ─┐     │  pdf_loader   unstructured(fast) + PyMuPDF tables + OCR fallback │
 Images    ─┤     │  image_loader Tesseract OCR (+ metadata)                         │
 Audio     ─┼───► │  audio_loader faster-whisper → timestamped segments             │
 Video     ─┘     │  video_loader ffmpeg → whisper  +  sampled-frame OCR            │
                  │        └─ unified Document{text, modality, source, page|time}    │
                  │  chunk → Ollama nomic-embed-text → ChromaDB (dense)              │
                  │                                  └→ SQLite FTS5 (lexical BM25)   │
                  └─────────────────────────────────────────────────────────────────┘
                                            │
  QUERY ─► ┌──────────────── LangGraph StateGraph (agentic orchestration) ─────────┐
           │ analyze     query understanding + hybrid (FTS5-BM25 + dense, RRF)      │
           │             + reranker + modality scoping + adaptive segment-k         │
           │ evaluate    sufficiency judge → decision + include_kb                  │
           │   └─(conditional edge)─► research  web search (Tavily, capped+cached)  │
           │                          finalize  context fusion (KB-priority) →      │
           │                                    grounded answer + Sources +         │
           │                                    Source Type + Confidence            │
           └─────────────────────────────────────────────────────────────────────┘
                                            │
                Streamlit: answer · sources (file/page/timestamp) · type · confidence
```

Each graph node is a plain function. Only the **answer synthesizer** calls the LLM by
default (query analysis and web-snippet distillation are LLM steps gated off behind
config flags), so a typical query is **one LLM call** — which is what keeps latency
manageable on a local 3B model.

---

## How it works

1. **Understand** — classify the question type (WHO / WHEN / LIST / COMPARE / …) and
   detect whether it needs live/current data.
2. **Retrieve** — hybrid lexical + dense, RRF-fused, reranked. If the query names a
   modality ("the poster", "the video"), retrieval is **scoped** to it; if results are
   transcript/frame-heavy, **more segments** are pulled so synthesis sees enough context.
3. **Evaluate sufficiency** — a deterministic judge decides `sufficient` vs `insufficient`
   from retrieval scores (and forces a web search for "latest/current" questions).
4. **Web fallback (only if needed)** — Tavily, with a per-session call cap and on-disk
   cache to respect free-tier limits.
5. **Fuse** — merge knowledge-base and web evidence with **knowledge-base priority**,
   de-duplicate, and **drop web items that contradict the knowledge base**.
6. **Answer & attribute** — generate a grounded answer in the question-type's format,
   then append **Sources / Source Type / Confidence** computed from real metadata.

---

## Engineering decisions & nuances

These are the parts that make it more than a tutorial RAG:

- **LangGraph over a heavier agent framework.** The workflow is a deterministic state
  machine, so it's modeled as a `StateGraph` with a conditional edge for the web branch.
  An earlier CrewAI implementation worked but added a large dependency tree and
  per-call framework overhead; migrating to LangGraph + direct `ChatOllama` calls
  **cut mean query latency ~2.6×** and dropped a heavy dependency.
- **Deterministic, un-fakeable citations.** The model never emits a citation. The flow
  records which chunks were used and renders `file.pdf (Page 12)` / `clip.mp4 (00:12)`
  from real metadata. Measured **faithfulness = 1.0** (no source hallucination).
- **Lexical index = SQLite FTS5, not an in-memory library.** BM25 lives in a persistent,
  **incremental** FTS5 table (insert only new chunks), removing an O(n) rebuild and a
  third-party dependency — the lexical side stays fast even at 100k chunks.
- **Embedding task prefixes.** `nomic-embed-text` is trained with `search_document:` /
  `search_query:` prefixes; applying them (and fixing a latent score-keying bug) lifted
  **context precision from 0.66 → 0.87**.
- **Groundedness-gated confidence.** Confidence isn't just "did retrieval score high" —
  it checks that the *answer* is actually supported by the retrieved evidence (cosine of
  answer vs context). This drove **calibration error (ECE) from 0.40 → 0.075** and lets a
  single decisive, well-grounded fact earn "High" even when the reranker under-scores
  short facts (table rows, OCR text).
- **8 GB memory discipline.** Ingest-time models (Whisper, OCR) and the query-time
  reranker are never resident simultaneously; only one Ollama chat model + a small
  embedding model stay loaded. Verified peak ≤ ~600 MB even at 100k indexed chunks.
- **Latency/quality knobs.** `LLM_QUERY_ANALYSIS` and `LLM_WEB_DISTILL` trade a little
  latency for extra quality; off by default.

---

## Results

Deterministic, embedding-based evaluation over a **23-row dataset** spanning all four
modalities plus a real 10-page PDF (synthetic + real-world content; reproduce with
`python eval/run_eval.py`):

| Family | Metric | Score |
|---|---|---|
| Generation | answer correctness | 0.83 |
| | answer relevancy | 0.88 |
| | **faithfulness (no hallucination)** | **1.00** |
| | citation accuracy | 0.95 |
| | refusal accuracy | 1.00 |
| Retrieval | context precision | 0.87 |
| | context recall | 1.00 |
| | Hit@k / MRR / nDCG | 0.95 / 0.90 / 0.90 |
| Agentic routing | routing accuracy | 1.00 |
| | source-type accuracy | 1.00 |
| | **confidence calibration (ECE, lower=better)** | **0.075** |
| Per-modality correctness | pdf / image / audio / text / video | 1.00 / 0.85 / 0.83 / 0.78 / 0.59 |

**Retrieval A/B** (`eval/retrieval_ab.py`, LLM-free sweep): `nomic-embed-text` + reranker
+ BM25 weight 0.5 → **nDCG 0.93, Hit@k 1.0**; the reranker adds ~+0.10 nDCG. (A higher-
"quality" alternative embedding was found **unusable** here — its 512-token context is
smaller than the chunk size — a decision made on data, not reputation.)

**Scale test** (`eval/scale_test.py`, needle-in-haystack to 100k chunks): memory stays
bounded (≤ ~600 MB) and needle recall stays perfect (Hit@k 1.0) at 100k; the lexical
index remains fast. Dense-retrieval latency above ~50k is left as an explicitly *open,
documented* question rather than an unverified claim — see [Limitations](#limitations).

---

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph (StateGraph + conditional edges) |
| Generation LLM | Ollama `qwen2.5:3b` (fallback `llama3.2:3b`) |
| Embeddings | Ollama `nomic-embed-text` (768-dim, task prefixes applied) |
| Vector store | ChromaDB (dense) + SQLite **FTS5** (lexical BM25), RRF-fused |
| Reranker | `BAAI/bge-reranker-base` cross-encoder (optional, query-time) |
| PDF | `unstructured` (fast) + PyMuPDF tables + Tesseract OCR fallback |
| Image OCR | Tesseract (`pytesseract`) |
| Audio/Video STT | `faster-whisper` (CTranslate2, int8) + `ffmpeg` |
| Web fallback | Tavily (capped + on-disk cached) |
| UI | Streamlit |

---

## Prerequisites

- **Python 3.10–3.12** (tested on 3.12; the full ML stack is most reliable here).
- **Ollama** running locally with the two models pulled:
  ```bash
  ollama pull qwen2.5:3b
  ollama pull nomic-embed-text
  ```
- **System binaries**: `ffmpeg` (audio/video) and `tesseract` (OCR), on your PATH:
  ```bash
  # macOS (Homebrew)
  brew install ffmpeg tesseract
  # Debian / Ubuntu
  sudo apt-get update && sudo apt-get install -y ffmpeg tesseract-ocr
  # Windows (winget) — or install each from its project site and add to PATH
  winget install Gyan.FFmpeg UB-Mannheim.TesseractOCR
  ```
- A **Tavily API key** for web fallback (free tier is fine) — optional; without it the
  system runs knowledge-base-only and refuses when the KB can't answer.
- **~8 GB RAM and a few GB of free disk** for the models. On first run the embedding /
  reranker / speech-to-text models are downloaded from Hugging Face, so an internet
  connection is needed once; afterwards it runs offline (except optional web fallback).

## Quickstart

End-to-end, from nothing to a running app:

1. Install **Ollama** and pull the models (see Prerequisites), and install **ffmpeg** + **tesseract**.
2. Clone, create a venv, install:
   ```bash
   git clone https://github.com/Ilan-07/agentic-multimodal-rag.git
   cd agentic-multimodal-rag
   python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. (Optional) `cp .env.example .env` and set `TAVILY_API_KEY` for web fallback.
4. **Verify everything is wired up** — this prints a green/red checklist (binaries, Ollama, models, key):
   ```bash
   python -m config --check
   ```
5. Run it:
   ```bash
   streamlit run app.py
   ```

> Just want to confirm the code is healthy without installing the model stack?
> `pip install pytest pytest-cov pytest-mock langchain-core langgraph numpy pydantic pillow psutil && pytest`
> runs the full suite with all heavy dependencies mocked — no Ollama required.

## Setup (detail)

```bash
git clone https://github.com/Ilan-07/agentic-multimodal-rag.git
cd agentic-multimodal-rag

python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then edit .env and set TAVILY_API_KEY (optional)
python -m config --check    # green/red readiness report
```

## Usage

**App:**
```bash
streamlit run app.py
```
Upload any mix of PDF / image / audio / video, then ask. Each answer shows its Sources,
Source Type, Confidence, and an expandable agent trace (which branch fired and why).

**Library:**
```python
from src.pipeline import get_pipeline

pipe = get_pipeline()
pipe.ingest("eval/sample_docs/aurora_handbook.txt")
result = pipe.ask("What is the SR-7's maximum payload?")
print(result["rendered"])     # Answer / Sources / Source Type / Confidence
```

**Evaluation & analysis:**
```bash
python eval/make_fixtures.py                       # build image/audio/video fixtures
python eval/run_eval.py --output eval/baseline.json    # full metric suite
python eval/retrieval_ab.py                        # embedding × weight × reranker sweep
python eval/scale_test.py --sizes 1000 10000 50000 100000   # scale / needle test
```

## Configuration

All settings live in `config.py` and read from the environment / `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | generation model |
| `EMBED_MODEL` | `nomic-embed-text` | embedding model |
| `WHISPER_MODEL` | `base` | faster-whisper size (`tiny`/`base`/`small`) |
| `USE_RERANKER` | `1` | cross-encoder rerank (set `0` to save RAM) |
| `RETRIEVAL_K` / `RETRIEVAL_POOL` / `SEGMENT_K` | `4` / `20` / `8` | top-k / candidate pool / transcript-heavy k |
| `BM25_WEIGHT` | `0.5` | hybrid lexical/dense balance |
| `SUFFICIENCY_TAU_HIGH` / `_LOW` | `0.55` / `0.30` | KB-sufficiency thresholds |
| `CONFIDENCE_TAU_HIGH` / `_MED` | `0.70` / `0.45` | confidence-label thresholds |
| `GROUNDEDNESS_MIN` / `_LOW` / `CONFIDENCE_GROUNDED_HIGH` | `0.50` / `0.35` / `0.65` | groundedness gates |
| `LLM_QUERY_ANALYSIS` / `LLM_WEB_DISTILL` | `0` / `0` | extra LLM steps (quality vs latency) |
| `ENABLE_WEB_SEARCH` | `1` | web fallback on/off |
| `TAVILY_MAX_CALLS_PER_SESSION` | `20` | free-tier guardrail |

### 8 GB tuning
- Ingest-time models (Whisper, OCR) and the query-time reranker are never co-resident.
- If memory is tight: `USE_RERANKER=0` and keep `WHISPER_MODEL=base`.
- The dominant per-query cost is the 3B answer-synthesis call on CPU, not RAM.

## Project structure

```
config.py              central settings + `--check` readiness report
app.py                 Streamlit UI
src/
  schema.py            unified Document + citation formatting
  loaders/             pdf, image, audio, video + load_any dispatch
  chunking.py  embeddings.py (prefixed)  vectorstore.py (Chroma + FTS5)
  lexical.py           SQLite FTS5 lexical index (persistent, incremental BM25)
  retrieval.py         hybrid FTS5-BM25 + dense (RRF) + reranker + modality scoping
  tools/               kb_retrieval, web_search (Tavily), sufficiency
  agents/              query_analyst, web_researcher, answer_synthesizer, llm
  fusion.py  prompts.py  synthesis.py
  flow.py              LangGraph StateGraph
  pipeline.py          ingest() / ask() public API
eval/
  run_eval.py          5-family metric suite (deterministic, no LLM judge)
  retrieval_ab.py      embedding/weight/reranker sweep
  scale_test.py        100k-chunk needle-in-haystack load test
  metrics.py  dataset.jsonl  make_fixtures.py  sample_docs/
tests/                 156 tests
```

## Testing

```bash
pytest        # 156 tests, ≥90% coverage gate (currently ~94%)
```

Tests **mock every heavy, lazily-imported dependency** (Ollama, torch, ChromaDB,
unstructured, faster-whisper), so the suite runs in seconds and needs only light
libraries — which is why CI runs green without a model server. LangGraph is light enough
that the **real** state graph is exercised end-to-end (analyze → evaluate →
research/finalize) with only the leaf functions stubbed.

## Evaluation methodology

Scoring is **deterministic and embedding-based** (reproducible; no LLM-as-judge). Five
families: retrieval (precision/recall, Hit@k, MRR, nDCG), generation (correctness,
relevancy, faithfulness, citation accuracy, refusal accuracy, format compliance),
agentic routing (routing accuracy, web-trigger precision/recall, source-type accuracy,
confidence calibration/ECE), per-modality correctness, and efficiency (latency, peak
memory, ingest throughput).

## Limitations

Stated honestly — these are real and mostly inherent to the scope:

- **Video is the weakest modality (~0.59 correctness).** Local speech-to-text on a real
  product-demo video produces minor transcription errors; the content is retrieved and
  answered, but exact-match scoring is dragged down. This is a small-local-model ceiling.
- **The eval set is 23 rows.** Metrics are directional and now include real-world
  content, but are not yet statistically large; the harness makes expansion easy.
- **Dense-retrieval latency above ~50k chunks is unverified.** Memory and recall are
  verified to 100k; dense latency at that scale gave conflicting measurements not yet
  cleanly isolated, so no claim is made there (a dedicated warm latency benchmark is the
  right next step).
- **Single-tenant, single knowledge base.** No auth, no multi-user isolation — it's a
  local assistant, not a hosted service.

## Roadmap

- Token streaming in the UI (cut perceived latency).
- Larger, balanced evaluation set for statistically robust metrics.
- A dedicated retrieval-latency benchmark for large corpora.

## License

[MIT](LICENSE)
