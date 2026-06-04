import sys
import types
from pathlib import Path

import pytest

from src.errors import IngestError
from src.loaders import pdf_loader


# ── pymupdf-backed table extraction ──────────────────────────────────────────────

class _FakeTable:
    def __init__(self, rows):
        self._rows = rows

    def extract(self):
        return self._rows


class _FakePage:
    def __init__(self, rows=None, text=""):
        self._rows = rows or []
        self._text = text

    def find_tables(self):
        return types.SimpleNamespace(tables=[_FakeTable(self._rows)] if self._rows else [])

    def get_text(self, *a, **k):
        return self._text

    def get_pixmap(self, dpi=200):
        return types.SimpleNamespace(tobytes=lambda fmt: b"\x89PNG fake")


class _FakeDoc:
    def __init__(self, pages):
        self._pages = pages

    def __iter__(self):
        return iter(self._pages)

    def close(self):
        pass


def _stub_pymupdf(monkeypatch, pages):
    monkeypatch.setitem(sys.modules, "pymupdf",
                        types.SimpleNamespace(open=lambda p: _FakeDoc(pages)))


def test_extract_tables_emits_markdown_and_rows(monkeypatch):
    rows = [["Item", "Price"], ["SR-7", "24500"], ["Monitor", "350"]]
    _stub_pymupdf(monkeypatch, [_FakePage(rows=rows)])
    out = pdf_loader._extract_tables(Path("x.pdf"), "x.pdf", 0)
    cats = [d.metadata["category"] for d in out]
    assert "Table" in cats
    assert cats.count("TableRow") == 2
    assert out[0].metadata["page"] == 1


def test_extract_tables_open_failure_returns_empty(monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf",
                        types.SimpleNamespace(open=lambda p: (_ for _ in ()).throw(OSError("bad"))))
    assert pdf_loader._extract_tables(Path("x.pdf"), "x.pdf", 0) == []


def test_ocr_scanned_pages(monkeypatch):
    _stub_pymupdf(monkeypatch, [_FakePage(text="")])  # empty text => scanned
    monkeypatch.setattr(pdf_loader, "ocr_image", lambda img: "scanned text content")
    # Stub PIL.Image.open used inside the fallback.
    monkeypatch.setitem(sys.modules, "PIL",
                        types.SimpleNamespace(Image=types.SimpleNamespace(open=lambda b: "IMG")))
    out = pdf_loader._ocr_scanned_pages(Path("x.pdf"), "x.pdf", 0)
    assert out and out[0].metadata["category"] == "OCR"


def test_load_pdf_full_path(monkeypatch, tmp_path):
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)

    def fake_partition_pdf(filename, strategy=None, infer_table_structure=None):
        meta = types.SimpleNamespace(page_number=1)
        return [types.SimpleNamespace(text="SR-7 payload is 85 kg.",
                                      category="NarrativeText", metadata=meta)]

    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf",
                        types.SimpleNamespace(partition_pdf=fake_partition_pdf))

    class FakeChunk:
        def __init__(self, text):
            self.text = text
            self.category = "CompositeElement"
            self.metadata = types.SimpleNamespace(page_number=1)

    monkeypatch.setitem(sys.modules, "unstructured.chunking.title",
                        types.SimpleNamespace(chunk_by_title=lambda els, **k: [FakeChunk(e.text) for e in els]))
    monkeypatch.setattr(pdf_loader, "_extract_tables", lambda p, n, o: [])

    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF-1.4 fake")
    docs = pdf_loader.load_pdf(str(f))
    assert any("SR-7" in d.page_content for d in docs)
    assert docs[0].metadata["modality"] == "pdf"


def test_load_pdf_partition_error(monkeypatch, tmp_path):
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)

    def boom(filename, strategy=None, infer_table_structure=None):
        raise RuntimeError("corrupt")

    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf",
                        types.SimpleNamespace(partition_pdf=boom))
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF fake")
    with pytest.raises(IngestError):
        pdf_loader.load_pdf(str(f))


def test_load_pdf_no_text_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)
    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf",
                        types.SimpleNamespace(partition_pdf=lambda **k: []))
    monkeypatch.setitem(sys.modules, "unstructured.chunking.title",
                        types.SimpleNamespace(chunk_by_title=lambda els, **k: []))
    monkeypatch.setattr(pdf_loader, "_extract_tables", lambda p, n, o: [])
    monkeypatch.setattr(pdf_loader, "_ocr_scanned_pages", lambda p, n, o: [])
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF empty")
    with pytest.raises(IngestError):
        pdf_loader.load_pdf(str(f))


# ── video / audio internals ───────────────────────────────────────────────────────

def test_extract_audio_success_and_failure(monkeypatch, tmp_path):
    from src.loaders import video_loader as V

    monkeypatch.setattr(V.shutil, "which", lambda n: "/usr/bin/ffmpeg")
    out = tmp_path / "a.wav"

    def ok(cmd, capture_output=True, text=True):
        out.write_bytes(b"RIFF")
        return types.SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(V.subprocess, "run", ok)
    V._extract_audio(Path("v.mp4"), out)
    assert out.exists()

    def fail(cmd, capture_output=True, text=True):
        return types.SimpleNamespace(returncode=1, stderr="ffmpeg error")
    monkeypatch.setattr(V.subprocess, "run", fail)
    with pytest.raises(IngestError):
        V._extract_audio(Path("v.mp4"), tmp_path / "missing.wav")


def test_sample_frame(monkeypatch, tmp_path):
    from src.loaders import video_loader as V

    out = tmp_path / "frame.png"

    def write_ok(cmd, capture_output=True, text=True):
        out.write_bytes(b"PNGDATA")
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(V.subprocess, "run", write_ok)
    assert V._sample_frame(Path("v.mp4"), 0.0, out) is True


def test_probe_duration_no_ffprobe(monkeypatch):
    from src.loaders import video_loader as V
    monkeypatch.setattr(V.shutil, "which", lambda n: None)
    assert V._probe_duration(Path("v.mp4")) == 0.0


def test_load_video_no_content_raises(monkeypatch, tmp_path):
    from src.loaders import video_loader as V

    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(V.shutil, "which", lambda n: f"/usr/bin/{n}")

    def audio_fails(v, w):
        raise IngestError("no audio")
    monkeypatch.setattr(V, "_extract_audio", audio_fails)
    monkeypatch.setattr(V, "_probe_duration", lambda v: 0.0)
    monkeypatch.setattr(V, "_sample_frame", lambda v, t, o: False)
    with pytest.raises(IngestError):
        V.load_video(str(f))


def test_audio_transcribe_error(monkeypatch, tmp_path):
    class FakeModel:
        def __init__(self, *a, **k): pass
        def transcribe(self, path, **k):
            raise RuntimeError("bad codec")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeModel))
    from src.loaders import audio_loader as A
    A.release_model()
    with pytest.raises(IngestError):
        A.transcribe(str(tmp_path / "a.wav"))


def test_audio_model_cached(monkeypatch):
    builds = []

    class FakeModel:
        def __init__(self, size, device=None, compute_type=None):
            builds.append(size)

    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeModel))
    from src.loaders import audio_loader as A
    A.release_model()
    A._get_model("base")
    A._get_model("base")
    assert builds == ["base"]  # built once, cached
