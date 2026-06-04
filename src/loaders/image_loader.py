"""Image ingestion via Tesseract OCR.

Extracts text from an image plus lightweight metadata (dimensions, format).
Also exposes `ocr_image` so the PDF scanned-page fallback and the video
frame-sampler can reuse the exact same OCR path.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from langchain_core.documents import Document

from src.errors import IngestError
from src.schema import make_document


def ocr_image(image, lang: str = "eng") -> str:
    """Run Tesseract and return stripped text.

    Accepts a file path (str/Path) or a PIL.Image. We always hand Tesseract a
    *file path*: some Tesseract builds make pytesseract's PIL-object code path
    fail (and pytesseract's own error decoder then crashes on binary stderr), so
    PIL images are written to a temp PNG first.
    """
    import pytesseract
    from PIL import Image

    try:
        if isinstance(image, (str, Path)):
            return (pytesseract.image_to_string(str(image), lang=lang) or "").strip()
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            image.save(tmp_path)
            return (pytesseract.image_to_string(tmp_path, lang=lang) or "").strip()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except pytesseract.TesseractNotFoundError as exc:  # pragma: no cover - env-specific
        raise IngestError(
            "Tesseract OCR engine not found. Install it with `brew install tesseract`."
        ) from exc


def load_image(file_path: str) -> list[Document]:
    """OCR a single image file into (at most) one Document."""
    from PIL import Image, UnidentifiedImageError

    path = Path(file_path)
    try:
        with Image.open(path) as img:
            width, height = img.size
            fmt = img.format or path.suffix.lstrip(".").upper()
            text = ocr_image(img)
    except (UnidentifiedImageError, OSError) as exc:
        raise IngestError(
            f"Could not open image {path.name}. It may be corrupt or an unsupported format."
        ) from exc

    if not text:
        # Not fatal: an image with no detectable text simply yields nothing.
        return []

    return [
        make_document(
            text,
            source_file=path.name,
            modality="image",
            ordinal=0,
            category="OCR",
            extra={"width": width, "height": height, "image_format": fmt},
        )
    ]
