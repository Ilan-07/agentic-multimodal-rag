"""One-time NLTK data download for `unstructured`'s PDF partitioning.

macOS Python builds often ship without system CA roots, which makes NLTK's
HTTPS download fail. We fall back to an unverified SSL context *only* for the
download, then restore the default. After the first successful run the data is
cached and the pipeline works fully offline.
"""

from __future__ import annotations

_REQUIRED = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]

_DONE = False


def ensure_nltk_data() -> None:
    """Download required NLTK resources once (idempotent, cached)."""
    global _DONE
    if _DONE:
        return

    import nltk

    missing = []
    for resource, pkg in _REQUIRED:
        try:
            nltk.data.find(resource)
        except LookupError:
            missing.append(pkg)

    if not missing:
        _DONE = True
        return

    import ssl

    original = getattr(ssl, "_create_default_https_context", None)
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        for pkg in missing:
            nltk.download(pkg, quiet=True)
    finally:
        if original is not None:
            ssl._create_default_https_context = original

    _DONE = True
