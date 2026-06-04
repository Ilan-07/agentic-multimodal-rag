from src.chunking import _recursive_split, chunk_documents


def test_atomic_categories_not_split(make_doc):
    big = "row " * 500
    doc = make_doc(big, category="Table")
    out = chunk_documents([doc], chunk_size=100)
    assert len(out) == 1
    assert out[0].page_content == big


def test_short_doc_passthrough(make_doc):
    doc = make_doc("short text", category="NarrativeText")
    out = chunk_documents([doc], chunk_size=100)
    assert len(out) == 1


def test_long_prose_is_split_with_unique_ids(make_doc):
    text = ". ".join(f"sentence number {i} here" for i in range(200))
    doc = make_doc(text, category="NarrativeText")
    out = chunk_documents([doc], chunk_size=120, chunk_overlap=20)
    assert len(out) > 1
    assert all(len(c.page_content) <= 200 for c in out)
    ids = [c.metadata["chunk_id"] for c in out]
    assert len(ids) == len(set(ids))  # ids unique


def test_recursive_split_hard_window():
    text = "x" * 1000  # no separators
    pieces = _recursive_split(text, size=100, overlap=0)
    assert all(len(p) <= 100 for p in pieces)
    assert "".join(pieces) == text
