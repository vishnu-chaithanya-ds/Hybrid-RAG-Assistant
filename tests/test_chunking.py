import pytest
from langchain_core.documents import Document

from rag.exceptions import IngestionError
from rag.ingestion import fixed_chunking, load_pdf


def _pages():
    return [Document(page_content="x" * 2500, metadata={"page": 0, "source": "/tmp/a.pdf"})]


def test_chunks_respect_size_and_metadata():
    chunks = fixed_chunking(_pages(), 1000, 200)
    assert len(chunks) >= 3
    assert all(len(c.page_content) <= 1000 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0].metadata["page"] == 1
    assert chunks[0].metadata["source"] == "a.pdf"  # no full path leaked


def test_invalid_settings():
    with pytest.raises(IngestionError):
        fixed_chunking(_pages(), 100, 100)


def test_missing_pdf(tmp_path):
    with pytest.raises(IngestionError):
        load_pdf(tmp_path / "nope.pdf")
