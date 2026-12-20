"""Ingestion pipeline: PDF -> fixed-size chunks -> embeddings -> FAISS index."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Callable, TypeVar

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

from .config import Settings, get_api_key, setup_logging
from .exceptions import IndexIntegrityError, IngestionError, RagError

logger = logging.getLogger(__name__)
T = TypeVar("T")

INDEX_FILES = ("index.faiss", "index.pkl", "chunks.json")


# ---------- loading ----------
def load_pdf(pdf_path: Path) -> list[Document]:
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise IngestionError(
            f"PDF not found at '{pdf_path}'. Place the report in the data/ folder."
        )
    if pdf_path.suffix.lower() != ".pdf":
        raise IngestionError("Only .pdf files are supported.")
    try:
        pages = PyPDFLoader(str(pdf_path)).load()
    except Exception as exc:  # pypdf raises many different errors
        logger.exception("PDF loading failed")
        raise IngestionError("Could not read the PDF. The file may be corrupted.") from exc

    pages = [p for p in pages if p.page_content and p.page_content.strip()]
    if not pages:
        raise IngestionError("The PDF has no extractable text (is it a scanned image?).")
    return pages


# ---------- fixed chunking ----------
def fixed_chunking(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Cut text into fixed windows of `chunk_size` characters with overlap."""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise IngestionError("Invalid chunk settings: need 0 <= overlap < chunk_size.")

    splitter = CharacterTextSplitter(
        separator="", chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(pages)

    clean: list[Document] = []
    for i, chunk in enumerate(chunks):
        if not chunk.page_content.strip():
            continue
        meta = chunk.metadata or {}
        clean.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    "chunk_id": len(clean),
                    "page": int(meta.get("page", 0)) + 1,  # 1-based for humans
                    "source": Path(str(meta.get("source", "report.pdf"))).name,
                },
            )
        )
    if not clean:
        raise IngestionError("Chunking produced no chunks.")
    return clean


# ---------- persistence of chunks (JSON, not pickle) ----------
def save_chunks(chunks: list[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [{"text": c.page_content, "metadata": c.metadata} for c in chunks]
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_chunks(path: Path) -> list[Document]:
    if not path.is_file():
        raise IndexIntegrityError("Chunks file not found. Build the index first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [Document(page_content=d["text"], metadata=d["metadata"]) for d in data]
    except (ValueError, KeyError, TypeError) as exc:
        raise IndexIntegrityError("chunks.json is corrupted. Rebuild the index.") from exc


# ---------- embeddings + FAISS ----------
def get_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, google_api_key=get_api_key()
    )


def _with_retry(func: Callable[..., T], *args, attempts: int = 4, base_delay: float = 5.0) -> T:
    """Retry transient failures (free-tier rate limits) with exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return func(*args)
        except Exception as exc:
            if attempt == attempts:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            logger.warning("Attempt %d failed (%s). Retrying in %.0fs", attempt, type(exc).__name__, delay)
            time.sleep(delay)
    raise RuntimeError("unreachable")


def _build_vector_store(chunks: list[Document], embeddings, settings: Settings) -> FAISS:
    size = settings.embed_batch_size
    batches = [chunks[i : i + size] for i in range(0, len(chunks), size)]
    store: FAISS | None = None
    for n, batch in enumerate(batches, start=1):
        logger.info("Embedding batch %d/%d", n, len(batches))
        if store is None:
            store = _with_retry(FAISS.from_documents, batch, embeddings)
        else:
            _with_retry(store.add_documents, batch)
        if n < len(batches):
            time.sleep(settings.embed_batch_pause)
    assert store is not None
    return store


# ---------- integrity manifest ----------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_manifest(settings: Settings, n_chunks: int) -> None:
    manifest = {
        "chunks": n_chunks,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": settings.embedding_model,
        "sha256": {name: _sha256(settings.index_dir / name) for name in INDEX_FILES},
    }
    settings.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def verify_index(settings: Settings) -> None:
    """FAISS stores a pickle file. Check hashes so we only load files we wrote."""
    if not settings.manifest_path.is_file():
        raise IndexIntegrityError("Index not found. Build it first (sidebar button or CLI).")
    try:
        manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
        expected = manifest["sha256"]
    except (ValueError, KeyError) as exc:
        raise IndexIntegrityError("Manifest is corrupted. Rebuild the index.") from exc
    for name in INDEX_FILES:
        file = settings.index_dir / name
        if not file.is_file() or _sha256(file) != expected.get(name):
            raise IndexIntegrityError(f"'{name}' is missing or was modified. Rebuild the index.")


def build_index(settings: Settings | None = None) -> int:
    """Run the full ingestion pipeline. Returns the number of chunks indexed."""
    settings = settings or Settings()
    try:
        pages = load_pdf(settings.pdf_path)
        chunks = fixed_chunking(pages, settings.chunk_size, settings.chunk_overlap)
        logger.info("Loaded %d pages -> %d chunks", len(pages), len(chunks))

        embeddings = get_embeddings(settings)
        store = _build_vector_store(chunks, embeddings, settings)

        settings.index_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(settings.index_dir), index_name="index")
        save_chunks(chunks, settings.chunks_path)
        _write_manifest(settings, len(chunks))
        return len(chunks)
    except RagError:
        raise
    except Exception as exc:
        logger.exception("Index build failed")
        raise IngestionError(
            "Index build failed (check API key, quota and model names). See logs for details."
        ) from exc


def load_vector_store(settings: Settings, embeddings) -> FAISS:
    verify_index(settings)
    try:
        # Safe here: hashes verified above, so the pickle is the one this app wrote.
        return FAISS.load_local(
            str(settings.index_dir), embeddings, index_name="index",
            allow_dangerous_deserialization=True,
        )
    except Exception as exc:
        logger.exception("Loading FAISS failed")
        raise IndexIntegrityError("Could not load the vector index. Rebuild it.") from exc


if __name__ == "__main__":
    setup_logging()
    try:
        print(f"Indexed {build_index()} chunks.")
    except RagError as err:
        raise SystemExit(f"Error: {err}")
