"""Hybrid retrieval: BM25 (keyword) + FAISS (semantic) via EnsembleRetriever."""
from __future__ import annotations

import logging

from langchain_community.retrievers import BM25Retriever

try:  # langchain 0.3.x
    from langchain.retrievers import EnsembleRetriever
except ImportError:  # langchain 1.x moved it
    from langchain_classic.retrievers import EnsembleRetriever

from .config import Settings
from .exceptions import RagError, RetrievalError
from .ingestion import get_embeddings, load_chunks, load_vector_store

logger = logging.getLogger(__name__)


def build_hybrid_retriever(settings: Settings) -> EnsembleRetriever:
    try:
        chunks = load_chunks(settings.chunks_path)
        embeddings = get_embeddings(settings)
        vector_store = load_vector_store(settings, embeddings)

        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = settings.top_k
        semantic = vector_store.as_retriever(search_kwargs={"k": settings.top_k})

        return EnsembleRetriever(
            retrievers=[bm25, semantic],
            weights=[settings.bm25_weight, settings.vector_weight],
        )
    except RagError:
        raise
    except Exception as exc:
        logger.exception("Could not build hybrid retriever")
        raise RetrievalError("Could not initialise retrieval. Rebuild the index.") from exc
