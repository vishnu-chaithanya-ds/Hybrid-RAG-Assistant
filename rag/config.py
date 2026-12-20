"""Central configuration. Secrets are read from the environment only."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .exceptions import ConfigError

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    pdf_path: Path = BASE_DIR / "data" / "Invest Telangana Global Summit 2026 Report.pdf"
    index_dir: Path = BASE_DIR / "index_store"

    # Fixed-size chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Hybrid retrieval
    top_k: int = 4            # chunks fetched by each retriever
    final_k: int = 5          # chunks passed to the LLM after merging
    bm25_weight: float = 0.4
    vector_weight: float = 0.6

    # Models (override through environment if a name is retired)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    # Input safety
    max_question_length: int = 500

    # Free-tier friendly embedding batches
    embed_batch_size: int = 40
    embed_batch_pause: float = 3.0

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.json"

    @property
    def manifest_path(self) -> Path:
        return self.index_dir / "manifest.json"


def get_api_key() -> str:
    key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ConfigError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your Gemini key."
        )
    return key


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
