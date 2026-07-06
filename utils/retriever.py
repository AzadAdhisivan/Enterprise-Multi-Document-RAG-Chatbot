"""Semantic retrieval with optional MMR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

import config
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A retrieved chunk with score and citation metadata."""

    text: str
    source: str
    page: int | None
    chunk_id: str
    score: float
    metadata: dict[str, Any]

    def citation_label(self) -> str:
        page_label = f", page {self.page}" if self.page is not None else ""
        return f"{self.source}{page_label} (chunk {self.chunk_id})"


def _document_to_chunk(document: Document, score: float) -> RetrievedChunk:
    metadata = document.metadata or {}
    page = metadata.get("page")
    return RetrievedChunk(
        text=document.page_content,
        source=str(metadata.get("source", "unknown")),
        page=int(page) if page is not None else None,
        chunk_id=str(metadata.get("chunk_id", "unknown")),
        score=float(score),
        metadata=metadata,
    )


def retrieve(
    store: VectorStore,
    query: str,
    top_k: int | None = None,
    use_mmr: bool | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-K relevant chunks, optionally using MMR for diversity."""
    if store is None:
        raise ValueError("Vector store is not initialized. Index documents first.")

    k = top_k or config.TOP_K
    mmr_enabled = config.USE_MMR if use_mmr is None else use_mmr

    try:
        if mmr_enabled:
            logger.info("Retrieving with MMR for query: %s", query[:120])
            documents = store.max_marginal_relevance_search(
                query,
                k=k,
                fetch_k=config.MMR_FETCH_K,
                lambda_mult=config.MMR_LAMBDA,
            )
            chunks = [_document_to_chunk(doc, 0.0) for doc in documents]
        else:
            logger.info("Retrieving top-%s chunks for query: %s", k, query[:120])
            results = store.similarity_search_with_score(query, k=k)
            chunks = [_document_to_chunk(doc, score) for doc, score in results]
    except Exception as exc:
        logger.exception("Retrieval failed: %s", exc)
        raise RuntimeError(f"Retrieval failed: {exc}") from exc

    logger.info("Retrieved %s chunks.", len(chunks))
    return chunks


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks for inclusion in the RAG prompt."""
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        page_label = f", page {chunk.page}" if chunk.page is not None else ""
        blocks.append(
            f"[Source {index}] Document: {chunk.source}{page_label} | "
            f"Chunk ID: {chunk.chunk_id}\n{chunk.text}"
        )
    return "\n\n".join(blocks)
