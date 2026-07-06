"""Recursive text chunking with metadata enrichment."""

from __future__ import annotations

import hashlib
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from utils.logger import get_logger

logger = get_logger(__name__)


def _make_chunk_id(source: str, page: int | None, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}|{page}|{chunk_index}|{text[:120]}".encode()).hexdigest()
    return digest[:16]


def chunk_segments(segments: list[tuple[str, dict[str, Any]]]) -> list[Document]:
    """Split document segments into overlapping chunks with enriched metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: list[Document] = []
    chunk_counter = 0

    for text, metadata in segments:
        source = str(metadata.get("source", "unknown"))
        page = metadata.get("page")
        chunks = splitter.split_text(text)
        for local_index, chunk_text in enumerate(chunks):
            chunk_id = _make_chunk_id(source, page, chunk_counter, chunk_text)
            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source": source,
                        "page": page,
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_counter,
                        "local_chunk_index": local_index,
                    },
                )
            )
            chunk_counter += 1

    logger.info("Created %s chunks from %s segments", len(documents), len(segments))
    return documents
