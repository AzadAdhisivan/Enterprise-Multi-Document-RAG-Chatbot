"""Tests for semantic retrieval."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from utils.retriever import RetrievedChunk, format_context, retrieve
from utils.vector_store import add_documents_incrementally, clear_vector_store


@pytest.fixture(autouse=True)
def _clean_vector_store() -> None:
    clear_vector_store()
    yield
    clear_vector_store()


@pytest.fixture
def indexed_store(embeddings):
    documents = [
        Document(
            page_content="Employees receive 20 days of paid annual leave.",
            metadata={"source": "faq.txt", "page": 1, "chunk_id": "leave1"},
        ),
        Document(
            page_content="Customer satisfaction rose to 92% in Q1 2026.",
            metadata={"source": "report.txt", "page": 2, "chunk_id": "csat1"},
        ),
    ]
    store, _ = add_documents_incrementally(
        None,
        documents,
        embeddings,
        {"faq.txt": "hash1", "report.txt": "hash2"},
    )
    return store


def test_retrieve_returns_requested_top_k(indexed_store) -> None:
    chunks = retrieve(indexed_store, "annual leave days", top_k=2)
    assert len(chunks) == 2
    assert {chunk.source for chunk in chunks} == {"faq.txt", "report.txt"}


def test_format_context_includes_citation_fields() -> None:
    chunks = [
        RetrievedChunk(
            text="Customer satisfaction rose to 92% in Q1 2026.",
            source="report.txt",
            page=2,
            chunk_id="csat1",
            score=0.12,
            metadata={"source": "report.txt", "page": 2, "chunk_id": "csat1"},
        )
    ]
    context = format_context(chunks)
    assert "Source 1" in context
    assert "report.txt" in context
    assert "92%" in context
