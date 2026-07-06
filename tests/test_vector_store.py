"""Tests for vector store persistence and incremental indexing."""

from __future__ import annotations

import json

import pytest
from langchain_core.documents import Document

import config
from utils.vector_store import (
    add_documents_incrementally,
    clear_vector_store,
    load_vector_store,
)


@pytest.fixture(autouse=True)
def _clean_vector_store() -> None:
    clear_vector_store()
    yield
    clear_vector_store()


def test_create_and_load_faiss_store(embeddings) -> None:
    documents = [
        Document(
            page_content="Remote work is allowed up to three days per week.",
            metadata={"source": "policy.txt", "page": 1, "chunk_id": "abc123"},
        )
    ]
    store, manifest = add_documents_incrementally(
        None,
        documents,
        embeddings,
        {"policy.txt": "hash-1"},
    )
    assert manifest["policy.txt"] == "hash-1"

    reloaded = load_vector_store(embeddings)
    assert reloaded is not None
    results = reloaded.similarity_search("remote work days", k=1)
    assert results
    assert "three days" in results[0].page_content.lower()


def test_idempotent_indexing_skips_duplicate_files(embeddings) -> None:
    documents = [
        Document(
            page_content="Annual leave is 20 days.",
            metadata={"source": "faq.txt", "page": 1, "chunk_id": "faq1"},
        )
    ]
    store, manifest = add_documents_incrementally(
        None,
        documents,
        embeddings,
        {"faq.txt": "hash-faq"},
    )
    store2, manifest2 = add_documents_incrementally(
        store,
        documents,
        embeddings,
        {"faq.txt": "hash-faq"},
    )
    assert manifest2 == manifest
    assert store2 is store
    assert json.loads(config.INDEX_MANIFEST_PATH.read_text(encoding="utf-8")) == manifest
