"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
from langchain_community.embeddings import FakeEmbeddings


@pytest.fixture
def embeddings() -> FakeEmbeddings:
    """Deterministic embeddings for vector store and retriever tests."""
    return FakeEmbeddings(size=384)
