"""Tests for text chunking."""

from __future__ import annotations

from utils.chunker import chunk_segments


def test_chunk_segments_adds_metadata() -> None:
    segments = [
        ("A" * 600 + " important fact.", {"source": "doc.txt", "page": 2}),
        ("Short segment.", {"source": "doc.txt", "page": 3}),
    ]
    documents = chunk_segments(segments)
    assert documents
    for doc in documents:
        assert doc.metadata["source"] == "doc.txt"
        assert "chunk_id" in doc.metadata
        assert doc.page_content


def test_chunk_overlap_creates_multiple_chunks() -> None:
    long_text = "word " * 400
    segments = [(long_text, {"source": "long.txt", "page": 1})]
    documents = chunk_segments(segments)
    assert len(documents) > 1
