"""Tests for document loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils.loaders import compute_file_hash, load_document, load_txt


def test_load_txt_extracts_text() -> None:
    content = b"Hello world.\n\nSecond paragraph."
    segments = load_txt(content, "sample.txt")
    assert len(segments) == 1
    text, metadata = segments[0]
    assert "Hello world" in text
    assert metadata["source"] == "sample.txt"
    assert metadata["page"] == 1


def test_compute_file_hash_is_stable() -> None:
    data = b"same-content"
    assert compute_file_hash(data) == compute_file_hash(data)
    assert compute_file_hash(data) != compute_file_hash(b"different")


def test_load_document_from_sample_policy() -> None:
    sample_path = Path("data/sample_docs/company_policy.txt")
    if not sample_path.exists():
        pytest.skip("Sample policy file not available.")
    segments = load_document(sample_path.read_bytes(), sample_path.name)
    assert segments
    assert any("remote work" in text.lower() for text, _ in segments)


def test_unsupported_extension_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(b"data", "file.xyz")
