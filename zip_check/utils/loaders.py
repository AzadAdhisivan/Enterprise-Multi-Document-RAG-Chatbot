"""Document loaders for supported file formats."""

from __future__ import annotations

import hashlib
import re
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber
from docx import Document as DocxDocument
from pptx import Presentation

from utils.logger import get_logger

logger = get_logger(__name__)

DocumentSegment = tuple[str, dict[str, Any]]


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip noise from extracted text."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _base_metadata(source: str, page: int | None = None) -> dict[str, Any]:
    metadata: dict[str, Any] = {"source": source}
    if page is not None:
        metadata["page"] = page
    return metadata


def compute_file_hash(file_bytes: bytes) -> str:
    """Return SHA-256 hash for idempotent indexing."""
    return hashlib.sha256(file_bytes).hexdigest()


def load_pdf(file_bytes: bytes, source_name: str) -> list[DocumentSegment]:
    """Extract text from a PDF with page numbers."""
    segments: list[DocumentSegment] = []
    try:
        with pdfplumber.open(BytesIO(file_bytes)) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                cleaned = _clean_text(text)
                if cleaned:
                    segments.append(
                        (_clean_text(cleaned), _base_metadata(source_name, page_number))
                    )
    except Exception as exc:
        logger.exception("Failed to parse PDF %s: %s", source_name, exc)
        raise ValueError(f"Could not parse PDF '{source_name}': {exc}") from exc
    return segments


def load_docx(file_bytes: bytes, source_name: str) -> list[DocumentSegment]:
    """Extract text from a DOCX file."""
    try:
        document = DocxDocument(BytesIO(file_bytes))
        paragraphs = [_clean_text(p.text) for p in document.paragraphs if p.text.strip()]
        text = _clean_text("\n".join(paragraphs))
        if not text:
            return []
        return [(text, _base_metadata(source_name, 1))]
    except Exception as exc:
        logger.exception("Failed to parse DOCX %s: %s", source_name, exc)
        raise ValueError(f"Could not parse DOCX '{source_name}': {exc}") from exc


def load_txt(file_bytes: bytes, source_name: str) -> list[DocumentSegment]:
    """Extract text from a plain text file."""
    try:
        text = file_bytes.decode("utf-8", errors="replace")
        cleaned = _clean_text(text)
        if not cleaned:
            return []
        return [(cleaned, _base_metadata(source_name, 1))]
    except Exception as exc:
        logger.exception("Failed to parse TXT %s: %s", source_name, exc)
        raise ValueError(f"Could not parse TXT '{source_name}': {exc}") from exc


def load_csv(file_bytes: bytes, source_name: str) -> list[DocumentSegment]:
    """Extract row-oriented text from a CSV file."""
    try:
        dataframe = pd.read_csv(StringIO(file_bytes.decode("utf-8", errors="replace")))
        segments: list[DocumentSegment] = []
        for row_index, row in dataframe.iterrows():
            row_text = ", ".join(f"{col}: {row[col]}" for col in dataframe.columns)
            cleaned = _clean_text(row_text)
            if cleaned:
                segments.append(
                    (cleaned, _base_metadata(source_name, int(row_index) + 2))
                )
        return segments
    except Exception as exc:
        logger.exception("Failed to parse CSV %s: %s", source_name, exc)
        raise ValueError(f"Could not parse CSV '{source_name}': {exc}") from exc


def load_pptx(file_bytes: bytes, source_name: str) -> list[DocumentSegment]:
    """Extract text from a PowerPoint file."""
    try:
        presentation = Presentation(BytesIO(file_bytes))
        segments: list[DocumentSegment] = []
        for slide_number, slide in enumerate(presentation.slides, start=1):
            texts: list[str] = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    texts.append(shape.text.strip())
            cleaned = _clean_text("\n".join(texts))
            if cleaned:
                segments.append(
                    (cleaned, _base_metadata(source_name, slide_number))
                )
        return segments
    except Exception as exc:
        logger.exception("Failed to parse PPTX %s: %s", source_name, exc)
        raise ValueError(f"Could not parse PPTX '{source_name}': {exc}") from exc


def load_xlsx(file_bytes: bytes, source_name: str) -> list[DocumentSegment]:
    """Extract text from an Excel workbook."""
    try:
        workbook = pd.read_excel(BytesIO(file_bytes), sheet_name=None)
        segments: list[DocumentSegment] = []
        for sheet_index, (sheet_name, dataframe) in enumerate(workbook.items(), start=1):
            for row_index, row in dataframe.iterrows():
                row_text = ", ".join(
                    f"{col}: {row[col]}" for col in dataframe.columns if pd.notna(row[col])
                )
                cleaned = _clean_text(f"Sheet {sheet_name}: {row_text}")
                if cleaned:
                    segments.append(
                        (cleaned, _base_metadata(source_name, sheet_index * 1000 + int(row_index) + 1))
                    )
        return segments
    except Exception as exc:
        logger.exception("Failed to parse XLSX %s: %s", source_name, exc)
        raise ValueError(f"Could not parse XLSX '{source_name}': {exc}") from exc


LOADER_MAP = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".csv": load_csv,
    ".pptx": load_pptx,
    ".xlsx": load_xlsx,
}


def load_document(file_bytes: bytes, source_name: str) -> list[DocumentSegment]:
    """Load a document based on its file extension."""
    extension = Path(source_name).suffix.lower()
    loader = LOADER_MAP.get(extension)
    if loader is None:
        raise ValueError(
            f"Unsupported file type '{extension}'. Supported: {', '.join(sorted(LOADER_MAP))}"
        )
    logger.info("Loading document %s (%s)", source_name, extension)
    return loader(file_bytes, source_name)


def load_document_from_path(path: Path) -> list[DocumentSegment]:
    """Load a document from disk."""
    file_bytes = path.read_bytes()
    return load_document(file_bytes, path.name)
