"""Vector store build, persistence, and incremental updates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

import config
from utils.logger import get_logger

logger = get_logger(__name__)


def _load_manifest() -> dict[str, str]:
    if not config.INDEX_MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(config.INDEX_MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Corrupt index manifest; starting fresh.")
        return {}


def _save_manifest(manifest: dict[str, str]) -> None:
    config.ensure_directories()
    config.INDEX_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def _faiss_paths() -> tuple[Path, Path]:
    index_dir = config.VECTOR_DB_DIR / config.FAISS_INDEX_NAME
    return index_dir, index_dir / "index.faiss"


def _chroma_path() -> Path:
    return config.VECTOR_DB_DIR / "chroma"


def load_vector_store(embeddings: Embeddings) -> VectorStore | None:
    """Load a persisted vector store if one exists."""
    config.ensure_directories()

    if config.VECTOR_DB == "chroma":
        chroma_path = _chroma_path()
        if not chroma_path.exists():
            return None
        logger.info("Loading Chroma vector store from %s", chroma_path)
        return Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(chroma_path),
        )

    index_dir, index_file = _faiss_paths()
    if not index_file.exists():
        return None
    logger.info("Loading FAISS vector store from %s", index_dir)
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def _create_vector_store(documents: list[Document], embeddings: Embeddings) -> VectorStore:
    if config.VECTOR_DB == "chroma":
        chroma_path = _chroma_path()
        logger.info("Creating Chroma vector store at %s", chroma_path)
        store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=config.CHROMA_COLLECTION_NAME,
            persist_directory=str(chroma_path),
        )
        store.persist()
        return store

    index_dir, _ = _faiss_paths()
    logger.info("Creating FAISS vector store at %s", index_dir)
    store = FAISS.from_documents(documents, embeddings)
    store.save_local(str(index_dir))
    return store


def persist_vector_store(store: VectorStore) -> None:
    """Persist the current vector store to disk."""
    if config.VECTOR_DB == "chroma":
        store.persist()
        return

    index_dir, _ = _faiss_paths()
    store.save_local(str(index_dir))


def add_documents_incrementally(
    store: VectorStore | None,
    documents: list[Document],
    embeddings: Embeddings,
    file_hashes: dict[str, str],
) -> tuple[VectorStore, dict[str, str]]:
    """
    Add documents to the vector store without duplicating already-indexed files.

    Returns the updated store and manifest mapping file name -> content hash.
    """
    manifest = _load_manifest()
    new_files = {
        name: digest
        for name, digest in file_hashes.items()
        if manifest.get(name) != digest
    }

    if not new_files:
        logger.info("No new or changed documents to index.")
        if store is None:
            raise ValueError("No vector store exists and no new documents were provided.")
        return store, manifest

    docs_to_add = [
        doc
        for doc in documents
        if doc.metadata.get("source") in new_files
    ]

    if not docs_to_add:
        logger.info("Manifest changed but no matching chunks found.")
        if store is None:
            raise ValueError("No vector store exists and no chunks matched the manifest.")
        return store, manifest

    if store is None:
        store = _create_vector_store(docs_to_add, embeddings)
    else:
        if config.VECTOR_DB == "chroma":
            store.add_documents(docs_to_add)
        else:
            incremental = FAISS.from_documents(docs_to_add, embeddings)
            store.merge_from(incremental)
        persist_vector_store(store)

    for name, digest in new_files.items():
        manifest[name] = digest
    _save_manifest(manifest)
    logger.info("Indexed %s new/changed file(s), %s chunks.", len(new_files), len(docs_to_add))
    return store, manifest


def clear_vector_store() -> None:
    """Remove persisted vector data and manifest."""
    manifest = _load_manifest()
    manifest.clear()
    _save_manifest(manifest)

    index_dir, _ = _faiss_paths()
    if index_dir.exists():
        for path in index_dir.glob("*"):
            path.unlink(missing_ok=True)
        index_dir.rmdir()

    chroma_path = _chroma_path()
    if chroma_path.exists():
        for path in chroma_path.rglob("*"):
            if path.is_file():
                path.unlink()
        for path in sorted(chroma_path.rglob("*"), reverse=True):
            if path.is_dir():
                path.rmdir()
        chroma_path.rmdir()

    logger.info("Cleared vector store and manifest.")
