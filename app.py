"""Streamlit entrypoint for the Enterprise Multi-Document RAG Chatbot."""

from __future__ import annotations

import traceback
from pathlib import Path

import streamlit as st
from langchain_core.documents import Document

import config
from utils.chunker import chunk_segments
from utils.embeddings import get_embeddings
from utils.llm import get_llm_client
from utils.loaders import compute_file_hash, load_document
from utils.logger import get_logger
from utils.memory import ConversationMemory
from utils.prompts import build_query_condensation_prompt, build_rag_prompt
from utils.retriever import format_context, retrieve
from utils.vector_store import (
    add_documents_incrementally,
    clear_vector_store,
    load_vector_store,
)

logger = get_logger(__name__)

st.set_page_config(
    page_title="Enterprise RAG Chatbot",
    page_icon="📚",
    layout="wide",
)

config.ensure_directories()


def _init_session_state() -> None:
    defaults = {
        "memory": ConversationMemory(),
        "vector_store": None,
        "indexed_files": [],
        "chat_messages": [],
        "embeddings": None,
        "indexing_errors": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _save_uploaded_files(uploaded_files) -> list[tuple[str, bytes, str]]:
    saved: list[tuple[str, bytes, str]] = []
    for uploaded in uploaded_files:
        extension = Path(uploaded.name).suffix.lower()
        if extension not in config.SUPPORTED_EXTENSIONS:
            st.warning(f"Skipping unsupported file: {uploaded.name}")
            continue
        file_bytes = uploaded.getvalue()
        destination = config.UPLOADED_FILES_DIR / uploaded.name
        destination.write_bytes(file_bytes)
        file_hash = compute_file_hash(file_bytes)
        saved.append((uploaded.name, file_bytes, file_hash))
    return saved


def _index_files(saved_files: list[tuple[str, bytes, str]]) -> tuple[int, list[str]]:
    if not saved_files:
        return 0, ["No valid files were uploaded."]

    errors: list[str] = []
    all_segments = []
    file_hashes: dict[str, str] = {}

    for name, file_bytes, file_hash in saved_files:
        try:
            segments = load_document(file_bytes, name)
            if not segments:
                errors.append(f"{name}: no extractable text found.")
                continue
            all_segments.extend(segments)
            file_hashes[name] = file_hash
        except Exception as exc:
            logger.exception("Failed to load %s", name)
            errors.append(f"{name}: {exc}")

    if not all_segments:
        return 0, errors or ["No text could be extracted from uploaded files."]

    documents: list[Document] = chunk_segments(all_segments)

    try:
        if st.session_state.embeddings is None:
            st.session_state.embeddings = get_embeddings()
        store = load_vector_store(st.session_state.embeddings)
        store, manifest = add_documents_incrementally(
            store,
            documents,
            st.session_state.embeddings,
            file_hashes,
        )
        st.session_state.vector_store = store
        st.session_state.indexed_files = sorted(manifest.keys())
        logger.info("Indexing complete for %s file(s).", len(file_hashes))
        return len(file_hashes), errors
    except Exception as exc:
        logger.exception("Indexing failed")
        errors.append(f"Indexing failed: {exc}")
        return 0, errors


def _condense_question(question: str, memory: ConversationMemory) -> str:
    history = memory.get_history_excluding_last_user()
    if history == "None":
        return question
    try:
        llm = get_llm_client()
        prompt = build_query_condensation_prompt(question, history)
        condensed = llm.generate(prompt).strip()
        return condensed or question
    except Exception as exc:
        logger.warning("Query condensation failed, using original question: %s", exc)
        return question


def _answer_question(question: str) -> tuple[str, list[dict], str | None]:
    store = st.session_state.vector_store
    if store is None:
        return (
            "Please upload and index documents before asking questions.",
            [],
            None,
        )

    memory: ConversationMemory = st.session_state.memory
    search_query = _condense_question(question, memory)

    try:
        chunks = retrieve(store, search_query)
        context = format_context(chunks)
        prompt = build_rag_prompt(
            question=question,
            context=context,
            chat_history=memory.get_history_excluding_last_user(),
        )
        llm = get_llm_client()
        answer = llm.generate(prompt)
        citations = [
            {
                "label": chunk.citation_label(),
                "text": chunk.text,
                "score": chunk.score,
            }
            for chunk in chunks
        ]
        return answer, citations, None
    except Exception as exc:
        logger.exception("Failed to answer question")
        return (
            "Sorry, I couldn't generate an answer due to an internal error.",
            [],
            str(exc),
        )


def _load_sample_docs() -> None:
    sample_paths = sorted(config.SAMPLE_DOCS_DIR.glob("*"))
    if not sample_paths:
        st.sidebar.warning("No sample documents found in data/sample_docs/.")
        return

    saved: list[tuple[str, bytes, str]] = []
    for path in sample_paths:
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS:
            file_bytes = path.read_bytes()
            destination = config.UPLOADED_FILES_DIR / path.name
            destination.write_bytes(file_bytes)
            saved.append((path.name, file_bytes, compute_file_hash(file_bytes)))

    indexed_count, errors = _index_files(saved)
    if indexed_count:
        st.sidebar.success(f"Indexed {indexed_count} sample document(s).")
    for error in errors:
        st.sidebar.error(error)


def main() -> None:
    _init_session_state()

    st.title("Enterprise Multi-Document RAG Chatbot")
    st.caption(
        "Upload documents, index them into a vector store, and ask grounded questions "
        "with source citations."
    )

    with st.sidebar:
        st.header("Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, TXT, CSV, PPTX, or XLSX files",
            type=[ext.lstrip(".") for ext in sorted(config.SUPPORTED_EXTENSIONS)],
            accept_multiple_files=True,
        )

        if st.button("Process / Index Documents", use_container_width=True):
            with st.spinner("Parsing, chunking, and indexing documents..."):
                saved = _save_uploaded_files(uploaded_files) if uploaded_files else []
                indexed_count, errors = _index_files(saved)
            if indexed_count:
                st.success(f"Indexed {indexed_count} file(s) successfully.")
            for error in errors:
                st.error(error)

        if st.button("Load Sample Documents", use_container_width=True):
            with st.spinner("Loading sample documents..."):
                _load_sample_docs()

        if st.button("Clear Index", use_container_width=True):
            clear_vector_store()
            st.session_state.vector_store = None
            st.session_state.indexed_files = []
            st.session_state.memory.clear()
            st.session_state.chat_messages = []
            st.success("Vector index and chat history cleared.")

        st.divider()
        st.header("Settings")
        st.text(f"Embedding: {config.EMBEDDING_PROVIDER} / {config.EMBEDDING_MODEL}")
        st.text(f"Vector DB: {config.VECTOR_DB.upper()}")
        st.text(f"LLM: {config.LLM_PROVIDER} / {config.LLM_MODEL}")
        st.text(f"Top-K: {config.TOP_K}")
        st.text(f"MMR: {'Enabled' if config.USE_MMR else 'Disabled'}")

        if st.session_state.indexed_files:
            st.divider()
            st.subheader("Indexed Files")
            for file_name in st.session_state.indexed_files:
                st.write(f"- {file_name}")

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("citations"):
                with st.expander("Sources"):
                    for citation in message["citations"]:
                        st.markdown(f"**{citation['label']}**")
                        if citation.get("score"):
                            st.caption(f"Similarity score: {citation['score']:.4f}")
                        st.write(citation["text"])

    user_input = st.chat_input("Ask a question about your documents...")
    if user_input:
        st.session_state.memory.add_user_message(user_input)
        st.session_state.chat_messages.append(
            {"role": "user", "content": user_input}
        )

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                answer, citations, error = _answer_question(user_input)
            st.markdown(answer)
            if error:
                st.error(f"Details: {error}")
            if citations:
                with st.expander("Sources"):
                    for citation in citations:
                        st.markdown(f"**{citation['label']}**")
                        if citation.get("score"):
                            st.caption(f"Similarity score: {citation['score']:.4f}")
                        st.write(citation["text"])

        st.session_state.memory.add_assistant_message(answer)
        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": answer,
                "citations": citations,
            }
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.exception("Unhandled application error")
        st.error(f"Application error: {exc}")
        st.code(traceback.format_exc())
