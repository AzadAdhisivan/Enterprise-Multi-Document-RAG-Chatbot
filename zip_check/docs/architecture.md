# Architecture

The Enterprise Multi-Document RAG Chatbot follows a modular ingestion-to-answer pipeline with session-scoped conversational memory.

## High-Level Flow

```mermaid
flowchart TD
    A[User uploads documents] --> B[Streamlit UI]
    B --> C[Document loaders]
    C --> D[Text cleaning]
    D --> E[Recursive chunker]
    E --> F[Embedding model]
    F --> G[Vector store FAISS/Chroma]
    H[User asks question] --> B
    B --> I[Conversation memory]
    I --> J[Query condensation optional]
    J --> K[Retriever Top-K / MMR]
    G --> K
    K --> L[RAG prompt builder]
    L --> M[LLM backend]
    M --> N[Grounded answer]
    K --> O[Citation panel]
    N --> B
    O --> B
    N --> I
```

## Components

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit UI, session state, orchestration |
| `config.py` | Central configuration and paths |
| `utils/loaders.py` | Parse PDF, DOCX, TXT, CSV, PPTX, XLSX |
| `utils/chunker.py` | Recursive splitting with metadata |
| `utils/embeddings.py` | Embedding provider factory |
| `utils/vector_store.py` | Build, persist, incrementally update index |
| `utils/retriever.py` | Semantic search and context formatting |
| `utils/llm.py` | Unified LLM client abstraction |
| `utils/prompts.py` | Grounded RAG and condensation prompts |
| `utils/memory.py` | In-session chat history |
| `utils/logger.py` | Rotating file + console logging |

## Conversational Memory Loop

1. User submits a follow-up question.
2. Prior turns are stored in session memory.
3. A condensation prompt may rewrite the follow-up into a standalone retrieval query.
4. Retrieved chunks and chat history are injected into the RAG prompt.
5. The assistant answer and citations are appended back to memory for subsequent turns.

## Persistence

- Uploaded files: `uploaded_files/`
- Vector index: `vector_db/`
- Index manifest (file hashes): `vector_db/index_manifest.json`
- Logs: `logs/rag_app.log`

## Default Runtime Profile

- Embeddings: SentenceTransformers (`all-MiniLM-L6-v2`)
- Vector DB: FAISS
- LLM: Ollama (`llama3.2`)

This profile keeps embedding generation local. LLM inference requires a running Ollama instance unless switched to a cloud provider.
