# Design Document

## Goals

Build a modular, demo-ready enterprise RAG chatbot that:

- Grounds answers in uploaded documents only
- Shows transparent source citations
- Supports multiple file formats and incremental indexing
- Runs locally for embeddings with configurable cloud/local LLM backends

## Key Design Decisions

### FAISS vs ChromaDB

**Choice:** FAISS as default, Chroma as optional swap.

**Rationale:**
- FAISS is lightweight, fast for in-memory similarity search, and easy to persist locally with LangChain.
- Chroma adds collection management and metadata filtering but introduces a heavier dependency stack.

**Tradeoff:** FAISS incremental updates use `merge_from`, which is simple but can grow index size over time without compaction.

### Chunking Strategy

**Choice:** `RecursiveCharacterTextSplitter` with 1000-character chunks and 200-character overlap.

**Rationale:**
- Preserves paragraph boundaries better than fixed windows.
- Overlap reduces boundary clipping for facts spanning chunk edges.

**Tradeoff:** Character-based sizing is approximate rather than token-exact for all LLM contexts.

### Embeddings

**Choice:** SentenceTransformers (`all-MiniLM-L6-v2`) by default.

**Rationale:**
- No API key required
- Good latency for demos and tests
- Strong baseline semantic retrieval quality

**Tradeoff:** Lower accuracy than larger embedding models or OpenAI embeddings on complex enterprise corpora.

### LLM Backend Abstraction

**Choice:** Factory returning a unified `.generate(prompt)` client for Ollama, OpenAI, and Azure OpenAI.

**Rationale:**
- Keeps `app.py` provider-agnostic
- Makes local/cloud switching an environment-variable change

**Tradeoff:** Ollama must be installed separately; the app does not bundle a local generative model.

### Idempotent Indexing

**Choice:** SHA-256 file hash manifest stored in `vector_db/index_manifest.json`.

**Rationale:**
- Re-uploading unchanged files avoids duplicate chunks
- Changed files are re-indexed by filename/hash comparison

**Tradeoff:** Renaming a file treats it as a new document. Deleted-file chunk cleanup is not implemented.

### Anti-Hallucination Prompting

**Choice:** Strict system instructions requiring context-only answers and an explicit fallback sentence.

**Rationale:**
- Reduces unsupported claims in enterprise Q&A settings
- Makes abstention behavior predictable for evaluators

**Tradeoff:** Prompting alone does not guarantee zero hallucinations; retrieval quality and LLM behavior still matter.

## Assumptions

1. Users run the app in a trusted environment with local disk access.
2. Uploaded documents are UTF-8 compatible or safely decodable for text formats.
3. PDFs contain extractable text rather than scanned images only.
4. Ollama is available when `LLM_PROVIDER=ollama`.
5. Streamlit session state is sufficient for conversational memory (no cross-session persistence).

## Known Limitations

1. No OCR for image-only PDFs.
2. No deletion of stale chunks when files are removed from the index.
3. Query condensation depends on the configured LLM and may fail silently to the original question.
4. MMR scores are not surfaced when MMR mode is enabled.
5. Large uploads may increase memory usage because FAISS indexes are loaded locally.
6. Cloud LLM and embedding providers require valid credentials and network access.

## Future Improvements

- OCR pipeline for scanned PDFs
- File removal / index compaction
- Token-based chunk sizing aligned to LLM context windows
- Persistent chat history per user
- Evaluation harness for retrieval precision and answer grounding
