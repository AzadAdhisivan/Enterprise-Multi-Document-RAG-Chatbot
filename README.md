# Enterprise Multi-Document RAG Chatbot

A production-style Streamlit application for uploading multiple documents, indexing them into a vector store, and asking grounded questions with source citations.

## Features

- Multi-file upload: PDF, DOCX, TXT, CSV, PPTX, XLSX
- Recursive chunking with metadata (`source`, `page`, `chunk_id`)
- Local embeddings via SentenceTransformers (default) or OpenAI
- FAISS vector store (default) or ChromaDB
- Top-K retrieval with optional MMR
- Pluggable LLM backends: Ollama, OpenAI, Azure OpenAI
- Anti-hallucination prompting and citation panel
- Conversational memory within a Streamlit session
- Idempotent indexing via file content hashes

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example file and adjust as needed:

```bash
copy .env.example .env
```

Defaults use **FAISS + SentenceTransformers** for fully local embeddings. For answers, the default LLM provider is **Ollama**:

```bash
ollama pull llama3.2
```

Alternatively, set `LLM_PROVIDER=openai` and provide `OPENAI_API_KEY`.

### 4. Run the app

```bash
streamlit run app.py
```

### 5. Demo with sample documents

In the sidebar, click **Load Sample Documents**, then ask questions such as:

- "How many remote days are allowed?"
- "What was customer satisfaction in Q1 2026?"
- "How do I reset my password?"

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PROVIDER` | `sentence_transformers` | `sentence_transformers` or `openai` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model name |
| `VECTOR_DB` | `faiss` | `faiss` or `chroma` |
| `TOP_K` | `5` | Number of chunks retrieved |
| `USE_MMR` | `false` | Enable MMR retrieval |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, or `azure_openai` |
| `LLM_MODEL` | `llama3.2` | Model/deployment name |
| `OPENAI_API_KEY` | empty | Required for OpenAI provider |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |

See `.env.example` for the full list.

## Project Structure

```
├── app.py
├── config.py
├── requirements.txt
├── utils/
├── uploaded_files/
├── vector_db/
├── data/sample_docs/
├── tests/
└── docs/
```

## Running Tests

```bash
pytest tests/ -v
```

The vector store tests download/load the SentenceTransformers model on first run.

## Adding Your Own Documents

1. Upload files in the Streamlit sidebar.
2. Click **Process / Index Documents**.
3. Ask questions in the chat panel.
4. Expand **Sources** under each answer to inspect citations.

Re-uploading the same unchanged file will not duplicate chunks.

## Switching Providers

- **OpenAI LLM + embeddings:** set `LLM_PROVIDER=openai`, `EMBEDDING_PROVIDER=openai`, and `OPENAI_API_KEY`.
- **Azure OpenAI:** set `LLM_PROVIDER=azure_openai` and Azure-specific variables in `.env`.
- **ChromaDB:** set `VECTOR_DB=chroma`.

## Troubleshooting

- **Ollama connection errors:** ensure Ollama is running and the model is pulled.
- **First run is slow:** SentenceTransformers downloads model weights on first use.
- **Empty answers:** verify documents were indexed and indexed files appear in the sidebar.

## License

Internal/demo use.
