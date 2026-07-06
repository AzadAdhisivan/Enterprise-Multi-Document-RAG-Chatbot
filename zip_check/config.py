"""Central configuration for the Enterprise RAG Chatbot."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOADED_FILES_DIR = BASE_DIR / "uploaded_files"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
DATA_DIR = BASE_DIR / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_docs"
LOG_DIR = BASE_DIR / "logs"
INDEX_MANIFEST_PATH = VECTOR_DB_DIR / "index_manifest.json"

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Embeddings
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "sentence_transformers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Vector database
VECTOR_DB = os.getenv("VECTOR_DB", "faiss").lower()
FAISS_INDEX_NAME = os.getenv("FAISS_INDEX_NAME", "faiss_index")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "enterprise_rag")

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))
USE_MMR = os.getenv("USE_MMR", "false").lower() in {"1", "true", "yes"}
MMR_FETCH_K = int(os.getenv("MMR_FETCH_K", "20"))
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.5"))

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = LOG_DIR / "rag_app.log"

# Supported upload extensions
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".pptx", ".xlsx"}


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (
        UPLOADED_FILES_DIR,
        VECTOR_DB_DIR,
        DATA_DIR,
        SAMPLE_DOCS_DIR,
        LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
