"""Embedding model factory."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

import config
from utils.logger import get_logger

logger = get_logger(__name__)


def get_embeddings() -> Embeddings:
    """Return an embedding model based on configuration."""
    provider = config.EMBEDDING_PROVIDER.lower()

    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai."
            )
        from langchain_openai import OpenAIEmbeddings

        logger.info("Using OpenAI embeddings model: %s", config.EMBEDDING_MODEL)
        return OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            api_key=config.OPENAI_API_KEY,
        )

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    logger.info("Using SentenceTransformers embeddings model: %s", config.EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
