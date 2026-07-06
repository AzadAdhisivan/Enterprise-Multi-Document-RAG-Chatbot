"""LLM backend factory with a unified generate interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_openai import AzureChatOpenAI, ChatOpenAI

import config
from utils.logger import get_logger

logger = get_logger(__name__)


class BaseLLMClient(ABC):
    """Unified chat LLM interface."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a response for the given prompt."""


class LangChainLLMClient(BaseLLMClient):
    """Adapter around a LangChain chat model."""

    def __init__(self, chat_model) -> None:
        self._chat_model = chat_model

    def generate(self, prompt: str) -> str:
        try:
            response = self._chat_model.invoke([HumanMessage(content=prompt)])
            content = response.content
            if isinstance(content, list):
                return "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return str(content)
        except Exception as exc:
            logger.exception("LLM generation failed: %s", exc)
            raise RuntimeError(f"LLM generation failed: {exc}") from exc


def get_llm_client() -> BaseLLMClient:
    """Return an LLM client based on configuration."""
    provider = config.LLM_PROVIDER.lower()

    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        logger.info("Using OpenAI LLM: %s", config.LLM_MODEL)
        model = ChatOpenAI(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            api_key=config.OPENAI_API_KEY,
        )
        return LangChainLLMClient(model)

    if provider == "azure_openai":
        if not all(
            [
                config.AZURE_OPENAI_API_KEY,
                config.AZURE_OPENAI_ENDPOINT,
                config.AZURE_OPENAI_DEPLOYMENT,
            ]
        ):
            raise ValueError(
                "AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and "
                "AZURE_OPENAI_DEPLOYMENT are required when LLM_PROVIDER=azure_openai."
            )
        logger.info("Using Azure OpenAI deployment: %s", config.AZURE_OPENAI_DEPLOYMENT)
        model = AzureChatOpenAI(
            azure_deployment=config.AZURE_OPENAI_DEPLOYMENT,
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
            temperature=config.LLM_TEMPERATURE,
        )
        return LangChainLLMClient(model)

    logger.info("Using Ollama LLM: %s at %s", config.LLM_MODEL, config.OLLAMA_BASE_URL)
    model = ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.LLM_TEMPERATURE,
    )
    return LangChainLLMClient(model)
