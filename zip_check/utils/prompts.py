"""Prompt templates for grounded RAG and query condensation."""

from __future__ import annotations

RAG_SYSTEM_INSTRUCTIONS = """You are an enterprise document assistant.
Answer the user's question using ONLY the retrieved context below.
Do not use outside knowledge.
If the answer is not contained in the context, respond exactly with:
"I don't know based on the provided documents."
When you answer, be concise and factual.
Reference the supporting sources inline using [Source N] markers that match the context blocks.
Do not invent citations or facts."""

RAG_PROMPT_TEMPLATE = """{system_instructions}

Conversation history:
{chat_history}

Retrieved context:
{context}

User question:
{question}

Instructions:
- Answer strictly from the retrieved context.
- Use [Source N] markers in the answer where appropriate.
- If the context does not contain enough information, say:
  "I don't know based on the provided documents."
"""

QUERY_CONDENSATION_TEMPLATE = """Given the conversation history and a follow-up question,
rewrite the follow-up into a standalone search query that preserves intent.

Conversation history:
{chat_history}

Follow-up question:
{question}

Standalone search query:"""


def build_rag_prompt(
    question: str,
    context: str,
    chat_history: str = "None",
) -> str:
    """Build the anti-hallucination RAG prompt."""
    return RAG_PROMPT_TEMPLATE.format(
        system_instructions=RAG_SYSTEM_INSTRUCTIONS,
        chat_history=chat_history or "None",
        context=context or "No context retrieved.",
        question=question,
    )


def build_query_condensation_prompt(question: str, chat_history: str) -> str:
    """Build a prompt to condense multi-turn questions for retrieval."""
    return QUERY_CONDENSATION_TEMPLATE.format(
        chat_history=chat_history or "None",
        question=question,
    )
