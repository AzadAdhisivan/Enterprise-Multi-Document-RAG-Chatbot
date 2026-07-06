"""Conversation memory scoped to a Streamlit session."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    """Simple in-session conversation buffer."""

    messages: list[dict[str, str]] = field(default_factory=list)
    max_turns: int = 10

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})
        self._trim()

    def clear(self) -> None:
        self.messages.clear()

    def _trim(self) -> None:
        if len(self.messages) > self.max_turns * 2:
            self.messages = self.messages[-self.max_turns * 2 :]

    def as_text(self) -> str:
        if not self.messages:
            return "None"
        lines: list[str] = []
        for message in self.messages:
            role = message["role"].capitalize()
            lines.append(f"{role}: {message['content']}")
        return "\n".join(lines)

    def get_history_excluding_last_user(self) -> str:
        """Return history without the latest user message (used during answer generation)."""
        if len(self.messages) <= 1:
            return "None"
        prior = self.messages[:-1]
        if not prior:
            return "None"
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in prior]
        return "\n".join(lines)
