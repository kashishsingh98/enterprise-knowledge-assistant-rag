"""Conversation memory: a windowed list of (original question, final answer) turns, bound to one index.

Only the user's ORIGINAL question and the final answer are stored (not the rewritten query), so follow-ups are
always resolved against what the user actually said. Rebuilding the index changes `index_id`, which clears the
memory so old answers can never be mixed with new documents.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_CITATIONS = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


@dataclass(frozen=True)
class Turn:
    user: str
    assistant: str


class ConversationMemory:
    def __init__(self, window_turns: int = 6, index_id: str | None = None, max_answer_chars: int = 500) -> None:
        self.window_turns = window_turns
        self.max_answer_chars = max_answer_chars
        self.index_id = index_id
        self._turns: list[Turn] = []

    def bind(self, index_id: str) -> None:
        """Attach to an index; switching to a different one resets the conversation."""
        if self.index_id is not None and index_id != self.index_id:
            self._turns.clear()
        self.index_id = index_id

    def add(self, user: str, assistant: str) -> None:
        self._turns.append(Turn(user, assistant))
        del self._turns[: -self.window_turns]

    def reset(self) -> None:
        self._turns.clear()

    @property
    def turns(self) -> list[Turn]:
        return list(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    def format_history(self) -> str:
        """Text for the condense prompt. Citation numbers are removed (they referred to an old context) and long
        answers are truncated."""
        lines = []
        for t in self._turns:
            ans = _CITATIONS.sub("", t.assistant).strip()
            if len(ans) > self.max_answer_chars:
                ans = ans[: self.max_answer_chars].rsplit(" ", 1)[0] + "..."
            lines.append(f"User: {t.user}\nAssistant: {ans}")
        return "\n\n".join(lines)
