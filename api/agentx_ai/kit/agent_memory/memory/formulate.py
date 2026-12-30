"""What to ask memory before a turn (Memory-Roadmap "Active Memory Recall", Tier 2).

A message is often understood only with the turns before it: "What about her?". Searched as it
stands, it finds little. So when the message alone finds nothing convincing, the search is formed
from the conversation:

- with a fast model, the message is restated as questions that stand alone, which is what
  chat-over-documents systems call condensing the question;
- without one, it is searched together with the last turns.

Plain functions and data, with no store and no provider: ``RecallLayer`` decides and calls.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

MAX_QUESTIONS = 3
_TURN_CHARS = 400  # of each turn that the model reads
_ANCHOR_CHARS = 240  # of each turn that is searched with the message
_QUESTION_CHARS = 300

SYSTEM_PROMPT = (
    "You prepare searches of an assistant's long-term memory about its user. The memory holds what "
    "was learned in earlier conversations: who the people around the user are, what the user does, "
    "prefers, decided and plans. It knows nothing of the conversation you are shown.\n"
    "You are given the last turns of that conversation, the user's newest message, and sometimes a "
    "few lines the memory holds that may be meant. Write what to search the memory for: at most "
    f"{MAX_QUESTIONS} lines, one search per line, and nothing else.\n"
    "Line 1: the newest message, written so that it is understood without the conversation. "
    "Replace words such as \"she\", \"it\", \"this\", \"there\" or \"the other one\" by what they "
    "stand for. Where the memory's lines name who or what is meant, use that name together with "
    "what it is to the user: \"Dana, the user's neighbor\". If the message is understood alone "
    "already, repeat it.\n"
    "More lines only if they help: what the memory may hold that one has to know to answer well, "
    "such as the user's goals, earlier decisions, constraints, preferences, or what else is planned "
    "for the same time.\n"
    "Call the user \"the user\". Ask for what the memory can hold, not for what happened in this "
    "conversation. Do not answer the message."
)


@dataclass(frozen=True)
class RecallContext:
    """What the conversation was about when the message came: its last turns, oldest first, each
    as (role, text). The message itself is not among them."""

    turns: tuple[tuple[str, str], ...] = ()

    def __bool__(self) -> bool:
        return any(text.strip() for _, text in self.turns)

    @classmethod
    def from_messages(cls, messages: Iterable[Any], last: int = 4) -> RecallContext:
        """From a session's messages before the newest one. Only what the user and the agent said
        in words counts: tool calls and results are no part of what "it" can stand for."""
        said: list[tuple[str, str]] = []
        for message in messages:
            role = getattr(getattr(message, "role", None), "value", getattr(message, "role", None))
            text = getattr(message, "content", None)
            if role in ("user", "assistant") and isinstance(text, str) and text.strip():
                said.append((role, text.strip()))
        return cls(turns=tuple(said[-last:]))


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def anchored_query(message: str, context: RecallContext) -> str:
    """The message after the two turns before it: what is searched when no model restates it."""
    before = [_clip(text, _ANCHOR_CHARS) for _, text in context.turns[-2:] if text.strip()]
    return "\n".join([*before, message.strip()])


def formulation_request(message: str, context: RecallContext, held: Iterable[str] = ()) -> str:
    """What the model reads beside ``SYSTEM_PROMPT``. ``held``: lines of the memory that a search
    with the last turns found, so that the model can call people and things by their names."""
    turns = "\n".join(f"{role}: {_clip(text, _TURN_CHARS)}" for role, text in context.turns if text.strip())
    lines = "\n".join(f"- {_clip(line, _ANCHOR_CHARS)}" for line in held if line.strip())
    memory = f"\n\nThe memory holds, among other things (it may be unrelated):\n{lines}" if lines else ""
    return f"Conversation:\n{turns}\n\nNewest message: {_clip(message, _TURN_CHARS)}{memory}\n\nSearches:"


def parse_questions(answer: str, limit: int = MAX_QUESTIONS) -> list[str]:
    """The model's lines as searches: without list marks, without repeats, at most ``limit``."""
    questions: list[str] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*•").strip()
        head, dot, rest = line.partition(".")
        if dot and head.isdigit():  # "1. …"
            line = rest.strip()
        if line.lower().startswith(("line 1:", "line 2:", "line 3:", "search:", "searches:")):
            line = line.split(":", 1)[1].strip()
        line = line.strip("\"'")
        if len(line) < 3 or line.lower() in (q.lower() for q in questions):
            continue
        questions.append(_clip(line, _QUESTION_CHARS))
        if len(questions) == limit:
            break
    return questions
