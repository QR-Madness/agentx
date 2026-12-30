"""What to ask memory before a turn (Memory-Roadmap "Active Memory Recall", Tier 2).

A message is often understood only with the turns before it: "What about her?". Searched as it
stands, it finds little. So when the message alone finds nothing convincing, a fast model restates
it as questions that stand alone, which is what chat-over-documents systems call condensing the
question, and memory is searched for those.

Plain functions and data, with no store and no provider: ``RecallLayer`` decides and calls.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

QUERY_CHARS = 2000  # of a long message, what memory is searched with
MAX_QUESTIONS = 3
NOTHING = "NONE"  # the model's word for a message that needs nothing from memory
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
    "conversation. Do not answer the message.\n"
    f"If the newest message needs nothing from the memory, write {NOTHING} and nothing else. That is so "
    "for thanks, a greeting, an agreement such as \"ok, go on\", and a request about the wording, "
    "length or form of what was just said. A question or a decision the user faces is never that."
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


def searched_as(message: str, limit: int = QUERY_CHARS) -> str:
    """What of a message memory is searched with: all of it, or its beginning and its end.

    A document pasted with a question is many thousand characters, and the question stands at one of
    its ends. Nothing reads the whole of it anyway: the cross-encoder reads its first 512 tokens, and
    a keyword search for all of its words finds nothing. The embedder on a processor, though, needs
    longer for it than its time limit allows, and then the turn has waited half a minute for no
    memory at all."""
    if len(message) <= limit:
        return message
    half = limit // 2
    return f"{message[:half]}\n[...]\n{message[-half:]}"


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def anchored_query(message: str, context: RecallContext) -> str:
    """The message after the two turns before it. Searching for it finds the names that memory
    uses for who and what the conversation is about."""
    before = [_clip(text, _ANCHOR_CHARS) for _, text in context.turns[-2:] if text.strip()]
    return "\n".join([*before, message.strip()])


def formulation_request(message: str, context: RecallContext, held: Iterable[str] = ()) -> str:
    """What the model reads beside ``SYSTEM_PROMPT``. ``held``: lines of the memory that a search
    with the last turns found, so that the model can call people and things by their names."""
    turns = "\n".join(f"{role}: {_clip(text, _TURN_CHARS)}" for role, text in context.turns if text.strip())
    lines = "\n".join(f"- {_clip(line, _ANCHOR_CHARS)}" for line in held if line.strip())
    memory = (
        "\n\nThe memory holds, among other things. These lines may be unrelated; they tell you names, "
        f"and none of them is a search:\n{lines}" if lines else ""
    )
    newest = searched_as(" ".join(message.split()), 2 * _TURN_CHARS)  # the question may stand at either end
    return f"Conversation:\n{turns}\n\nNewest message: {newest}{memory}\n\nSearches:"


def says_nothing(answer: str) -> bool:
    """Whether the model found that the message needs nothing from memory."""
    lines = answer.strip().splitlines()
    return bool(lines) and lines[0].strip(" .\"'*`").upper() == NOTHING


def _plain(line: str) -> str:
    return " ".join(line.lower().split()).strip(" .!?\"'")


def parse_questions(answer: str, limit: int = MAX_QUESTIONS, held: Iterable[str] = ()) -> list[str]:
    """The model's lines as searches: without list marks, without repeats, at most ``limit``.

    A line of ``held`` that comes back is no search: a small model sometimes copies what it was
    shown, and a copied line finds itself with the best of scores."""
    shown = {_plain(line) for line in held}
    questions: list[str] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*•").strip()
        head, dot, rest = line.partition(".")
        if dot and head.isdigit():  # "1. …"
            line = rest.strip()
        if line.lower().startswith(("line 1:", "line 2:", "line 3:", "search:", "searches:")):
            line = line.split(":", 1)[1].strip()
        line = line.strip("\"'")
        if says_nothing(line):  # "1. NONE"
            continue
        if len(line) < 3 or line.lower() in (q.lower() for q in questions) or _plain(line) in shown:
            continue
        questions.append(_clip(line, _QUESTION_CHARS))
        if len(questions) == limit:
            break
    return questions
