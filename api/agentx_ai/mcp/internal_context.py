"""
Per-request context for internal tool handlers.

Internal tools registered in :mod:`internal_tools` execute as plain functions
without access to the calling agent. Some tools (``recall_user_history``,
``checkpoint``) need to know which user/channel/conversation invoked them. This
module exposes a :class:`contextvars.ContextVar` that the chat endpoint sets
before dispatching tools, and tool handlers read.

Using a :mod:`contextvars` ``ContextVar`` keeps the binding per-task even when
multiple chat streams run concurrently in the same process.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field


@dataclass(frozen=True)
class InternalToolContext:
    user_id: str
    channel: str | None = None
    agent_id: str | None = None
    conversation_id: str | None = None
    workspace_id: str | None = None  # active workspace for document-RAG tools
    # The end of the chat (`said`), what the user says in this turn last. What memory is asked to remember
    # or forget is read from it, and never from an agent's words. A specialist shares its chat's.
    chat: list[dict[str, str]] = field(default_factory=list)
    # What was done with memory for what the user says in this turn.
    done_with_memory: dict[str, object] = field(default_factory=dict)

    def hear(self, text: str) -> None:
        """Take in what the user says while the turn runs."""
        self.chat.append(said("user", text, now=True))
        self.done_with_memory.clear()


def said(role: str, text: str, *, now: bool = False) -> dict[str, str]:
    """A message as `InternalToolContext.chat` holds it. A long one keeps its beginning and its end."""
    half = 2000 if now else 700
    return {
        "role": role, "when": "now" if now else "earlier",
        "text": text if len(text) <= 2 * half else f"{text[:half]}\n[...]\n{text[-half:]}",
    }


_active: contextvars.ContextVar[InternalToolContext | None] = contextvars.ContextVar(
    "agentx_internal_tool_context",
    default=None,
)


def set_context(ctx: InternalToolContext | None) -> contextvars.Token:
    """Bind the active context. Returns a token to pass to :func:`reset_context`."""
    return _active.set(ctx)


def reset_context(token: contextvars.Token) -> None:
    """Restore the previous binding."""
    _active.reset(token)


def current_context() -> InternalToolContext | None:
    """Return the active context, or ``None`` when no chat is in flight."""
    return _active.get()
