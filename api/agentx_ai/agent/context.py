"""
Context management for agent conversations: the digest of the turns that have left
the window. What goes into a turn's prompt is decided in ``context_ledger``.
"""

import logging
from dataclasses import dataclass

from ..providers.base import Message, MessageRole
from ..providers.registry import get_registry

logger = logging.getLogger(__name__)


@dataclass
class ContextConfig:
    """Configuration for context management: the model and the size of a digest."""
    summary_model: str = "anthropic:claude-haiku-4-5-20251001"
    # Output budget for one compaction pass. The digest is re-summarized in place
    # each pass, so this bounds the digest's steady-state size (not its coverage).
    summary_max_tokens: int = 800


class ContextManager:
    """Writes the digest of a conversation's older turns, for ``SessionManager``."""

    def __init__(self, config: ContextConfig):
        self.config = config
        self._registry = None

    @property
    def registry(self):
        """Lazy-load the provider registry."""
        if self._registry is None:
            self._registry = get_registry()
        return self._registry

    async def _summarize_messages(self, messages: list[Message]) -> str:
        """Fold messages into a rolling compaction digest (one LLM call).

        Serves both compaction targets — the conversation-state ``digest`` and the
        legacy prose rolling summary; the caller rolls the prior digest/summary in
        as a leading SYSTEM message. The instruction lives in
        ``system_prompts.yaml`` (``compression.compaction_digest``) — recall-first,
        per INV-CTX-1: this digest is the only surviving view of the aged-out turns.
        """
        if not messages:
            return ""

        try:
            provider, model_id, _ = self.registry.resolve_with_fallback(
                self.config.summary_model
            )

            # Build conversation text
            conversation = []
            for msg in messages:
                role_name = msg.role.value.capitalize()
                conversation.append(f"{role_name}: {msg.content}")

            conversation_text = "\n\n".join(conversation)

            try:
                from ..prompts.loader import get_prompt_loader
                digest_prompt = get_prompt_loader().get("compression.compaction_digest")
            except Exception:  # pragma: no cover — YAML missing/corrupt
                digest_prompt = (
                    "Summarize the following conversation concisely, preserving key "
                    "information and context needed for future responses."
                )

            summary_messages = [
                Message(role=MessageRole.SYSTEM, content=digest_prompt),
                Message(
                    role=MessageRole.USER,
                    content=conversation_text
                ),
            ]
            
            result = await provider.complete(
                summary_messages,
                model_id,
                temperature=0.3,
                max_tokens=self.config.summary_max_tokens,
            )
            
            return result.content
            
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            # Fall back to truncation
            return "Previous conversation context (details truncated)"
