"""
Abstract base classes for model providers.
"""

import base64
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from collections.abc import AsyncIterator

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def log_llm_request(provider_name: str, request_params: dict[str, Any]) -> None:
    """Log an LLM request via the logging_kit cards.

    Verbosity is governed by ``AGENTX_LLM_LOG_LEVEL`` (off|summary|full); the
    legacy ``DEBUG_LOG_LLM_REQUESTS`` switch still maps to ``full``.

    The console only ever sees the compact one-line **summary** (logged at INFO,
    so it shows inline in the API console). When the level is ``full`` the entire
    redacted payload rides the ``llm_detail`` record extra — captured by the ring
    buffer (the in-app Log panel) and the on-disk archive, but **never rendered on
    the console**, so a single request can't wipe the scrollback. Best-effort —
    never let logging break a request.
    """
    try:
        from agentx_ai.logging_kit.llm_cards import render_llm_log

        rendered = render_llm_log(provider_name, request_params)
        if not rendered:
            return
        summary, detail = rendered
        if detail:
            logger.info(summary, extra={"llm_detail": detail})
        else:
            logger.info(summary)
    except Exception:  # noqa: BLE001
        pass


# Reasoning-suppression knob for small-budget utility completions (titles,
# classifiers, HyDE, self-query). Reasoning-enabled routes burn the whole
# max_tokens budget on hidden thinking and return EMPTY content (observed:
# gemini-flash-latest alias drifting onto a thinking model broke auto-titling
# at max_tokens=24). Pass as `extra_body=NO_REASONING`: OpenAI-style providers
# (openrouter/openai/vercel) forward it into the request (OpenRouter's unified
# `reasoning` param); anthropic/lmstudio drop unmerged kwargs — safe everywhere.
NO_REASONING: dict[str, Any] = {"reasoning": {"enabled": False}}


class MessageRole(str, Enum):
    """Role of a message in a conversation."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class MediaRef(BaseModel):
    """A reference to a media blob attached to a user message (image/audio input).

    Points at an already-uploaded blob in the workspace store (typically the
    personal ``ws_home`` workspace) rather than carrying bytes — the actual
    base64 is materialized lazily at provider-conversion time
    (:func:`resolve_media_data`). The same shape rides the chat wire request and
    the persisted user-turn ``metadata.images`` / ``metadata.audio``.

    ``transcript`` (audio only) caches an STT fallback result on the persisted
    ref so reloads/regenerations never re-transcribe (or re-bill).
    """
    workspace_id: str
    doc_id: str
    media_type: str  # e.g. "image/png" | "audio/wav" | "audio/mpeg"
    transcript: str | None = None


# Back-compat alias — the vision path predates the multi-modal generalization.
ImageRef = MediaRef


class Message(BaseModel):
    """A message in a conversation."""
    role: MessageRole
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    # Vision input: images attached to a user message. Default None → every
    # existing Message(...) construction is unaffected. Materialized to base64
    # blocks only by the provider converters when the model accepts vision.
    images: list[MediaRef] | None = None
    # Audio input: clips attached to a user message. Same lazy-ref pattern —
    # converted to `input_audio` blocks only when the model accepts audio
    # (a non-capable model gets the STT-transcript fallback upstream instead).
    audio: list[MediaRef] | None = None
    # Of a tool's result, for the chat and never for a model: whether the tool failed,
    # and its whole output when `content` is a summary of it.
    failed: bool = False
    full_output: str | None = Field(default=None, exclude=True, repr=False)


class ToolCall(BaseModel):
    """A tool call requested by the model."""
    id: str
    name: str
    arguments: dict[str, Any]


def accumulate_tool_call_delta(
    pending_calls: dict[int, dict[str, Any]],
    tc_delta: dict[str, Any],
) -> None:
    """
    Accumulate a streaming tool call delta fragment.

    Tool calls arrive incrementally across multiple chunks. This helper
    accumulates the fragments into complete tool calls.

    Args:
        pending_calls: Dict mapping tool index to accumulated call data
        tc_delta: Delta fragment from a streaming chunk
    """
    idx = tc_delta.get("index", 0)
    if idx not in pending_calls:
        pending_calls[idx] = {"id": "", "name": "", "arguments": ""}

    entry = pending_calls[idx]
    if tc_delta.get("id"):
        entry["id"] = tc_delta["id"]

    func = tc_delta.get("function", {})
    if func.get("name"):
        entry["name"] = func["name"]
    if func.get("arguments"):
        entry["arguments"] += func["arguments"]


def process_reasoning_delta(
    reasoning: str,
    content: str,
    in_reasoning: bool,
) -> tuple[str, bool]:
    """
    Merge a streaming delta's reasoning and content fields into one output string.

    Reasoning models emit thinking in a separate delta field (`reasoning` on
    OpenRouter, `reasoning_content` on OpenAI-compatible servers). This wraps it
    in <think> tags — the shared convention the client renders as a live
    ThinkingBubble and the output parser strips before persistence. Without
    this, reasoning tokens burn the output budget invisibly.

    Args:
        reasoning: reasoning text from the delta ("" when absent)
        content: visible content from the delta ("" when absent)
        in_reasoning: whether we're currently inside a <think> block

    Returns:
        (output_string, new_in_reasoning_state)
    """
    output = ""

    if reasoning:
        if not in_reasoning:
            output = f"<think>{reasoning}"
            in_reasoning = True
        else:
            output = reasoning

    if content:
        if in_reasoning:
            output += f"</think>{content}"
            in_reasoning = False
        else:
            output += content

    return output, in_reasoning


# Think tags a vendor spells its own way, and the shared spelling each becomes.
# Everything after the providers (the client's ThinkingBubble, the output parser,
# the tool loop's guards) knows the shared spelling only: a new vendor spelling
# is one entry here and nothing downstream. Keys are lower case.
VENDOR_THINK_TAGS: dict[str, str] = {
    "<mm:think>": "<think>",
    "</mm:think>": "</think>",
}

_VENDOR_TAGS = tuple(VENDOR_THINK_TAGS)
# Closing tags that are dropped when they open the content (see ThinkTagNormalizer).
_LEADING_CLOSERS = ("</think>", "</thinking>") + tuple(
    tag for tag in _VENDOR_TAGS if tag.startswith("</")
)
_TAGS_AT_START = _VENDOR_TAGS + ("</think>", "</thinking>")


class ThinkTagNormalizer:
    """
    Brings the think tags in one answer's content to the shared spelling.

    Two rules:
    - a vendor's tag (``VENDOR_THINK_TAGS``) becomes the shared one, wherever it stands;
    - a closing tag before any other text is dropped: it closes a block whose
      opening never reached the content (the provider sent the reasoning in its
      own field, or kept it), so nothing of it belongs to the answer.

    Fed a stream's content piece by piece. A tag cut by a chunk boundary is held
    until it is whole, so the pieces join to exactly what the whole text gives
    (``normalize_think_tags``). Text that holds no such tag passes unchanged.
    """

    def __init__(self) -> None:
        self._held = ""
        self._at_start = True

    def feed(self, text: str) -> str:
        """The text to pass on for one more piece of content."""
        if not text:
            return ""
        pending = self._held + text
        self._held = ""
        out: list[str] = []
        pos = 0
        while True:
            lt = pending.find("<", pos)
            if lt == -1:
                self._emit(out, pending[pos:])
                break
            self._emit(out, pending[pos:lt])
            rest = pending[lt:]
            tag = self._tag_at(rest)
            if tag is not None:
                pos = lt + len(tag)
                if not (self._at_start and tag in _LEADING_CLOSERS):
                    self._emit(out, VENDOR_THINK_TAGS.get(tag, tag))
                continue
            if self._may_become_tag(rest):
                self._held = rest
                break
            self._emit(out, "<")
            pos = lt + 1
        return "".join(out)

    def flush(self) -> str:
        """What is still held when the content ends: text that looked like the
        start of a tag and never became one."""
        held, self._held = self._held, ""
        return held

    def _tags(self) -> tuple[str, ...]:
        return _TAGS_AT_START if self._at_start else _VENDOR_TAGS

    def _tag_at(self, rest: str) -> str | None:
        for tag in self._tags():
            if rest[:len(tag)].lower() == tag:
                return tag
        return None

    def _may_become_tag(self, rest: str) -> bool:
        low = rest.lower()
        return any(len(low) < len(tag) and tag.startswith(low) for tag in self._tags())

    def _emit(self, out: list[str], text: str) -> None:
        if not text:
            return
        out.append(text)
        if self._at_start and text.strip():
            self._at_start = False


def normalize_think_tags(text: str) -> str:
    """``ThinkTagNormalizer`` for an answer that arrives whole (``complete``)."""
    tags = ThinkTagNormalizer()
    return tags.feed(text) + tags.flush()


class ReasoningStream:
    """
    One streamed answer's reasoning, in the shared ``<think>`` form.

    What the stream loop of every OpenAI-dialect provider keeps between deltas:
    whether a ``<think>`` block is open around the reasoning field
    (``process_reasoning_delta``), and the content's own think tags
    (``ThinkTagNormalizer``). A provider never passes a model's content on
    without it.
    """

    def __init__(self) -> None:
        self._in_reasoning = False
        self._tags = ThinkTagNormalizer()

    def delta(self, reasoning: str | None, content: str | None) -> str:
        """The text to emit for one delta's reasoning and content fields (either
        may be missing: a local server sends ``null`` for a field it leaves out)."""
        output, self._in_reasoning = process_reasoning_delta(
            reasoning or "", self._tags.feed(content or ""), self._in_reasoning
        )
        return output

    def finish(self) -> str:
        """The text to emit when the stream ends: content that was held as a
        possible tag, and the close of a reasoning block still open. Empty when
        there is neither, and on every later call."""
        output, self._in_reasoning = process_reasoning_delta(
            "", self._tags.flush(), self._in_reasoning
        )
        if self._in_reasoning:
            output += "</think>"
            self._in_reasoning = False
        return output


def finalize_tool_calls(pending_calls: dict[int, dict[str, Any]]) -> list[ToolCall]:
    """
    Convert accumulated tool call fragments to ToolCall objects.

    Args:
        pending_calls: Dict of accumulated tool call data

    Returns:
        List of complete ToolCall objects
    """
    completed = []
    for tc_data in pending_calls.values():
        try:
            args = json.loads(tc_data["arguments"]) if tc_data["arguments"] else {}
        except json.JSONDecodeError:
            args = {"raw": tc_data["arguments"]}
        completed.append(ToolCall(
            id=tc_data["id"],
            name=tc_data["name"],
            arguments=args,
        ))
    return completed


def resolve_media_data(ref: MediaRef) -> tuple[str, str] | None:
    """Materialize a :class:`MediaRef` into ``(media_type, base64_str)``.

    Reads the auth-gated workspace blob (which an external provider can't fetch)
    and base64-encodes it so it can be inlined as a data-URI / base64 source.
    **Never raises** — a missing/deleted/mismatched ref is logged and returns
    ``None`` so a stale attachment can't kill a live turn. Imports are lazy to
    avoid a providers→workspaces import cycle.
    """
    try:
        from ..kit.workspaces import repository, storage

        doc = repository.get_document(ref.doc_id)
        if not doc or doc.get("workspace_id") != ref.workspace_id:
            logger.warning("Media ref unresolved (doc %s missing/mismatched)", ref.doc_id)
            return None
        raw = storage.read_blob(doc["storage_key"])
        if not raw:
            logger.warning("Media blob missing for doc %s", ref.doc_id)
            return None
        media_type = doc.get("content_type") or ref.media_type
        return media_type, base64.b64encode(raw).decode("ascii")
    except Exception:  # noqa: BLE001 — best-effort; a bad attachment must not break the turn
        logger.warning("Media resolution failed for doc %s", ref.doc_id, exc_info=True)
        return None


# Audio containers OpenRouter's OpenAI-spec `input_audio` block accepts, mapped
# to the block's `format` string. webm is NOT accepted natively — a webm clip
# rides the STT-transcript fallback instead (gated upstream in views).
INPUT_AUDIO_FORMATS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "aac",
    "audio/flac": "flac",
}


def convert_messages_to_openai_format(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert internal Message objects to the OpenAI chat format.

    Shared by the OpenAI-compatible providers (OpenAI, OpenRouter, Vercel).
    """
    result: list[dict[str, Any]] = []
    for msg in messages:
        m: dict[str, Any] = {
            "role": msg.role.value,
            "content": msg.content,
        }
        # Media input: when a user message carries images/audio, content becomes
        # a block list (text + image_url data-URIs + input_audio). Text-only
        # messages keep the plain string form, so the 99% path is byte-identical.
        if msg.images or msg.audio:
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for ref in msg.images or []:
                resolved = resolve_media_data(ref)
                if resolved is None:
                    continue
                media_type, b64 = resolved
                blocks.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{b64}"},
                })
            for ref in msg.audio or []:
                # Refs reaching here passed the upstream capability/format gate;
                # an unmapped container is skipped (never a malformed block).
                resolved = resolve_media_data(ref)
                if resolved is None:
                    continue
                media_type, b64 = resolved
                fmt = INPUT_AUDIO_FORMATS.get(media_type)
                if fmt is None:
                    logger.warning("Audio ref %s has non-native container %s; skipped", ref.doc_id, media_type)
                    continue
                blocks.append({
                    "type": "input_audio",
                    "input_audio": {"data": b64, "format": fmt},
                })
            if blocks:
                m["content"] = blocks
        if msg.name:
            m["name"] = msg.name
        if msg.tool_call_id:
            m["tool_call_id"] = msg.tool_call_id
        if msg.tool_calls:
            m["tool_calls"] = msg.tool_calls
        result.append(m)
    return result


def parse_openai_tool_calls(tool_calls: Any) -> list[ToolCall]:
    """Parse OpenAI SDK tool calls into internal ToolCall objects.

    Shared by the OpenAI-compatible providers (OpenAI, OpenRouter, Vercel).
    """
    result: list[ToolCall] = []
    for tc in tool_calls:
        args = tc.function.arguments
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        result.append(ToolCall(
            id=tc.id,
            name=tc.function.name,
            arguments=args,
        ))
    return result


class StreamChunk(BaseModel):
    """A chunk of streaming response."""
    content: str = ""
    finish_reason: str | None = None
    tool_calls: list[ToolCall] | None = None
    # Token usage, available on the final chunk. Beyond the token counts this
    # may carry provider extensions: `cost` (the provider's actually-billed
    # USD for the request) and `reasoning_tokens` (hidden thinking tokens —
    # billed as output but invisible to any text-side estimate).
    usage: dict[str, Any] | None = None
    # Non-text payloads the completion carried (image/audio-output models):
    # content-block wire dicts (see `content_blocks` — {"type":"image", data,
    # mimeType}). None on the 99% text path; consumers that ignore it lose
    # nothing they had before.
    media: list[dict[str, Any]] | None = None


def normalize_openai_usage(usage: Any) -> dict[str, Any]:
    """Normalize an OpenAI-compatible usage payload into the ``StreamChunk.usage`` dict.

    Accepts **either** an SDK usage object (OpenAI/OpenRouter/Vercel clients) **or**
    a plain dict (LM Studio parses raw SSE JSON via httpx) — providers differ, the
    shape doesn't. Beyond the token counts it surfaces two provider extensions when
    present: ``cost`` (the actually-billed USD — OpenRouter/Vercel-gateway report it,
    OpenAI/LM Studio don't, so it stays absent → downstream falls back to a list-price
    estimate) and ``reasoning_tokens`` (hidden thinking billed at the output rate but
    invisible to any text-side estimate; a reasoning turn metered ~10x low without it).
    """
    is_dict = isinstance(usage, dict)

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    out: dict[str, Any] = {
        "prompt_tokens": _get(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": _get(usage, "completion_tokens", 0) or 0,
        "total_tokens": _get(usage, "total_tokens", 0) or 0,
    }

    # `cost` is a non-standard extension: on the SDK object it rides `model_extra`
    # (Pydantic's catch-all for unknown fields); on a raw dict it's a top-level key.
    extra = usage if is_dict else (getattr(usage, "model_extra", None) or {})
    cost = extra.get("cost") if isinstance(extra, dict) else None
    if isinstance(cost, (int, float)):
        out["cost"] = float(cost)

    details = _get(usage, "completion_tokens_details")
    reasoning = _get(details, "reasoning_tokens")
    if reasoning:
        out["reasoning_tokens"] = int(reasoning)
    return out


def extract_media_blocks(message_like: Any) -> list[dict[str, Any]] | None:
    """Extract non-text payloads from an OpenAI-format message/delta into
    content-block wire dicts (see :mod:`agentx_ai.content_blocks`).

    Handles the OpenRouter image-output shape (``message.images[] →
    image_url.url`` base64 data URLs) and the OpenAI audio-output shape
    (``message.audio.data``). Accepts an SDK object or a plain dict (unknown
    SDK fields ride ``model_extra``). Returns ``None`` when the message carries
    no media — the 99% text path allocates nothing. Never raises.
    """
    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        val = getattr(obj, key, None)
        if val is not None:
            return val
        extra = getattr(obj, "model_extra", None)
        if isinstance(extra, dict):
            return extra.get(key, default)
        return default

    try:
        blocks: list[dict[str, Any]] = []
        for img in _get(message_like, "images") or []:
            url = _get(_get(img, "image_url"), "url") or ""
            if not (isinstance(url, str) and url.startswith("data:") and "," in url):
                continue
            header, b64 = url.split(",", 1)
            mime = header[len("data:"):].split(";", 1)[0] or "image/png"
            blocks.append({"type": "image", "data": b64, "mimeType": mime})
        audio = _get(message_like, "audio")
        audio_b64 = _get(audio, "data")
        if isinstance(audio_b64, str) and audio_b64:
            fmt = _get(audio, "format") or "mp3"
            mime = {"wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg"}.get(
                str(fmt).lower(), "audio/mpeg"
            )
            blocks.append({"type": "audio", "data": audio_b64, "mimeType": mime})
        return blocks or None
    except Exception:  # noqa: BLE001 — media capture must never break a completion
        logger.debug("media block extraction failed", exc_info=True)
        return None


class CompletionResult(BaseModel):
    """Result of a completion request."""
    content: str
    finish_reason: str
    tool_calls: list[ToolCall] | None = None
    usage: dict[str, int] | None = None
    model: str
    raw_response: dict[str, Any] | None = None
    # Non-text payloads (see StreamChunk.media) — content-block wire dicts.
    media: list[dict[str, Any]] | None = None


@dataclass
class SpeechResult:
    """Result of a text-to-speech synthesis request.

    ``audio`` is the raw encoded audio (e.g. MP3 bytes), ready to write to a file
    or stream to a browser ``<audio>`` element. ``content_type`` is the response
    MIME type (``audio/mpeg`` for MP3).
    """
    audio: bytes
    content_type: str = "audio/mpeg"
    model: str = ""
    voice: str = ""
    generation_id: str | None = None


@dataclass
class ImageResult:
    """Result of an image-generation request.

    ``image`` is the raw encoded image (e.g. PNG bytes), ready to store as a blob or
    serve to an ``<img>``. ``content_type`` is the MIME type (``image/png``).
    """
    image: bytes
    content_type: str = "image/png"
    model: str = ""
    generation_id: str | None = None


@dataclass
class TranscriptionResult:
    """Result of a speech-to-text (transcription) request."""
    text: str
    model: str = ""
    language: str | None = None
    raw_response: dict[str, Any] | None = None


@dataclass
class ModelCapabilities:
    """Capabilities of a model."""
    supports_tools: bool = False
    supports_vision: bool = False
    supports_streaming: bool = True
    supports_json_mode: bool = False
    supports_speech: bool = False
    supports_transcription: bool = False
    # Model emits thinking/reasoning tokens that count against the output
    # budget — grants a larger default max_tokens so the visible answer isn't
    # starved by the reasoning burn.
    supports_reasoning: bool = False
    context_window: int = 4096
    max_output_tokens: int | None = None
    cost_per_1k_input: float | None = None
    cost_per_1k_output: float | None = None
    input_modalities: list[str] = field(default_factory=lambda: ["text"])
    output_modalities: list[str] = field(default_factory=lambda: ["text"])
    description: str | None = None
    pricing_currency: str = "USD"


@dataclass
class ProviderConfig:
    """Configuration for a model provider."""
    api_key: str | None = None
    base_url: str | None = None
    # None means "unset" — each provider applies its own default (cloud: 60s,
    # LM Studio: 300s). An explicit value is always honored as-is.
    timeout: float | None = None
    max_retries: int = 3
    extra: dict[str, Any] = field(default_factory=dict)


# What a provider at work can answer to a request for its models too: this key may chat and not
# list them (403), there is no list (404, behind a proxy), or there were many requests (429).
_AT_WORK = frozenset({403, 404, 429})


def health_failure(provider: str, error: Exception) -> dict[str, Any] | None:
    """What a health check reports when the list of models could not be had, or None when the
    answer is one that a provider at work gives too."""
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    if status in _AT_WORK:
        return None
    reason = str(error) or type(error).__name__
    logger.error(f"{provider} health check failed: {reason}")
    return {"status": "unhealthy", "error": reason}


class ModelProvider(ABC):
    """
    Abstract base class for model providers.

    All LLM providers (LM Studio, Anthropic, OpenAI) implement this interface
    to provide a unified way to interact with different models.
    """
    
    def __init__(self, config: ProviderConfig):
        self.config = config
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of this provider."""
    
    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> CompletionResult:
        """
        Generate a completion for the given messages.

        Args:
            messages: The conversation messages
            model: The model to use
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            tools: Tool definitions for function calling
            tool_choice: How to select tools ("auto", "none", or specific tool)
            stop: Stop sequences
            **kwargs: Additional provider-specific parameters

        Returns:
            CompletionResult with the generated content
        """
        ...
    
    @abstractmethod
    def stream(
        self,
        messages: list[Message],
        model: str,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a completion for the given messages.

        Args:
            messages: The conversation messages
            model: The model to use
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            tools: Tool definitions for function calling
            tool_choice: How to select tools
            stop: Stop sequences
            **kwargs: Additional provider-specific parameters

        Yields:
            StreamChunk objects as they arrive
        """
        ...
    
    @abstractmethod
    def get_capabilities(self, model: str) -> ModelCapabilities:
        """
        Get the capabilities of a specific model.
        
        Args:
            model: The model name
            
        Returns:
            ModelCapabilities describing what the model supports
        """
    
    @abstractmethod
    def list_models(self) -> list[str]:
        """
        List all available models for this provider.
        
        Returns:
            List of model names
        """
    
    async def health_check(self) -> dict[str, Any]:
        """
        Check if the provider is healthy and reachable.

        Returns:
            Health status dict with 'status' and optional details
        """
        return {"status": "unknown", "message": "Health check not implemented"}

    async def synthesize_speech(
        self,
        text: str,
        *,
        model: str,
        voice: str | None = None,
        response_format: str = "mp3",
        speed: float | None = None,
        **kwargs: Any,
    ) -> SpeechResult:
        """Synthesize speech (text-to-speech) for ``text``.

        Default raises — only providers exposing a TTS backend (currently
        OpenRouter, via the OpenAI-compatible ``/audio/speech`` endpoint) override
        this. Callers that need graceful degradation should resolve a
        speech-capable model and surface a clear "voice unconfigured" message.

        Args:
            text: The text to speak.
            model: The TTS model id.
            voice: Voice id (provider/model specific; omit to use the model default).
            response_format: Output container — ``mp3`` (default) or ``pcm``.
            speed: Optional playback-speed multiplier (provider-dependent).

        Returns:
            SpeechResult with the encoded audio bytes.
        """
        raise NotImplementedError(
            f"{self.name} does not support speech synthesis"
        )

    async def generate_image(
        self,
        prompt: str,
        *,
        model: str,
        input_images: list[tuple[str, str]] | None = None,
        **kwargs: Any,
    ) -> ImageResult:
        """Generate an image from ``prompt``.

        ``input_images`` — optional source images as ``(media_type, base64)`` pairs —
        turns the call into **image-to-image** (edit/restyle/variation) on models that
        accept image input alongside image output (e.g. gemini-flash-image); models
        that don't simply error and the caller degrades.

        Default raises — only providers exposing an image backend (currently OpenRouter,
        via the chat-completions endpoint with ``modalities: ["image"]``) override
        this. Callers should resolve an image-capable model (``output_modalities`` includes
        ``image``) and surface a clear "image generation unconfigured" message otherwise.

        Returns:
            ImageResult with the encoded image bytes.
        """
        raise NotImplementedError(
            f"{self.name} does not support image generation"
        )

    async def transcribe_speech(
        self,
        audio: bytes,
        *,
        model: str,
        audio_format: str = "webm",
        language: str | None = None,
        **kwargs: Any,
    ) -> TranscriptionResult:
        """Transcribe spoken audio to text (speech-to-text).

        Default raises — only providers exposing an STT backend (currently
        OpenRouter, via the OpenAI-compatible ``/audio/transcriptions`` endpoint)
        override this.

        Args:
            audio: The raw encoded audio bytes to transcribe.
            model: The STT model id.
            audio_format: Container of ``audio`` (``webm``/``mp3``/``wav``/``m4a``/``ogg``/…).
            language: Optional ISO-639-1 hint to override auto-detection.

        Returns:
            TranscriptionResult with the transcript text.
        """
        raise NotImplementedError(
            f"{self.name} does not support speech transcription"
        )

    async def close(self) -> None:
        """
        Release any long-lived resources (HTTP/SDK clients).

        A no-op for every built-in provider: each makes a fresh client per request
        and closes it itself, because connections belong to the event loop that
        opened them, and every turn has its own.
        """
        return None
