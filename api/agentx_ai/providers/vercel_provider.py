"""
Vercel AI Gateway model provider implementation.

Vercel AI Gateway provides a unified API to 100+ LLM models through an
OpenAI-compatible interface with automatic fallbacks and high availability.
"""

import logging
import time
from typing import Any
from collections.abc import AsyncIterator

import httpx

from .base import (
    CompletionResult,
    Message,
    ModelCapabilities,
    ModelProvider,
    ProviderConfig,
    ReasoningStream,
    StreamChunk,
    accumulate_tool_call_delta,
    convert_messages_to_openai_format,
    drop_stray_think_closer,
    finalize_tool_calls,
    health_failure,
    log_llm_request,
    normalize_openai_usage,
    parse_openai_tool_calls,
)

logger = logging.getLogger(__name__)

# Vercel AI Gateway base URL
VERCEL_GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1"

# Cache duration for model catalog (5 minutes)
MODEL_CACHE_TTL = 300

# Default capabilities for models not in cache
DEFAULT_CAPABILITIES = ModelCapabilities(
    supports_tools=True,
    supports_streaming=True,
    context_window=8192,
)


class VercelProvider(ModelProvider):
    """
    Vercel AI Gateway provider using OpenAI-compatible API.

    Vercel AI Gateway aggregates 100+ models from multiple providers
    (Anthropic, OpenAI, Google, xAI, Meta, etc.) through a unified API
    with automatic fallbacks and zero token markup.
    """

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._client: Any | None = None
        self._model_cache: dict[str, dict[str, Any]] = {}
        self._cache_timestamp: float = 0

    @property
    def name(self) -> str:
        return "vercel"

    def _get_client(self) -> Any:
        """Create async OpenAI client configured for Vercel AI Gateway.

        Creates a fresh client per request to avoid event loop issues.
        """
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError(
                "OpenAI package not installed. "
                "Install with: pip install openai"
            ) from None

        return AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url or VERCEL_GATEWAY_BASE_URL,
            timeout=self.config.timeout or 60.0,
            max_retries=self.config.max_retries,
        )

    async def _fetch_models_if_stale(self) -> None:
        """Refresh the model catalog if it is stale. If that fails, the old one stays in use."""
        try:
            await self._refresh_models()
        except Exception as e:  # noqa: BLE001 — a listing failure must not break a turn
            logger.error(f"Failed to fetch Vercel AI Gateway models: {e}")

    async def _refresh_models(self) -> None:
        """Fetch the model catalog from Vercel AI Gateway if the cache is stale. Raises when that fails."""
        now = time.time()
        if self._model_cache and (now - self._cache_timestamp) < MODEL_CACHE_TTL:
            return

        # Vercel's /v1/models endpoint doesn't require auth
        async with httpx.AsyncClient(timeout=30) as http_client:
            response = await http_client.get(
                f"{self.config.base_url or VERCEL_GATEWAY_BASE_URL}/models",
            )
            response.raise_for_status()
            data = response.json()

            # Build cache indexed by model ID
            self._model_cache = {
                model["id"]: model
                for model in data.get("data", [])
            }
            self._cache_timestamp = now
            logger.info(f"Fetched {len(self._model_cache)} models from Vercel AI Gateway")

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
        """Generate a completion using Vercel AI Gateway API."""
        request_params: dict[str, Any] = {
            "model": model,
            "messages": convert_messages_to_openai_format(messages),
            "temperature": temperature,
        }

        if max_tokens:
            request_params["max_tokens"] = max_tokens
        if tools:
            request_params["tools"] = tools
        if tool_choice:
            request_params["tool_choice"] = tool_choice
        if stop:
            request_params["stop"] = stop

        request_params.update(kwargs)

        logger.debug(f"Vercel AI Gateway request: model={model}, messages={len(messages)}")
        log_llm_request("Vercel", request_params)

        client = self._get_client()
        try:
            response = await client.chat.completions.create(**request_params)
        finally:
            await client.close()

        choice = response.choices[0]
        tool_calls = None
        if choice.message.tool_calls:
            tool_calls = parse_openai_tool_calls(choice.message.tool_calls)

        usage = None
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return CompletionResult(
            content=drop_stray_think_closer(choice.message.content or ""),
            finish_reason=choice.finish_reason or "stop",
            tool_calls=tool_calls,
            usage=usage,
            model=response.model,
            raw_response=response.model_dump(),
        )

    async def stream(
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
        """Stream a completion using Vercel AI Gateway API."""
        request_params: dict[str, Any] = {
            "model": model,
            "messages": convert_messages_to_openai_format(messages),
            "temperature": temperature,
            "stream": True,
            # Opt into authoritative usage on a trailing chunk; the gateway may
            # also report the actually-billed `cost` (→ cost_source: provider).
            "stream_options": {"include_usage": True},
        }

        if max_tokens:
            request_params["max_tokens"] = max_tokens
        if tools:
            request_params["tools"] = tools
        if tool_choice:
            request_params["tool_choice"] = tool_choice
        if stop:
            request_params["stop"] = stop

        request_params.update(kwargs)

        logger.debug(f"Vercel AI Gateway stream: model={model}, messages={len(messages)}")
        log_llm_request("Vercel (stream)", request_params)

        client = self._get_client()
        try:
            stream = await client.chat.completions.create(**request_params)
            pending_tool_calls: dict[int, dict[str, Any]] = {}
            reasoning_stream = ReasoningStream()
            usage_payload: dict[str, Any] | None = None

            async for chunk in stream:
                # Usage rides a trailing chunk with EMPTY `choices` — read it
                # before the choices guard skips that chunk entirely.
                if getattr(chunk, "usage", None) is not None:
                    usage_payload = normalize_openai_usage(chunk.usage)
                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                delta = choice.delta
                finish_reason = choice.finish_reason

                # Accumulate tool call deltas
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        tc_dict = {
                            "index": tc_delta.index,
                            "id": tc_delta.id,
                            "function": {
                                "name": tc_delta.function.name if tc_delta.function else None,
                                "arguments": tc_delta.function.arguments if tc_delta.function else None,
                            } if tc_delta.function else {},
                        }
                        accumulate_tool_call_delta(pending_tool_calls, tc_dict)

                # Gateway-proxied reasoning models stream thinking in a
                # non-standard delta field; surface it as <think> content.
                reasoning = (
                    getattr(delta, "reasoning", None)
                    or getattr(delta, "reasoning_content", None)
                    or ""
                )
                content = reasoning_stream.delta(reasoning, delta.content or "")
                if content:
                    yield StreamChunk(content=content, finish_reason=finish_reason)

                # Handle stream end
                if finish_reason:
                    closing = reasoning_stream.finish()
                    if closing:
                        # A reasoning block left open, or text held as a possible tag
                        yield StreamChunk(content=closing, finish_reason=None)
                    if finish_reason == "tool_calls" and pending_tool_calls:
                        yield StreamChunk(
                            content="",
                            finish_reason="tool_calls",
                            tool_calls=finalize_tool_calls(pending_tool_calls),
                        )
                        pending_tool_calls.clear()
                    elif finish_reason != "tool_calls":
                        yield StreamChunk(content="", finish_reason=finish_reason)

            # A stream that ends without a finish reason: close its reasoning block
            # and give up the text it held.
            closing = reasoning_stream.finish()
            if closing:
                yield StreamChunk(content=closing)

            if usage_payload is not None:
                yield StreamChunk(content="", usage=usage_payload)
        finally:
            await client.close()

    def get_capabilities(self, model: str) -> ModelCapabilities:
        """Get capabilities for a Vercel AI Gateway model from cached catalog."""
        if model in self._model_cache:
            info = self._model_cache[model]
            tags = info.get("tags", [])

            context_window = info.get("context_window", 8192)
            max_output = info.get("max_tokens")

            pricing = info.get("pricing", {}) or {}
            cost_input = float(pricing["input"]) * 1000 if pricing.get("input") else None
            cost_output = float(pricing["output"]) * 1000 if pricing.get("output") else None
            currency = pricing.get("currency", "USD")

            modalities = info.get("modalities", {}) or {}
            input_modalities = list(modalities.get("input") or ["text"])
            output_modalities = list(modalities.get("output") or ["text"])

            supports_vision = "vision" in tags or "image" in input_modalities

            return ModelCapabilities(
                supports_tools="tool-use" in tags,
                supports_vision=supports_vision,
                supports_streaming=info.get("type") == "language",
                supports_json_mode=True,
                supports_reasoning="reasoning" in tags,
                context_window=context_window,
                max_output_tokens=max_output,
                cost_per_1k_input=cost_input,
                cost_per_1k_output=cost_output,
                input_modalities=input_modalities,
                output_modalities=output_modalities,
                description=info.get("description"),
                pricing_currency=currency,
            )

        logger.warning(f"Unknown Vercel AI Gateway model: {model}, using default capabilities")
        return DEFAULT_CAPABILITIES

    def list_models(self) -> list[str]:
        """List available models from cache."""
        return list(self._model_cache.keys())

    async def fetch_models(self) -> list[dict[str, Any]]:
        """Fetch and return full model catalog."""
        await self._fetch_models_if_stale()
        return list(self._model_cache.values())

    async def health_check(self) -> dict[str, Any]:
        """Check if Vercel AI Gateway API is reachable."""
        if not self.config.api_key:
            return {
                "status": "not_configured",
                "error": "AI_GATEWAY_API_KEY not set",
            }

        try:
            await self._refresh_models()
        except Exception as e:  # noqa: BLE001 — health never raises, it reports
            if failure := health_failure("Vercel AI Gateway", e):
                return failure
        return {
            "status": "healthy",
            "models_available": len(self._model_cache),
            "models": list(self._model_cache.keys())[:20],  # First 20
        }
