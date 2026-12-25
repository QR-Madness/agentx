"""
Core Agent implementation.

The Agent class carries a conversation's model, tools and memory:
- Model resolution (``resolve_model``)
- Tool execution via MCP (``_complete_with_tools``)
- Context and memory management (``chat``)
"""

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ..exceptions import ModelNotFoundError, NoModelChosenError, NoProviderConnectedError
from ..providers.base import CompletionResult, Message, MessageRole, ModelProvider, ToolCall
from ..providers.registry import get_registry, ProviderRegistry
from ..kit.memory_utils import get_agent_memory
from ..kit.agent_memory.models import Turn
from .hooks import AgentHooks, MemoryRecorder
from ..utils.async_bridge import run_coro_sync
from .tool_output_compressor import get_compressor
from .tool_output_storage import store_tool_output

if TYPE_CHECKING:
    from ..mcp.client import MCPClientManager
    from ..mcp.tool_executor import ToolInfo, ToolResult
    from .models import AgentProfile

logger = logging.getLogger(__name__)


#: The model an agent runs on when nothing chose one: no model for the turn, none
#: on the agent profile, and no Global Default Model. Local LM Studio keeps an
#: offline install working with no setup. An install without LM Studio has to
#: choose a model, and ``Agent.resolve_model`` then says where to choose one.
FLOOR_MODEL = "lmstudio:llama3.2"

#: Why a turn on the floor can't run, when at least one provider is connected.
#: The docs quote this text (getting-started troubleshooting and first session).
NO_MODEL_CHOSEN_MESSAGE = (
    "No model chosen: set the Global Default Model in Settings → Model Roles, "
    "or pick a model for this conversation."
)

#: The same, when no provider is connected at all, so no model can be picked yet.
NO_PROVIDER_CONNECTED_MESSAGE = (
    "No model provider connected: add one in Settings → Model Providers, "
    "then set the Global Default Model in Settings → Model Roles."
)


def resolve_agent_model(
    request_model: str | None = None,
    agent_profile: AgentProfile | None = None,
) -> str | None:
    """The model a new agent is built with: the one chain every builder shares.

    Priority: the model chosen for this request → the agent profile's model →
    the Global Default Model (``preferences.default_model``, set in Settings →
    Model Roles). An empty value counts as unset, so a blank request or profile
    model can't outrank the global default. Returns None when nothing chose a
    model: leave ``AgentConfig.default_model`` unset and it applies
    ``FLOOR_MODEL`` and marks it, so ``Agent.resolve_model`` can say where to
    choose one.

    Streaming chat, plan resume, ``/api/agent/chat``, background chat jobs and
    the ``get_agent`` singleton all build their agent's model here. Each used to
    keep its own copy of the chain, and two of them left out the global default,
    so they ran on the floor even when the user had chosen a model.
    """
    from ..config import get_config_manager

    profile_model = agent_profile.default_model if agent_profile is not None else None
    return (
        request_model
        or profile_model
        or get_config_manager().get("preferences.default_model")
        or None
    )


def tool_settings(profile: AgentProfile | None) -> dict[str, Any]:
    """The ``AgentConfig`` arguments that say which tools an agent may use, from its profile.

    Streaming chat, plan resume, background chat jobs and a delegated run all take
    them from here, so that an agent has the same tools wherever it works. The agent
    id is one of them: a server's whitelist goes by it.
    """
    if profile is None:
        return {}
    settings: dict[str, Any] = {"enable_tools": bool(profile.enable_tools)}
    if profile.allowed_tools is not None:
        settings["allowed_tools"] = list(profile.allowed_tools)
    if profile.blocked_tools:
        settings["blocked_tools"] = list(profile.blocked_tools)
    if profile.agent_id:
        settings["agent_id"] = profile.agent_id
    return settings


class AgentStatus(str, Enum):
    """Status of an agent task."""
    IDLE = "idle"
    COMPLETE = "complete"
    FAILED = "failed"


class AgentResult(BaseModel):
    """Result of an agent task."""
    task_id: str
    status: AgentStatus
    answer: str
    # The conversation the turns are stored under (`chat()` only): the session id
    # given, else the UUID of the session it made.
    session_id: str | None = None
    
    # Parsed output components
    thinking: str | None = None  # Extracted thinking/reasoning content
    has_thinking: bool = False
    
    # Execution details
    plan_steps: int = 0
    reasoning_steps: int = 0
    tools_used: list[str] = []
    models_used: list[str] = []
    
    # Metrics
    total_tokens: int = 0
    total_time_ms: float = 0.0
    
    # Trace for debugging
    trace: list[dict[str, Any]] | None = None


@dataclass
class AgentConfig:
    """Configuration for an Agent instance."""
    # Identity
    name: str = "agentx"
    user_id: str | None = None
    
    # Model settings (provider:model format). Leave default_model empty when
    # nothing chose a model: __post_init__ applies FLOOR_MODEL and sets
    # model_is_floor, which is how the floor stays distinct from an explicit
    # choice of the same model.
    default_model: str = ""
    # Set by __post_init__, never passed: True when default_model is the floor.
    model_is_floor: bool = field(default=False, init=False)
    
    # Behavior settings
    max_iterations: int = 20
    timeout_seconds: float = 300.0
    
    # Capabilities
    enable_memory: bool = True
    enable_tools: bool = True
    # Direct mode: send the model only the user message — no system prompt, no memory,
    # no tools. Set from the agent profile (and auto-forced for image-only models in the
    # streaming chat path). See AgentProfile.direct_mode.
    direct_mode: bool = False

    # Tool settings
    allowed_tools: list[str] | None = None
    blocked_tools: list[str] | None = None
    # Max tool-call ↔ result round-trips per request. Raised 10 → 30 with
    # DEFAULT_MAX_TOOL_ROUNDS (keep the two in step): delegated specialists
    # run real multi-round document work and were force-wrapped mid-job at 10.
    max_tool_rounds: int = 30
    max_tool_result_chars: int = 12000  # Threshold for storing oversized results in Redis
    store_oversized_results: bool = True  # Store large results in Redis instead of truncating
    tool_output_ttl_seconds: int = 3600  # TTL for stored tool outputs (1 hour default)
    compress_tool_outputs: bool = True  # Use LLM compression for oversized tool outputs

    # User message caching settings
    user_message_cache_threshold: int = 5000  # Chars threshold for caching user messages
    user_message_cache_ttl: int = 3600  # TTL for cached user messages (1 hour default)
    user_message_preview_chars: int = 2000  # Chars to keep in context after caching

    # Context settings
    max_context_tokens: int = 8000
    summarize_threshold: int = 6000
    
    # Prompt settings
    prompt_profile_id: str | None = None  # Use default if None
    agent_id: str | None = None  # Human-friendly agent identifier for self-memory channel

    # Memory settings
    memory_channel: str = "_default"  # Channel for memory scoping (use _default, not _global)
    memory_top_k: int = 10  # Number of memories to retrieve
    memory_time_window_hours: int | None = None  # Time window filter for retrieval
    memory_recall_turn_chars: int = 2000  # Per-turn char budget when formatting recall context
    memory_recall_max_turns: int = 10  # Max recalled turns surfaced in the prompt

    def __post_init__(self) -> None:
        if not self.default_model:
            self.default_model = FLOOR_MODEL
            self.model_is_floor = True


class Agent:
    """
    AgentX Core Agent.
    
    Holds one agent's model, tools and memory. The streaming chat path, plan
    execution and Agent Teams specialists drive its pieces directly;
    ``chat()`` is the non-streaming turn.

    Example usage:
        agent = Agent(AgentConfig(
            default_model="anthropic:claude-3-5-sonnet-latest",
            enable_tools=True,
        ))

        result = agent.chat("Weigh two readings of the same evidence.")
    """
    
    def __init__(self, config: AgentConfig, *, registry: ProviderRegistry | None = None):
        self.config = config
        self.status = AgentStatus.IDLE

        # Core components (lazy-loaded). An injected registry takes precedence;
        # the `registry` property falls back to get_registry() when None.
        self._registry: ProviderRegistry | None = registry
        self._context_manager = None
        self._session_manager = None
        self._memory = None
        self._mcp_client = None
        self._offered: dict[str, ToolInfo] | None = None  # the tools the model was offered, by name
        # Lifecycle subscribers (built lazily once memory resolves)
        self._hooks: list[AgentHooks] | None = None


    @property
    def registry(self) -> ProviderRegistry:
        """Lazy-load the provider registry."""
        if self._registry is None:
            self._registry = get_registry()
        return self._registry

    def resolve_model(self) -> tuple[ModelProvider, str, str | None]:
        """Resolve this agent's own model to ``(provider, model_id, fallback_note)``.

        Runs the registry's fallback chain. When nothing chose a model (the config
        sits on ``FLOOR_MODEL``) and the chain has nothing to run, the provider
        error becomes a ``NoModelChosenError`` that says where to choose one
        (``NoProviderConnectedError`` when no provider is connected at all); it
        never falls through to a model the user didn't choose. A model that *was*
        chosen keeps its provider error, which names the provider to fix.
        """
        try:
            return self.registry.resolve_with_fallback(self.config.default_model)
        except ModelNotFoundError as e:
            if not self.config.model_is_floor:
                raise
            if not self.registry.list_providers():
                raise NoProviderConnectedError(
                    NO_PROVIDER_CONNECTED_MESSAGE, model=self.config.default_model
                ) from e
            raise NoModelChosenError(NO_MODEL_CHOSEN_MESSAGE, model=self.config.default_model) from e

    @property
    def memory(self):
        """
        Lazy-load the agent memory system.
        
        Returns None if memory is disabled or databases are unavailable.
        """
        if self._memory is None and self.config.enable_memory:
            user_id = self.config.user_id or "default"
            self._memory = get_agent_memory(
                user_id=user_id,
                channel=self.config.memory_channel,
                agent_id=self.config.agent_id,
            )
            if self._memory is None:
                logger.warning("Memory system unavailable, agent will operate without persistent memory")
        return self._memory

    @property
    def hooks(self) -> list[AgentHooks]:
        """Agent lifecycle subscribers. Built once; registers a MemoryRecorder
        when memory is available so write-backs route through the hook seam."""
        if self._hooks is None:
            self._hooks = []
            mem = self.memory
            if mem is not None:
                self._hooks.append(MemoryRecorder(mem))
        return self._hooks

    def _dispatch(self, event: str, *args: Any) -> None:
        """Fire a lifecycle event to all hooks, isolating subscriber failures."""
        for hook in self.hooks:
            try:
                getattr(hook, event)(*args)
            except Exception as e:
                logger.warning(f"Agent hook {type(hook).__name__}.{event} failed: {e}")

    @property
    def mcp_client(self):
        """Lazy-load the MCP client manager using the global singleton.

        The manager is shared by every agent in the process and holds no
        reference to any of them: each agent records its own tool usage in
        ``_execute_tool_calls``.
        """
        if self._mcp_client is None and self.config.enable_tools and not self.config.direct_mode:
            from ..mcp import get_mcp_manager
            self._mcp_client = get_mcp_manager()

        return self._mcp_client

    def _record_tool_result(self, tc: ToolCall, result: ToolResult) -> None:
        """Dispatch ``on_tool_use`` for an MCP tool call that returned.

        Only a call that reached the server's session carries ``latency_ms``
        (set by ``ToolExecutor.execute``); a result made without one (server
        not connected, reconnect failed, sign-in needed) is not a tool use and
        is not recorded. A call the executor caught raising carries its error
        and no output.
        """
        latency_ms = result.latency_ms
        if latency_ms is None:
            return
        error = result.error
        self._dispatch(
            "on_tool_use",
            tc.name,
            tc.arguments,
            None if error is not None else result.content,
            bool(result.success),
            latency_ms,
            error,
        )
    
    # ──────────────────────────────────────────────
    #  Tool helpers
    # ──────────────────────────────────────────────
    
    def _server_gate(self, mcp: MCPClientManager) -> dict[str, bool]:
        """Which registered servers this agent may use (``allowed_agent_ids`` on ServerConfig).

        A server with a whitelist refuses an agent whose id is unknown: a misrouted request
        must not get past the whitelist that way.
        """
        agent_id = getattr(self.config, "agent_id", None)
        gate: dict[str, bool] = {}
        try:
            for cfg in mcp.registry.list():
                allowed = cfg.allowed_agent_ids
                gate[cfg.name] = allowed is None or (agent_id is not None and agent_id in allowed)
        except Exception as e:
            logger.warning(f"Failed to build server gate: {e}")
        return gate

    def _may_use(self, tool: ToolInfo, server_gate: dict[str, bool]) -> bool:
        """Whether this agent may use a tool: its server's whitelist, then the profile's
        block and allow lists. An allow-list does not leave out a tool that the platform's
        own messages name (``NAMED_IN_MESSAGES``); a block does."""
        from ..mcp.internal_tools import INTERNAL_SERVER_NAME, NAMED_IN_MESSAGES

        # Servers that are not in the registry are allowed (the internal tools' "_internal").
        if server_gate.get(tool.server_name) is False or self._listed(tool, self.config.blocked_tools):
            return False
        return self._chosen(tool) or (tool.server_name == INTERNAL_SERVER_NAME and tool.name in NAMED_IN_MESSAGES)

    def _chosen(self, tool: ToolInfo) -> bool:
        """Whether the profile itself leaves the tool in: it has no allow-list, or the list names it."""
        return not self.config.allowed_tools or self._listed(tool, self.config.allowed_tools)

    @staticmethod
    def _listed(tool: ToolInfo, entries: list[str] | None) -> bool:
        """Whether a profile's list names the tool.

        The lists are keyed by the fully-qualified `{server_name}.{tool_name}`, since two
        servers may have a tool of one name; tools without a server fall back to the bare
        name. A renamed built-in tool (workspace_search → project_search) also matches its
        former names, so lists written before the rename hold.
        """
        from ..mcp.internal_tools import INTERNAL_SERVER_NAME, legacy_names_for

        names = {tool.name}
        if tool.server_name == INTERNAL_SERVER_NAME:
            names.update(legacy_names_for(tool.name))
        keys = {f"{tool.server_name}.{n}" for n in names} if tool.server_name else names
        return not keys.isdisjoint(entries or ())

    def _offered_tools(self, mcp: MCPClientManager, server_gate: dict[str, bool]) -> tuple[dict[str, ToolInfo], list[str]]:
        """The tools this agent is offered now, by name, and those it could use whose name is
        taken.

        A call names no server, so there is one tool per name: a built-in one before a
        server's, and that of the server that connected first before another's. A server's
        tool gets the name when the built-in one is not offered (blocked for this agent, or
        switched off), and when an allow-list names the server's and only keeps the built-in
        one.
        """
        from ..mcp.internal_tools import INTERNAL_SERVER_NAME

        usable = [t for t in mcp.list_tools() if self._may_use(t, server_gate)]
        first: dict[str, ToolInfo] = {}
        for t in sorted(usable, key=lambda t: (not self._chosen(t), t.server_name != INTERNAL_SERVER_NAME)):
            first.setdefault(t.name, t)
        offered = {t.name: t for t in usable if first[t.name] is t}
        return offered, [f"{t.server_name}.{t.name}" for t in usable if first[t.name] is not t]

    def _get_tools_for_provider(self) -> list[dict[str, Any]] | None:
        """
        The tools this agent is offered, in OpenAI function-calling format.

        Returns None when this agent has none (``has_tools``), which tells providers
        to skip tool-calling entirely.
        """
        if not self.has_tools():
            logger.info(
                f"[tool-gate] agent_id={getattr(self.config, 'agent_id', None)!r}: no tools (switched off, "
                f"none left by its lists, direct mode, or {self.config.default_model!r} takes none)"
            )
            return None
        mcp = self.mcp_client
        if mcp is None:
            return None

        server_gate = self._server_gate(mcp)
        offered, taken = self._offered_tools(mcp, server_gate)
        self._offered = offered
        agent_id = getattr(self.config, "agent_id", None)
        for server_name, allowed in server_gate.items():
            if agent_id is None and not allowed:
                logger.warning(f"Server '{server_name}' has whitelist but agent_id is unknown — denying")
        logger.info(
            f"[tool-gate] agent_id={agent_id!r} gate={server_gate}: {len(offered)} tools"
            + (f"; not offered, as another tool has the name: {', '.join(taken)}" if taken else "")
        )
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema or {"type": "object"},
                },
            }
            for t in offered.values()
        ]

    def _model_supports_tools(self) -> bool:
        """Whether the agent's chat model takes tools, by its provider's catalog. A provider
        may refuse a request with tools for a model that takes none (OpenRouter: "no
        endpoints support tool use").

        This only reads. A turn loads the catalog before it asks (``warm_catalog_for``): an
        empty one answers with the provider's defaults, which say yes. True as well when the
        question fails: a capable model never loses its tools over that, unlike in
        ``probe_model_capability``."""
        try:
            provider, model_id, _ = self.resolve_model()
            return bool(provider.get_capabilities(model_id).supports_tools)
        except Exception as e:  # noqa: BLE001 — never block tools on a capability-probe failure
            logger.debug(f"[tool-gate] capability probe failed, assuming tools ok: {e}")
            return True
    
    def _tool_for(self, name: str, mcp: MCPClientManager, server_gate: dict[str, bool]) -> ToolInfo | None:
        """The tool that a call by this name runs, or None when this agent may not run one."""
        from ..mcp.internal_tools import find_internal_tool

        if self._offered is None:
            self._offered, _ = self._offered_tools(mcp, server_gate)
        # A name that was not offered can still be a built-in tool's, by a former name or
        # switched off: the call is made, and its answer says what is switched off.
        tool = self._offered.get(name) or find_internal_tool(name)
        return tool if tool is not None and self._may_use(tool, server_gate) else None

    def runs(self, name: str) -> bool:
        """Whether a call by this name would run a tool. For what is shown before the call is made."""
        mcp = self.mcp_client
        return mcp is not None and self._tool_for(name, mcp, self._server_gate(mcp)) is not None

    def has_tools(self) -> bool:
        """Whether this agent's model is sent tools at all: not when its profile switches them
        off or its lists leave none, not in direct mode, and not when the model takes none.
        Delegation is apart."""
        if not self.config.enable_tools or self.config.direct_mode or not self._model_supports_tools():
            return False
        mcp = self.mcp_client
        return mcp is not None and bool(self._offered_tools(mcp, self._server_gate(mcp))[0])

    def can_call(self, name: str) -> bool:
        """Whether this agent's model could call the tool, so that a note may tell it to."""
        return self.has_tools() and self.runs(name)

    def message_for_model(self, message: str, session_id: str | None) -> str:
        """The user's message as the model gets it.

        A long one is stored and cut short, with a note on how to read the rest, but only
        for an agent that can (``can_call``). Any other gets it whole.
        """
        if len(message) <= self.config.user_message_cache_threshold or not self.can_call("read_user_message"):
            return message
        from .user_message_storage import store_user_message

        key = store_user_message(
            message_id=str(uuid.uuid4())[:8],
            content=message,
            session_id=session_id,
            ttl_seconds=self.config.user_message_cache_ttl,
        )
        if not key:
            return message
        logger.info(f"Cached large user message: {key} ({len(message):,} chars)")
        return (
            f"{message[:self.config.user_message_preview_chars]}\n\n"
            f"[USER MESSAGE CACHED - key: {key}]\n"
            f"Full message ({len(message):,} chars) stored in cache. "
            f"Use read_user_message(key=\"{key}\") to retrieve full content."
        )

    def _execute_tool_calls(self, tool_calls: list[ToolCall], task_context: str = "") -> list[Message]:
        """
        Execute tool calls via MCP and return tool-result messages.
        
        A call runs the tool that this agent was last offered under that name
        (``_get_tools_for_provider``), if its server still lets this agent in.
        Each tool call produces a Message with role=TOOL containing the result
        text, keyed by tool_call_id so the provider can match call → result.

        Each MCP tool call is recorded once, by this agent, through its hooks
        (``on_tool_use``: name, arguments, output, success, latency, error) —
        never by the shared executor. Internal tools are not recorded.
        """
        results: list[Message] = []

        mcp = self.mcp_client
        if mcp is None:
            # Tools are disabled; surface a result per call rather than crashing.
            return [
                Message(
                    role=MessageRole.TOOL,
                    content=json.dumps({"error": "Tools are not enabled"}),
                    tool_call_id=tc.id,
                    name=tc.name,
                    failed=True,
                )
                for tc in tool_calls
            ]

        from ..mcp.internal_tools import INTERNAL_SERVER_NAME, is_retrieval_tool

        server_gate = self._server_gate(mcp)
        for tc in tool_calls:
            tool_info = self._tool_for(tc.name, mcp, server_gate)
            if tool_info is None:
                results.append(Message(
                    role=MessageRole.TOOL,
                    content=json.dumps({"error": f"Tool '{tc.name}' is not available to this agent"}),
                    tool_call_id=tc.id,
                    name=tc.name,
                    failed=True,
                ))
                continue

            is_built_in = tool_info.server_name == INTERNAL_SERVER_NAME
            records_usage = not is_built_in
            tool_result = None
            failed = True
            call_started = time.perf_counter()
            try:
                tool_result = mcp.call_tool_sync(
                    tool_info.server_name,
                    tc.name,
                    tc.arguments,
                )
                if records_usage:
                    self._record_tool_result(tc, tool_result)
                # Flatten content blocks — text-only results are byte-identical to the
                # legacy `.text`; image/audio blocks get stored + surfaced as served-blob
                # refs (see mcp.media_passthrough). Errors from MCP tools ride content too.
                from ..mcp.media_passthrough import flatten_result_content

                content = flatten_result_content(
                    tool_result.content,
                    tool_name=tc.name,
                    server_name=tool_info.server_name,
                )
                if not content:
                    content = tool_result.error or "Tool execution failed (no output)"
                failed = not tool_result.success
                if failed:
                    logger.warning(f"Tool '{tc.name}' returned error: {content[:200]}")
            except Exception as e:
                logger.error(f"Tool execution error for '{tc.name}': {e}")
                content = json.dumps({"error": str(e)})
                if records_usage and tool_result is None:
                    # The call itself raised (e.g. no answer in time): a failure.
                    self._dispatch(
                        "on_tool_use",
                        tc.name,
                        tc.arguments,
                        None,
                        False,
                        int((time.perf_counter() - call_started) * 1000),
                        str(e),
                    )

            whole = content
            # What a built-in tool read from storage is never stored again.
            if not (is_built_in and is_retrieval_tool(tool_info.name)):
                content = self.handle_oversized_tool_output(
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    content=content,
                    task_context=task_context,
                )

            results.append(Message(
                role=MessageRole.TOOL,
                content=content,
                tool_call_id=tc.id,
                name=tc.name,
                failed=failed,
                full_output=whole if whole != content else None,
            ))

        return results

    def handle_oversized_tool_output(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        content: str,
        task_context: str = "",
    ) -> str:
        """
        Apply storage + compression to a tool result if it exceeds the
        size threshold, returning the (possibly summarized) content with
        a retrieval hint pointing to the stored key. An agent that cannot
        call the retrieval tools gets the result itself, up to the threshold.

        Used by both ``_execute_tool_calls`` (regular tool path) and the
        Agent Alloy delegation path so the supervisor sees the same
        ``read_stored_output``/``tool_output_query`` affordances when a
        specialist returns a large response.
        """
        max_chars = self.config.max_tool_result_chars
        original_len = len(content)
        if original_len <= max_chars:
            return content

        if self.config.store_oversized_results and self.can_call("read_stored_output"):
            storage_key = store_tool_output(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                content=content,
                ttl_seconds=self.config.tool_output_ttl_seconds,
            )
            if storage_key:
                compressed_preview = None
                if self.config.compress_tool_outputs:
                    try:
                        compressor = get_compressor()
                        cr = compressor.compress_sync(
                            tool_name=tool_name,
                            tool_output=content,
                            task_context=task_context,
                            preferred_fallback=self.config.default_model,
                        )
                        if cr.success and cr.compressed_text:
                            compressed_preview = cr.compressed_text
                            logger.info(
                                f"Compressed tool output for '{tool_name}': "
                                f"{original_len:,} -> {cr.compressed_chars:,} chars "
                                f"({cr.tokens_used} tokens)"
                            )
                    except Exception as e:
                        logger.warning(f"Compression failed for '{tool_name}', using preview: {e}")

                tool_hint = (
                    f"Retrieval tools for key=\"{storage_key}\":\n"
                    f"- read_stored_output(key, offset=0, limit=12000) — paginated raw content\n"
                    f"- tool_output_query(key, query) — semantic search (best for finding specific info)\n"
                    f"- tool_output_section(key) — list/access named sections\n"
                    f"- tool_output_path(key, jsonpath) — JSON path query\n"
                    f"TIP: Prefer query/section/path over reading raw content."
                )
                if compressed_preview:
                    body = (
                        f"{compressed_preview}\n\n"
                        f"[COMPRESSED SUMMARY - {original_len:,} chars total]\n"
                        f"{tool_hint}"
                    )
                else:
                    preview = content[:1000] + "..." if len(content) > 1000 else content
                    body = (
                        f"{preview}\n\n"
                        f"[OUTPUT STORED - {original_len:,} chars total]\n"
                        f"{tool_hint}"
                    )
                logger.info(
                    f"Stored tool result for '{tool_name}' in Redis: {storage_key} ({original_len:,} chars)"
                )
                return body

        # Fall back to truncation (Redis unavailable, storage disabled, or no way to read on)
        truncated_content = content[:max_chars]
        logger.info(f"Truncated tool result for '{tool_name}': {original_len:,} -> {max_chars:,} chars")
        return (
            f"{truncated_content}\n\n"
            f"[OUTPUT TRUNCATED - {original_len:,} chars total, showing first {max_chars:,}]"
        )

    def _complete_with_tools(
        self,
        provider,
        model_id: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        *,
        max_context_tokens: int | None = None,
        **kwargs: Any,
    ) -> tuple[CompletionResult, list[str]]:
        """
        Call provider.complete() in a tool-use loop.

        If the model returns tool_calls, execute them, append results to
        messages, and call again — up to max_tool_rounds iterations.
        ``max_context_tokens`` is the in-turn trajectory-compression ceiling;
        callers that resolved the model's real window pass it (``chat()``),
        others fall back to the conservative ``config.max_context_tokens``.

        Returns:
            (final CompletionResult, list of tool names used)
        """
        tools_used: list[str] = []
        trajectory_limit = max_context_tokens or self.config.max_context_tokens
        
        for _ in range(self.config.max_tool_rounds):
            # Provider.complete is async; bridge it to this sync path (used by
            # the non-streaming chat + background worker). 10 min covers slow
            # local models pulling tools.
            result = run_coro_sync(
                provider.complete(
                    messages,
                    model_id,
                    tools=tools,
                    tool_choice="auto" if tools else None,
                    **kwargs,
                ),
                timeout=600.0,
            )
            
            if not result.tool_calls:
                return result, tools_used
            
            # Model wants to call tools — build assistant + tool messages
            tools_used.extend(tc.name for tc in result.tool_calls)
            
            # Add the assistant message with tool_calls attached
            messages.append(Message(
                role=MessageRole.ASSISTANT,
                content=result.content or "",
                tool_calls=[
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in result.tool_calls
                ],
            ))
            
            # Extract task context from last user message for compression
            task_context = ""
            for msg in reversed(messages):
                if msg.role == MessageRole.USER:
                    task_context = msg.content[:500]
                    break

            # Execute and append results
            tool_messages = self._execute_tool_calls(result.tool_calls, task_context=task_context)
            messages.extend(tool_messages)

            logger.info(
                f"Tool round: executed {len(result.tool_calls)} tools "
                f"({', '.join(tc.name for tc in result.tool_calls)})"
            )

            # Trajectory compression: consolidate older rounds if context is growing large
            from ..streaming.trajectory_compression import compress_trajectory
            if compress_trajectory(
                messages, trajectory_limit, task_context,
                active_model=self.config.default_model,
            ):
                logger.info("Trajectory compressed, continuing with reduced context")

        # Exhausted rounds — do one final call without tools
        logger.warning(f"Reached max tool rounds ({self.config.max_tool_rounds})")
        result = run_coro_sync(provider.complete(messages, model_id, **kwargs), timeout=600.0)
        return result, tools_used

    def chat(
        self,
        message: str,
        session_id: str | None = None,
        profile_id: str | None = None,
        **kwargs: Any,
    ) -> AgentResult:
        """
        Handle a conversational message.

        Maintains context across messages within a session.

        Args:
            message: The user message
            session_id: Optional session ID for context
            profile_id: Optional prompt profile ID to use
            **kwargs: Additional parameters

        Returns:
            AgentResult with the response
        """
        task_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        # Get or create session — use the process-wide singleton so history
        # survives across per-request Agent instances.
        from .session import get_session_manager
        self._session_manager = get_session_manager()

        session = self._session_manager.get_or_create(session_id)
        conversation_id = session_id or session.id

        # Rehydrate a cold session (new process / evicted / a queued background
        # job picking up an existing conversation) from durable history before
        # the new turn is appended. Idempotent — a no-op on an already-live or
        # already-hydrated session — so it never clobbers in-process state. This
        # is what makes the background-chat path resume warm (the interactive
        # stream hydrates separately in views.py).
        try:
            from .conversation_history import hydrate_session_from_history
            hydrate_session_from_history(session, conversation_id, token_budget=10_000_000)
        except Exception as _hy_err:  # pragma: no cover - DB offline
            logger.debug(f"Session rehydration skipped: {_hy_err}")

        # Update memory with conversation context if available
        if self.memory:
            self.memory.conversation_id = conversation_id

        # Add user message to session (full message for history)
        user_message = Message(role=MessageRole.USER, content=message)
        session.add_message(user_message)

        # Store user turn in memory (full message)
        if self.hooks:
            user_turn = Turn(
                conversation_id=conversation_id,
                index=len(session.get_messages()) - 1,
                role="user",
                content=message,
            )
            self._dispatch("on_turn", user_turn)

        # Get context from session (excluding current message for the prompt)
        context = session.get_messages()[:-1]

        # Retrieve relevant memories for context injection
        memory_bundle = None
        if self.memory:
            try:
                memory_bundle = self.memory.recall(
                    query=message,
                    top_k=self.config.memory_top_k,
                    time_window_hours=self.config.memory_time_window_hours,
                )
            except Exception as e:
                logger.warning(f"Failed to retrieve memories: {e}")

        try:
            provider, model_id, _ = self.resolve_model()

            # Budget-fit assembly (window-aware): this path previously dumped
            # the ENTIRE rehydrated session into the prompt — a long resumed
            # conversation could exceed the provider window outright. Resolve
            # the model's real window (per-model overrides win, like the
            # streaming path) and fit the recent verbatim tail; persisted
            # compaction coverage (state digest / legacy summary) rides as a
            # system block so aged-out turns stay represented.
            from ..config import get_config_manager, get_context_limit_overrides
            from ..providers.capabilities import CATALOG_WARM_TIMEOUT, warm_catalog_for

            # Warm first, as the streaming path does: a registry reload leaves
            # the catalog empty, and a cold read is the provider's fallback
            # window (8192 for a 1M model) and tool support, not the model's.
            try:
                run_coro_sync(
                    warm_catalog_for(provider, model_id),
                    timeout=CATALOG_WARM_TIMEOUT + 5.0,
                )
            except Exception as e:  # noqa: BLE001 — a cold catalog must never fail the chat
                logger.debug(f"[chat] catalog warm skipped: {e}")
            caps = provider.get_capabilities(model_id)
            overrides = get_context_limit_overrides(model_id, provider.name)
            context_window = overrides.get("context_window") or caps.context_window
            max_tokens = kwargs.get("max_tokens", 2000)

            # Get system prompt from prompt manager
            from ..prompts import get_prompt_manager
            prompt_manager = get_prompt_manager()
            system_prompt = prompt_manager.get_system_prompt(
                profile_id=profile_id or self.config.prompt_profile_id,
                with_tools=self.has_tools(),
            )

            system_blocks = [Message(
                role=MessageRole.SYSTEM,
                content=system_prompt or "You are a helpful AI assistant.",
            )]
            try:
                from .conversation_state_storage import render_state_block
                coverage = render_state_block(conversation_id)
                if coverage:
                    system_blocks.append(
                        Message(role=MessageRole.SYSTEM, content=coverage)
                    )
            except Exception as st_err:  # pragma: no cover — Redis offline
                logger.debug(f"State block skipped (chat path): {st_err}")
            if session.summary:
                system_blocks.append(Message(
                    role=MessageRole.SYSTEM,
                    content=f"Earlier conversation summary: {session.summary}",
                ))

            from .context import ContextManager, ContextConfig
            if self._context_manager is None:
                self._context_manager = ContextManager(ContextConfig())
            cfg_mgr = get_config_manager()
            messages = self._context_manager.assemble_turn_context(
                system_blocks=system_blocks,
                history=context,
                new_message=Message(role=MessageRole.USER, content=self.message_for_model(message, session_id)),
                context_window=context_window,
                reserved_tokens=max_tokens + 2000,
                verbatim_ratio=float(cfg_mgr.get("context.verbatim_budget_ratio", 0.9)),
                recent_floor=int(cfg_mgr.get("context.recent_floor", 4)),
            )

            # Inject memories into context
            if memory_bundle:
                messages = self._context_manager.inject_memory(messages, memory_bundle)

            logger.info(f"Agent chat {task_id} using {model_id}")

            # Get MCP tools for function calling
            tools = self._get_tools_for_provider()

            result, tools_used = self._complete_with_tools(
                provider,
                model_id,
                messages,
                tools,
                max_context_tokens=max(context_window - max_tokens - 2000, 4096),
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=max_tokens,
            )

            # Parse output to extract thinking tags
            from .output_parser import parse_output
            parsed = parse_output(result.content)

            answer = parsed.content
            thinking = parsed.thinking
            total_tokens = result.usage.get("total_tokens", 0) if result.usage else 0

            # Add assistant response to session (store parsed content)
            session.add_message(Message(role=MessageRole.ASSISTANT, content=answer))

            # Post-turn compaction pre-warm — the SAME target gate as the
            # streaming path — so background/queued conversations keep their
            # digest fresh instead of growing until a later fit drops turns.
            try:
                from .session import compaction_uses_state
                input_budget = min(
                    int(context_window * float(
                        cfg_mgr.get("context.verbatim_budget_ratio", 0.9))),
                    context_window - (max_tokens + 2000),
                )
                threshold = int(input_budget * float(
                    cfg_mgr.get("context.summary_trigger_ratio", 0.85)))
                recent_floor = int(cfg_mgr.get("context.recent_floor", 4))
                if threshold > 0:
                    if compaction_uses_state(cfg_mgr):
                        run_coro_sync(self._session_manager.maybe_compact_to_state(
                            session.id, token_threshold=threshold,
                            recent_floor=recent_floor,
                        ))
                    else:
                        run_coro_sync(self._session_manager.maybe_update_summary(
                            session.id, token_threshold=threshold,
                            recent_floor=recent_floor,
                        ))
            except Exception as pw_err:  # noqa: BLE001 — never fail the turn
                logger.debug(f"Compaction pre-warm skipped (chat path): {pw_err}")

            total_time = (time.time() - start_time) * 1000

            # Store assistant turn in memory
            if self.hooks:
                assistant_turn = Turn(
                    conversation_id=conversation_id,
                    index=len(session.get_messages()) - 1,
                    role="assistant",
                    content=answer,
                    token_count=total_tokens,
                    agent_id=self.config.agent_id,
                    metadata={
                        "model": model_id,
                        "latency_ms": total_time,
                        "task_id": task_id,
                        "agent_name": self.config.name,
                    }
                )
                self._dispatch("on_turn", assistant_turn)

            return AgentResult(
                task_id=task_id,
                session_id=conversation_id,
                status=AgentStatus.COMPLETE,
                answer=answer,
                thinking=thinking,
                has_thinking=parsed.has_thinking,
                tools_used=tools_used,
                models_used=[self.config.default_model],
                total_tokens=total_tokens,
                total_time_ms=total_time,
            )

        except Exception as e:
            logger.error(f"Agent chat {task_id} failed: {e}")
            return AgentResult(
                task_id=task_id,
                session_id=conversation_id,
                status=AgentStatus.FAILED,
                answer=f"Sorry, I encountered an error: {str(e)}",
                total_time_ms=(time.time() - start_time) * 1000,
            )
    
    def get_status(self) -> dict[str, Any]:
        """Get the current agent status."""
        return {
            "name": self.config.name,
            "status": self.status.value,
            "config": {
                "default_model": self.config.default_model,
                "enable_memory": self.config.enable_memory,
                "enable_tools": self.config.enable_tools,
            },
        }
