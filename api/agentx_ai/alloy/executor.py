"""
AlloyExecutor — runs one in-flight delegation for a workflow.

The executor is constructed per chat request when ``workflow_id`` is set and
stashed on the supervising Agent as ``_active_alloy_executor``. The streaming
tool loop hands every ``delegate_to`` tool call to ``executor.delegate(...)``,
which spins up a specialist Agent, streams its tokens back as
``delegation_chunk`` SSE events, and returns the final accumulated content as
the supervisor's tool result.
"""

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING
from collections.abc import AsyncGenerator

if TYPE_CHECKING:
    from ..providers.pricing import CostEstimate
from uuid import uuid4

from ..agent.profiles import get_profile_manager
from ..agent.session import Session
from ..providers.base import Message, MessageRole
from .models import MemberRole, Workflow

logger = logging.getLogger(__name__)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _next_free_position(conversation_id: str) -> int | None:
    """The first turn position the conversation's transcript has not used, or None
    when the transcript cannot be read."""
    try:
        from sqlalchemy import text

        from ..kit.agent_memory.connections import get_postgres_session

        with get_postgres_session() as pg:
            highest = pg.execute(
                text("SELECT MAX(turn_index) FROM conversation_logs WHERE conversation_id = :cid"),
                {"cid": conversation_id},
            ).scalar()
        return 0 if highest is None else int(highest) + 1
    except Exception as e:  # noqa: BLE001 - the caller records nothing rather than guess a position
        logger.warning(f"Could not read the next turn position of {conversation_id!r}: {e}")
        return None


class _TurnPositions:
    """Hands the delegations of one chat turn their places in the conversation.

    A delegation's result is stored as a turn of the supervisor's conversation, so
    it needs a position nothing else holds. The transcript keeps one row per
    position and a second write there replaces the first: a result stored at a
    position counted from anything but the conversation (it used to be the number
    of delegations this executor had run, so 0, 1, 2 …) overwrote the
    conversation's opening turns.

    The first position is read from the transcript once; the rest follow it. One
    instance is shared by an executor and every executor nested under it, so
    branches running at once never take the same place.
    """

    def __init__(self, conversation_id: str) -> None:
        self._conversation_id = conversation_id
        self._next: int | None = None
        self._lock = asyncio.Lock()

    async def take(self) -> int | None:
        """The next free position, or None when it cannot be told (the caller then
        stores no turn)."""
        async with self._lock:
            if self._next is None:
                self._next = _next_free_position(self._conversation_id)
                if self._next is None:
                    return None
            position = self._next
            self._next += 1
            return position


def _effort_rounds(effort: str | None, fallback: int) -> int:
    """Resolve a dispatch's `effort` tier to a tool-round budget.

    The dispatching model only ever names a tier; the numbers come from
    `alloy.effort_tiers` config (operator-owned — never raw integers from
    prompt space). Unknown tier, missing map, or a non-positive value all
    fall back to the specialist's own default, so a bad dispatch can never
    zero out an agent's budget.
    """
    if not effort:
        return fallback
    try:
        from ..config import DEFAULT_EFFORT_TIERS, get_config_manager

        # Constant fallback: a pre-existing config.json predating the
        # `effort_tiers` key won't carry it (`_load` does NOT merge new
        # defaults) — the feature must not silently die on existing installs.
        tiers = get_config_manager().get("alloy.effort_tiers", None) or DEFAULT_EFFORT_TIERS
        rounds = int(tiers.get(str(effort).strip().lower(), 0))
        return rounds if rounds > 0 else fallback
    except Exception:  # noqa: BLE001 — a config hiccup must never break a dispatch
        return fallback


class AlloyExecutor:
    """Owns one in-flight workflow execution for a single supervising agent."""

    def __init__(
        self,
        supervisor_agent,
        session: Session,
        *,
        workflow: Workflow | None = None,
        channel: str | None = None,
        delegator_agent_id: str | None = None,
        max_delegation_depth: int = 3,
        max_parallel_delegations: int = 3,
        delegation_timeout_seconds: int = 300,
        non_blocking_enabled: bool = True,
        base_depth: int = 0,
        delegation_path: tuple[str, ...] | None = None,
        parent_delegation_id: str | None = None,
        turn_positions: _TurnPositions | None = None,
    ):
        """Owns one delegating agent's in-flight delegations.

        Two modes:
        - **Workflow** (Agent Alloy): pass ``workflow``; the shared channel and
          delegator id are derived from it and targets must be workflow
          specialists.
        - **Ad-hoc** (Phase 16.4): pass ``channel`` + ``delegator_agent_id``;
          any agent profile (except the delegator) is a valid target — gated to
          chain adjacency for org participants (Agentic Orgs).

        Chain nesting (Agentic Orgs): a NESTED executor (attached to a
        lead-specialist mid-delegation) carries per-instance immutables —
        ``base_depth`` (its delegations start there: the tool loop calls
        ``delegate()`` without a depth), ``delegation_path`` (agent_ids from the
        top-level delegator down to this executor's owner; the loop guard), and
        ``parent_delegation_id`` (stamped on its ``delegation_*`` events so the
        client nests them under the parent work order). Immutable per instance —
        one executor per branch — so concurrent fan-out never races shared state.
        """
        self.workflow = workflow
        self.supervisor = supervisor_agent
        self.session = session
        self.max_delegation_depth = max_delegation_depth
        self.max_parallel_delegations = max_parallel_delegations
        # Per-delegation wall-clock cap (enforced by the tool loop's drivers)
        # and the gate for offering `delegate_start` (background work orders).
        self.delegation_timeout_seconds = delegation_timeout_seconds
        self.non_blocking_enabled = non_blocking_enabled
        self.base_depth = base_depth
        self.parent_delegation_id = parent_delegation_id
        # `history` is appended from concurrent delegate() branches (fan-out);
        # guard slot allocation + append with a lock so Turn indices stay unique.
        self.history: list[dict] = []  # {target_agent_id, status, result_preview}
        self._history_lock = asyncio.Lock()
        # Where each delegation's result goes in the conversation. A nested executor
        # is handed its parent's, so every branch draws from one sequence.
        self._turn_positions = turn_positions or _TurnPositions(session.id)

        if workflow is not None:
            self.channel: str = workflow.shared_channel
            self.delegator_agent_id: str = workflow.supervisor_agent_id
        else:
            self.channel = channel or "_global"
            self.delegator_agent_id = delegator_agent_id or ""

        if delegation_path is not None:
            self.delegation_path: tuple[str, ...] = delegation_path
        else:
            self.delegation_path = (
                (self.delegator_agent_id,) if self.delegator_agent_id else ()
            )

    def _validate_target(
        self, target_agent_id: str, *, path: tuple[str, ...] = ()
    ) -> str | None:
        """Return an error string if ``target_agent_id`` is not delegable, else None."""
        # No self-delegation (both modes) — satisfies the Phase 16.4 safeguard
        # and is harmless for workflow supervisors (they never list themselves).
        # Checked before the loop guard so direct self-delegation keeps its
        # specific message (self is always on its own path).
        if target_agent_id == self.delegator_agent_id:
            return "an agent cannot delegate to itself"
        # Loop guard (both modes): a target already on the delegation path would
        # cycle (manager→lead→member→lead…) — reject categorically.
        if target_agent_id in path:
            return (
                f"delegation loop: {target_agent_id!r} is already in this "
                "delegation chain"
            )
        if self.workflow is not None:
            member = self.workflow.get_member(target_agent_id)
            if member is None or member.role != MemberRole.SPECIALIST:
                return f"agent_id {target_agent_id!r} is not a specialist in this workflow"
        else:
            if get_profile_manager().get_profile_by_agent_id(target_agent_id) is None:
                return f"no agent profile for agent_id {target_agent_id!r}"
            # Chain of command (Agentic Orgs): an org participant may only
            # delegate along its chain. Second enforcement point — the tool
            # enum is the first (INV: dual enforcement, one derivation source).
            from . import org_chart

            if (
                self.delegator_agent_id
                and org_chart.chain_of_command_enabled()
                and org_chart.in_org(self.delegator_agent_id)
            ):
                legal = {t.agent_id for t in org_chart.chain_targets(self.delegator_agent_id)}
                if target_agent_id not in legal:
                    return (
                        f"chain of command: {target_agent_id!r} is not adjacent to "
                        f"{self.delegator_agent_id!r} in the organization"
                    )
        return None

    def _chain_nesting_for(
        self,
        specialist_agent,
        target_agent_id: str,
        *,
        depth: int,
        path: tuple[str, ...],
        delegation_id: str,
    ) -> tuple[dict | None, AlloyExecutor | None]:
        """Chain nesting (Agentic Orgs): when the delegated specialist is itself
        a lead, return a ``delegate_to`` descriptor scoped to its own members
        plus a nested executor to run them — ``(None, None)`` otherwise.

        Nested runs are BLOCKING-ONLY in v1 (``non_blocking_enabled=False`` —
        no ``delegate_start`` work orders below the top level); members already
        on the delegation path are excluded (loop guard, enforced again at
        validation). Fan-out amplification (N leads × M members) is bounded by
        the depth ceiling — the documented v1 posture.

        The TARGET must be an org participant: a supervisor of a manager-less
        team stays a leaf specialist exactly as today (org-free installs are
        untouched — nesting is a chain-of-command feature).
        """
        from . import org_chart
        from .delegation_tool import _annotate_chain_hint, _build_descriptor

        if not org_chart.chain_of_command_enabled():
            return None, None
        if depth + 1 >= self.max_delegation_depth:
            return None, None
        try:
            if not org_chart.in_org(target_agent_id):
                return None, None
            down = [
                t for t in org_chart.chain_targets(target_agent_id)
                if t.relation == "down_member" and t.agent_id not in path
            ]
        except Exception as e:  # noqa: BLE001 - derivation must never kill a delegation
            logger.warning(f"Chain nesting derivation failed for {target_agent_id!r}: {e}")
            return None, None
        if not down:
            return None, None

        descriptor = _build_descriptor(
            [(t.agent_id, t.name, _annotate_chain_hint(t)) for t in down]
        )
        nested = AlloyExecutor(
            specialist_agent,
            self.session,
            channel=self.channel,
            delegator_agent_id=target_agent_id,
            max_delegation_depth=self.max_delegation_depth,
            max_parallel_delegations=self.max_parallel_delegations,
            delegation_timeout_seconds=self.delegation_timeout_seconds,
            non_blocking_enabled=False,
            base_depth=depth + 1,
            delegation_path=(*path, target_agent_id),
            parent_delegation_id=delegation_id,
            turn_positions=self._turn_positions,
        )
        return descriptor, nested

    async def delegate(
        self,
        target_agent_id: str,
        task: str,
        *,
        tool_call_id: str,
        depth: int = 0,
        mode: str = "await",
        parent_delegation_id: str | None = None,
        delegation_id: str | None = None,
        media: list[str] | None = None,
        delegation_path: list[str] | None = None,
        effort: str | None = None,
    ) -> AsyncGenerator[tuple[str, str]]:
        """
        Run one specialist for one task.

        Yields ``(sse_event_string, partial_text)`` tuples. The final
        ``partial_text`` value is the full specialist content and becomes the
        tool result returned to the supervisor.

        ``depth`` is the caller's delegation depth (0 at the top level). It is a
        parameter rather than instance state so concurrent fan-out branches do
        not race a shared counter; this delegation runs at ``depth + 1``.

        ``mode`` is ``"await"`` (blocking ``delegate_to``) or ``"background"``
        (``delegate_start`` work order). ``parent_delegation_id`` links a nested
        delegation to its parent (null at the top level — reserved for the
        delegation tree). ``delegation_id`` may be pre-minted by the caller so a
        dispatch receipt can cite it before this generator first yields.

        ``media`` is an optional list of **document_ids** the supervisor handed
        over (images/audio). They resolve + access-check via the neutral seam
        (``agent.media_input.resolve_media_docs``) and are delivered inside the
        specialist's FIRST message, capability-gated — the load-bearing case is
        a direct-input specialist (image model, direct mode) that has no tool
        loop and can only receive context upfront.

        ``effort`` is the dispatcher-chosen tier name sizing this task's
        tool-round budget (``alloy.effort_tiers`` config resolves it
        server-side via ``_effort_rounds``; None/unknown ⇒ the specialist's
        own default).
        """
        # A caller-minted id lets the tool loop cite the work order in its
        # dispatch receipt before this generator first yields.
        delegation_id = delegation_id or uuid4().hex[:8]
        # Chain nesting: the tool loop calls delegate() without depth/path/parent
        # kwargs (test-fake compatibility) — a nested executor supplies its own
        # per-instance defaults; the top-level executor's are 0 / (delegator,) / None.
        depth = depth if depth else self.base_depth
        path = tuple(delegation_path) if delegation_path is not None else self.delegation_path
        parent_delegation_id = parent_delegation_id or self.parent_delegation_id

        def _reject_payload(err: str) -> dict:
            return {
                "delegation_id": delegation_id,
                "target_agent_id": target_agent_id,
                "tool_call_id": tool_call_id,
                "status": "failed",
                "error": err,
                "result_preview": "",
                "mode": mode,
                "parent_delegation_id": parent_delegation_id,
            }

        # ------- validate target -------
        err = self._validate_target(target_agent_id, path=path)
        if err is not None:
            yield _sse("delegation_complete", _reject_payload(err)), \
                f"[delegation rejected: {err}]"
            return

        if depth >= self.max_delegation_depth:
            err = f"max delegation depth ({self.max_delegation_depth}) reached"
            yield _sse("delegation_complete", _reject_payload(err)), \
                f"[delegation rejected: {err}]"
            return

        # ------- resolve specialist profile -------
        pm = get_profile_manager()
        profile = next(
            (p for p in pm.list_profiles() if p.agent_id == target_agent_id),
            None,
        )
        if profile is None:
            err = f"no profile found for agent_id {target_agent_id!r}"
            yield _sse("delegation_complete", _reject_payload(err)), \
                f"[delegation rejected: {err}]"
            return

        # ------- announce -------
        yield _sse("delegation_start", {
            "delegation_id": delegation_id,
            "target_agent_id": target_agent_id,
            "tool_call_id": tool_call_id,
            "task": task[:500],
            "depth": depth + 1,
            "supervisor_agent_id": self.delegator_agent_id,
            "shared_channel": self.channel,
            "mode": mode,
            "parent_delegation_id": parent_delegation_id,
        }), ""

        # ------- create child goal (best effort) -------
        child_goal_id: str | None = None
        memory_for_goal = getattr(self.supervisor, "memory", None)
        if memory_for_goal is not None:
            try:
                from ..kit.agent_memory.models import Goal
                goal = Goal(
                    id=str(uuid4()),
                    description=f"[delegation→{target_agent_id}] {task[:400]}",
                    status="active",
                    priority=3,
                    channel=self.channel,
                )
                memory_for_goal.add_goal(goal)
                child_goal_id = goal.id
            except Exception as e:
                logger.warning(f"Failed to create delegation goal: {e}")

        # ------- build specialist agent -------
        from ..agent.core import Agent, AgentConfig
        from ..streaming.tool_loop import streaming_tool_loop, ToolLoopResult

        profile_allowed = getattr(profile, "allowed_tools", None)
        profile_blocked = getattr(profile, "blocked_tools", None)
        specialist_config = AgentConfig(
            name=profile.name,
            user_id=self.supervisor.config.user_id,
            default_model=profile.default_model or self.supervisor.config.default_model,
            agent_id=profile.agent_id,
            prompt_profile_id=profile.prompt_profile_id,
            memory_channel=self.channel,
            enable_memory=profile.enable_memory,
            enable_tools=profile.enable_tools,
            max_tool_rounds=self.supervisor.config.max_tool_rounds,
            # Phase 18.2 parity: the specialist's own per-profile tool gating
            # applies inside a delegation too (previously dropped here).
            allowed_tools=list(profile_allowed) if profile_allowed is not None else None,
            blocked_tools=list(profile_blocked) if profile_blocked else None,
            # Parity with the direct chat path: a direct-mode specialist behaves the
            # same inside a delegation (image-only routing below is capability-driven
            # and doesn't depend on this flag, but keep the two paths aligned).
            direct_mode=getattr(profile, "direct_mode", False),
        )
        specialist = Agent(specialist_config)
        # LEAF specialists do not re-delegate: giving them `delegate_to` creates
        # a self-referential descriptor and routinely confuses smaller models
        # into emitting fake delegation JSON as their assistant text.
        # Chain nesting (Agentic Orgs) is the one exception: a specialist that
        # LEADS a team gets a `delegate_to` scoped to its own members, executed
        # by a nested executor attached below (the specialist's tool loop routes
        # delegate_to via `_active_alloy_executor`).
        nested_descriptor, nested_executor = self._chain_nesting_for(
            specialist, target_agent_id,
            depth=depth, path=path, delegation_id=delegation_id,
        )
        if nested_executor is not None:
            specialist._active_alloy_executor = nested_executor  # type: ignore[attr-defined]

        # ------- resolve handed-over media (document ids → typed refs) -------
        # Same access rule as view_image: attached workspace or the user's Home.
        # Unusable ids become notes appended to the task, never failures.
        from ..agent.media_input import resolve_media_docs
        from ..mcp.internal_context import current_context as _cur_ctx
        _octx = _cur_ctx()
        media_images, media_audio, media_notes = resolve_media_docs(
            media,
            user_id=_octx.user_id if _octx else (self.supervisor.config.user_id or "default"),
            workspace_id=_octx.workspace_id if _octx else None,
        )

        # ------- compose specialist messages -------
        messages = self._build_specialist_messages(profile, task, specialist)

        # ------- pick provider + tool list -------
        provider, model_id, _ = specialist.registry.resolve_with_fallback(
            specialist.config.default_model
        )

        # ------- capability-gate the media onto the specialist's first message ----
        # The exact chat-turn gates (media_input): vision refs ride only a seeing
        # model; audio rides natively or degrades to an inline transcript. The
        # gated refs/lines land on the LAST message (the user-role task) so a
        # direct-input specialist — no tools, no harness — still gets everything.
        if media_images or media_audio or media_notes:
            from ..agent.media_input import (
                gate_audio_input, gate_vision_images, model_accepts_audio,
                model_accepts_vision,
            )

            def _noop_emit(*_a, **_k) -> None:  # delegation has no status feed
                return None

            sees = await model_accepts_vision(provider, model_id)
            gated_images = gate_vision_images(media_images, sees, _noop_emit)
            hears = await model_accepts_audio(provider, model_id)
            gated_audio, transcript_lines = await gate_audio_input(
                media_audio, hears, _noop_emit,
            )
            extra_lines = list(transcript_lines)
            if media_images and not sees:
                extra_lines.append(
                    f"[{len(media_images)} image(s) were handed over, but this "
                    "model can't see images]"
                )
            extra_lines += [f"[{n}]" for n in media_notes]

            last = messages[-1]
            content = last.content
            if extra_lines:
                content = (content + "\n\n" + "\n".join(extra_lines)).strip()
            messages[-1] = last.model_copy(update={
                "content": content,
                "images": gated_images or None,
                "audio": gated_audio or None,
            })
        # An image-OUTPUT-only specialist (e.g. gemini-flash-image, flux) makes a
        # picture, not text. Its chat completion carries the image in a field the tool
        # loop ignores (StreamChunk has no image field) → "empty completion" and no
        # image. Route it through the same generate→store→exhibit seam the direct chat
        # path uses so the delegated image actually renders. Never raises.
        from ..agent.image_gen import model_outputs_image
        image_only = await model_outputs_image(provider, model_id)
        tools = None if image_only else (
            specialist._get_tools_for_provider() if profile.enable_tools else None
        )
        # Chain nesting: offer the members-scoped delegate_to even when the
        # lead-specialist's other tools are off (parity with the main chat
        # path, which appends delegation descriptors independently of
        # enable_tools). Image-only specialists never delegate.
        if not image_only and nested_descriptor is not None:
            tools = list(tools or []) + [{
                "type": "function",
                "function": {
                    "name": nested_descriptor["name"],
                    "description": nested_descriptor["description"],
                    "parameters": nested_descriptor["input_schema"],
                },
            }]

        # ------- stream specialist run -------
        # Bind a specialist-scoped internal-tool context for the duration of the
        # run. The outer chat turn's binding does reach us via contextvars, but
        # it attributes tool usage (usage ledger, checkpoints, doc writes) to
        # the SUPERVISOR and breaks entirely for ambient-less callers. Inherit
        # user/conversation/workspace from the outer binding, re-scope
        # agent_id/channel to the specialist.
        from ..mcp.internal_context import (
            InternalToolContext, current_context, set_context, reset_context,
        )
        outer_ctx = current_context()
        _uid = outer_ctx.user_id if outer_ctx else (self.supervisor.config.user_id or "default")
        _conv = outer_ctx.conversation_id if outer_ctx else self.session.id
        _ws = outer_ctx.workspace_id if outer_ctx else None
        ctx_token = set_context(InternalToolContext(
            user_id=_uid,
            channel=self.channel,
            agent_id=profile.agent_id,
            conversation_id=_conv,
            workspace_id=_ws,
        ))

        accumulated = ""
        status = "success"
        error: str | None = None
        # Exhibit wires the specialist produced (generate_image/present_exhibit)
        # that we forwarded to the client — used for the tool-result note and
        # the delegation_complete payload (persistence seam).
        forwarded_exhibits: list[dict] = []
        loop_result = ToolLoopResult()
        t0 = time.perf_counter()
        try:
            if image_only:
                # Image-generation delegation (no tool loop): the task is the prompt,
                # and any handed-over images become image-to-image inputs (edit/
                # restyle/variation) — the case that made media-less delegation
                # debilitating for image workflows.
                from ..agent.image_gen import generate_image_exhibit
                res = await generate_image_exhibit(
                    task, provider=provider, model=model_id,
                    exhibit_id=f"exh_img_{delegation_id}",
                    workspace_id=_ws, user_id=_uid,
                    conversation_id=_conv, agent_id=profile.agent_id,
                    input_refs=media_images or None,
                )
                if res["exhibit_wire"] is not None:
                    forwarded_exhibits.append(res["exhibit_wire"])
                    # Forwarded top-level so the client renders the image + attaches the
                    # workspace, exactly like the main loop (and it rides the
                    # delegation_complete persistence seam via forwarded_exhibits).
                    yield _sse("exhibit", res["exhibit_wire"]), accumulated
                    if res["workspace_id"]:
                        yield _sse("workspace_attached", {"workspace_id": res["workspace_id"]}), accumulated
                    # Reference the image by id (so a genuinely vision-capable
                    # supervisor CAN view_image it), but don't *instruct* viewing:
                    # provider vision flags are unreliable (e.g. OpenRouter reports
                    # kimi-latest as vision-capable, but it degenerates on real image
                    # input), and pushing such a model to view melts it down. The image
                    # is already shown to the user above, so the note is informational.
                    accumulated = (
                        f"🖼️ Generated an image — shown to the user above "
                        f"(document_id: {res['doc_id']})."
                    )
                else:
                    # Generation/exhibit failure — surface the note; don't hard-fail the
                    # turn (mirrors the direct chat path).
                    accumulated = res["note"]
            else:
              async for event_str in streaming_tool_loop(
                provider, model_id, messages, tools, specialist,
                temperature=profile.temperature,
                max_tokens=4096,
                # Per-dispatch effort tier sizes this task's budget; the
                # specialist's own default is the floor state (no tier given).
                max_tool_rounds=_effort_rounds(
                    effort, specialist.config.max_tool_rounds,
                ),
                task_context=task,
                emit_trajectory_info=False,
                result=loop_result,
              ):
                # Re-wrap every nested event as a delegation-scoped event so
                # the specialist's activity stays inside the delegation card
                # rather than fragmenting the supervisor's chat flow.
                event_name, _, payload = event_str.partition("\n")
                event_name = event_name.removeprefix("event: ").strip()
                data_line = payload.split("data: ", 1)[1].rstrip() if "data: " in payload else "{}"
                try:
                    inner = json.loads(data_line)
                except json.JSONDecodeError:
                    inner = {}

                if event_name == "chunk":
                    yield _sse("delegation_chunk", {
                        "delegation_id": delegation_id,
                        "target_agent_id": target_agent_id,
                        "content": inner.get("content", ""),
                    }), accumulated
                elif event_name == "tool_call":
                    yield _sse("delegation_tool_call", {
                        "delegation_id": delegation_id,
                        "target_agent_id": target_agent_id,
                        "tool": inner.get("tool"),
                        "tool_call_id": inner.get("tool_call_id"),
                        "arguments": inner.get("arguments", {}),
                    }), accumulated
                elif event_name == "tool_result":
                    yield _sse("delegation_tool_result", {
                        "delegation_id": delegation_id,
                        "target_agent_id": target_agent_id,
                        "tool": inner.get("tool"),
                        "tool_call_id": inner.get("tool_call_id"),
                        "content": inner.get("content", ""),
                        "success": inner.get("success", True),
                        "duration_ms": inner.get("duration_ms"),
                    }), accumulated
                elif event_name in ("exhibit", "workspace_attached"):
                    # Multimodal output is conversation-level: pass it through
                    # TOP-LEVEL, unchanged, so the client renders the exhibit
                    # and auto-attaches the workspace exactly like the main
                    # loop (zero client changes). The card lands right under
                    # the streaming delegation card.
                    if event_name == "exhibit" and len(forwarded_exhibits) < 5:
                        forwarded_exhibits.append(inner)
                    yield event_str, accumulated
                elif event_name.startswith("delegation_"):
                    # Chain nesting (Agentic Orgs): a lead-specialist working its
                    # members emits its own delegation_* stream. Pass it through
                    # top-level UNCHANGED — the events carry their own
                    # delegation_id + parent_delegation_id, so the client nests
                    # them under this work order (buildDelegationTree).
                    if event_name == "delegation_complete":
                        # The nested complete owns persistence of its exhibits
                        # (they streamed through the exhibit branch above first)
                        # — drop them from OUR forwarded set to avoid double
                        # persistence on this delegation's complete event.
                        nested_ids = {
                            e.get("id")
                            for e in (inner.get("exhibits") or [])
                            if isinstance(e, dict)
                        }
                        if nested_ids:
                            forwarded_exhibits[:] = [
                                e for e in forwarded_exhibits
                                if e.get("id") not in nested_ids
                            ]
                    yield event_str, accumulated
                # Drop info/status/other events — they would create top-level cards.
                accumulated = loop_result.content
        except Exception as e:
            logger.exception(f"Specialist {target_agent_id} failed during delegation")
            status = "failed"
            error = str(e)
            accumulated = accumulated or f"[delegation failed: {error}]"
        finally:
            reset_context(ctx_token)
        duration_ms = (time.perf_counter() - t0) * 1000

        async with self._history_lock:
            self.history.append({
                "target_agent_id": target_agent_id,
                "status": status,
                "result_preview": accumulated[:200],
            })
        # ------- cost estimate (reuses the supervisor done-event path) -------
        cost: CostEstimate | None = None
        try:
            from ..providers.pricing import estimate_cost
            caps = provider.get_capabilities(model_id)
            cost = estimate_cost(caps, loop_result.tokens_in, loop_result.tokens_out)
        except Exception as e:
            logger.warning(f"Failed to estimate delegation cost: {e}")

        # ------- record result in shared channel + close goal -------
        # Store the full accumulated specialist output (no pre-truncation):
        # recall is responsible for budgeting, not the storage layer.
        if memory_for_goal is not None:
            # The result's place in the conversation: the next position nothing holds,
            # not this delegation's place in `history` (see `_TurnPositions`). None when
            # the transcript cannot be read; no turn is stored then. Asked for only
            # here: a supervisor without memory stores no turn, so it has no position
            # to ask for and no transcript to read.
            turn_index = await self._turn_positions.take()
            try:
                if turn_index is None:
                    raise LookupError("the conversation's next free position could not be read")
                from ..kit.agent_memory.models import Turn
                delegation_metadata = {
                    "delegation_id": delegation_id,
                    "agent_id": target_agent_id,
                    "agent_name": profile.name,
                    "task": task[:500],
                    "tokens_input": loop_result.tokens_in,
                    "tokens_output": loop_result.tokens_out,
                }
                # Carry the cost into the turn metadata (parity with the chat path)
                # so it persists and the usage backfill can read it.
                if cost is not None:
                    delegation_metadata["cost_estimate"] = cost["cost_total"]
                    delegation_metadata["cost_currency"] = cost["currency"]
                    delegation_metadata["pricing_snapshot"] = cost["pricing_snapshot"]
                # Frame it as a delegation (not a bare summary): on cold rehydration
                # `load_recent_turns` drops the tool_call/tool_result rows, so this
                # assistant turn is the ONLY surviving trace — without the framing the
                # supervisor just sees "a summary was generated", never that it
                # delegated (who + what). The task is otherwise lost with the tool rows.
                memory_for_goal.store_turn(Turn(
                    conversation_id=self.session.id,
                    index=turn_index,
                    role="assistant",
                    content=f"[Delegated to {profile.name}] Task: {task[:200]}\nResult: {accumulated}",
                    channel=self.channel,
                    # Attribute the turn to the specialist so its self-knowledge
                    # consolidates into the specialist's own _self_ channel.
                    agent_id=target_agent_id,
                    metadata=delegation_metadata,
                ))
            except Exception as e:
                logger.warning(f"Failed to store delegation turn: {e}")

            # Cost ledger (Foundation #5): record the specialist's spend, keyed by
            # the same turn_index so the history backfill upserts (no double-count).
            try:
                from ..agent.usage_ledger import record_usage, turn_ref
                _cost = None
                if cost is not None:
                    _cost = {
                        "cost_total": cost["cost_total"],
                        "currency": cost["currency"],
                        "pricing_snapshot": cost["pricing_snapshot"],
                    }
                record_usage(
                    source="alloy",
                    model=model_id,
                    provider=provider.name,
                    conversation_id=self.session.id,
                    agent_id=target_agent_id,
                    units={
                        "tokens_in": loop_result.tokens_in,
                        "tokens_out": loop_result.tokens_out,
                        "tokens_total": loop_result.tokens_in + loop_result.tokens_out,
                    },
                    cost=_cost,
                    ref=turn_ref(self.session.id, turn_index),
                )
            except Exception as _uerr:  # pragma: no cover - best-effort
                logger.debug(f"alloy usage-ledger record skipped: {_uerr}")
        if child_goal_id and memory_for_goal is not None:
            try:
                memory_for_goal.complete_goal(
                    child_goal_id,
                    status="completed" if status == "success" else "blocked",
                    result=accumulated[:500] if accumulated else None,
                )
            except Exception as e:
                logger.warning(f"Failed to close delegation goal: {e}")

        yield _sse("delegation_complete", {
            "delegation_id": delegation_id,
            "target_agent_id": target_agent_id,
            "tool_call_id": tool_call_id,
            "status": status,
            "error": error,
            "result_preview": accumulated[:500],
            # Exhibit wires the specialist produced (already forwarded live as
            # top-level `exhibit` events) — the outer loop persists these as
            # synthetic present_exhibit turns so reload rebuilds the cards.
            "exhibits": forwarded_exhibits or None,
            "tokens_input": loop_result.tokens_in,
            "tokens_output": loop_result.tokens_out,
            "duration_ms": duration_ms,
            "cost_estimate": cost["cost_total"] if cost else None,
            "cost_currency": cost["currency"] if cost else None,
            "pricing_snapshot": cost["pricing_snapshot"] if cost else None,
            "mode": mode,
            "parent_delegation_id": parent_delegation_id,
        }), accumulated

    # ------------------------------------------------------------------

    def _build_specialist_messages(self, profile, task: str, specialist) -> list[Message]:
        """Compose a self-contained message list for the specialist."""
        from ..prompts import get_prompt_manager

        pm = get_prompt_manager()
        system_prompt = pm.get_system_prompt(
            profile_id=profile.prompt_profile_id,
            agent_name=profile.name,
            agent_system_prompt=profile.system_prompt,
        )

        messages: list[Message] = [
            Message(
                role=MessageRole.SYSTEM,
                content=(
                    (system_prompt or "You are a specialist agent.")
                    + "\n\nYou are operating as part of a multi-agent conversation. "
                    "You were delegated this task by another agent and do not "
                    "have access to the user's original conversation. Focus on "
                    "completing the task and return a concise, complete answer."
                ),
            )
        ]

        # Project context: the executor rebinds the specialist's tool context to the
        # parent conversation's workspace (so its project tools operate on it), but a
        # self-contained specialist is otherwise never TOLD it's in a project. Surface
        # the same identity + instructions the main agent gets (the outer supervisor
        # context is still active here — the specialist rebind happens after this
        # builds) so it reaches for project tools (not external filesystem) and follows
        # the user's project instructions.
        try:
            from ..mcp.internal_context import current_context
            _ctx = current_context()
            _ws_id = _ctx.workspace_id if _ctx else None
            if _ws_id:
                from ..kit.workspaces.retrieval import (
                    render_instructions_block,
                    render_project_identity_block,
                )
                identity = render_project_identity_block(_ws_id)
                if identity:
                    messages.append(Message(role=MessageRole.SYSTEM, content=identity))
                instructions = render_instructions_block(_ws_id)
                if instructions:
                    messages.append(Message(role=MessageRole.SYSTEM, content=instructions))
        except Exception as e:  # best-effort — project awareness must never fail the delegation
            logger.debug(f"Specialist project-context injection skipped: {e}")

        # Inject relevant memories from the shared channel if memory is up.
        memory = specialist.memory if profile.enable_memory else None
        if memory is not None:
            try:
                bundle = memory.recall(
                    query=task,
                    top_k=specialist.config.memory_top_k,
                    time_window_hours=specialist.config.memory_time_window_hours,
                )
                if bundle:
                    ctx = bundle.to_context_string(
                        turn_char_limit=specialist.config.memory_recall_turn_chars,
                        max_turns=specialist.config.memory_recall_max_turns,
                    )
                    if ctx:
                        messages.append(Message(
                            role=MessageRole.SYSTEM,
                            content=f"Shared workflow memory:\n{ctx}",
                        ))
            except Exception as e:
                logger.warning(f"Specialist memory recall failed: {e}")

        messages.append(Message(role=MessageRole.USER, content=task))
        return messages
