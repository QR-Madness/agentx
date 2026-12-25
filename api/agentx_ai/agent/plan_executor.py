"""
Plan Execution Engine.

Iterates TaskPlan subtasks respecting dependency order, executing each
via the provider's streaming or synchronous completion with tool-use loops.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any
from collections.abc import AsyncGenerator
from uuid import uuid4

from ..providers.base import Message, MessageRole
from .planner import (
    SubtaskStatus,
    TaskPlan,
    Subtask,
    build_plan_card,
    classify_result,
    subtask_status,
)

logger = logging.getLogger(__name__)


def _sse(event: str, data: dict) -> str:
    """Format a Server-Sent Event string."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@dataclass
class PlanResult:
    """Accumulated outputs of a streaming plan run, owned by the caller.

    Mirrors ``ToolLoopResult``: the caller pre-allocates one and passes it into
    ``execute_streaming(result=…)`` so the executor's outputs are a single typed
    contract rather than scattered ``self.*`` attributes (which silently dropped
    the steers field before this existed).
    """
    full_content: str = ""
    tools_used: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    steers: list[dict] = field(default_factory=list)
    plan_id: str = ""


class PlanExecutor:
    """
    Executes a TaskPlan by iterating subtasks with dependency ordering.

    For each subtask, builds a self-contained message list and runs
    through the provider's completion with tool-use support.
    """

    def __init__(self, agent, state_store):
        """
        Args:
            agent: Agent instance (provides provider registry, MCP client, tool execution)
            state_store: PlanStateStore for Redis progress tracking
        """
        self.agent = agent
        self.state = state_store
        # Conversation context inherited from the chat request. Set per-call
        # via execute()/execute_streaming(); subtasks reuse only the system
        # framing, synthesis reuses the full thread.
        self.conversation_context: list[Message] = []

    def _complete_subtask_goal(
        self,
        subtask: Subtask,
        status: str,
        result: str | None = None,
    ) -> None:
        """Update the memory goal linked to a subtask, if one exists."""
        if not subtask.goal_id:
            return
        # Route through the agent's hook seam (MemoryRecorder subscribes). This
        # is a goal-state update only — not a task-completion event, so it does
        # not trigger reflection.
        self.agent._dispatch("on_goal_complete", subtask.goal_id, status, result)

    def _complete_plan_goal(
        self,
        plan: TaskPlan,
        status: str,
        result: str | None = None,
    ) -> None:
        """Update the memory goal linked to the plan itself, if one exists."""
        if not plan.goal_id:
            return
        # Same hook seam as the subtask goals: a goal-state update only.
        self.agent._dispatch("on_goal_complete", plan.goal_id, status, result)

    def _close_open_goals(self, plan: TaskPlan, status: str, result: str) -> None:
        """Close the goal of every subtask that has not completed, then the plan's.

        Goal-state updates only: the subtasks themselves are left as they are, so
        a stopped plan keeps its pending steps for a resume.
        """
        for step in plan.steps:
            if not step.completed:
                self._complete_subtask_goal(step, status, result)
        self._complete_plan_goal(plan, status, result)

    def _settle_plan_goal(self, plan: TaskPlan) -> None:
        """Settle the plan's goal from its subtasks once the step loop has ended.

        The plan's goal is ``completed`` when at least one subtask completed and
        ``blocked`` when none did. A subtask the loop ended without running has
        its goal closed as ``abandoned``.
        """
        done = sum(
            1 for step in plan.steps if subtask_status(step) == SubtaskStatus.COMPLETE
        )
        for step in plan.steps:
            if not step.completed:
                self._complete_subtask_goal(
                    step, "abandoned", "[SKIPPED: plan ended before this step ran]"
                )
        if done:
            self._complete_plan_goal(
                plan, "completed", f"{done}/{len(plan.steps)} steps completed"
            )
        else:
            self._complete_plan_goal(
                plan, "blocked", "[FAILED: no step of the plan completed]"
            )

    @staticmethod
    def _completed_count(plan: TaskPlan, *, exclude_abandoned: bool = False) -> int:
        """Count subtasks that produced a result (not FAILED; optionally not ABANDONED).

        Used for the plan_complete / plan_cancelled event payloads.
        """
        n = 0
        for s in plan.steps:
            st = classify_result(s.result)
            if not s.result or st == SubtaskStatus.FAILED:
                continue
            if exclude_abandoned and st == SubtaskStatus.ABANDONED:
                continue
            n += 1
        return n

    @staticmethod
    def _subtask_status(step: Subtask) -> str:
        """UI status from a subtask's terminal result sentinel (thin wrapper over
        the shared :func:`subtask_status` so snapshots match the persistence path)."""
        return subtask_status(step)

    @staticmethod
    def _resume_plan_summary(plan: TaskPlan, plan_id: str, status: str = "interrupted") -> dict:
        """Durable plan-card metadata for an interrupted/resumed plan — the shared
        :func:`build_plan_card` shape, carrying a top-level ``status`` (e.g.
        ``interrupted``) the client maps faithfully."""
        return build_plan_card(plan, plan_id, status)

    @classmethod
    def _subtask_snapshot(cls, plan: TaskPlan) -> list[dict]:
        """Render the full subtask list for a ``plan_resumed`` event so a fresh
        client (which never saw ``plan_start``) can paint already-done steps."""
        snapshot = []
        for step in plan.steps:
            result = step.result or ""
            snapshot.append({
                "subtask_id": step.id,
                "description": step.description,
                "type": step.type.value,
                "status": cls._subtask_status(step),
                "result_preview": result[:200] if cls._subtask_status(step) == "complete" else "",
            })
        return snapshot

    # ------------------------------------------------------------------
    # Synchronous execution (no production caller since Agent.run was removed)
    # ------------------------------------------------------------------

    def execute(self, plan: TaskPlan, context: list[Message] | None = None) -> str:
        """
        Execute a plan synchronously, returning the composed final answer.

        Args:
            plan: The task plan with subtasks
            context: Optional conversation context messages (system prompts +
                prior turns) inherited from the chat request. Subtasks see
                only the system slice; synthesis sees the full thread.

        Returns:
            Composed answer string from all subtask results
        """
        self.conversation_context = context or []
        plan_id = uuid4().hex[:8]
        self.plan_id = plan_id
        self.state.create(plan_id, plan)

        cancelled = False
        inflight: Subtask | None = None
        terminated_cleanly = False
        try:
            while not plan.is_complete():
                if self.state.is_cancel_requested(plan_id):
                    cancelled = True
                    break

                subtask = plan.get_next_subtask()
                if subtask is None:
                    logger.warning("Plan deadlocked — no executable subtask found")
                    break

                self.state.update_subtask(plan_id, subtask.id, "running")
                inflight = subtask

                try:
                    result = self._execute_subtask_sync(plan, subtask)
                    plan.mark_complete(subtask.id, result)
                    self.state.update_subtask(plan_id, subtask.id, "complete", result=result)
                    self._complete_subtask_goal(
                        subtask, "completed", result[:500] if result else None
                    )
                    inflight = None
                    logger.info(f"Subtask {subtask.id} complete: {subtask.description[:60]}")
                except Exception as e:
                    logger.error(f"Subtask {subtask.id} failed: {e}")
                    self._handle_failure(plan, plan_id, subtask, e)
                    inflight = None

                # Safety net (parity with execute_streaming): a selected subtask must
                # reach a terminal state, else get_next_subtask could re-select it
                # forever (defends against the historical id/index mismatch loop).
                if not subtask.completed:
                    logger.error(
                        f"Subtask {subtask.id} did not reach a terminal state; "
                        f"force-failing to prevent a loop."
                    )
                    self._handle_failure(
                        plan, plan_id, subtask,
                        RuntimeError("subtask did not complete"),
                    )
                    inflight = None

            terminated_cleanly = True
        finally:
            # Parity with execute_streaming: an interrupt (CancelledError/
            # KeyboardInterrupt) mid-subtask leaves a resumable state.
            if not terminated_cleanly and not cancelled and inflight is not None:
                self.state.update_subtask(plan_id, inflight.id, "pending")
                self.state.mark_interrupted(plan_id)

        if cancelled:
            self._abandon_pending_subtasks(plan, plan_id)
            self.state.mark_complete(plan_id, status="cancelled")
            self.state.clear_cancel(plan_id)
            return "[CANCELLED]"

        final_answer = self._compose_answer_sync(plan)
        self.state.mark_complete(plan_id)
        return final_answer

    # ------------------------------------------------------------------
    # Async streaming execution (for views.py SSE endpoint)
    # ------------------------------------------------------------------

    async def execute_streaming(
        self,
        plan: TaskPlan,
        provider,
        model_id: str,
        tools: list[dict[str, Any]] | None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        max_context_tokens: int = 100000,
        conversation_context: list[Message] | None = None,
        result: PlanResult | None = None,
        resume_plan_id: str | None = None,
    ) -> AsyncGenerator[str]:
        """
        Execute a plan as an async generator, yielding SSE event strings.

        The caller (generate_sse) iterates with ``async for event in ...`` and
        reads the run's outputs off the ``result`` it passed in (a ``PlanResult``;
        one is created internally if omitted).

        When ``resume_plan_id`` is set, the plan is assumed to be one rebuilt by
        ``PlanStateStore.load_plan`` (terminal subtasks already marked complete).
        Resumption reuses the existing Redis state (no fresh ``create``), emits a
        ``plan_resumed`` snapshot instead of ``plan_start``, then runs the same
        loop — which naturally skips completed subtasks and continues from the
        first non-terminal one, so no completed work is replayed.

        Memory goals: when the step loop ends, the plan's goal is settled before
        the synthesis starts (``completed`` when at least one subtask completed,
        ``blocked`` when none did). A cooperative cancel closes it ``abandoned``.
        When the run is stopped before the loop ended (the generator is closed,
        its task is cancelled, or an error leaves the loop) with subtasks still to
        run, the plan's goal and the goal of every subtask not yet completed are
        closed ``abandoned``; those subtasks stay pending, and a run resumed
        through the resume endpoint settles the goals again at its own end. A stop
        that finds every subtask with its outcome settles the plan's goal as the
        end of the loop does.

        Yields:
            SSE-formatted event strings (plan_start | plan_resumed, subtask_start,
            chunk, tool_call, tool_result, subtask_complete, subtask_failed,
            plan_complete)
        """
        self.conversation_context = conversation_context or []
        resuming = resume_plan_id is not None
        plan_id = resume_plan_id if resuming else uuid4().hex[:8]
        self.plan_id = plan_id
        start_time = time.time()
        if not resuming:
            self.state.create(plan_id, plan)

        # Single caller-owned outputs object (full_content, tools, tokens, steers).
        self._result = result if result is not None else PlanResult()
        self._result.plan_id = plan_id

        cancelled = False
        # The subtask currently between "running" and a terminal state. Non-None
        # only while one is genuinely in-flight, so a hard Stop (GeneratorExit) /
        # CancelledError mid-subtask can leave a clean, resumable state.
        inflight: Subtask | None = None
        terminated_cleanly = False
        try:
            if resuming:
                yield _sse("plan_resumed", {
                    "plan_id": plan_id,
                    "task": plan.task[:200],
                    "subtask_count": len(plan.steps),
                    "complexity": plan.complexity.value,
                    "completed_count": self._completed_count(plan),
                    "progress": plan.get_progress(),
                    "subtasks": self._subtask_snapshot(plan),
                })
            else:
                yield _sse("plan_start", {
                    "plan_id": plan_id,
                    "task": plan.task[:200],
                    "subtask_count": len(plan.steps),
                    "complexity": plan.complexity.value,
                })

            while not plan.is_complete():
                if self.state.is_cancel_requested(plan_id):
                    cancelled = True
                    break

                subtask = plan.get_next_subtask()
                if subtask is None:
                    logger.warning("Plan deadlocked — no executable subtask found")
                    break

                self.state.update_subtask(plan_id, subtask.id, "running")
                inflight = subtask
                yield _sse("subtask_start", {
                    "plan_id": plan_id,
                    "subtask_id": subtask.id,
                    "description": subtask.description,
                    "type": subtask.type.value,
                    "progress": plan.get_progress(),
                })

                try:
                    self._last_subtask_content = ""
                    self._last_subtask_content_source = "final"
                    async for event_str in self._execute_subtask_streaming(
                        plan, subtask, provider, model_id, tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        max_context_tokens=max_context_tokens,
                    ):
                        yield event_str

                    subtask_content = self._last_subtask_content
                    plan.mark_complete(subtask.id, subtask_content)
                    self.state.update_subtask(plan_id, subtask.id, "complete", result=subtask_content)
                    self._complete_subtask_goal(
                        subtask, "completed", subtask_content[:500] if subtask_content else None
                    )
                    inflight = None

                    yield _sse("subtask_complete", {
                        "plan_id": plan_id,
                        "subtask_id": subtask.id,
                        "result_preview": subtask_content[:200] if subtask_content else "",
                        "progress": plan.get_progress(),
                    })
                    logger.info(
                        f"Subtask {subtask.id} complete [{self._last_subtask_content_source}]: "
                        f"{subtask.description[:60]}"
                    )

                except Exception as e:
                    logger.error(f"Subtask {subtask.id} failed: {e}")
                    self._handle_failure(plan, plan_id, subtask, e)
                    inflight = None
                    yield _sse("subtask_failed", {
                        "plan_id": plan_id,
                        "subtask_id": subtask.id,
                        "error": str(e)[:500],
                        "progress": plan.get_progress(),
                    })

                # Safety net: a selected subtask must always reach a terminal state.
                # If it somehow didn't, force-fail it so get_next_subtask can't re-select
                # it forever (defends against the historical id/index mismatch loop).
                if not subtask.completed:
                    logger.error(
                        f"Subtask {subtask.id} did not reach a terminal state; "
                        f"force-failing to prevent a loop."
                    )
                    self._handle_failure(
                        plan, plan_id, subtask,
                        RuntimeError("subtask did not complete"),
                    )
                    inflight = None
                    yield _sse("subtask_failed", {
                        "plan_id": plan_id,
                        "subtask_id": subtask.id,
                        "error": "subtask did not complete",
                        "progress": plan.get_progress(),
                    })

            terminated_cleanly = True
        finally:
            # Hard Stop (GeneratorExit) / CancelledError / an error that leaves
            # the step loop before it ended. Skipped on clean completion and on
            # cooperative cancel (handled below). Kept synchronous (no await, no
            # yield): the generator is being closed while this runs, and the
            # exception re-raises naturally afterwards (no return/suppress).
            if not terminated_cleanly and not cancelled:
                if inflight is not None:
                    # Mid-subtask: leave a resumable state instead of a stuck
                    # 'running'. Reset the in-flight subtask so resume re-runs
                    # it, and mark the plan interrupted.
                    self.state.update_subtask(plan_id, inflight.id, "pending")
                    self.state.mark_interrupted(plan_id)
                if plan.is_complete():
                    # Every subtask has its outcome, so nothing is left for a
                    # resume: settle the plan's goal as the end of the loop does.
                    self._settle_plan_goal(plan)
                else:
                    # Close the goals of the work that is left. The subtasks stay
                    # pending; a resumed run settles these goals again at its end.
                    self._close_open_goals(
                        plan, "abandoned", "[INTERRUPTED: plan stopped before it finished]"
                    )

        if cancelled:
            self._abandon_pending_subtasks(plan, plan_id)
            self._complete_plan_goal(plan, "abandoned", "[ABANDONED: plan cancelled]")
            total_time = (time.time() - start_time) * 1000
            self.state.mark_complete(plan_id, status="cancelled")
            self.state.clear_cancel(plan_id)  # observed → safe to clear
            yield _sse("plan_cancelled", {
                "plan_id": plan_id,
                "subtask_count": len(plan.steps),
                "completed_count": self._completed_count(plan, exclude_abandoned=True),
                "total_time_ms": round(total_time, 1),
            })
            return

        # The step loop has ended: settle the plan's goal before the answer
        # starts streaming, so it stays settled whatever happens to the synthesis.
        self._settle_plan_goal(plan)

        # Synthesis: compose final answer from subtask results
        async for event_str in self._compose_answer_streaming(
            plan, provider, model_id,
            temperature=temperature, max_tokens=max_tokens,
        ):
            yield event_str

        total_time = (time.time() - start_time) * 1000
        self.state.mark_complete(plan_id)

        yield _sse("plan_complete", {
            "plan_id": plan_id,
            "subtask_count": len(plan.steps),
            "completed_count": self._completed_count(plan),
            "total_time_ms": round(total_time, 1),
        })

    # ------------------------------------------------------------------
    # Internal: subtask execution
    # ------------------------------------------------------------------

    def _execute_subtask_sync(self, plan: TaskPlan, subtask: Subtask) -> str:
        """Execute a single subtask synchronously using _complete_with_tools."""
        messages = self._build_subtask_messages(plan, subtask)
        provider, model_id, _ = self.agent.registry.resolve_with_fallback(
            self.agent.config.default_model
        )
        use_tools = bool(subtask.tools_needed)
        tools = self.agent._get_tools_for_provider() if use_tools else None

        result, _ = self.agent._complete_with_tools(
            provider, model_id, messages, tools,
            temperature=0.7, max_tokens=2000,
        )
        return result.content

    async def _execute_subtask_streaming(
        self,
        plan: TaskPlan,
        subtask: Subtask,
        provider,
        model_id: str,
        tools: list[dict[str, Any]] | None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        max_context_tokens: int = 100000,
    ) -> AsyncGenerator[str]:
        """Stream a single subtask's execution, yielding SSE events."""
        from ..streaming.tool_loop import streaming_tool_loop, ToolLoopResult

        messages = self._build_subtask_messages(plan, subtask)
        max_tool_rounds = getattr(self.agent.config, 'max_tool_rounds', 10)
        subtask_tools = tools if subtask.tools_needed else None

        # Always expose `delegate_to` to alloy subtasks. The planner has no
        # awareness of the per-workflow delegation tool, so `tools_needed`
        # never lists it; without this injection, supervisors running inside
        # a subtask can only narrate delegation in text rather than actually
        # invoking a specialist. An ad-hoc executor (non-workflow conversation
        # with delegation enabled) has no workflow — its targets come from the
        # opted-in roster. The plan path stays blocking-only (no delegate_start).
        # A model that takes no tools is not sent this one either.
        alloy_executor = getattr(self.agent, "_active_alloy_executor", None)
        if alloy_executor is not None and self.agent._model_supports_tools():
            from ..alloy.delegation_tool import (
                DELEGATION_TOOL_NAME,
                build_adhoc_delegation_tool,
                build_delegation_tool,
            )

            delegation_descriptor = (
                build_delegation_tool(alloy_executor.workflow)
                if alloy_executor.workflow is not None
                else build_adhoc_delegation_tool(
                    getattr(alloy_executor, "delegator_agent_id", "") or ""
                )
            )
            delegation_tool = {
                "type": "function",
                "function": {
                    "name": DELEGATION_TOOL_NAME,
                    "description": delegation_descriptor["description"],
                    "parameters": delegation_descriptor["input_schema"],
                },
            }
            existing = list(subtask_tools or [])
            already_present = any(
                t.get("function", {}).get("name") == DELEGATION_TOOL_NAME
                for t in existing
            )
            if not already_present:
                existing.append(delegation_tool)
            subtask_tools = existing

        # Stop a subtask mid-tool-round on EITHER the plan-cancel flag (Cancel
        # button) or the ambient run-cancel flag (Stop) — not just at subtask
        # boundaries. Cooperative: checked between rounds inside the loop.
        from ..streaming.tool_loop import _ambient_cancel_check
        _plan_id = self.plan_id

        def _subtask_cancel() -> bool:
            return self.state.is_cancel_requested(_plan_id) or _ambient_cancel_check()

        loop_result = ToolLoopResult()
        async for event_str in streaming_tool_loop(
            provider, model_id, messages, subtask_tools, self.agent,
            temperature=temperature,
            max_tokens=max_tokens,
            max_tool_rounds=max_tool_rounds,
            max_context_tokens=max_context_tokens,
            task_context=subtask.description,
            emit_trajectory_info=False,
            result=loop_result,
            cancel_check=_subtask_cancel,
        ):
            yield event_str

        # Accumulate metrics from this subtask onto the caller-owned result.
        self._result.tools_used.extend(loop_result.tools_used)
        self._result.tokens_in += loop_result.tokens_in
        self._result.tokens_out += loop_result.tokens_out
        self._result.steers.extend(loop_result.steers)

        # Pick the most useful representation of this subtask's output:
        # the supervisor's post-tool synthesis if it produced one; otherwise
        # the specialist's delegated output(s); otherwise the legacy
        # cross-round aggregate (used by non-alloy plans).
        content = (loop_result.final_content or "").strip()
        source = "final"
        if not content and loop_result.delegations:
            content = "\n\n---\n\n".join(loop_result.delegations).strip()
            source = "delegation"
        if not content:
            content = (loop_result.content or "").strip()
            source = "aggregate"
        self._last_subtask_content = content
        self._last_subtask_content_source = source

    # ------------------------------------------------------------------
    # Internal: message building
    # ------------------------------------------------------------------

    def _build_subtask_messages(self, plan: TaskPlan, subtask: Subtask) -> list[Message]:
        """Build a self-contained message list for a subtask.

        Inherits the *system* slice of the chat-request context (profile
        system prompt, Alloy supervisor framing, memory bundle, rolling
        summary) so each subtask has the same base framing as a normal turn.
        Prior user/assistant turns are intentionally not propagated — they
        explode token cost and pull focus away from the subtask.
        """
        messages = []

        # Carry over inherited system framing (skip non-system turns to keep
        # subtasks tightly scoped).
        for m in self.conversation_context:
            if m.role == MessageRole.SYSTEM:
                messages.append(m)

        # System prompt scoped to this subtask
        system_parts = [
            f"You are executing step {subtask.id + 1} of {len(plan.steps)} in a multi-step plan.",
            f"Overall task: {plan.task}",
            f"Your step: {subtask.description}",
            f"Step type: {subtask.type.value}",
            "Focus on completing this step thoroughly. Be concise but complete.",
        ]
        messages.append(Message(
            role=MessageRole.SYSTEM,
            content="\n".join(system_parts),
        ))

        # Inject results from completed dependency subtasks
        dep_results = []
        for dep_id in subtask.dependencies:
            if 0 <= dep_id < len(plan.steps):
                dep = plan.steps[dep_id]
                if dep.completed and dep.result and classify_result(dep.result) != SubtaskStatus.FAILED:
                    dep_results.append(
                        f"Step {dep_id + 1} ({dep.description}):\n{dep.result}"
                    )

        if dep_results:
            messages.append(Message(
                role=MessageRole.SYSTEM,
                content="Results from prerequisite steps:\n\n" + "\n\n---\n\n".join(dep_results),
            ))

        # User message is the subtask description
        messages.append(Message(
            role=MessageRole.USER,
            content=subtask.description,
        ))

        return messages

    # ------------------------------------------------------------------
    # Internal: failure handling
    # ------------------------------------------------------------------

    def _handle_failure(self, plan: TaskPlan, plan_id: str, subtask: Subtask, error: Exception):
        """Mark failed subtask and skip dependents whose dependencies all failed."""
        plan.steps[subtask.id].completed = True
        plan.steps[subtask.id].result = f"[FAILED: {error}]"
        self.state.update_subtask(plan_id, subtask.id, "failed", error=str(error))
        self._complete_subtask_goal(subtask, "blocked", f"[FAILED: {error}]"[:500])

        for step in plan.steps:
            if step.completed:
                continue
            if subtask.id not in step.dependencies:
                continue

            # Check if ALL dependencies of this step have failed
            all_deps_failed = all(
                plan.steps[d].completed
                and classify_result(plan.steps[d].result) == SubtaskStatus.FAILED
                for d in step.dependencies
                if 0 <= d < len(plan.steps)
            )
            if all_deps_failed:
                step.completed = True
                step.result = "[SKIPPED: all dependencies failed]"
                self.state.update_subtask(plan_id, step.id, "skipped")
                self._complete_subtask_goal(step, "abandoned", "[SKIPPED: all dependencies failed]")
                logger.info(f"Skipped subtask {step.id}: all dependencies failed")

    def _abandon_pending_subtasks(self, plan: TaskPlan, plan_id: str) -> None:
        """Mark all not-yet-completed subtasks as abandoned (called on cancel)."""
        for step in plan.steps:
            if step.completed:
                continue
            step.completed = True
            step.result = "[ABANDONED: plan cancelled]"
            self.state.update_subtask(plan_id, step.id, "abandoned")
            self._complete_subtask_goal(step, "abandoned", "[ABANDONED: plan cancelled]")

    # ------------------------------------------------------------------
    # Internal: answer synthesis
    # ------------------------------------------------------------------

    def _compose_answer_sync(self, plan: TaskPlan) -> str:
        """Compose final answer from subtask results via a single LLM call."""
        messages = self._build_synthesis_messages(plan)
        provider, model_id, _ = self.agent.registry.resolve_with_fallback(
            self.agent.config.default_model
        )
        result = provider.complete(messages, model_id, temperature=0.5, max_tokens=4000)
        return result.content

    async def _compose_answer_streaming(
        self,
        plan: TaskPlan,
        provider,
        model_id: str,
        *,
        temperature: float = 0.5,
        max_tokens: int = 4000,
    ) -> AsyncGenerator[str]:
        """Stream the synthesis step, yielding chunk SSE events."""
        messages = self._build_synthesis_messages(plan)

        async for chunk in provider.stream(
            messages, model_id,
            temperature=temperature, max_tokens=max_tokens,
        ):
            if chunk.content:
                self._result.full_content += chunk.content
                yield _sse("chunk", {"content": chunk.content})

    def _build_synthesis_messages(self, plan: TaskPlan) -> list[Message]:
        """Build messages for the synthesis LLM call.

        Synthesis is the message the user actually reads, so it inherits the
        full conversation context (system framing + prior turns) and ends
        with the synthesis instruction + step results, ensuring the answer
        reads as a continuation of the chat rather than a standalone report.
        """
        step_summaries = []
        for step in plan.steps:
            if step.result and classify_result(step.result) not in (SubtaskStatus.FAILED, SubtaskStatus.SKIPPED):
                step_summaries.append(
                    f"Step {step.id + 1} ({step.description}):\n{step.result}"
                )
            else:
                status = step.result or "no result"
                step_summaries.append(
                    f"Step {step.id + 1} ({step.description}): {status}"
                )

        messages: list[Message] = list(self.conversation_context)
        messages.append(Message(
            role=MessageRole.SYSTEM,
            content=(
                "You are composing a final response from the results of a multi-step plan. "
                "Synthesize the step results into a coherent, well-structured answer that "
                "continues the ongoing conversation above. Do not mention the steps or plan "
                "structure unless it adds clarity. If some steps failed, work with whatever "
                "results are available."
            ),
        ))
        messages.append(Message(
            role=MessageRole.USER,
            content=f"Original task: {plan.task}\n\nStep results:\n\n"
            + "\n\n---\n\n".join(step_summaries),
        ))
        return messages
