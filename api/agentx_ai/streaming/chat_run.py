"""
Detached chat runs — decouple SSE generation from the client connection.

The chat generator (``generate_sse`` in ``views.py``) used to be driven directly
by the ASGI server pulling the ``StreamingHttpResponse``. When the client
disconnected (tab close, or even a tab switch), the server stopped pulling, the
LLM stream was abandoned, and — because turns are persisted only at the *end* of
the generator — nothing was saved. New chats vanished entirely.

This module runs the generator in a detached daemon thread (own event loop),
fanning every SSE event into a Redis Stream and marking run state. The HTTP
endpoint becomes a *tail* over that stream: it can be detached from (close the
connection) and re-attached to (replay from 0 + continue live) without affecting
the run, which always plays to completion and persists its turns.

Mirrors the patterns in ``agent/plan_state.py`` and ``background/chat_jobs.py``
(Redis hash for state + Redis Stream for events + daemon thread + best-effort
degradation when Redis is down).

Keys:
    Events:  chat_run:{run_id}:events   (Redis Stream, MAXLEN-capped, TTL)
    State:   chat_run:{run_id}          (Redis Hash, TTL)
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import datetime, UTC
from typing import Any, cast
from collections.abc import AsyncGenerator, Callable
from uuid import uuid4

logger = logging.getLogger(__name__)

RUN_KEY_PREFIX = "chat_run"
RUN_INDEX_PREFIX = "chat_run:index"    # per-user ZSET of run_ids for enumeration
RUN_TTL_SECONDS = 2 * 60 * 60          # 2h — outlives a reasonable reopen window
EVENTS_MAXLEN = 5000                   # cap buffered events per run
STEER_MAXLEN = 10                      # cap pending steer messages per run
TAIL_BLOCK_MS = 2000                   # XREAD block timeout while tailing
STALE_RUNNING_SECONDS = 15 * 60        # legacy orphan threshold (no alive_at field)
HEARTBEAT_SECONDS = 20                 # driver-thread liveness beacon period
ALIVE_STALE_SECONDS = 90               # no beacon for this long ⇒ the driver is dead
MAX_INDEX = 50                         # cap runs retained per user in the index
MESSAGE_LABEL_MAX = 200                # truncate the stored message used as a label

# Sentinel appended after the generator finishes so the tail knows to stop even
# though the underlying generator doesn't emit a terminal event itself.
CLOSE_EVENT = "event: close\ndata: {}\n\n"


def _redis():
    from ..kit.agent_memory.connections import RedisConnection
    return RedisConnection.get_client()


def _events_key(run_id: str) -> str:
    return f"{RUN_KEY_PREFIX}:{run_id}:events"


def _queue_key(run_id: str) -> str:
    return f"{RUN_KEY_PREFIX}:{run_id}:queue"


def _state_key(run_id: str) -> str:
    return f"{RUN_KEY_PREFIX}:{run_id}"


def _index_key(user_id: str) -> str:
    return f"{RUN_INDEX_PREFIX}:{user_id or 'default'}"


def _decode(value: Any) -> Any:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _extract_session_id(sse_event: str) -> str | None:
    """Pull session_id from an SSE event's `data:` JSON line, if present."""
    for line in sse_event.splitlines():
        if line.startswith("data:"):
            try:
                payload = json.loads(line[len("data:"):].strip())
            except (ValueError, TypeError):
                return None
            sid = payload.get("session_id") if isinstance(payload, dict) else None
            return sid or None
    return None


class ChatRunStore:
    """Redis-backed state + event buffer for a detached chat run."""

    def create(
        self,
        run_id: str,
        *,
        user_id: str = "default",
        message: str = "",
        session_id: str | None = None,
        indexed: bool = True,
    ) -> None:
        try:
            client = _redis()
            now = datetime.now(UTC).isoformat()
            client.hset(
                _state_key(run_id),
                mapping={
                    "status": "running",
                    "created_at": now,
                    "updated_at": now,
                    "alive_at": now,
                    "user_id": user_id or "default",
                    "message": (message or "")[:MESSAGE_LABEL_MAX],
                    "session_id": session_id or "",
                },
            )
            client.expire(_state_key(run_id), RUN_TTL_SECONDS)
            # Index per user so the run is enumerable for recovery surfaces.
            # Sidecar runs (e.g. the Ambassador's parallel briefing) pass
            # indexed=False so they stay tailable/cancellable but never surface
            # in `list_runs` -> /api/agent/chat/runs (Relay inbox / selector).
            if indexed:
                index_key = _index_key(user_id)
                score = datetime.now(UTC).timestamp() * 1000
                client.zadd(index_key, {run_id: score})
                # Trim to the most-recent MAX_INDEX entries (drop lowest scores).
                client.zremrangebyrank(index_key, 0, -(MAX_INDEX + 1))
                client.expire(index_key, RUN_TTL_SECONDS)
        except Exception as e:
            logger.warning(f"chat_run create failed: {e}")

    def set_session(self, run_id: str, session_id: str) -> None:
        """Backfill the session id once a (new) chat discovers it mid-run."""
        if not session_id:
            return
        try:
            client = _redis()
            client.hset(_state_key(run_id), "session_id", session_id)
            client.expire(_state_key(run_id), RUN_TTL_SECONDS)
        except Exception as e:
            logger.warning(f"chat_run set_session failed: {e}")

    def append_event(self, run_id: str, sse_event: str) -> None:
        try:
            client = _redis()
            client.xadd(
                _events_key(run_id),
                {"data": sse_event},
                maxlen=EVENTS_MAXLEN,
                approximate=True,
            )
            client.expire(_events_key(run_id), RUN_TTL_SECONDS)
        except Exception as e:
            logger.warning(f"chat_run append_event failed: {e}")

    def touch_alive(self, run_id: str) -> None:
        """Liveness beacon from the driver thread. A run whose beacon stops is
        orphaned (process died mid-run) — stale detection keys off this."""
        try:
            client = _redis()
            client.hset(_state_key(run_id), "alive_at", datetime.now(UTC).isoformat())
            client.expire(_state_key(run_id), RUN_TTL_SECONDS)
        except Exception as e:
            logger.debug(f"chat_run touch_alive failed: {e}")

    def mark(self, run_id: str, status: str) -> None:
        try:
            client = _redis()
            now = datetime.now(UTC).isoformat()
            client.hset(_state_key(run_id), mapping={"status": status, "updated_at": now})
            client.expire(_state_key(run_id), RUN_TTL_SECONDS)
        except Exception as e:
            logger.warning(f"chat_run mark failed: {e}")

    def get_state(self, run_id: str) -> dict | None:
        try:
            raw = cast(dict, _redis().hgetall(_state_key(run_id)))
            if not raw:
                return None
            return {_decode(k): _decode(v) for k, v in raw.items()}
        except Exception as e:
            logger.warning(f"chat_run get_state failed: {e}")
            return None

    def request_cancel(self, run_id: str) -> bool:
        try:
            client = _redis()
            if not client.exists(_state_key(run_id)):
                return False
            client.hset(_state_key(run_id), "cancel_requested", "1")
            client.expire(_state_key(run_id), RUN_TTL_SECONDS)
            return True
        except Exception as e:
            logger.warning(f"chat_run request_cancel failed: {e}")
            return False

    def is_cancel_requested(self, run_id: str) -> bool:
        try:
            value = _redis().hget(_state_key(run_id), "cancel_requested")
            return _decode(value) == "1"
        except Exception:
            return False

    def push_steer(self, run_id: str, message: str) -> bool:
        """Queue a steer message for an in-flight run. False if the run is gone."""
        try:
            client = _redis()
            if not client.exists(_state_key(run_id)):
                return False
            key = _queue_key(run_id)
            client.rpush(key, json.dumps({"content": message, "at": datetime.now(UTC).isoformat()}))
            # Keep only the most recent STEER_MAXLEN pending messages.
            client.ltrim(key, -STEER_MAXLEN, -1)
            client.expire(key, RUN_TTL_SECONDS)
            return True
        except Exception as e:
            logger.warning(f"chat_run push_steer failed: {e}")
            return False

    def drain_steer(self, run_id: str) -> list[tuple[str, datetime]]:
        """Atomically read + clear the run's pending steer messages (in order), each with
        the time it came in."""
        try:
            client = _redis()
            key = _queue_key(run_id)
            pipe = client.pipeline()
            pipe.lrange(key, 0, -1)
            pipe.delete(key)
            items, _ = pipe.execute()
            steers = [json.loads(_decode(m)) for m in items]
            return [(steer["content"], datetime.fromisoformat(steer["at"])) for steer in steers]
        except Exception as e:
            logger.warning(f"chat_run drain_steer failed: {e}")
            return []

    def list_runs(self, user_id: str, *, limit: int = MAX_INDEX) -> list[dict]:
        """Return this user's runs newest-first, pruning stale index entries.

        Settles orphans in passing: a "running" run whose driver stopped
        beaconing (process died mid-run) is marked failed here instead of
        haunting the Relay inbox as eternally-running until its 2h TTL.
        """
        try:
            client = _redis()
            index_key = _index_key(user_id)
            run_ids = [_decode(rid)
                       for rid in cast(list, client.zrevrange(index_key, 0, max(0, limit - 1)))]
        except Exception as e:
            logger.warning(f"chat_run list_runs failed: {e}")
            return []

        runs: list[dict] = []
        for run_id in run_ids:
            state = self.get_state(run_id)
            if not state:
                # State hash expired/evicted but the index still points at it.
                try:
                    client.zrem(index_key, run_id)
                except Exception:
                    pass
                continue
            status = state.get("status", "running")
            if _is_stale_running(state):
                self.mark(run_id, "failed")
                status = "failed"
            runs.append(
                {
                    "run_id": run_id,
                    "status": status,
                    "message": state.get("message", ""),
                    "session_id": state.get("session_id") or None,
                    "created_at": state.get("created_at", ""),
                    "updated_at": state.get("updated_at", ""),
                }
            )
        return runs


store = ChatRunStore()


# Factory yielding the SSE async generator to drive. Kept as a zero-arg callable
# so the (request-free) ``generate_sse`` closure can be handed over as-is.
GenFactory = Callable[[], AsyncGenerator[str]]


def start_chat_run(
    gen_factory: GenFactory,
    *,
    user_id: str = "default",
    message: str = "",
    session_id: str | None = None,
    indexed: bool = True,
) -> str:
    """Create run state and spawn the detached runner thread. Returns run_id.

    ``indexed=False`` keeps the run out of the per-user recovery index (used by
    sidecar runs like the Ambassador briefing, which must not pollute the
    conversation recovery surfaces).
    """
    run_id = uuid4().hex[:16]
    store.create(
        run_id,
        user_id=user_id,
        message=message,
        session_id=session_id,
        indexed=indexed,
    )
    threading.Thread(
        target=_drive_run,
        args=(run_id, gen_factory),
        name=f"chat-run-{run_id}",
        daemon=True,
    ).start()
    logger.info(f"Started detached chat run {run_id}")
    return run_id


def _drive_run(run_id: str, gen_factory: GenFactory) -> None:
    """Consume the generator in a fresh event loop, fanning events into Redis."""
    from .status import clear_run_throttle, current_run_id

    # Liveness beacon on a sibling thread: immune to the event loop blocking on
    # a slow provider/tool. If this process dies, the beacon stops and stale
    # detection settles the run instead of leaving an eternal "running" orphan.
    hb_stop = threading.Event()

    def _heartbeat() -> None:
        while not hb_stop.wait(HEARTBEAT_SECONDS):
            store.touch_alive(run_id)

    threading.Thread(
        target=_heartbeat, name=f"chat-run-hb-{run_id}", daemon=True
    ).start()

    async def _run() -> None:
        # Make the run resolvable ambiently so any phase in the generator's call
        # tree (recall, context assembly, tool loop) can publish a `status` event
        # via `emit_status()` without threading run_id through every signature.
        token = current_run_id.set(run_id)
        gen = gen_factory()
        cancelled = False
        failed = False
        session_seen = False
        try:
            async for sse_event in gen:
                # This driver's finally owns stream termination — a `close` the
                # generator yields for its direct-HTTP consumers would land as a
                # duplicate on the bus (completed runs used to carry two), so it
                # is not copied.
                if sse_event == CLOSE_EVENT:
                    continue
                store.append_event(run_id, sse_event)
                # A new chat only learns its session_id mid-run (it rides the
                # `done` event). Backfill it once so recovery surfaces can reopen
                # the real conversation rather than seeding a fresh one.
                if not session_seen and '"session_id"' in sse_event:
                    sid = _extract_session_id(sse_event)
                    if sid:
                        store.set_session(run_id, sid)
                        session_seen = True
                if store.is_cancel_requested(run_id):
                    cancelled = True
                    await gen.aclose()
                    break
        except BaseException:
            # Let the outer handler terminate the stream: appending CLOSE here
            # would bury its `error` event behind the tail's first-close stop
            # (and briefly mis-mark the run "done" before "failed").
            failed = True
            raise
        finally:
            if not failed:
                # Terminate the tail and settle status (normal end or cancel).
                store.append_event(run_id, CLOSE_EVENT)
                store.mark(run_id, "cancelled" if cancelled else "done")
            current_run_id.reset(token)
            clear_run_throttle(run_id)

    try:
        asyncio.run(_run())
        logger.info(f"Detached chat run {run_id} finished")
    except Exception as e:  # noqa: BLE001 — runner thread must not crash the worker
        logger.exception(f"Detached chat run {run_id} failed: {e}")
        try:
            store.append_event(
                run_id,
                f"event: error\ndata: {json.dumps({'error': str(e)[:500]})}\n\n",
            )
            store.append_event(run_id, CLOSE_EVENT)
            store.mark(run_id, "failed")
        except Exception:
            pass
    finally:
        hb_stop.set()


def _is_stale_running(state: dict) -> bool:
    """True when a "running" run's driver is evidently gone.

    Primary signal: the ``alive_at`` beacon (refreshed every HEARTBEAT_SECONDS
    by the driver's sibling thread) going quiet for ALIVE_STALE_SECONDS —
    a process death shows up within ~2 beacon periods. Legacy entries written
    before the beacon existed fall back to the coarse updated_at threshold.
    """
    if state.get("status") != "running":
        return False
    stamp = state.get("alive_at")
    threshold = ALIVE_STALE_SECONDS
    if not stamp:
        stamp = state.get("updated_at")
        threshold = STALE_RUNNING_SECONDS
    if not stamp:
        return False
    try:
        ts = datetime.fromisoformat(stamp)
        age = (datetime.now(UTC) - ts).total_seconds()
        return age > threshold
    except Exception:
        return False


def cancel_run(run_id: str) -> dict:
    """Cancel a run, settling it immediately when its driver is already dead.

    A live run is cancelled cooperatively (the driver checks the flag at SSE
    event boundaries). An orphaned run has no driver to honor the flag — mark
    it cancelled right here so Stop actually clears it from the inbox.
    """
    state = store.get_state(run_id)
    if state is None:
        return {"run_id": run_id, "cancel_requested": False, "status": None}
    requested = store.request_cancel(run_id)
    status = state.get("status", "running")
    if _is_stale_running(state):
        store.mark(run_id, "cancelled")
        status = "cancelled"
        logger.info(f"Settled orphaned chat run {run_id} as cancelled (driver gone)")
    return {"run_id": run_id, "cancel_requested": requested, "status": status}


async def tail_chat_run(run_id: str, last_id: str = "0") -> AsyncGenerator[str]:
    """
    Yield SSE event strings for a run, replaying from ``last_id`` then following
    live. Stops on the CLOSE sentinel or a terminal/orphaned state. Emits a
    ``run_missing`` event when the run's state/events are gone (TTL expiry) so
    the client can fall back to restoring from conversation history.
    """
    loop = asyncio.get_event_loop()
    key = _events_key(run_id)

    state = store.get_state(run_id)
    if state is None:
        yield f"event: run_missing\ndata: {json.dumps({'run_id': run_id})}\n\n"
        return
    if _is_stale_running(state):
        store.mark(run_id, "failed")
        yield f"event: run_missing\ndata: {json.dumps({'run_id': run_id, 'reason': 'stale'})}\n\n"
        return

    redis = _redis()
    while True:
        try:
            entries = cast(list, await loop.run_in_executor(
                None,
                lambda lid=last_id: redis.xread({key: lid}, block=TAIL_BLOCK_MS, count=100),
            ))
        except Exception as e:
            logger.warning(f"tail_chat_run xread failed: {e}")
            yield f"event: error\ndata: {json.dumps({'error': 'stream read failed'})}\n\n"
            return

        if not entries:
            # No new events in the block window — stop if the run has settled.
            st = store.get_state(run_id)
            if st is None or st.get("status") != "running":
                return
            continue

        for _stream_key, msgs in entries:
            for msg_id, fields in msgs:
                last_id = _decode(msg_id)
                sse_event = _decode(fields.get(b"data") or fields.get("data") or "")
                if sse_event == CLOSE_EVENT:
                    yield CLOSE_EVENT
                    return
                if sse_event:
                    yield sse_event
