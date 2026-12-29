"""
Background chat job queue.

Fire-and-forget chat runs that surface in a per-user inbox when complete.
Uses Redis Streams for the queue and a Redis hash per job for state.

Job lifecycle:
    queued -> running -> done | failed

Storage keys:
    Stream:   background_chat_jobs           (Redis Stream)
    Hash:     agentx:bg_chat:{job_id}        (TTL 24h)
    Index:    agentx:bg_chat:index:{user_id} (ZSET, score=created_at_ms, capped at MAX_INDEX)
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from datetime import datetime, UTC
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from redis.typing import EncodableT, FieldT

logger = logging.getLogger(__name__)

STREAM_KEY = "background_chat_jobs"
JOB_TTL_SECONDS = 24 * 60 * 60
MAX_INDEX = 50
STORING_SECONDS = 60  # how long a job waits for its turn to be stored
CONSUMER_GROUP = "bg_chat_workers"
CONSUMER_NAME = "bg_chat_worker_1"


def _job_key(job_id: str) -> str:
    return f"agentx:bg_chat:{job_id}"


def _index_key(user_id: str) -> str:
    return f"agentx:bg_chat:index:{user_id}"


def _redis():
    from ..kit.agent_memory.connections import RedisConnection
    return RedisConnection.get_client()


def enqueue_background_chat(
    *,
    user_id: str,
    message: str,
    session_id: str | None = None,
    profile_id: str | None = None,
    agent_profile_id: str | None = None,
    workflow_id: str | None = None,
    workspace_id: str | None = None,
    model: str | None = None,
    thinking_pattern: str | None = None,
    use_memory: bool = True,
    disable_delegation: bool = False,
    research_mode: bool = False,
    agent_chosen: bool = False,
) -> str:
    """Enqueue a background chat run. Returns the new job_id. The rest of the arguments
    are those of a chat request, and mean what they mean there; `agent_chosen` is that of
    ``views.chat_turn``."""
    job_id = uuid.uuid4().hex[:16]
    now = datetime.now(UTC).isoformat()
    now_ms = int(time.time() * 1000)

    payload: dict[FieldT, EncodableT] = {
        "job_id": job_id,
        "user_id": user_id,
        "message": message,
        "session_id": session_id or "",
        "profile_id": profile_id or "",
        "agent_profile_id": agent_profile_id or "",
        "workflow_id": workflow_id or "",
        "workspace_id": workspace_id or "",
        "model": model or "",
        "thinking_pattern": thinking_pattern or "",
        "use_memory": "1" if use_memory else "0",
        "disable_delegation": "1" if disable_delegation else "0",
        "research_mode": "1" if research_mode else "0",
        "agent_chosen": "1" if agent_chosen else "0",
        "status": "queued",
        "created_at": now,
        "response": "",
        "error": "",
    }

    redis = _redis()
    pipe = redis.pipeline()
    pipe.hset(_job_key(job_id), mapping=payload)
    pipe.expire(_job_key(job_id), JOB_TTL_SECONDS)
    pipe.zadd(_index_key(user_id), {job_id: now_ms})
    # Cap index at MAX_INDEX (drop oldest)
    pipe.zremrangebyrank(_index_key(user_id), 0, -(MAX_INDEX + 1))
    pipe.expire(_index_key(user_id), JOB_TTL_SECONDS)
    pipe.xadd(STREAM_KEY, {"data": json.dumps({"job_id": job_id})})
    pipe.execute()

    logger.info(f"Enqueued background chat job {job_id} for user {user_id}")
    return job_id


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def get_background_chat(job_id: str) -> dict[str, Any] | None:
    """Fetch a single job by id, or None if missing/expired."""
    raw = _redis().hgetall(_job_key(job_id))
    if not raw:
        return None
    return {_decode(k): _decode(v) for k, v in raw.items()}  # type: ignore[union-attr]


def list_background_chats(user_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent jobs for a user, most recent first."""
    redis = _redis()
    ids = redis.zrevrange(_index_key(user_id), 0, max(0, limit - 1))
    out: list[dict[str, Any]] = []
    for raw_id in ids:  # type: ignore[union-attr]
        jid = _decode(raw_id)
        rec = get_background_chat(jid)
        if rec is None:
            # Clean up stale index entry
            redis.zrem(_index_key(user_id), jid)
            continue
        out.append(rec)
    return out


def dismiss_background_chat(job_id: str, *, user_id: str) -> bool:
    """Delete the job hash and remove from the user index. Returns True if deleted."""
    redis = _redis()
    deleted = redis.delete(_job_key(job_id))
    redis.zrem(_index_key(user_id), job_id)
    return bool(deleted)


def _update_job(job_id: str, **fields: str) -> None:
    from ..kit.agent_memory.models import storable_text

    redis = _redis()
    # hset's mapping keys are FieldT (invariant). A model can write half a character, which has no encoding.
    mapping: dict[FieldT, EncodableT] = {name: storable_text(value) for name, value in fields.items()}
    redis.hset(_job_key(job_id), mapping=mapping)
    redis.expire(_job_key(job_id), JOB_TTL_SECONDS)


def _request(job: dict[str, Any]) -> dict[str, Any]:
    """The body of the chat request that a job stands for."""
    names = ("message", "session_id", "profile_id", "agent_profile_id", "workflow_id", "workspace_id", "model", "thinking_pattern")
    return {
        **{name: job.get(name) or None for name in names},
        "use_memory": job.get("use_memory") != "0",
        "disable_delegation": job.get("disable_delegation") == "1",
        "research_mode": job.get("research_mode") == "1",
    }


async def _play(turn: Callable[[], AsyncGenerator[str]]) -> str | None:
    """Run a chat turn to its end. Returns why it failed, or None: a turn says so in an event."""
    failure = None
    async for event in turn():
        if event.startswith("event: error\n"):
            failure = str(json.loads(event.partition("data: ")[2]).get("error") or "the turn failed")
    return failure


def _run_job(job: dict[str, Any]) -> None:
    """Run a job's message as a chat turn that nobody follows, and record how it ended.

    It is the chat endpoint's own turn, so the agent works as it does in a chat: with its
    name, prompt, model, tools and memory, in the conversation's project. The turn is stored
    in the conversation too, and "done" says that it can be read there. A job that ends in
    any other way is "failed", with the reason, and with what there is of an answer.
    """
    job_id = job["job_id"]
    _update_job(
        job_id,
        status="running",
        started_at=datetime.now(UTC).isoformat(),
    )

    outcome: dict[str, Any] = {}
    try:
        from ..views import chat_turn

        turn = chat_turn(
            _request(job), outcome, agent_chosen=job.get("agent_chosen") == "1",
            asked_at=datetime.fromisoformat(job["created_at"]) if job.get("created_at") else None,
        )
        failure = asyncio.run(_play(turn))
        if "storing" in outcome:
            outcome["storing"].join(STORING_SECONDS)
        if failure is None and outcome.get("stored") is False:
            failure = "The answer could not be stored in its conversation."
        if failure is None and outcome.get("finish_reason") == "error":
            failure = "The model failed before the turn was complete."
            if outcome.get("stored"):
                failure += " What there is of it is in the conversation."
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 — worker must not crash
        logger.exception(f"Background chat job {job_id} raised")
        failure = str(exc) or type(exc).__name__

    if failure is None:
        logger.info(f"Background chat job {job_id} completed")
    else:
        logger.warning(f"Background chat job {job_id} failed: {failure}")
    _update_job(
        job_id,
        status="done" if failure is None else "failed",
        error=(failure or "")[:1000],
        response=outcome.get("answer") or "",
        total_tokens=str(outcome.get("tokens") or 0),
        total_time_ms=str(outcome.get("time_ms") or 0),
        completed_at=datetime.now(UTC).isoformat(),
        # The conversation the job's turns are stored under.
        session_id=outcome.get("session_id") or job.get("session_id") or "",
    )


_worker_thread: threading.Thread | None = None
_worker_started = threading.Lock()


def _worker_loop(stop_event: threading.Event) -> None:
    logger.info("Background chat worker started")
    redis = _redis()

    # Ensure consumer group exists (idempotent)
    try:
        redis.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="$", mkstream=True)
    except Exception as exc:  # group already exists
        if "BUSYGROUP" not in str(exc):
            logger.warning(f"xgroup_create: {exc}")

    # When Redis is unreachable (e.g. the dev DB was stopped while the API kept
    # running) xreadgroup raises every cycle. Back off with a growing delay and
    # log the outage ONCE — then DEBUG — rather than flooding the console every
    # 2s, and announce recovery when it returns. stop_event.wait keeps shutdown
    # prompt (no fixed sleep to sit through).
    backoff = 2
    degraded = False
    while not stop_event.is_set():
        try:
            # The legacy reply shape the client pins (connections.py):
            # [[stream, [(msg_id, fields), ...]], ...]
            entries = cast(list, redis.xreadgroup(
                CONSUMER_GROUP,
                CONSUMER_NAME,
                {STREAM_KEY: ">"},
                count=1,
                block=2000,
            ))
        except Exception as exc:  # noqa: BLE001 — typically Redis being down
            if not degraded:
                logger.warning(f"xreadgroup failed ({exc}); backing off until Redis is reachable")
                degraded = True
            else:
                logger.debug(f"xreadgroup still failing: {exc}")
            stop_event.wait(backoff)
            backoff = min(backoff * 2, 30)
            continue

        if degraded:
            logger.info("Redis reachable again — background chat worker resumed")
            degraded = False
            backoff = 2

        if not entries:
            continue

        for _stream, msgs in entries:
            for msg_id, fields in msgs:
                try:
                    raw = fields.get(b"data") or fields.get("data")
                    payload = json.loads(_decode(raw))
                    job_id = payload["job_id"]
                    job = get_background_chat(job_id)
                    if job is None:
                        logger.warning(f"Job {job_id} missing from store, skipping")
                    else:
                        _run_job(job)
                except Exception as exc:  # noqa: BLE001
                    logger.exception(f"Worker error on msg {msg_id}: {exc}")
                finally:
                    try:
                        redis.xack(STREAM_KEY, CONSUMER_GROUP, msg_id)
                    except Exception:
                        pass

    logger.info("Background chat worker stopped")


_stop_event = threading.Event()


def start_worker() -> None:
    """Start the daemon worker thread (idempotent)."""
    global _worker_thread
    with _worker_started:
        if _worker_thread is not None and _worker_thread.is_alive():
            return
        _stop_event.clear()
        _worker_thread = threading.Thread(
            target=_worker_loop,
            args=(_stop_event,),
            name="bg-chat-worker",
            daemon=True,
        )
        _worker_thread.start()
