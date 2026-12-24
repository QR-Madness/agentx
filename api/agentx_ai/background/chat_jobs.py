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

import json
import logging
import threading
import time
import uuid
from datetime import datetime, UTC
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from redis.typing import EncodableT, FieldT

logger = logging.getLogger(__name__)

STREAM_KEY = "background_chat_jobs"
JOB_TTL_SECONDS = 24 * 60 * 60
MAX_INDEX = 50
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
    model: str | None = None,
    use_memory: bool = True,
) -> str:
    """Enqueue a background chat run. Returns the new job_id."""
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
        "model": model or "",
        "use_memory": "1" if use_memory else "0",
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
    redis = _redis()
    mapping: dict[FieldT, EncodableT] = {**fields}  # hset's mapping keys are FieldT (invariant)
    redis.hset(_job_key(job_id), mapping=mapping)
    redis.expire(_job_key(job_id), JOB_TTL_SECONDS)


def _run_job(job: dict[str, Any]) -> None:
    """Execute a single chat job and persist the result."""
    job_id = job["job_id"]
    _update_job(
        job_id,
        status="running",
        started_at=datetime.now(UTC).isoformat(),
    )

    try:
        from ..agent import Agent, AgentConfig, resolve_agent_model
        from ..agent.profiles import get_profile_manager

        config_kwargs: dict[str, Any] = {
            "enable_memory": job.get("use_memory") != "0",
        }

        # Resolve the agent profile so the job runs on the same model/prompt
        # profile as a foreground send would.
        agent_profile = None
        agent_profile_id = job.get("agent_profile_id") or None
        if agent_profile_id:
            agent_profile = get_profile_manager().get_profile(agent_profile_id)

        # Model: job > profile > global default (Settings) > the floor, the chain
        # every agent builder shares. It used to stop at the profile, so with LM
        # Studio connected a job with no model ran on the floor even when a global
        # default was set.
        resolved_model = resolve_agent_model(job.get("model"), agent_profile)
        if resolved_model:
            config_kwargs["default_model"] = resolved_model
        if agent_profile and agent_profile.prompt_profile_id:
            config_kwargs["prompt_profile_id"] = agent_profile.prompt_profile_id
        if agent_profile and agent_profile.agent_id:
            config_kwargs["agent_id"] = agent_profile.agent_id
        if agent_profile and agent_profile.allowed_tools is not None:
            config_kwargs["allowed_tools"] = list(agent_profile.allowed_tools)
        if agent_profile and agent_profile.blocked_tools:
            config_kwargs["blocked_tools"] = list(agent_profile.blocked_tools)

        agent = Agent(AgentConfig(**config_kwargs))
        result = agent.chat(
            job["message"],
            session_id=job.get("session_id") or None,
            profile_id=job.get("profile_id") or None,
        )

        _update_job(
            job_id,
            status="done",
            completed_at=datetime.now(UTC).isoformat(),
            response=result.answer or "",
            # The conversation the job's turns are stored under.
            session_id=result.session_id or job.get("session_id") or "",
            total_tokens=str(getattr(result, "total_tokens", 0) or 0),
            total_time_ms=str(getattr(result, "total_time_ms", 0) or 0),
        )
        logger.info(f"Background chat job {job_id} completed")
    except Exception as exc:  # noqa: BLE001 — worker must not crash
        logger.exception(f"Background chat job {job_id} failed: {exc}")
        _update_job(
            job_id,
            status="failed",
            completed_at=datetime.now(UTC).isoformat(),
            error=str(exc)[:1000],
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
