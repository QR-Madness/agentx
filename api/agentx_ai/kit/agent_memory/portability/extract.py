"""Extract — export with verified deletion (Slice 1 of the Cores arc).

The hard invariant, in order and non-negotiable:

    export → write → verify → wipe → receipt

The wipe never runs until the written artifact re-parses cleanly from disk and
the verify holds it to what the wipe takes. The export runs in **exact-channel**
mode (``include_global=False``): a memory family is exported, counted and wiped
by the same channels, so its count stands for its rows. The tables beside the
store are exported by conversation and wiped by channel, so they are held row
for row: the rows a wipe of the channels takes there, as read at the verify,
must be the artifact's rows (``_live_rows``, ``_ROW_NAMES``). Artifacts land in the vault
(``data/vault/``, bind-mounted → survives containers) beside a ``.receipt.json``
sidecar; nothing hard-deletes them automatically (the grace window).

While an extract runs, its channels are **consolidation-frozen** via Redis keys
(``extract_freeze:{user_id}:{channel}``) so a sweep can't land facts mid-extract
(silent loss). Deeper write-freezes (``store_turn``) are deliberately deferred —
see ``todo/backlog/cores.md``.

The verify step is envelope-agnostic on purpose: a per-family
``(name, count_query)`` table (``memory.portability_store._count_queries``), so
future core envelopes (Agent/Project Cores) plug into the same verify-before-wipe
machinery. The counts and the wipe are the portability store's
(``memory.backend``), on whichever store the process runs; this module keeps the
freeze, the artifact, the tables beside the store (the transcript and, beside the
graph, the tool-call audit table) and the receipt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import text

from ..audit import MemoryAuditLogger, MemoryType, OperationType
from ..connections import RedisConnection, get_postgres_session
from ..memory.backend import portability_store
from ..query_utils import SQLFilterBuilder
from .exporter import MemoryExporter
from .importer import mirror_tables, wipe_pg_mirror
from .schema import MemoryExport

logger = logging.getLogger(__name__)

# Freeze TTL is a safety net — the finally-block thaw is the real cleanup.
FREEZE_TTL_S = 600
_FREEZE_KEY = "extract_freeze:{user_id}:{channel}"

DEFAULT_VAULT_DIR = Path("data") / "vault"

# What names a row of each table beside the store, in the artifact and in the
# table alike. A transcript row is the only one of its name; an audit row has no
# key of its own, so those rows are held as a count per name. A count per name
# is enough there because the export takes every audit row of its conversations
# (`exporter._export_pg_tools`): a narrower read there needs a finer name here.
_ROW_NAMES: dict[str, tuple[str, ...]] = {
    "conversation_logs": ("conversation_id", "turn_index"),
    "tool_invocations": ("conversation_id", "turn_index", "tool_name"),
}

class ExtractError(ValueError):
    """Bad extract request (channels missing / '_all' not allowed in v1)."""


class ExtractReceipt(BaseModel):
    """What an extract did — written beside the artifact and audit-logged."""

    user_id: str
    channels: list[str]
    file: str | None = None
    sha256: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    wiped_counts: dict[str, int] = Field(default_factory=dict)
    exported_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    verified: bool = False
    wiped: bool = False
    dry_run: bool = False
    error: str | None = None


# -- freeze (consolidation quiesce, v1 scope) ---------------------------


def freeze_key(user_id: str, channel: str) -> str:
    return _FREEZE_KEY.format(user_id=user_id, channel=channel)


def freeze_channels(user_id: str, channels: list[str]) -> None:
    client = RedisConnection.get_client()
    for chan in channels:
        client.set(freeze_key(user_id, chan), "1", ex=FREEZE_TTL_S)


def thaw_channels(user_id: str, channels: list[str]) -> None:
    client = RedisConnection.get_client()
    for chan in channels:
        client.delete(freeze_key(user_id, chan))


def is_channel_frozen(user_id: str, channel: str) -> bool:
    """True while an extract holds `channel`. Fail-open: Redis trouble must
    never stall consolidation (the extract's verify step still protects it)."""
    try:
        return bool(RedisConnection.get_client().exists(freeze_key(user_id, channel)))
    except Exception:  # noqa: BLE001
        return False


# -- pipeline -----------------------------------------------------------


def _normalize_channels(channels: list[str] | str | None) -> list[str]:
    if isinstance(channels, str):
        channels = [channels]
    chans = [c for c in (channels or []) if c and c.strip()]
    if not chans:
        raise ExtractError("Extract requires an explicit channel list.")
    if "_all" in chans:
        raise ExtractError(
            "Extract of '_all' is not supported — name the channels explicitly "
            "(cluster-wide snapshots live in portability.cluster)."
        )
    return list(dict.fromkeys(chans))


def _artifact_path(vault_dir: Path, channels: list[str]) -> Path:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^A-Za-z0-9_+-]+", "-", "+".join(channels)).strip("-_") or "core"
    return vault_dir / f"memcore_{slug[:80]}_{ts}.json"


def _write_artifact(path: Path, export: MemoryExport) -> str:
    """Write the envelope and return the file's sha256 (of the bytes on disk)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(export.model_dump_json(indent=2), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _live_counts(user_id: str, channels: list[str]) -> dict[str, int]:
    """Count every family in the live stores under the exact extract scope."""
    store = portability_store()
    counts = store.count_channels(user_id, channels)

    for table in mirror_tables(store):
        family = f"pg_{table}"
        builder = SQLFilterBuilder().add_channel_filter(channels, include_global=False)
        with get_postgres_session() as session:
            row = session.execute(
                text(f"SELECT count(*) AS c FROM {table} {builder.build()}"),  # noqa: S608
                builder.params,
            ).first()
            counts[family] = (row.c if row else 0) or 0
    return counts


def _live_rows(channels: list[str]) -> dict[str, Counter[tuple[Any, ...]]]:
    """The rows a wipe of `channels` takes from each table beside the store, by
    name (`_ROW_NAMES`), under the family the counts use (``pg_<table>``)."""
    rows: dict[str, Counter[tuple[Any, ...]]] = {}
    for table in mirror_tables(portability_store()):
        names = ", ".join(
            "conversation_id::text" if name == "conversation_id" else name for name in _ROW_NAMES[table]
        )
        builder = SQLFilterBuilder().add_channel_filter(channels, include_global=False)
        with get_postgres_session() as session:
            found = session.execute(
                text(f"SELECT {names} FROM {table} {builder.build()}"),  # noqa: S608 — fixed names, bound params
                builder.params,
            ).all()
        rows[f"pg_{table}"] = Counter(tuple(row) for row in found)
    return rows


def _artifact_rows(envelope: MemoryExport, family: str) -> Counter[tuple[Any, ...]]:
    """The artifact's rows of one table beside the store, by the same names."""
    names = _ROW_NAMES[family.removeprefix("pg_")]
    return Counter(tuple(row.get(name) for name in names) for row in getattr(envelope, family))


def verify_artifact(
    path: Path, live_counts: dict[str, int], live_rows: dict[str, Counter[tuple[Any, ...]]],
) -> tuple[bool, dict[str, int], list[str]]:
    """Re-read the artifact from disk and reconcile it against the live stores.

    Returns ``(ok, artifact_counts, mismatches)``. Envelope-agnostic: compares
    exactly the families present in both count dicts. A family in `live_rows`
    (a table beside the store, see `_live_rows`) is held row for row instead:
    the artifact's rows must be the live rows, name for name, so a wipe of the
    channels takes no row there, as read at the verify, that the artifact does
    not hold.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    envelope = MemoryExport.model_validate(payload)
    artifact_counts = envelope.counts()
    mismatches = [
        f"{family}: artifact={artifact_counts[family]} live={live}"
        for family, live in live_counts.items()
        if family in artifact_counts and family not in live_rows and artifact_counts[family] != live
    ]
    for family, live in live_rows.items():
        held = _artifact_rows(envelope, family)
        if held != live:
            mismatches.append(
                f"{family}: artifact={sum(held.values())} live={sum(live.values())} "
                f"({sum((live - held).values())} live not in the artifact, "
                f"{sum((held - live).values())} of the artifact not live in the channels)"
            )
    return (not mismatches, artifact_counts, mismatches)


def extract_memory(
    user_id: str,
    channels: list[str] | str,
    vault_dir: Path | str | None = None,
    dry_run: bool = False,
) -> ExtractReceipt:
    """Extract `channels` for `user_id`: export → write → verify → wipe → receipt.

    ``dry_run`` returns the counts + prospective vault path without writing or
    wiping anything. On any verify mismatch the artifact is kept and NOTHING is
    deleted (``verified=False`` on the receipt).
    """
    chans = _normalize_channels(channels)
    vault = Path(vault_dir) if vault_dir else DEFAULT_VAULT_DIR
    receipt = ExtractReceipt(user_id=user_id, channels=chans, dry_run=dry_run)

    if dry_run:
        receipt.counts = _live_counts(user_id, chans)
        receipt.file = str(_artifact_path(vault, chans))
        return receipt

    freeze_channels(user_id, chans)
    try:
        # 1. Export — exact-channel scope: the artifact must equal the wiped set.
        export = MemoryExporter(
            user_id=user_id, channels=chans, include_global=False
        ).export()

        # 2. Write + hash.
        path = _artifact_path(vault, chans)
        receipt.file = str(path)
        receipt.sha256 = _write_artifact(path, export)

        # 3. Verify from disk against the live stores. A file that won't even
        #    re-parse is a verify failure, not a crash — the artifact is kept
        #    and nothing gets deleted either way.
        try:
            ok, artifact_counts, mismatches = verify_artifact(
                path, _live_counts(user_id, chans), _live_rows(chans),
            )
        except Exception as e:  # noqa: BLE001
            ok, artifact_counts, mismatches = False, {}, [f"unreadable artifact: {e}"]
        receipt.counts = artifact_counts
        receipt.verified = ok
        if not ok:
            receipt.error = "verify failed: " + "; ".join(mismatches)
            logger.error(
                "Extract verify FAILED (user=%s channels=%s): %s — artifact kept, "
                "nothing deleted", user_id, chans, receipt.error,
            )
            return receipt

        # 4. Wipe — only now, and only the verified scope.
        store = portability_store()
        receipt.wiped_counts = store.wipe_channels(user_id, chans)
        receipt.wiped_counts.update(wipe_pg_mirror(chans, mirror_tables(store)))
        receipt.wiped = True
        return receipt
    finally:
        thaw_channels(user_id, chans)
        _finish_receipt(receipt)


def _finish_receipt(receipt: ExtractReceipt) -> None:
    """Persist the receipt beside the artifact + audit-log the operation."""
    if receipt.file and not receipt.dry_run:
        try:
            receipt_path = Path(receipt.file).with_suffix(".receipt.json")
            receipt_path.write_text(
                receipt.model_dump_json(indent=2), encoding="utf-8"
            )
        except OSError as e:  # keep the extract result even if the sidecar fails
            logger.warning("Could not write extract receipt sidecar: %s", e)
    try:
        MemoryAuditLogger().log_write(
            operation=OperationType.EXTRACT.value,
            memory_type=MemoryType.COMPOSITE.value,
            user_id=receipt.user_id,
            channel=",".join(receipt.channels),
            success=receipt.dry_run or receipt.wiped,
            error_message=receipt.error,
            metadata={
                "file": receipt.file,
                "sha256": receipt.sha256,
                "counts": receipt.counts,
                "wiped_counts": receipt.wiped_counts,
                "verified": receipt.verified,
                "dry_run": receipt.dry_run,
            },
        )
    except Exception as e:  # noqa: BLE001 — audit must not mask the receipt
        logger.warning("Could not audit-log extract: %s", e)

    logger.info(
        "Extract (user=%s channels=%s dry_run=%s verified=%s wiped=%s): %s",
        receipt.user_id, receipt.channels, receipt.dry_run, receipt.verified,
        receipt.wiped, receipt.file,
    )
