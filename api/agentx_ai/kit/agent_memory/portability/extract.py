"""Extract — export with verified deletion (Slice 1 of the Cores arc).

The hard invariant, in order and non-negotiable:

    export → write → verify → wipe → receipt

Nothing is deleted until the written artifact re-parses cleanly from disk and holds,
record for record, what is about to go. The export runs in **exact-channel** mode
(``include_global=False``), and every record goes by its own channel, a turn, a tool
call and a transcript row included. So a channel can be extracted out of a conversation
that continues in another: what the conversation holds there stays, and the
conversation with it.

- **The verify and the wipe are one transaction** that sees the store as it is at one
  moment (``PortabilityStore.wipe_channels``). It reads the channels again, the artifact
  is held to that (`verify_artifact`), and exactly that is deleted, memory and transcript.
  A channel that was written to since the export is therefore refused, and what is written
  to it later stays.
- **A record is compared whole**, but for the marks a recall leaves on it (`_USE`).
- **What goes and is not in the artifact** is a link that a record of another channel
  has to one of these: a fact elsewhere about an entity here.
- **A conversation memory does not hold** is in no export. Its transcript rows stay
  where they are, and the receipt says how many (``transcript_rows_left``).

Artifacts land in the vault (``data/vault/``, bind-mounted → survives containers)
beside a ``.receipt.json`` sidecar; nothing hard-deletes them automatically (the
grace window).

While an extract runs, its channels are **consolidation-frozen** via Redis keys
(``extract_freeze:{user_id}:{channel}``), so that a sweep does not write to them
mid-extract and have it refused. A fact that is shared with another channel can still
be replaced from there: then the extract is refused, and nothing is deleted. Deeper write-freezes (``store_turn``) are deliberately
deferred — see ``todo/backlog/cores.md``.

The verify step is envelope-agnostic on purpose: it compares whatever families the
envelope has, so future core envelopes (Agent/Project Cores) plug into the same
verify-before-wipe machinery. The reads and the wipe are the portability store's
(``memory.backend``), the transcript's included; this module keeps the freeze, the
artifact and the receipt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from datetime import datetime, UTC
from pathlib import Path

from pydantic import BaseModel, Field

from ..audit import MemoryAuditLogger, MemoryType, OperationType
from ..connections import RedisConnection
from ..memory.backend import portability_store
from ..memory.portability_store import ChannelsChanged, Collections
from .exporter import MemoryExporter
from .schema import MemoryExport

logger = logging.getLogger(__name__)

# Freeze TTL is a safety net — the finally-block thaw is the real cleanup.
FREEZE_TTL_S = 600
_FREEZE_KEY = "extract_freeze:{user_id}:{channel}"

DEFAULT_VAULT_DIR = Path("data") / "vault"

# What a recall writes on a record it returns (`stamp_access`). It is no part of what the
# record says, and may have moved on since the export.
_USE = frozenset({"last_accessed", "access_count"})


class ExtractError(ValueError):
    """Bad extract request (channels missing / '_all' not allowed in v1)."""


class _NotVerified(RuntimeError):
    """The artifact does not hold what the channels hold."""


class ExtractReceipt(BaseModel):
    """What an extract did — written beside the artifact and audit-logged."""

    user_id: str
    channels: list[str]
    file: str | None = None
    sha256: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    wiped_counts: dict[str, int] = Field(default_factory=dict)
    # Transcript rows of the channels that stay where they are: the user's memory does
    # not hold their conversations.
    transcript_rows_left: int = 0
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


def _records(envelope: MemoryExport, family: str) -> Counter[str]:
    """A family's records, each as one text to be compared whole, less the marks of `_USE`."""
    return Counter(
        json.dumps({key: value for key, value in record.items() if key not in _USE}, sort_keys=True)
        for record in getattr(envelope, family)
    )


def verify_artifact(path: Path, live: MemoryExport) -> tuple[dict[str, int], list[str]]:
    """Read the artifact back from disk and hold it to `live`, record for record.

    Returns the artifact's counts, and a line for each family in which the two differ:
    none, and the artifact holds what `live` holds.
    """
    artifact = MemoryExport.model_validate_json(path.read_text(encoding="utf-8"))
    now = MemoryExport.model_validate_json(live.model_dump_json())  # as the artifact was written and read
    mismatches = []
    for family in artifact.counts():
        ours, theirs = _records(artifact, family), _records(now, family)
        if ours != theirs:
            mismatches.append(f"{family}: {(ours - theirs).total()} only in the file, "
                              f"{(theirs - ours).total()} only in the channels")
    return artifact.counts(), mismatches


def extract_memory(
    user_id: str,
    channels: list[str] | str,
    vault_dir: Path | str | None = None,
    dry_run: bool = False,
) -> ExtractReceipt:
    """Extract `channels` for `user_id`: export → write → verify → wipe → receipt.

    ``dry_run`` returns the counts + prospective vault path without writing or
    wiping anything. Where the artifact does not hold what the channels hold, it is
    kept and NOTHING is deleted (``verified=False`` on the receipt).
    """
    chans = _normalize_channels(channels)
    vault = Path(vault_dir) if vault_dir else DEFAULT_VAULT_DIR
    receipt = ExtractReceipt(user_id=user_id, channels=chans, dry_run=dry_run)
    store = portability_store()

    if dry_run:
        receipt.counts = store.count_channels(user_id, chans)
        receipt.transcript_rows_left = store.count_transcript_rows_outside_memory(user_id, chans)
        receipt.file = str(_artifact_path(vault, chans))
        return receipt

    freeze_channels(user_id, chans)
    try:
        # 1. Export — exact-channel scope: the artifact must equal the wiped set.
        exporter = MemoryExporter(user_id=user_id, channels=chans, include_global=False)
        export = exporter.export()

        # 2. Write + hash.
        path = _artifact_path(vault, chans)
        receipt.file = str(path)
        receipt.sha256 = _write_artifact(path, export)
        receipt.transcript_rows_left = store.count_transcript_rows_outside_memory(user_id, chans)

        # 3. Verify from disk against what the wipe is about to delete, in its
        #    transaction. A file that won't even re-parse is a verify failure, not a
        #    crash — the artifact is kept and nothing gets deleted either way.
        def verify(held: Collections) -> None:
            try:
                receipt.counts, mismatches = verify_artifact(path, exporter.envelope(held))
            except (OSError, ValueError) as e:
                raise _NotVerified(f"unreadable artifact: {e}") from e
            if mismatches:
                raise _NotVerified(f"the channels are not what the file holds ({'; '.join(mismatches)})")
            receipt.verified = True

        # 4. Wipe — only what was verified.
        try:
            receipt.wiped_counts = store.wipe_channels(user_id, chans, verify)
        except (_NotVerified, ChannelsChanged) as e:
            receipt.verified = False
            receipt.error = f"verify failed: {e}"
            logger.error(
                "Extract verify FAILED (user=%s channels=%s): %s — artifact kept, "
                "nothing deleted", user_id, chans, receipt.error,
            )
            return receipt
        receipt.wiped = True
        return receipt
    except Exception as e:
        # Nothing was deleted: the wipe is one transaction. The caller hears the rest.
        receipt.error = f"extract failed: {type(e).__name__}"
        raise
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
                "transcript_rows_left": receipt.transcript_rows_left,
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
