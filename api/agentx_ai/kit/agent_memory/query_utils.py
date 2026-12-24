"""
Query utilities for the memory system.

Centralizes filter building, pagination, and type conversions for
PostgreSQL queries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import logging

logger = logging.getLogger(__name__)


# Common datetime fields found in memory records
COMMON_DATETIME_FIELDS = [
    "timestamp",
    "created_at",
    "last_accessed",
    "first_seen",
    "last_used",
    "started_at",
    "updated_at",
    "consolidated_at",
]


def convert_record_datetimes(
    record: dict[str, Any],
    fields: list[str] | None = None,
) -> dict[str, Any]:
    """
    Convert all DateTime fields in a record to ISO strings.

    Useful for preparing query results for JSON serialization.

    Args:
        record: A row as a dictionary
        fields: Specific fields to convert (default: common datetime fields)

    Returns:
        Record with converted datetime fields (mutates original)

    Usage:
        rows = session.execute(statement).mappings()
        entities = [convert_record_datetimes(dict(row)) for row in rows]
    """
    if fields is None:
        fields = COMMON_DATETIME_FIELDS

    for field_name in fields:
        value = record.get(field_name)
        if value is not None:
            record[field_name] = value.isoformat() if hasattr(value, "isoformat") else str(value)

    return record


def convert_all_datetimes(record: dict[str, Any]) -> dict[str, Any]:
    """
    Convert every temporal-valued field in a record to an ISO string.

    Unlike :func:`convert_record_datetimes` (which only touches a known allowlist),
    this walks all values and converts anything temporal — detected by
    duck-typing ``isoformat()`` — so no raw ``datetime`` reaches JSON
    serialization, whatever the field is called.
    Strings, numbers, lists, and dicts are left untouched.

    Args:
        record: A row as a dictionary.

    Returns:
        The record with temporal values converted (mutates original).
    """
    for key, value in record.items():
        if value is not None and not isinstance(value, str) and hasattr(value, "isoformat"):
            record[key] = value.isoformat()
    return record


def validate_pagination(
    offset: int = 0,
    limit: int = 20,
    max_limit: int = 100,
) -> tuple[int, int]:
    """
    Validate and clamp pagination parameters.

    Args:
        offset: Requested offset
        limit: Requested limit
        max_limit: Maximum allowed limit

    Returns:
        Tuple of (validated_offset, validated_limit)
    """
    return (
        max(0, int(offset)),
        min(max(1, int(limit)), max_limit),
    )


def validate_time_window(hours: int, max_hours: int = 8760) -> int:
    """
    Validate time window in hours.

    Args:
        hours: Requested hours
        max_hours: Maximum allowed (default: 1 year)

    Returns:
        Validated hours value
    """
    return max(1, min(int(hours), max_hours))


@dataclass
class SQLFilterBuilder:
    """
    Builder for PostgreSQL WHERE clauses.

    Usage:
        builder = SQLFilterBuilder()
        builder.add_user_filter(user_id).add_channel_filter(channel)
        where = builder.build()  # "WHERE user_id = :user_id AND ..."
        params = builder.params  # {"user_id": "...", "channel": "..."}
    """

    _conditions: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def add_user_filter(self, user_id: str | None) -> SQLFilterBuilder:
        """Add user_id filter if provided."""
        if user_id:
            self._conditions.append("user_id = :user_id")
            self.params["user_id"] = user_id
        return self

    def add_channel_filter(
        self,
        channel: str | list[str] | None,
        include_global: bool = True,
    ) -> SQLFilterBuilder:
        """Add channel filter with standard semantics (list = channel set).

        Lists render as numbered placeholders (``channel IN (:channel_0, …)``)
        so plain ``text()`` execution works without expanding bindparams.
        """
        if isinstance(channel, (list, tuple)):
            if not channel or "_all" in channel:
                return self
            names = []
            for i, chan in enumerate(channel):
                names.append(f":channel_{i}")
                self.params[f"channel_{i}"] = chan
            cond = f"channel IN ({', '.join(names)})"
            if include_global:
                cond = f"({cond} OR channel = '_global')"
            self._conditions.append(cond)
        elif channel == "_all" or channel is None:
            pass
        elif channel == "_global":
            self._conditions.append("channel = '_global'")
        else:
            if include_global:
                self._conditions.append(
                    "(channel = :channel OR channel = '_global')"
                )
            else:
                self._conditions.append("channel = :channel")
            self.params["channel"] = channel
        return self

    def add_custom(self, condition: str, **params: Any) -> SQLFilterBuilder:
        """Add custom condition with parameters."""
        if condition:
            self._conditions.append(condition)
            self.params.update(params)
        return self

    def build(self, prefix: str = "WHERE") -> str:
        """Build the WHERE clause."""
        if not self._conditions:
            return ""
        return f"{prefix} " + " AND ".join(self._conditions)

    def build_inline(self) -> str:
        """Build for inline use after existing WHERE."""
        if not self._conditions:
            return ""
        return " AND " + " AND ".join(self._conditions)
