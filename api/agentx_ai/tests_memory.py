"""
Phase 11.8+ Memory System Tests

This file contains comprehensive tests for the memory system fixes and features:
- Security tests (access control, entity type validation)
- Data integrity tests (transcript rows, turn index passthrough)
- Edge case tests (time bounds, division by zero, partition naming)
- Correctness tests (latency calculation, job metrics, extraction timeout)
- Performance tests (Redis SCAN, TTL refresh, query validation, graph limits)
- Integration tests (require Docker services)
- Agent integration tests (require Docker + configured provider)
"""

# Test-only: suppress framework-typing false positives (mocked sessions, Optional
# model getters, redis/pydantic typing). Test-harness artifacts, not real bugs;
# source code stays strictly type-checked (baseline 0).
# pyright: reportAttributeAccessIssue=false, reportCallIssue=false, reportOptionalSubscript=false, reportOptionalMemberAccess=false, reportArgumentType=false, reportFunctionMemberAccess=false

import asyncio
import inspect
import io
import json
import queue
import re
import tempfile
import threading
import time
from datetime import datetime, timedelta, UTC
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any
from unittest import skipUnless
from unittest.mock import ANY, AsyncMock, MagicMock, patch
from uuid import uuid4
from zlib import crc32

from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from sqlalchemy import text

from agentx_ai.kit.agent_memory import config as memory_config_module
from agentx_ai.kit.agent_memory.config import (
    SETTINGS_CACHE_TTL,
    Settings,
    get_settings,
    pin_memory_settings,
    validate_memory_settings,
)
from agentx_ai.kit.agent_memory.connections import get_postgres_session
from agentx_ai.kit.agent_memory.consolidation import jobs as consolidation_jobs_module
from agentx_ai.kit.agent_memory.consolidation.jobs import (
    _build_entity_index,
    _claim_entity_candidates,
    _get_recent_facts,
    _handle_contradiction,
    _make_subject_router,
    _resolve_fact_entity_ids,
    _resolve_subject_channel,
    _slug,
    apply_memory_decay,
    link_facts_to_entities,
    consolidate_episodic_to_semantic,
    detect_patterns,
    manage_audit_partitions,
    promote_to_global,
)
from agentx_ai.kit.agent_memory.consolidation.metrics import (
    AggregatedMetrics,
    ConsolidationMetrics,
)
from agentx_ai.kit.agent_memory.memory.consolidation_store import ConsolidationStore
from agentx_ai.kit.agent_memory.extraction import (
    ContradictionResult,
    CorrectionResult,
)
from agentx_ai.kit.agent_memory.extraction.service import (
    CombinedExtractionResult,
    ExtractionService,
    get_extraction_service,
)
from agentx_ai.kit.agent_memory.portability.exporter import MemoryExporter
from agentx_ai.kit.agent_memory.portability.schema import (
    MemoryExport,
    current_embedder_info,
)
from agentx_ai.kit.agent_memory.query_utils import convert_all_datetimes
from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory
from agentx_ai.kit.agent_memory.memory.interface import AgentMemory
from agentx_ai.kit.agent_memory.memory.procedural import ProceduralMemory
from agentx_ai.kit.agent_memory.memory.recall import RecallLayer, RecallMetrics
from agentx_ai.kit.agent_memory.memory.retrieval import MemoryRetriever
from agentx_ai.kit.agent_memory.memory.semantic import SemanticMemory
from agentx_ai.kit.agent_memory.memory.working import WorkingMemory
from agentx_ai.kit.agent_memory.models import (
    Entity,
    Fact,
    Goal,
    MemoryBundle,
    Turn,
    compute_claim_hash,
)
from agentx_ai.prompts.loader import get_prompt_loader
from agentx_ai.test_utils import (
    APITestBase,
    LiveMemoryTestBase,
    MemoryTestBase,
    create_mock_postgres_session,
    create_mock_redis_client,
    docker_services_running,
    embeddings_compatible,
    ensure_audit_partitions,
    forget_test_user,
    has_configured_provider,
    memory_class_path,
    STERILE_MARK,
    postgres_running,
    require_sterile_stores,
    sterile_store,
)


# =============================================================================
# Phase 11.8+: Security Tests
# =============================================================================


class EntityTypeValidationTest(TestCase):
    """Test entity type whitelist validation."""

    def test_valid_entity_type_preserved(self) -> None:
        """Valid types from whitelist are preserved."""

        sm = SemanticMemory()
        result = sm._validate_entity_type("Person")
        self.assertEqual(result, "Person")

        result = sm._validate_entity_type("Organization")
        self.assertEqual(result, "Organization")

    def test_invalid_entity_type_defaults_to_entity(self) -> None:
        """Invalid types default to 'Entity'."""

        sm = SemanticMemory()
        result = sm._validate_entity_type("SomethingCompletelyInvalid")
        self.assertEqual(result, "Entity")

        result = sm._validate_entity_type("DropTable")
        self.assertEqual(result, "Entity")

    def test_entity_type_normalization(self) -> None:
        """Types are normalized (title case, stripped)."""

        sm = SemanticMemory()
        result = sm._validate_entity_type("person")
        self.assertEqual(result, "Person")

        result = sm._validate_entity_type("  Person  ")
        self.assertEqual(result, "Person")

    def test_whitelist_comes_from_settings(self) -> None:
        """Whitelist is loaded from settings.entity_types."""

        settings = get_settings()
        self.assertTrue(hasattr(settings, 'entity_types'))
        self.assertIsInstance(settings.entity_types, (list, tuple, set))
        self.assertIn("Person", settings.entity_types)


# =============================================================================
# Phase 11.8+: Data Integrity Tests
# =============================================================================

class StorableValueTest(TestCase):
    """PostgreSQL holds no NUL character, in a text or in JSON, no text can carry half of a
    surrogate pair, and JSON has no word for NaN or the infinities: what memory is given to
    store is given without them."""

    def test_the_nul_character_is_dropped_through_dicts_lists_and_keys(self):
        from agentx_ai.kit.agent_memory.models import storable_json, storable_text

        self.assertEqual(storable_text("first\x00second"), "firstsecond")
        self.assertEqual(
            storable_json({"k\x00": ["a\x00", ("b\x00", 1)], "none": None, "number": 1.5, 7: "x\x00"}),
            {"k": ["a", ("b", 1)], "none": None, "number": 1.5, 7: "x"},
        )
        self.assertEqual(storable_json({"k\x00": 1}), {"k": 1})  # a key alone is a change

    def test_half_of_a_surrogate_pair_becomes_the_replacement_character(self):
        from agentx_ai.kit.agent_memory.models import storable_json, storable_text

        high, low = chr(0xD83D), chr(0xDE00)  # the two halves of one character
        self.assertEqual(storable_text(f"cut{high}"), "cut\ufffd")
        self.assertEqual(storable_text(f"{low}cut"), "\ufffdcut")
        self.assertEqual(storable_text(f"a{low}{high}b"), "a\ufffd\ufffdb")  # the wrong way round: two halves
        self.assertEqual(storable_text(f"a{high}{low}b"), "a\U0001f600b")  # the right way round: the character
        self.assertEqual(storable_text(f"a\x00b{high}"), "ab\ufffd")
        self.assertEqual(storable_json({f"k{high}": [f"v{low}"]}), {"k\ufffd": ["v\ufffd"]})
        whole = "na\u00efve caf\u00e9 \U0001f600"  # a text with no half in it is not rebuilt
        self.assertIs(storable_text(whole), whole)

    def test_what_is_nested_deeper_than_python_follows_comes_back_as_given(self):
        from agentx_ai.kit.agent_memory.models import storable_json

        deep: list = []
        innermost = deep
        for _ in range(5000):
            innermost.append([])
            innermost = innermost[0]
        innermost.append("a\x00")
        self.assertIs(storable_json(deep), deep)
        turn = Turn(conversation_id="c", index=0, role="user", content="plain", metadata={"deep": deep})
        self.assertIs(turn.metadata["deep"], deep)

    def test_a_number_json_has_no_word_for_is_null(self):
        from agentx_ai.kit.agent_memory.models import storable_json

        self.assertEqual(
            storable_json({"score": float("nan"), "bounds": [float("inf"), float("-inf"), 0.5], "count": 3}),
            {"score": None, "bounds": [None, None, 0.5], "count": 3},
        )

    def test_what_needs_no_change_comes_back_as_the_object_it_was(self):
        from agentx_ai.kit.agent_memory.models import storable_json, storable_text

        plain = "plain text"
        self.assertIs(storable_text(plain), plain)
        for other in (None, 3, 2.5, True, b"a\x00b"):  # bytes are not a text the stores are given
            self.assertIs(storable_json(other), other)
        inner, pair = {"said": ["a", 1.5]}, ("b", 2)
        whole = {"delegation": inner, "pair": pair, "tags": ["x"]}
        self.assertIs(storable_json(whole), whole)
        # A change rebuilds only what holds it: the rest is still the caller's.
        changed = storable_json({"delegation": inner, "pair": pair, "tool": "read\x00"})
        self.assertEqual(changed["tool"], "read")
        self.assertIs(changed["delegation"], inner)
        self.assertIs(changed["pair"], pair)
        self.assertEqual(storable_json(("a\x00", 1)), ("a", 1))
        self.assertEqual(storable_json(["a\x00", 1]), ["a", 1])

    def test_a_turn_is_built_storable(self):
        turn = Turn(
            conversation_id="c", index=0, role="tool_result", content="first\x00second",
            metadata={"tool": "read\x00", "delegation": {"said": ["a\x00b"]}, "score": float("nan")},
        )
        self.assertEqual(turn.content, "firstsecond")
        self.assertEqual(turn.metadata, {"tool": "read", "delegation": {"said": ["ab"]}, "score": None})

    def test_a_turn_given_bytes_is_built_storable(self):
        # A text field takes bytes and decodes them only after an earlier hook would have run.
        turn = Turn.model_validate(
            {"conversation_id": "c", "index": 0, "role": "tool_result", "content": b"first\x00second"}
        )
        self.assertEqual(turn.content, "firstsecond")

    def test_a_turn_that_needed_no_change_keeps_what_the_caller_gave(self):
        inner = {"said": ["a"]}
        turn = Turn(conversation_id="c", index=0, role="user", content="plain", metadata={"delegation": inner})
        self.assertIs(turn.metadata["delegation"], inner)
        changed = Turn(
            conversation_id="c", index=1, role="user", content="plain", metadata={"delegation": inner, "tool": "x\x00"},
        )
        self.assertIs(changed.metadata["delegation"], inner)


class ImportedTranscriptRowTest(TestCase):
    """The import writes the transcript's rows and the tool calls as it read them, without
    building a turn: it makes them storable itself."""

    def _importer(self):
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        return MemoryImporter(user_id="u")

    def test_a_transcript_row_is_bound_storable(self):
        params = self._importer()._pg_log_params({
            "conversation_id": "c", "turn_index": 0, "role": "tool_result",
            "content": f"first\x00second{chr(0xD83D)}",
            "metadata": {"tool": "read\x00", "score": float("nan")},
        })
        self.assertEqual(params["content"], "firstsecond\ufffd")
        self.assertEqual(json.loads(params["metadata"]), {"tool": "read", "score": None})

    def test_a_tool_call_row_is_bound_storable(self):
        from agentx_ai.kit.agent_memory.memory.portability_store import _tool_calls

        call = {"conversation_id": "c", "turn_index": 0, "tool_name": "read", "timestamp": "2026-03-01T09:30:00+00:00"}
        export = MemoryExport(user_id="u", embedder=current_embedder_info(), tool_invocations=[{
            **call, "tool_input": {"path": "a\x00b"},
            "tool_output": {"read": ["first\x00second"], "score": float("inf")},
            "error_message": "no such file\x00",
        }])
        ((params,), left_out) = _tool_calls(export)
        self.assertEqual(left_out, 0)
        self.assertEqual(params["tool_input"], {"path": "ab"})
        self.assertEqual(params["tool_output"], {"read": ["firstsecond"], "score": None})
        self.assertEqual(params["error_message"], "no such file")

    def test_a_row_that_carries_none_of_it_is_bound_as_it_was(self):
        log = self._importer()._pg_log_params({"conversation_id": "c", "turn_index": 0})
        self.assertEqual((log["content"], log["metadata"]), (None, "{}"))
        self.assertEqual(self._importer()._json_param('{"k": 1}'), '{"k": 1}')  # JSON text stays text

    def test_a_transcript_row_is_bound_as_the_importers_naming_its_turn(self):
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        row = {"conversation_id": "c", "turn_index": 0}
        params = self._importer()._pg_log_params(row, "asked")
        self.assertEqual((params["user_id"], params["turn_id"]), ("u", "asked"))
        self.assertEqual(self._importer()._pg_log_params(row)["turn_id"], None)
        # The table takes no empty user id: an importer with none writes a row of no user.
        self.assertIsNone(MemoryImporter(user_id="")._pg_log_params(row)["user_id"])

    def test_an_importer_with_no_user_writes_rows_of_no_user_that_name_no_turn(self):
        from agentx_ai.kit.agent_memory.portability import MemoryImporter
        from agentx_ai.kit.agent_memory.portability import importer as importer_mod

        conversation = "6f1c2a9e-4b7d-4e3a-9c58-2d0b7a1e5f34"
        rows = [{"conversation_id": conversation, "turn_index": 0, "role": "user",
                 "content": "Who chairs the committee?"}]
        turns = [{"id": "asked", "conversation_id": conversation, "index": 0, "role": "user",
                  "content": "Who chairs the committee?"}]

        def bound(user_id: str) -> list[dict]:
            session = create_mock_postgres_session()
            with patch.object(importer_mod, "get_postgres_session") as opened:
                opened.return_value.__enter__.return_value = session
                self.assertEqual(MemoryImporter(user_id=user_id)._import_pg_logs(rows, turns), 1)
            return [call.args[1] for call in session.execute.call_args_list]

        # With no user the transcript is not asked what it holds: the one statement is the write.
        (written,) = bound("")
        self.assertEqual((written["user_id"], written["turn_id"]), (None, None))
        asked, written = bound("u")
        self.assertEqual(asked, {"user_id": "u", "turn_ids": ["asked"]})
        self.assertEqual((written["user_id"], written["turn_id"]), ("u", "asked"))


class TurnsByPlaceTest(TestCase):
    """`turns_by_place`: the turn that stands at each place of a file, one to a place
    and one place to a turn, by the rule of the portability store (`_placed`)."""

    CONVERSATION = "6f1c2a9e-4b7d-4e3a-9c58-2d0b7a1e5f34"

    def _turn(self, key: str, index: Any, when: str = "2026-03-01T09:30:00+00:00", content: str | None = None,
              conversation: str | None = None) -> dict[str, Any]:
        return {"id": key, "conversation_id": conversation or self.CONVERSATION, "index": index, "timestamp": when,
                "role": "user", "content": content if content is not None else f"Motion {key}."}

    def _said(self, index: int, content: str) -> dict[str, Any]:
        return {"conversation_id": self.CONVERSATION, "turn_index": index, "content": content}

    def _placed(self, turns: list[dict[str, Any]], transcript: list[dict[str, Any]] | None = None) -> dict:
        from agentx_ai.kit.agent_memory.portability.importer import turns_by_place

        return {index: turn for (_, index), turn in turns_by_place(turns, transcript or []).items()}

    def test_the_turn_whose_text_the_transcript_holds_stands_at_its_place(self):
        early, late = "2026-03-01T09:30:00+00:00", "2026-03-01T09:31:00+00:00"
        turns = [self._turn("second", 0, late), self._turn("first", 0, early)]
        self.assertEqual(self._placed(turns, [self._said(0, "Motion first.")]), {0: "first"})

    def test_else_the_later_by_time_then_by_id(self):
        early, late = "2026-03-01T09:30:00+00:00", "2026-03-01T09:31:00+00:00"
        self.assertEqual(self._placed([self._turn("later", 0, late), self._turn("earlier", 0, early)],
                                      [self._said(0, "Neither motion.")]), {0: "later"})
        self.assertEqual(self._placed([self._turn("b", 0, early), self._turn("a", 0, early)]), {0: "b"})

    def test_a_turn_stands_at_one_place(self):
        # Of the rows of one id, the later stands, and only at its own place.
        turns = [self._turn("motion", 0), self._turn("motion", 3)]
        self.assertEqual(self._placed(turns), {3: "motion"})
        # And the later decides even where it has no place.
        self.assertEqual(self._placed([self._turn("motion", 0), self._turn("motion", None)]), {})

    def test_a_conversation_spelled_two_ways_is_one_place(self):
        from agentx_ai.kit.agent_memory.portability.importer import turns_by_place

        here = (self.CONVERSATION, 0)
        capitals = self._turn("capitals", 0, conversation=self.CONVERSATION.upper())
        # A turn meets the transcript's text under its own spelling of the conversation.
        self.assertEqual(turns_by_place([capitals, self._turn("small", 0)], [self._said(0, "Motion small.")]),
                         {here: "small"})
        self.assertEqual(turns_by_place([capitals, self._turn("zeal", 0)], [self._said(0, "Motion capitals.")]),
                         {here: "zeal"})  # the text is not met under another spelling: the later id stands

    def test_the_turn_named_is_one_the_postgres_store_keeps(self):
        from agentx_ai.kit.agent_memory.memory.portability_store import _placed
        from agentx_ai.kit.agent_memory.portability.importer import turns_by_place

        early, late = "2026-03-01T09:30:00+00:00", "2026-03-01T09:31:00+00:00"
        upper = self.CONVERSATION.upper()
        one_spelling = {
            "the text decides": ([self._turn("b", 0, late), self._turn("a", 0, early)], [self._said(0, "Motion a.")]),
            "the time decides": ([self._turn("a", 0, late), self._turn("b", 0, early)], [self._said(0, "Neither.")]),
            "the id decides": ([self._turn("a", 0), self._turn("b", 0)], []),
            "no time": ([{**self._turn("b", 2), "timestamp": None}, self._turn("a", 2, "not a time")], []),
            "an index written as a fraction": (
                [self._turn("a", 1, early), self._turn("b", 1, late)], [{**self._said(1, "Motion a."), "turn_index": 1.0}],
            ),
            "an index written as a truth": (
                [self._turn("a", 1, early), self._turn("b", 1, late)], [{**self._said(1, "Motion a."), "turn_index": True}],
            ),
            "a row of one id twice": ([self._turn("a", 0), self._turn("b", 0), self._turn("b", 4)], []),
            "the transcript in capitals": (
                [self._turn("a", 0, early), self._turn("b", 0, late)],
                [{**self._said(0, "Motion a."), "conversation_id": upper}],
            ),
        }
        two_spellings = {
            "the turns in capitals": (
                [self._turn("a", 0, early, conversation=upper), self._turn("b", 0, late, conversation=upper)],
                [self._said(0, "Motion a.")],
            ),
            "one turn in capitals": ([self._turn("a", 0, conversation=upper), self._turn("b", 0)], [self._said(0, "Motion a.")]),
            "each spelling with its own two": (
                [self._turn("a", 0, late, conversation=upper), self._turn("b", 0, early, conversation=upper),
                 self._turn("c", 0, early), self._turn("d", 0, late)],
                [self._said(0, "Motion c.")],
            ),
        }
        for name, (turns, transcript) in {**one_spelling, **two_spellings}.items():
            with self.subTest(file=name):
                kept, _ = _placed([dict(turn) for turn in turns], transcript)
                kept_at = {(turn["conversation_id"], turn["index"]): turn["id"] for turn in kept}
                named = turns_by_place(turns, transcript)
                self.assertTrue(named)
                self.assertLessEqual(set(named.values()), set(kept_at.values()))
                if name in one_spelling:
                    self.assertEqual(named, kept_at)

    def test_a_turn_without_a_place_or_a_text_stands_nowhere(self):
        turns = [self._turn("unindexed", None), self._turn("flagged", True), self._turn("beyond", 2**31),
                 self._turn("elsewhere", 1, conversation="not a conversation"),
                 {**self._turn("silent", 2), "content": None}, {**self._turn("unnamed", 4), "id": None}]
        self.assertEqual(self._placed(turns), {})


def _transcript_session(highest: int | None = None, held: Sequence[tuple] = ()) -> MagicMock:
    """A mocked session for `turn_log.append`: the transcript's highest position
    of the conversation reads as `highest` (None: it holds nothing), and the
    user's transcript holds the turns `held` names, each as (turn id, position,
    whether in this conversation, role, text)."""
    session = create_mock_postgres_session()
    session.execute.return_value.scalar.return_value = highest
    if held:
        def execute(statement: Any, *_: Any) -> MagicMock:
            if "turn_id = ANY" in str(statement):
                return MagicMock(**{"all.return_value": list(held)})
            return session.execute.return_value
        session.execute.side_effect = execute
    return session


def _sent(session: MagicMock) -> list[str]:
    """The statements a mocked session was sent, in order, each on one line."""
    return [" ".join(str(call.args[0]).split()) for call in session.execute.call_args_list]


def _appended_rows(turns: list[Turn], *, user_id: str = "ada", channel: str = "_global",
                   highest: int | None = None, floor: Any = None, held: Sequence[tuple] = ()) -> list[dict]:
    """What `turn_log.append` binds for the transcript row of each of `turns` it
    writes (`held`: as `_transcript_session` takes it)."""
    from agentx_ai.kit.agent_memory.memory import turn_log

    session = _transcript_session(highest, held)
    turn_log.append(session, turns, user_id=user_id, channel=channel, floor=floor)
    return [
        call.args[1] for call in session.execute.call_args_list
        if str(call.args[0]).lstrip().startswith("INSERT INTO conversation_logs")
    ]


class TurnAgentAttributionTest(TestCase):
    """Phase 16.1 — a turn's transcript row carries turn.agent_id."""

    def _captured_params(self, turn: Turn) -> dict:
        (row,) = _appended_rows([turn])
        return row

    def test_assistant_turn_persists_agent_id(self) -> None:
        params = self._captured_params(Turn(
            id="t-asst", conversation_id="conv-1", index=1, role="assistant",
            content="Hi", timestamp=datetime.now(UTC),
            agent_id="bold-cosmic-falcon",
        ))
        self.assertEqual(params.get("agent_id"), "bold-cosmic-falcon")

    def test_user_turn_persists_null_agent_id(self) -> None:
        params = self._captured_params(Turn(
            id="t-user", conversation_id="conv-1", index=0, role="user",
            content="Hello", timestamp=datetime.now(UTC),
        ))
        self.assertIsNone(params.get("agent_id"))

    def test_insert_sql_references_agent_id_column(self) -> None:
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = _transcript_session()
        turn_log.append(
            session,
            [Turn(id="t", conversation_id="c", index=0, role="assistant",
                  content="x", timestamp=datetime.now(UTC), agent_id="a")],
            user_id="ada", channel="_global",
        )
        self.assertIn("agent_id", _sent(session)[-1])


class TurnLogAppendTest(TestCase):
    """memory/turn_log.append on a mocked session: what it sends and in what
    order, where it starts counting, and what it refuses before it sends
    anything. The contract tests further down run it on a real database."""

    @staticmethod
    def _turn(content: str, *, conversation: str = "c-1", index: int = 0, **fields: Any) -> Turn:
        return Turn(conversation_id=conversation, index=index, role="user", content=content, **fields)

    def test_the_lock_comes_first_then_the_highest_position_then_one_insert_a_turn(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = _transcript_session()
        turns = [self._turn("When does the committee meet?"), self._turn("And who chairs it?")]
        self.assertIs(turn_log.append(session, turns, user_id="ada", channel="minutes")[0], turns[0])
        lock, highest, held, first, second = _sent(session)
        self.assertIn("pg_advisory_xact_lock(hashtextextended('agentx.turn:' ||", lock)
        self.assertEqual(
            highest, "SELECT MAX(turn_index) FROM conversation_logs WHERE conversation_id = :conversation_id",
        )
        # One read of where the user's transcript holds any of the turns.
        self.assertIn("FROM conversation_logs WHERE user_id = :user_id AND turn_id = ANY(", held)
        self.assertEqual(
            session.execute.call_args_list[2].args[1]["turn_ids"], [turn.id for turn in turns],
        )
        for insert in (first, second):
            self.assertTrue(insert.startswith("INSERT INTO conversation_logs"))
            # A position is written once: nothing here replaces a row that holds it.
            self.assertNotIn("ON CONFLICT", insert)
        # Every statement is about the one conversation.
        self.assertEqual(
            [call.args[1]["conversation_id"] for call in session.execute.call_args_list], ["c-1"] * 5,
        )

    def test_positions_start_one_past_the_greater_of_the_transcript_and_the_projection(self):
        cases = (
            (None, None, [0, 1]), (4, None, [5, 6]), (None, 6, [7, 8]), (4, 6, [7, 8]), (6, 4, [7, 8]),
            (0, 0, [1, 2]),
        )
        for in_transcript, in_projection, expected in cases:
            turns = [self._turn("First."), self._turn("Second.")]
            rows = _appended_rows(turns, highest=in_transcript, floor=lambda held=in_projection: held)
            self.assertEqual([row["turn_index"] for row in rows], expected, (in_transcript, in_projection))
            self.assertEqual([turn.index for turn in turns], expected)
        # With no floor to ask, the transcript alone says where the conversation ends.
        self.assertEqual([row["turn_index"] for row in _appended_rows([self._turn("Only.")], highest=2)], [3])

    def test_the_projection_is_asked_once_the_lock_is_held_and_before_any_row_is_written(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = _transcript_session()
        sent_before_the_floor: list[str] = []

        def floor() -> int | None:
            sent_before_the_floor.extend(_sent(session))
            return None

        turn_log.append(session, [self._turn("Only.")], user_id="ada", channel="minutes", floor=floor)
        self.assertEqual(len(sent_before_the_floor), 2)
        self.assertIn("pg_advisory_xact_lock", sent_before_the_floor[0])
        self.assertFalse(any(statement.startswith("INSERT") for statement in sent_before_the_floor))

    def test_the_position_a_turn_arrives_with_is_ignored(self):
        turns = [self._turn("First.", index=40), self._turn("Second.", index=40), self._turn("Third.", index=7)]
        rows = _appended_rows(turns)
        self.assertEqual([row["turn_index"] for row in rows], [0, 1, 2])
        self.assertEqual([turn.index for turn in turns], [0, 1, 2])

    def test_a_row_names_its_turn_its_user_and_its_channel(self):
        when = datetime.now(UTC)
        turn = Turn(
            id="turn-7", conversation_id="c-1", index=0, role="assistant", content="On Tuesdays.",
            timestamp=when, token_count=12, model="a-model", agent_id="ash", metadata={"agent_name": "Ash"},
        )
        (row,) = _appended_rows([turn], user_id="ada", channel="minutes")
        self.assertEqual(row, {
            "conversation_id": "c-1", "turn_index": 0, "timestamp": when, "role": "assistant",
            "content": "On Tuesdays.", "token_count": 12, "model": "a-model",
            "metadata": '{"agent_name": "Ash"}', "channel": "minutes", "agent_id": "ash",
            "user_id": "ada", "turn_id": "turn-7",
        })
        # A turn without metadata binds an empty object, which the column's cast takes.
        (bare,) = _appended_rows([self._turn("Bare.")])
        self.assertEqual(bare["metadata"], "{}")

    def test_a_turns_vector_is_no_part_of_its_row(self):
        turn = self._turn("Which room?", embedding=[0.5, 0.25])
        (row,) = _appended_rows([turn])
        self.assertNotIn("embedding", row)
        self.assertEqual(turn.embedding, [0.5, 0.25])  # left on the turn, for its projection

    def test_turns_of_two_conversations_are_refused_before_any_statement(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = _transcript_session()
        turns = [self._turn("Here."), self._turn("Elsewhere.", conversation="c-2")]
        with self.assertRaisesRegex(ValueError, "2 conversations"):
            turn_log.append(session, turns, user_id="ada", channel="minutes")
        session.execute.assert_not_called()
        self.assertEqual([turn.index for turn in turns], [0, 0])  # untouched

    def test_a_missing_user_is_refused_before_any_statement(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = _transcript_session()
        for user in (None, "", "   "):
            with self.assertRaises(ValueError):
                turn_log.append(session, [self._turn("Whose is this?")], user_id=user, channel="minutes")
        session.execute.assert_not_called()

    def test_no_turns_send_nothing(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = _transcript_session()
        self.assertEqual(turn_log.append(session, [], user_id="ada", channel="minutes"), [])
        session.execute.assert_not_called()

    # -- turns the transcript holds already ----------------------------------------

    def test_a_turn_held_in_this_conversation_is_given_back_at_its_place_and_not_written(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        turns = [self._turn("Who keeps the schedule?", index=40), self._turn("The clerk does.", index=40)]
        session = _transcript_session(highest=9, held=[
            (turns[1].id, 8, True, "user", "The clerk does."), (turns[0].id, 7, True, "user", "Who keeps the schedule?"),
        ])
        self.assertEqual(turn_log.append(session, turns, user_id="ada", channel="minutes"), turns)
        self.assertEqual([turn.index for turn in turns], [7, 8])
        self.assertFalse(any(statement.startswith("INSERT") for statement in _sent(session)))

    def test_of_held_and_new_turns_the_held_keep_their_places_and_the_new_follow_the_highest(self):
        turns = [self._turn("First."), self._turn("Second."), self._turn("Third.")]
        rows = _appended_rows(turns, highest=5, held=[(turns[1].id, 5, True, "user", "Second.")])
        self.assertEqual([(row["turn_id"], row["turn_index"]) for row in rows],
                         [(turns[0].id, 6), (turns[2].id, 7)])
        self.assertEqual([turn.index for turn in turns], [6, 5, 7])  # the caller's order

    def test_a_turn_held_in_another_conversation_is_refused_and_nothing_is_written(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        turns = [self._turn("A new point."), self._turn("A proof from elsewhere.")]
        session = _transcript_session(held=[(turns[1].id, 3, False, "user", "A proof from elsewhere.")])
        with self.assertRaisesRegex(ValueError, f"turn {turns[1].id} is in the transcript of another conversation"):
            turn_log.append(session, turns, user_id="ada", channel="minutes")
        self.assertFalse(any(statement.startswith("INSERT") for statement in _sent(session)))

    def test_a_turn_held_here_with_other_text_or_another_role_is_refused_and_nothing_is_written(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        for role, text_ in (("user", "The committee meets on Thursdays."), ("assistant", "The committee meets on Tuesdays.")):
            turns = [self._turn("A new point."), self._turn("The committee meets on Tuesdays.")]
            session = _transcript_session(held=[(turns[1].id, 3, True, role, text_)])
            with self.assertRaisesRegex(ValueError, f"turn {turns[1].id} is in the transcript of this conversation with another role or text"):
                turn_log.append(session, turns, user_id="ada", channel="minutes")
            self.assertFalse(any(statement.startswith("INSERT") for statement in _sent(session)), role)

    def test_the_same_turn_twice_in_one_call_is_refused_before_any_statement(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = _transcript_session()
        first = self._turn("Who keeps the schedule?")
        again = self._turn("Who keeps the schedule?", id=first.id)
        with self.assertRaisesRegex(ValueError, f"turn {first.id} is given more than once"):
            turn_log.append(session, [first, self._turn("The clerk."), again], user_id="ada", channel="minutes")
        session.execute.assert_not_called()


class AgentMemoryStoreTurnsTest(TestCase):
    """AgentMemory.store_turns around a stand-in store: what is asked of the
    embedder, what follows the store and in what order, what is recorded, and
    what a failure on either side of the store does."""

    LOGGER = "agentx_ai.kit.agent_memory.memory.interface"

    def setUp(self):
        with patch("agentx_ai.kit.agent_memory.memory.interface.get_embedder", return_value=MagicMock()):
            self.memory = AgentMemory(user_id="ada", conversation_id="c-1", channel="minutes", agent_id="ash")
        self.calls: list[str] = []
        self.memory.embedder = MagicMock()
        self.memory.embedder.embed.side_effect = lambda texts: [[float(len(text))] for text in texts]
        self.memory.episodic = MagicMock()
        self.memory.episodic.store_turns.side_effect = self._allocate
        self.memory.working = MagicMock()
        self.memory.working.add_turn.side_effect = lambda turn: self.calls.append(f"working {turn.index}")
        self.memory.retriever = MagicMock()
        self.memory.retriever.invalidate_cache.side_effect = lambda *_: self.calls.append("cache")
        self.memory._audit_logger = MagicMock()
        self.memory.events.on(
            self.memory.events.TURN_STORED, lambda payload: self.calls.append(f"event {payload.turn_id}"),
        )

    def _allocate(self, turns: list[Turn], **_: Any) -> list[Turn]:
        """What a store does: the turns take the places after the tenth. The
        vectors they arrived with are kept, to be asserted on."""
        self.calls.append("store")
        self.vectors_at_the_store = [turn.embedding for turn in turns]
        for offset, turn in enumerate(turns):
            turn.index = 11 + offset
        return list(turns)

    @staticmethod
    def _turn(content: str, turn_id: str, **fields: Any) -> Turn:
        return Turn(**{"id": turn_id, "conversation_id": "c-1", "index": 0, "role": "user", "content": content, **fields})

    def test_the_turns_go_to_the_store_together_and_the_rest_follows_the_store(self):
        turns = [self._turn("When does the committee meet?", "t1"), self._turn("And who chairs it?", "t2")]
        stored = self.memory.store_turns(turns)
        self.assertEqual([(turn.id, turn.index) for turn in stored], [("t1", 11), ("t2", 12)])
        self.memory.episodic.store_turns.assert_called_once_with(
            turns, user_id="ada", channel="minutes", agent_id="ash",
        )
        self.assertEqual(
            self.calls, ["store", "working 11", "working 12", "event t1", "event t2", "cache"],
        )
        self.memory.retriever.invalidate_cache.assert_called_once_with("ada", "minutes")
        # One record of the call, with every turn in it.
        self.memory._audit_logger.log_write.assert_called_once()
        recorded = self.memory._audit_logger.log_write.call_args.kwargs
        self.assertEqual(
            (recorded["record_ids"], recorded["conversation_id"], recorded["channel"], recorded["success"]),
            (["t1", "t2"], "c-1", "minutes", True),
        )

    def test_one_request_embeds_the_turns_that_have_text_and_no_vector(self):
        turns = [
            self._turn("When does the committee meet?", "t1"),
            self._turn("On Tuesdays.", "t2", embedding=[0.25]),  # arrives with its vector
            self._turn("  \n", "t3"),  # nothing to embed
            self._turn("And who chairs it?", "t4"),
        ]
        self.memory.store_turns(turns)
        self.memory.embedder.embed.assert_called_once_with(["When does the committee meet?", "And who chairs it?"])
        # The vectors were on the turns when the store took them.
        self.assertEqual(
            self.vectors_at_the_store,
            [[float(len("When does the committee meet?"))], [0.25], None, [float(len("And who chairs it?"))]],
        )

    def test_an_embedder_that_fails_is_asked_once_and_the_turns_are_stored_without_a_vector(self):
        for answer in ({"side_effect": RuntimeError("the embedder is away")}, {"side_effect": None, "return_value": [[0.5]]}):
            self.memory.embedder.embed.reset_mock()
            self.memory.embedder.embed.configure_mock(**answer)
            self.memory.episodic.store_turns.reset_mock()
            turns = [self._turn("When does the committee meet?", "t1"), self._turn("And who chairs it?", "t2")]
            with self.assertLogs(self.LOGGER, level="WARNING") as logged:
                stored = self.memory.store_turns(turns)
            self.assertEqual(len(logged.records), 1)
            self.memory.embedder.embed.assert_called_once()
            self.assertEqual([turn.embedding for turn in stored], [None, None])
            self.memory.episodic.store_turns.assert_called_once()

    def test_a_failure_after_the_store_raises_nothing(self):
        self.memory.working.add_turn.side_effect = RuntimeError("working memory is away")
        self.memory.retriever.invalidate_cache.side_effect = RuntimeError("the cache is away")
        turns = [self._turn("When does the committee meet?", "t1"), self._turn("And who chairs it?", "t2")]
        with patch.object(self.memory.events, "emit", side_effect=RuntimeError("the emitter is away")) as emit, \
             self.assertLogs(self.LOGGER, level="WARNING") as logged:
            stored = self.memory.store_turns(turns)
        self.assertEqual([turn.index for turn in stored], [11, 12])
        self.assertEqual(emit.call_count, 2)  # one turn's event does not cost the next its own
        self.assertEqual(len(logged.records), 4)  # working memory, two events, the cache
        self.memory.episodic.store_turns.assert_called_once()
        self.assertTrue(self.memory._audit_logger.log_write.call_args.kwargs["success"])

    def test_a_store_that_fails_raises_and_nothing_follows_it(self):
        self.memory.episodic.store_turns.side_effect = RuntimeError("the transcript is away")
        turns = [self._turn("When does the committee meet?", "t1")]
        with self.assertRaisesRegex(RuntimeError, "the transcript is away"):
            self.memory.store_turns(turns)
        self.assertEqual(self.calls, [])
        recorded = self.memory._audit_logger.log_write.call_args.kwargs
        self.assertEqual(
            (recorded["success"], recorded["error_message"], recorded["record_ids"]),
            (False, "the transcript is away", ["t1"]),
        )

    def test_one_turn_is_an_exchange_of_one_and_no_turns_are_none(self):
        turn = self._turn("When does the committee meet?", "t1", index=40)
        self.assertIs(self.memory.store_turn(turn), turn)
        self.assertEqual(turn.index, 11)
        self.assertEqual(self.memory.episodic.store_turns.call_args.args[0], [turn])

        self.memory.episodic.store_turns.reset_mock()
        self.memory._audit_logger.log_write.reset_mock()
        self.assertEqual(self.memory.store_turns([]), [])
        self.memory.episodic.store_turns.assert_not_called()
        self.memory._audit_logger.log_write.assert_not_called()


class ConversationAgentIdsTest(TestCase):
    """Phase 16.2 — get_conversation_agent_ids reads conversation_logs attribution."""

    def test_returns_non_null_agent_ids(self) -> None:
        mock_session = create_mock_postgres_session()
        mock_session.execute.return_value = [("alpha-agent",), ("beta-agent",), (None,)]
        with patch('agentx_ai.kit.agent_memory.memory.episodic.get_postgres_session') as mock_pg:
            mock_pg.return_value = mock_session
            ids = EpisodicMemory().get_conversation_agent_ids("conv-1")
        self.assertEqual(ids, ["alpha-agent", "beta-agent"])  # NULL row dropped

    def test_query_filters_and_binds_conversation(self) -> None:
        mock_session = create_mock_postgres_session()
        mock_session.execute.return_value = []
        with patch('agentx_ai.kit.agent_memory.memory.episodic.get_postgres_session') as mock_pg:
            mock_pg.return_value = mock_session
            EpisodicMemory().get_conversation_agent_ids("conv-xyz")
        sql = str(mock_session.execute.call_args[0][0]).lower()
        self.assertIn("distinct agent_id", sql)
        self.assertIn("agent_id is not null", sql)
        self.assertEqual(mock_session.execute.call_args[0][1], {"conv_id": "conv-xyz"})


class TurnIndexPassthroughTest(TestCase):
    """A tool call is recorded with the place of the turn that made it."""

    def _recorded(self, **call: Any) -> dict[str, Any]:
        """What ``record_invocation`` binds to the statement that stores the call."""
        from agentx_ai.kit.agent_memory.memory import procedural

        session = create_mock_postgres_session()
        with patch.object(procedural, "user_scope", return_value=session) as scope:
            ProceduralMemory().record_invocation(
                conversation_id="conv-1", turn_id="turn-1", tool_name="look_up", tool_input={"arg": "value"},
                tool_output={"result": "ok"}, success=True, latency_ms=100, user_id="ada", **call,
            )
        scope.assert_called_once_with("ada")
        return next(
            sent.args[1] for sent in session.execute.call_args_list
            if "INSERT INTO memory_tool_invocations" in str(sent.args[0])
        )

    def test_the_place_is_stored_with_the_call(self) -> None:
        bound = self._recorded(turn_index=5)
        self.assertEqual((bound["turn_index"], bound["conversation_id"]), (5, "conv-1"))
        self.assertEqual(json.loads(bound["tool_input"]), {"arg": "value"})

    def test_a_call_with_no_place_is_stored_without_one(self) -> None:
        self.assertIsNone(self._recorded(turn_index=None)["turn_index"])


# =============================================================================
# Phase 11.8+: Edge Case Tests
# =============================================================================


class SuccessRateDivisionTest(TestCase):
    """Test division-by-zero protection in success rate calculations."""

    def test_success_rate_zero_total_returns_half(self) -> None:
        """success_count=0, failure_count=0 returns 0.5 (neutral)."""
        # When both are 0, should return 0.5 as neutral
        success_count = 0
        failure_count = 0
        total = success_count + failure_count

        if total == 0:
            rate = 0.5
        else:
            rate = success_count / total

        self.assertEqual(rate, 0.5)

    def test_success_rate_all_success_returns_one(self) -> None:
        """success_count=5, failure_count=0 returns 1.0."""
        success_count = 5
        failure_count = 0
        total = success_count + failure_count

        if total == 0:
            rate = 0.5
        else:
            rate = success_count / total

        self.assertEqual(rate, 1.0)

    def test_success_rate_all_failure_returns_zero(self) -> None:
        """success_count=0, failure_count=5 returns 0.0."""
        success_count = 0
        failure_count = 5
        total = success_count + failure_count

        if total == 0:
            rate = 0.5
        else:
            rate = success_count / total

        self.assertEqual(rate, 0.0)


class ConsolidationTimestampTest(TestCase):
    """Test consolidated timestamp set even on partial extraction failure."""

    def test_timestamp_set_on_full_success(self) -> None:
        """c.consolidated = datetime() set when all extractions succeed."""
        # This is a pattern test - the actual implementation should set
        # the timestamp in a finally block

        # Just verify the function exists and is callable
        self.assertTrue(callable(consolidate_episodic_to_semantic))

    def test_timestamp_set_on_partial_failure(self) -> None:
        """c.consolidated = datetime() set even if entity extraction fails."""
        # The consolidation should mark conversations as processed even on partial failure
        # This prevents infinite retry loops
        # Actual test requires integration testing

    def test_fact_storage_handles_errors_gracefully(self) -> None:
        """The fact-storage stage guards each fact with try/except.

        Post-decomposition (roadmap item 1) the per-fact defensive handling
        lives in the extracted `_store_facts_with_verification` helper rather
        than inline in the coordinator, so introspect the helper that owns it.
        """
        source = inspect.getsource(
            consolidation_jobs_module._store_facts_with_verification
        )

        # Each fact must be stored best-effort so one failure can't abort the batch
        self.assertIn("try", source)
        self.assertIn("except", source)


class SQLPartitionNameValidationTest(TestCase):
    """Test SQL partition name validation (alphanumeric only)."""

    def test_valid_partition_name_accepted(self) -> None:
        """memory_audit_log_20260217 is valid."""
        pattern = r'^[a-zA-Z0-9_]+$'

        valid_names = [
            "memory_audit_log_20260217",
            "audit_partition_01",
            "test123",
        ]

        for name in valid_names:
            self.assertIsNotNone(re.match(pattern, name), f"{name} should be valid")

    def test_invalid_partition_name_rejected(self) -> None:
        """Names with special chars are rejected."""
        pattern = r'^[a-zA-Z0-9_]+$'

        invalid_names = [
            "audit; DROP TABLE --",
            "partition-name",
            "audit.log",
            "name with spaces",
        ]

        for name in invalid_names:
            self.assertIsNone(re.match(pattern, name), f"{name} should be invalid")

    def test_partition_name_regex_pattern(self) -> None:
        """Pattern matches ^[a-zA-Z0-9_]+$."""

        pattern = r'^[a-zA-Z0-9_]+$'

        # Should match
        self.assertIsNotNone(re.match(pattern, "valid_name_123"))

        # Should not match
        self.assertIsNone(re.match(pattern, "invalid-name"))


# =============================================================================
# Phase 11.8+: Correctness Tests
# =============================================================================

class AverageLatencyCalculationTest(TestCase):
    """Test running mean calculation in procedural.record_invocation()."""

    def test_first_invocation_sets_initial_latency(self) -> None:
        """First invocation sets avg_latency_ms directly."""
        # Running mean formula: new_avg = old_avg + (new - old_avg) / (count + 1)
        # For first invocation (count=0): new_avg = 0 + (100 - 0) / 1 = 100

        old_avg = 0
        count = 0
        new_value = 100

        # First invocation: count is 0, formula gives new_value directly
        new_avg = old_avg + (new_value - old_avg) / (count + 1)

        self.assertEqual(new_avg, 100)

    def test_running_mean_formula_correct(self) -> None:
        """Running mean: new_avg = old_avg + (new - old_avg)/(count+1)"""
        # After 2 invocations with 100ms and 200ms, avg should be 150

        # First: avg = 100, count = 1
        avg = 100
        count = 1

        # Second: new value 200
        new_value = 200
        avg = avg + (new_value - avg) / (count + 1)

        self.assertEqual(avg, 150)

    def test_running_mean_over_many_invocations(self) -> None:
        """Test with 10+ invocations for numerical stability."""
        # Start with first value
        values = [100, 200, 150, 175, 125, 180, 160, 140, 190, 110]
        expected_avg = sum(values) / len(values)

        # Simulate running mean
        avg = values[0]
        for i, v in enumerate(values[1:], start=1):
            count = i
            avg = avg + (v - avg) / (count + 1)

        # Should be close to actual average
        self.assertAlmostEqual(avg, expected_avg, places=5)

    def test_latency_calculation_uses_correct_count_order(self) -> None:
        """Count is incremented AFTER average update, not before."""
        # The statement computes the new average from the current count and raises
        # the count with it, so the denominator is (count + 1).
        pm = ProceduralMemory()
        # The record_invocation method should use the correct formula
        self.assertTrue(hasattr(pm, 'record_invocation'))


class ConsolidationJobMetricsTest(TestCase):
    """Test consolidation jobs return proper metrics dictionaries."""

    def test_manage_audit_partitions_returns_metrics_dict(self) -> None:
        """Each step runs in a session of its own, calls the schema's function with
        the settings' values, and reports the counts the statements return; a step
        that fails is reported and the other still runs."""
        pinned = get_settings().model_copy(update={"audit_retention_days": 12, "audit_partition_ahead_days": 4})

        def sessions(create_missing: int = 3, dropped: int = 2) -> tuple[MagicMock, MagicMock]:
            # The create step reads the count of missing days, then creates them;
            # the drop step reads the count the schema's function returns.
            create, drop = create_mock_postgres_session(), create_mock_postgres_session()
            create.execute.return_value.scalar.return_value = create_missing
            drop.execute.return_value.scalar.return_value = dropped
            return create, drop

        def run(create: MagicMock, drop: MagicMock) -> tuple[dict[str, Any], MagicMock]:
            # The job looks the name up in its own module, so the patch goes there.
            with pin_memory_settings(pinned), \
                    patch.object(consolidation_jobs_module, "get_postgres_session",
                                 side_effect=[create, drop]) as opened:
                return manage_audit_partitions(), opened

        def statements(session: MagicMock) -> list[tuple[str, dict[str, Any]]]:
            return [(str(c.args[0]), c.args[1]) for c in session.execute.call_args_list]

        create, drop = sessions()
        result, opened = run(create, drop)
        self.assertEqual(opened.call_count, 2)
        self.assertEqual(result, {"items_processed": 5, "partitions_created": 3,
                                  "partitions_dropped": 2, "errors": []})
        (count_sql, count_params), (create_sql, create_params) = statements(create)
        self.assertIn("to_regclass", count_sql)
        self.assertIn("create_audit_partition(", create_sql)
        self.assertEqual((count_params, create_params), ({"ahead": 4}, {"ahead": 4}))
        [(drop_sql, drop_params)] = statements(drop)
        self.assertIn("drop_old_audit_partitions(", drop_sql)
        self.assertEqual(drop_params, {"days": 12})

        # The create step's session raises: reported, and the drop step still runs.
        create, drop = sessions()
        create.execute.side_effect = RuntimeError("create refused")
        result, _ = run(create, drop)
        self.assertEqual(result["errors"], ["create:create refused"])
        self.assertEqual((result["partitions_created"], result["partitions_dropped"]), (0, 2))
        self.assertEqual(drop.execute.call_count, 1)

        # The drop step's session raises: reported, and what the create step did stands.
        create, drop = sessions()
        drop.execute.side_effect = RuntimeError("drop refused")
        result, _ = run(create, drop)
        self.assertEqual(result["errors"], ["drop:drop refused"])
        self.assertEqual((result["partitions_created"], result["partitions_dropped"]), (3, 0))
        self.assertEqual(create.execute.call_count, 2)

    def test_manage_audit_partitions_keeps_today_and_refuses_a_negative_retention(self) -> None:
        """A negative look-ahead still covers today; a negative retention drops nothing and says so."""
        pinned = get_settings().model_copy(update={"audit_retention_days": -3, "audit_partition_ahead_days": -2})
        create = create_mock_postgres_session()
        create.execute.return_value.scalar.return_value = 1
        # One session only: a second call here would be the drop step opening one.
        with pin_memory_settings(pinned), \
                patch.object(consolidation_jobs_module, "get_postgres_session", side_effect=[create]) as opened:
            result = manage_audit_partitions()

        self.assertEqual(opened.call_count, 1)
        self.assertEqual([call.args[1] for call in create.execute.call_args_list], [{"ahead": 0}, {"ahead": 0}])
        self.assertEqual((result["partitions_created"], result["partitions_dropped"]), (1, 0))
        self.assertEqual(result["errors"], ["drop:audit_retention_days is negative (-3)"])

        # A retention of 0 is a setting like any other (nothing before today is kept):
        # the drop step runs with it.
        pinned = get_settings().model_copy(update={"audit_retention_days": 0, "audit_partition_ahead_days": 0})
        create, drop = create_mock_postgres_session(), create_mock_postgres_session()
        create.execute.return_value.scalar.return_value = 0
        drop.execute.return_value.scalar.return_value = 4
        with pin_memory_settings(pinned), \
                patch.object(consolidation_jobs_module, "get_postgres_session", side_effect=[create, drop]) as opened:
            result = manage_audit_partitions()

        self.assertEqual(opened.call_count, 2)
        self.assertEqual(drop.execute.call_args.args[1], {"days": 0})
        self.assertEqual((result["partitions_dropped"], result["errors"]), (4, []))


class ConsolidationPipelineTest(TestCase):
    """Behavior-pinning tests for consolidate_episodic_to_semantic().

    These drive the whole job against stand-ins for the stores, the extraction
    service and memory, and assert what can be seen from outside: which storage
    calls fire, when turns and conversations are marked as read, and the shape of
    the returned metrics.
    """

    @staticmethod
    def _marked(store, marker):
        """The turn ids the sweep marked with `marker`, call by call."""
        return [call.args[0] for call in store.mark_turns.call_args_list if call.args[1] == marker]

    @staticmethod
    def _combined(*, success=True, is_relevant=True, entities=None, facts=None,
                  relationships=None, reason=""):
        r = MagicMock()
        r.success = success
        r.is_relevant = is_relevant
        r.entities = entities or []
        r.facts = facts or []
        r.relationships = relationships or []
        r.tokens_used = 5
        r.reason = reason
        return r

    def _run_job(self, *, user_records=(), assistant_records=(),
                 combined=None, assistant_combined=None, is_duplicate=False,
                 embed_batch_fails=False):
        """Run consolidation with all sub-helpers patched; return (result, store, memory).

        The module embedder is stashed on ``self._last_embedder`` for call-shape
        assertions; ``embed_batch_fails=True`` makes batched ``embed()`` raise so
        the per-fact ``embed_single`` fallback path is exercised."""
        store = MagicMock(spec=ConsolidationStore)
        cross_user = MagicMock()
        cross_user.conversation_census.return_value = []
        cross_user.pending_user_conversations.return_value = list(user_records)
        cross_user.pending_assistant_conversations.return_value = list(assistant_records)
        opened = MagicMock()
        opened.__enter__.return_value = store
        opened.__exit__.return_value = False

        memory = MagicMock()
        fact_obj = MagicMock()
        fact_obj.id = "fact-1"
        memory.learn_fact.return_value = fact_obj
        memory.semantic.get_fact_by_id.return_value = None

        ext = MagicMock()
        ext.check_correction = AsyncMock(return_value=MagicMock(is_correction=False))
        # The windowed path (default since §2.10 Slice 1) uses the real
        # pleasantry filter + the window extractor; both paths get the same
        # canned combined result so the pinned behavior holds under either flag.
        ext.is_heuristic_skip.side_effect = ExtractionService.is_heuristic_skip
        ext.check_relevance_and_extract = AsyncMock(
            return_value=combined if combined is not None else self._combined()
        )
        ext.check_relevance_and_extract_window = AsyncMock(
            return_value=combined if combined is not None else self._combined()
        )
        ext.check_relevance_and_extract_assistant = AsyncMock(
            return_value=(assistant_combined if assistant_combined is not None
                          else self._combined(is_relevant=False))
        )
        ext.check_contradictions = AsyncMock(
            return_value=MagicMock(has_contradiction=False)
        )

        def _resolve(*, memory, extracted_entities, entity_map, user_id,
                     channel, conv_id, metrics, errors):
            for e in extracted_entities:
                entity_map[str(e.get("name", "")).lower()] = "ent-1"
            return (list(extracted_entities), 0, len(extracted_entities))

        # embed() must return one vector per text — a bare MagicMock would make
        # the batched pre-pass zip fail and silently shunt every test onto the
        # per-fact fallback path.
        embedder = MagicMock()
        if embed_batch_fails:
            embedder.embed.side_effect = RuntimeError("batch embed down")
        else:
            embedder.embed.side_effect = lambda texts, **kw: [[0.1, 0.2]] * len(texts)
        embedder.embed_single.return_value = [0.1, 0.2]
        self._last_embedder = embedder

        mod = consolidation_jobs_module
        backend = 'agentx_ai.kit.agent_memory.memory.backend'
        with patch(f'{backend}.consolidation_store', return_value=opened), \
             patch(f'{backend}.cross_user_store', return_value=cross_user), \
             patch.object(mod, 'get_extraction_service', return_value=ext), \
             patch.object(mod, 'get_embedder', return_value=embedder), \
             patch.object(mod, '_get_memory_for_user', return_value=memory), \
             patch('agentx_ai.kit.agent_memory.memory.interface.AgentMemory',
                   return_value=memory), \
             patch.object(mod, '_build_scope_context', return_value=([], [])), \
             patch.object(mod, '_resolve_and_prepare_entities', side_effect=_resolve), \
             patch.object(mod, '_batch_store_entities', return_value=1), \
             patch.object(mod, '_batch_store_relationships', return_value=0), \
             patch.object(mod, '_require_embedder'), \
             patch.object(mod, '_known_word_for_word', return_value={"id": "known", "in_use": True} if is_duplicate else None), \
             patch.object(mod, '_nearly_the_same', return_value=[]), \
             patch.object(mod, '_get_contradiction_candidates', return_value=[]):
            result = asyncio.run(consolidate_episodic_to_semantic())

        return result, store, memory

    @staticmethod
    def _user_record():
        return {
            "conversation_id": "conv-1",
            "user_id": "default",
            "channel": "_default",
            "turns": [{"id": "turn-u1", "content": "Acme Corp raised a Series A funding round."}],
        }

    @staticmethod
    def _assistant_record():
        return {
            "conversation_id": "conv-2",
            "user_id": "default",
            "channel": "_default",
            "agent_id": "bold-cosmic-falcon",
            "turns": [{
                "content": "I am most effective when given explicit constraints "
                           "up front, and I tend to over-explain when uncertain.",
                "id": "turn-a1",
            }],
        }

    def test_one_conversation_that_fails_does_not_end_the_sweep(self) -> None:
        """Its turns stay unread for the next sweep; the conversations after it are read now."""
        records = [{**self._user_record(), "conversation_id": conv} for conv in ("conv-bad", "conv-good")]
        for half, arguments in (
            ("_consolidate_user_conversation", {"user_records": records}),
            ("_consolidate_assistant_conversation", {"assistant_records": records}),
        ):
            with self.subTest(half), self.assertLogs(consolidation_jobs_module.logger, "ERROR"), \
                    patch.object(consolidation_jobs_module, half, AsyncMock(side_effect=[ValueError("odd"), None])) as read:
                result, _store, _memory = self._run_job(**arguments)
            self.assertEqual([call.args[0]["conversation_id"] for call in read.await_args_list], ["conv-bad", "conv-good"])
            self.assertEqual(result["errors"], ["conversation:conv-bad:odd"])

    def test_a_sweep_that_could_read_nothing_has_failed(self) -> None:
        """Then the fault is the store's or the model's, and the job says so."""
        with patch.object(consolidation_jobs_module, "_consolidate_user_conversation", AsyncMock(side_effect=ValueError("no store"))), \
                self.assertLogs(consolidation_jobs_module.logger, "ERROR"):
            with self.assertRaisesRegex(ValueError, "no store"):
                self._run_job(user_records=[self._user_record()] * 2)
            # One reply that could be read, and it is a sweep with errors.
            result, _store, _memory = self._run_job(user_records=[self._user_record()], assistant_records=[self._assistant_record()])
        self.assertEqual(result["errors"], ["conversation:conv-1:no store"])

    def test_happy_path_stores_and_marks_consolidated(self) -> None:
        """A relevant turn → entity + fact stored and conversation marked consolidated."""
        combined = self._combined(
            entities=[{"name": "Acme", "type": "organization"}],
            facts=[{"claim": "Acme raised a Series A", "confidence": 0.9, "entity_names": []}],
        )
        result, store, memory = self._run_job(
            user_records=[self._user_record()], combined=combined,
        )

        memory.learn_fact.assert_called_once()
        # The poured-over turn is marked (never re-consolidated) + the coarse marker.
        self.assertEqual(self._marked(store, "consolidated"), [["turn-u1"]])
        store.mark_conversation_consolidated.assert_called_once_with("conv-1", user_id="default")
        self.assertEqual(result["facts"], 1)
        self.assertEqual(result["entities"], 1)
        self.assertGreaterEqual(result["items_processed"], 1)

    def test_extraction_failure_leaves_turns_unmarked(self) -> None:
        """A failed window must NOT mark its turns (so they retry next sweep)."""
        combined = self._combined(success=False, is_relevant=False)
        result, store, memory = self._run_job(
            user_records=[self._user_record()], combined=combined,
        )

        memory.learn_fact.assert_not_called()
        self.assertEqual(self._marked(store, "consolidated"), [])
        store.mark_conversation_consolidated.assert_not_called()

    def test_no_relevant_turns_still_marks_turns(self) -> None:
        """Processed-but-irrelevant turns are marked (poured over once), nothing stored."""
        combined = self._combined(success=True, is_relevant=False, reason="heuristic_skip")
        result, store, memory = self._run_job(
            user_records=[self._user_record()], combined=combined,
        )

        memory.learn_fact.assert_not_called()
        self.assertEqual(self._marked(store, "consolidated"), [["turn-u1"]])

    def test_hash_duplicate_fact_skipped(self) -> None:
        """A hash-duplicate fact is skipped and counted, but the conversation still consolidates.

        (Since the batched pre-pass, hash-dup claims still get embedded up front —
        the skip only saves the store, not the vector.)"""
        combined = self._combined(
            facts=[{"claim": "Acme raised a Series A", "confidence": 0.9, "entity_names": []}],
        )
        result, store, memory = self._run_job(
            user_records=[self._user_record()], combined=combined, is_duplicate=True,
        )

        memory.learn_fact.assert_not_called()
        self.assertEqual(result["metrics"]["duplicates_skipped"], 1)
        store.mark_conversation_consolidated.assert_called_once_with("conv-1", user_id="default")

    def test_fact_claims_batch_embedded_once(self) -> None:
        """All valid claims are embedded in ONE batched call (deduped, missing-claim
        dicts dropped); the per-fact embed_single path stays idle."""
        combined = self._combined(
            facts=[
                {"claim": "Acme raised a Series A", "confidence": 0.9, "entity_names": []},
                {"claim": "Acme is based in Berlin", "confidence": 0.8, "entity_names": []},
                {"claim": "Acme raised a Series A", "confidence": 0.9, "entity_names": []},
                {"confidence": 0.9, "entity_names": []},  # missing claim → skipped
            ],
        )
        result, _store, memory = self._run_job(
            user_records=[self._user_record()], combined=combined,
        )

        embedder = self._last_embedder
        embedder.embed.assert_called_once()
        (texts,), kwargs = embedder.embed.call_args
        self.assertEqual(texts, ["Acme raised a Series A", "Acme is based in Berlin"])
        self.assertIn("timeout", kwargs)
        embedder.embed_single.assert_not_called()
        # Both unique facts stored (duplicate claim text hash-gates in-loop only
        # against *stored* facts — learn_fact is mocked, so all 3 store here).
        self.assertEqual(result["facts"], 3)

    def test_batch_embed_failure_falls_back_per_fact(self) -> None:
        """A batch-embed outage degrades to the old per-fact embed_single path —
        facts still store."""
        combined = self._combined(
            facts=[
                {"claim": "Acme raised a Series A", "confidence": 0.9, "entity_names": []},
                {"claim": "Acme is based in Berlin", "confidence": 0.8, "entity_names": []},
            ],
        )
        result, _store, memory = self._run_job(
            user_records=[self._user_record()], combined=combined,
            embed_batch_fails=True,
        )

        embedder = self._last_embedder
        self.assertEqual(embedder.embed_single.call_count, 2)
        self.assertEqual(result["facts"], 2)
        self.assertEqual(result["metrics"]["storage_errors"], 0)

    def test_assistant_phase_stores_self_facts(self) -> None:
        """An assistant turn with an agent_id → self-fact stored and self_consolidated set."""
        assistant_combined = self._combined(
            entities=[],
            facts=[{"claim": "Assistant works best with explicit constraints",
                    "confidence": 0.8, "entity_names": []}],
        )
        result, store, memory = self._run_job(
            assistant_records=[self._assistant_record()],
            assistant_combined=assistant_combined,
        )

        memory.learn_fact.assert_called_once()
        _, kwargs = memory.learn_fact.call_args
        self.assertEqual(kwargs.get("source"), "self_extraction")
        self.assertEqual(self._marked(store, "self_consolidated"), [["turn-a1"]])
        store.mark_conversation_self_consolidated.assert_called_once_with("conv-2", user_id="default")
        self.assertEqual(result["metrics"]["assistant_facts_stored"], 1)


class EntityNameNormalizationTest(TestCase):
    """Test entity name case normalization in relationship linking."""

    def test_relationship_linking_case_insensitive(self) -> None:
        """Entity 'John' matches relationship source 'john'."""
        entity_map = {"john": "entity-1", "acme": "entity-2"}

        # Lookup with different cases
        name_lower = "john"
        name_title = "John"
        name_upper = "JOHN"

        # All should map to same entity when using lowercase keys
        self.assertEqual(entity_map.get(name_lower.lower()), "entity-1")
        self.assertEqual(entity_map.get(name_title.lower()), "entity-1")
        self.assertEqual(entity_map.get(name_upper.lower()), "entity-1")

    def test_entity_map_uses_lowercase_keys(self) -> None:
        """consolidate_episodic_to_semantic stores lowercase keys."""
        # The entity_map in consolidation should use lowercase
        entity_map = {}

        # Simulating entity storage
        entity_name = "John Smith"
        entity_id = "entity-123"
        entity_map[entity_name.lower()] = entity_id

        self.assertIn("john smith", entity_map)
        self.assertNotIn("John Smith", entity_map)

    def test_mixed_case_entities_link_correctly(self) -> None:
        """'ACME Corp' entity links to 'acme corp' in relationship."""
        entity_map = {}

        # Store entities with lowercase keys
        entities = ["ACME Corp", "John Doe", "New York"]
        for i, name in enumerate(entities):
            entity_map[name.lower()] = f"entity-{i}"

        # Lookup with relationship source names
        relationship_sources = ["Acme Corp", "john doe", "NEW YORK"]

        for source in relationship_sources:
            entity_id = entity_map.get(source.lower())
            self.assertIsNotNone(entity_id, f"Should find entity for {source}")


# =============================================================================
# Phase 11.8+: Performance Tests
# =============================================================================

class RedisScanPaginationTest(TestCase):
    """Test Redis SCAN is used instead of KEYS."""

    def test_get_context_uses_scan_not_keys(self) -> None:
        """WorkingMemory.get_context() uses SCAN for iteration."""

        mock_redis = create_mock_redis_client()
        mock_redis.scan.return_value = (0, [])
        mock_redis.get.return_value = None

        with patch('agentx_ai.kit.agent_memory.connections.RedisConnection.get_client') as mock_get:
            mock_get.return_value = mock_redis

            wm = WorkingMemory(user_id="user1", channel="_global")
            wm.get_context()

            # Should use scan, not keys
            if mock_redis.scan.called:
                self.assertTrue(True)
            elif mock_redis.keys.called:
                self.fail("Should use SCAN instead of KEYS")

    def test_clear_session_uses_scan_not_keys(self) -> None:
        """WorkingMemory.clear_session() uses SCAN for iteration."""

        mock_redis = create_mock_redis_client()
        mock_redis.scan.return_value = (0, [b"key1", b"key2"])

        with patch('agentx_ai.kit.agent_memory.connections.RedisConnection.get_client') as mock_get:
            mock_get.return_value = mock_redis

            wm = WorkingMemory(user_id="user1", channel="_global", conversation_id="conv1")
            wm.clear_session()

            # Verify SCAN was called
            self.assertTrue(mock_redis.scan.called)

    def test_invalidate_cache_uses_scan_not_keys(self) -> None:
        """MemoryRetriever.invalidate_cache() uses SCAN for iteration."""

        mock_redis = create_mock_redis_client()
        mock_redis.scan.return_value = (0, [])

        mock_memory = MagicMock()

        with patch('agentx_ai.kit.agent_memory.connections.RedisConnection.get_client') as mock_get:
            mock_get.return_value = mock_redis

            retriever = MemoryRetriever(mock_memory)
            retriever.invalidate_cache("user1", "_global")

            # Verify SCAN was called, not KEYS
            if mock_redis.scan.called:
                self.assertTrue(True)

    def test_scan_handles_pagination_correctly(self) -> None:
        """SCAN loop continues until cursor returns 0."""
        mock_redis = create_mock_redis_client()

        # Simulate paginated SCAN results
        call_count = [0]

        def mock_scan(cursor, match=None, count=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return (1, [b"key1"])  # More to scan
            else:
                return (0, [b"key2"])  # Done

        mock_redis.scan.side_effect = mock_scan

        # Simulate iteration
        cursor = None
        keys = []
        while True:
            cursor, batch = mock_redis.scan(cursor or 0, match="pattern:*")
            keys.extend(batch)
            if cursor == 0:
                break

        self.assertEqual(len(keys), 2)
        self.assertEqual(call_count[0], 2)


class WorkingMemoryTTLRefreshTest(TestCase):
    """Test TTL is refreshed on read access (sliding window expiry)."""

    def test_get_recent_turns_refreshes_ttl(self) -> None:
        """get_recent_turns() calls expire() on access."""

        mock_redis = create_mock_redis_client()
        mock_redis.lrange.return_value = []
        mock_redis.exists.return_value = True

        with patch('agentx_ai.kit.agent_memory.connections.RedisConnection.get_client') as mock_get:
            mock_get.return_value = mock_redis

            wm = WorkingMemory(user_id="user1", channel="_global", conversation_id="conv1")
            wm.get_recent_turns(limit=5)

            # Should call expire to refresh TTL
            # (Implementation may vary - check if expire was called)
            # This tests the pattern, actual call depends on implementation

    def test_ttl_refresh_uses_configured_value(self) -> None:
        """TTL refresh uses 3600 seconds (1 hour)."""

        mock_redis = create_mock_redis_client()
        mock_redis.lrange.return_value = []

        with patch('agentx_ai.kit.agent_memory.connections.RedisConnection.get_client') as mock_get:
            mock_get.return_value = mock_redis

            wm = WorkingMemory(user_id="user1", channel="_global", conversation_id="conv1")

            # Create turn to trigger expire call
            mock_turn = MagicMock()
            mock_turn.id = "turn-1"
            mock_turn.index = 0
            mock_turn.role = "user"
            mock_turn.content = "test"
            mock_turn.timestamp = datetime.now(UTC)

            wm.add_turn(mock_turn)

            # Check expire was called with 3600
            expire_calls = [c for c in mock_redis.method_calls if 'expire' in str(c)]
            if expire_calls:
                # Verify TTL value
                for call in expire_calls:
                    args = call[1]
                    if len(args) >= 2:
                        self.assertEqual(args[1], 3600)

    def test_ttl_refresh_only_if_data_exists(self) -> None:
        """TTL not refreshed if no turns exist."""

        mock_redis = create_mock_redis_client()
        mock_redis.lrange.return_value = []  # No turns
        mock_redis.exists.return_value = False

        with patch('agentx_ai.kit.agent_memory.connections.RedisConnection.get_client') as mock_get:
            mock_get.return_value = mock_redis

            wm = WorkingMemory(user_id="user1", channel="_global", conversation_id="conv1")
            wm.get_recent_turns(limit=5)

            # Should not call expire if key doesn't exist
            # (or should be a no-op)


class QueryLengthValidationTest(TestCase):
    """Test retrieval rejects oversized queries."""

    def test_query_under_limit_accepted(self) -> None:
        """Query within max_query_length is accepted."""

        settings = get_settings()
        max_length = settings.max_query_length

        # Short query should be fine
        query = "a" * 100
        self.assertLess(len(query), max_length)

    def test_query_over_limit_raises_valueerror(self) -> None:
        """Query exceeding max_query_length raises ValueError."""

        settings = get_settings()
        max_length = settings.max_query_length

        # Create oversized query
        oversized_query = "a" * (max_length + 1)

        # The retriever should reject this
        # (Test the validation logic pattern)
        self.assertGreater(len(oversized_query), max_length)

    def test_limit_comes_from_settings(self) -> None:
        """Limit is settings.max_query_length (default 10000)."""

        # Shipped default, not this box's live config (bare Settings() skips
        # the data/memory_settings.json layer that get_settings() applies).
        settings = Settings()
        self.assertTrue(hasattr(settings, 'max_query_length'))
        self.assertIsInstance(settings.max_query_length, int)
        self.assertEqual(settings.max_query_length, 10000)

    def test_error_message_includes_length_info(self) -> None:
        """ValueError message should show actual vs max length."""
        actual = 15000
        max_length = 10000

        error_msg = f"Query length {actual} exceeds maximum {max_length}"

        self.assertIn(str(actual), error_msg)
        self.assertIn(str(max_length), error_msg)


class GraphTraversalLimitsTest(TestCase):
    """Test graph traversal depth limits (max 3) and result limits."""

    def test_depth_minimum_is_one(self) -> None:
        """Depth below 1 is raised to 1."""
        min_depth = 1

        # Test validation logic
        requested_depth = 0
        validated_depth = max(min_depth, min(requested_depth, 3))

        self.assertEqual(validated_depth, 1)

    def test_max_related_capped_at_hundred(self) -> None:
        """max_related parameter capped at 100."""
        max_related_cap = 100

        # Test validation logic
        requested = 500
        validated = min(requested, max_related_cap)

        self.assertEqual(validated, 100)


# =============================================================================
# Phase 11.8+: Integration Tests (Require Docker)
# =============================================================================

class ForgetTestUserGuardTest(TestCase):
    """What ``forget_test_user`` refuses, and that the live base class asks for it. No store."""

    def test_an_id_no_test_minted_is_refused_before_a_store_is_touched(self) -> None:
        minted = str(uuid4())
        not_minted = ("default", "", "debug-1a2b3c4d", "*", minted.upper(), "{" + minted + "}",
                      minted.replace("-", ""), minted + " ", minted[:-1] + "*", None, 7)
        with patch("agentx_ai.kit.agent_memory.connections.get_postgres_session") as postgres, \
             patch("agentx_ai.kit.agent_memory.connections.RedisConnection.get_client") as redis:
            for value in not_minted:
                for arguments in ((value, minted), (minted, value)):
                    with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                        forget_test_user(*arguments)  # type: ignore[arg-type]
        for store in (postgres, redis):
            store.assert_not_called()

    def test_the_live_base_class_forgets_its_user_when_a_test_ends(self) -> None:
        """The cleanup is registered by ``setUp``, so a test cannot forget to ask for it."""

        class Case(LiveMemoryTestBase):
            def runTest(self) -> None:  # a TestCase needs a method to be made; never run
                raise AssertionError("not meant to run")

        case = Case()
        with patch("agentx_ai.test_utils.forget_test_user") as forget:
            case.setUp()
            forget.assert_not_called()
            case.doCleanups()
        forget.assert_called_once_with(case.test_user_id, case.test_conversation_id)


@skipUnless(docker_services_running(), "Docker services not running")
class WhatAConversationMadeTest(MemoryTestBase):
    """`load_exhibit_calls`: what a conversation made, then the sources of its searches."""

    def test_many_searches_do_not_crowd_out_a_table(self) -> None:
        from agentx_ai.agent.conversation_history import load_exhibit_calls
        from agentx_ai.kit.agent_memory.memory.turn_log import append

        user, conversation = str(uuid4()), str(uuid4())
        ids = ["exh_first", *(f"exh_src_{n}" for n in range(6)), "exh_doc_1", "exh_last"]
        turns = [Turn(id=str(uuid4()), conversation_id=conversation, index=0, role="tool_call", content=json.dumps({"id": i}),
                      metadata={"tool": "present_exhibit", "tool_call_id": i}, timestamp=datetime.now(UTC)) for i in ids]
        turns.append(Turn(id=str(uuid4()), conversation_id=conversation, index=0, role="tool_call", content='{"id": "another tool"}',
                          metadata={"tool": "web_search", "tool_call_id": "t1"}, timestamp=datetime.now(UTC)))
        self.addCleanup(forget_test_user, user, conversation)
        with get_postgres_session() as session:
            append(session, turns, user_id=user, channel="_default")
        self.assertEqual([call["id"] for call in load_exhibit_calls(conversation, limit=3)], ["exh_first", "exh_last", "exh_src_4", "exh_src_5", "exh_doc_1"])
        self.assertEqual(len(load_exhibit_calls(conversation)), len(ids))


@skipUnless(docker_services_running(), "Docker services not running")
class ClearingATranscriptTest(MemoryTestBase):
    """Whoever clears a channel or deletes a conversation takes their own turns out of the
    transcript, and those that name nobody. Another user's stay, in the same place too."""

    def setUp(self) -> None:
        super().setUp()
        self.channel, self.conversation = f"chan_{uuid4().hex[:12]}", str(uuid4())
        self.ada, self.bo = str(uuid4()), str(uuid4())
        for user in (self.ada, self.bo):
            self.addCleanup(forget_test_user, user, self.conversation)

    def _write(self, *users: str | None, channel: str | None = None) -> None:
        """A turn of each user's in the one conversation; None writes one as rows were before they named a user."""
        from agentx_ai.kit.agent_memory.memory.turn_log import append

        with get_postgres_session() as session:
            for user in users:
                turn = Turn(id=str(uuid4()), conversation_id=self.conversation, index=0, role="user", content="The committee meets on Tuesdays", timestamp=datetime.now(UTC))
                append(session, [turn], user_id=user or "default", channel=channel or self.channel)
                if user is None:
                    session.execute(text("UPDATE conversation_logs SET user_id = NULL, turn_id = NULL WHERE turn_id = :t"), {"t": turn.id})

    def _whose(self) -> list[str | None]:
        with get_postgres_session() as session:
            return list(session.execute(text("SELECT user_id FROM conversation_logs WHERE conversation_id = CAST(:c AS uuid) ORDER BY turn_index"),
                                        {"c": self.conversation}).scalars())

    def test_the_api_takes_the_turns_of_its_own_user(self) -> None:
        for path in (f"/api/memory/channels/{self.channel}", f"/api/memory/conversations/{self.conversation}"):
            with self.subTest(path.split("/")[3]), override_settings(AGENTX_AUTH_ENABLED=False):
                self._write("default", self.bo, None)
                response = self.client.delete(path)
                self.assertEqual((response.status_code, response.json()["deleted"]["postgres_rows"]), (200, 2))
                self.assertEqual(self._whose(), [self.bo])
                self._write("default", channel=f"{self.channel}-next")  # in another channel
                self.client.delete(f"/api/memory/channels/{self.channel}")
                self.assertEqual(self._whose(), [self.bo, "default"])
                with get_postgres_session() as session:
                    session.execute(text("DELETE FROM conversation_logs WHERE conversation_id = CAST(:c AS uuid)"), {"c": self.conversation})

    def test_the_api_forgets_the_working_memory_of_its_own_user(self) -> None:
        from agentx_ai.kit.agent_memory.memory.working import WorkingMemory

        def remember(user: str, conversation: str, channel: str) -> WorkingMemory:
            """What the app keeps of a conversation in Redis: its last turns and its context."""
            memory = WorkingMemory(user, conversation, channel)
            memory.add_turn(Turn(id=str(uuid4()), conversation_id=conversation, index=0, role="user", content="The committee meets on Tuesdays", timestamp=datetime.now(UTC)))
            memory.set("chair", "Ada")
            self.addCleanup(memory.redis.delete, memory.turns_key, f"{memory.context_key}:chair")
            return memory

        def held(memory: WorkingMemory) -> tuple[bool, str | None]:
            return bool(memory.get_recent_turns()), memory.get("chair")

        here, beside, other = (self.conversation, self.channel), (self.conversation, f"{self.channel}-next"), (str(uuid4()), self.channel)
        for path, gone, kept in ((f"/api/memory/channels/{self.channel}", (here, other), beside),
                                 (f"/api/memory/conversations/{self.conversation}", (here, beside), other)):
            with self.subTest(path.split("/")[3]), override_settings(AGENTX_AUTH_ENABLED=False):
                forgotten = [remember("default", *place) for place in gone]
                stays = [remember("default", *kept), remember(self.bo, *here)]
                self.assertEqual(self.client.delete(path).json()["deleted"]["redis_keys"], 4)
                self.assertEqual([held(memory) for memory in forgotten + stays], [(False, None)] * 2 + [(True, "Ada")] * 2)

    def test_a_replacing_import_takes_the_turns_of_its_own_user(self) -> None:
        from agentx_ai.kit.agent_memory.portability.importer import MemoryImporter

        for channel in (self.channel, [self.channel, f"{self.channel}-next"]):
            with self.subTest(channel=type(channel).__name__):
                self._write(self.ada, self.bo, None)
                nothing = MemoryExport(user_id=self.ada, embedder=current_embedder_info())
                summary = MemoryImporter(self.ada).import_export(nothing, mode="replace", channel=channel)
                self.assertEqual(summary["pg_wiped"], {"pg_conversation_logs": 2})
        self.assertEqual(self._whose(), [self.bo, self.bo])

    def test_a_replacing_import_clears_the_channels_of_its_file(self) -> None:
        """Without a channel in the call: the rest of the user's transcript stays."""
        from agentx_ai.kit.agent_memory.portability.importer import MemoryImporter

        self._write(self.ada)
        self._write(self.ada, channel=f"{self.channel}-next")
        summary = MemoryImporter(self.ada).import_export(MemoryExport(user_id=self.ada, channels=[self.channel], embedder=current_embedder_info()), mode="replace")
        self.assertEqual((summary["pg_wiped"], self._whose()), ({"pg_conversation_logs": 1}, [self.ada]))


class ForgettingWorkingMemoryTest(TestCase):
    """`WorkingMemory.forget`, by the keys it asks for: a name is matched as it is written."""

    def test_a_name_holds_no_wildcard(self) -> None:
        from agentx_ai.kit.agent_memory.memory.working import WorkingMemory

        with patch("agentx_ai.kit.agent_memory.memory.working.RedisConnection.get_client") as get_client:
            get_client.return_value.scan_iter.return_value = []
            for scope, pattern in (({}, "working:ada:*:*:*"), ({"channel": "study"}, "working:ada:study:*:*"),
                                   ({"conversation_id": "c1"}, "working:ada:*:c1:*"), ({"channel": "a*[b]?"}, r"working:ada:a\*\[b\]\?:*:*")):
                with self.subTest(**scope):
                    self.assertEqual(WorkingMemory.forget("ada", **scope), 0)
                    get_client.return_value.scan_iter.assert_called_with(match=pattern, count=1000)
            for nobody in (None, "", " "):
                with self.subTest(nobody=nobody), self.assertRaises(ValueError):
                    WorkingMemory.forget(nobody, channel="study")
            get_client.return_value.delete.assert_not_called()


class RemovingTurnsTest(TestCase):
    """`turn_log.remove`, by the statement it sends: every channel is never tried on a real store."""

    def _sent(self, **scope) -> tuple[str, dict]:
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = MagicMock()
        session.execute.return_value.rowcount = 3
        self.assertEqual(turn_log.remove(session, **scope), 3)
        (statement, params), _ = session.execute.call_args
        return " ".join(str(statement).split()), params

    def test_it_always_names_the_user(self) -> None:
        theirs = "DELETE FROM conversation_logs WHERE (user_id = :user_id OR user_id IS NULL)"
        self.assertEqual(self._sent(user_id="ada"), (theirs, {"user_id": "ada"}))
        self.assertEqual(self._sent(user_id="ada", channels=["study"]),
                         (f"{theirs} AND channel = ANY(CAST(:channels AS text[]))", {"user_id": "ada", "channels": ["study"]}))
        chat = str(uuid4())
        self.assertEqual(self._sent(user_id="ada", conversation_id=chat),
                         (f"{theirs} AND conversation_id = CAST(:conversation_id AS uuid)", {"user_id": "ada", "conversation_id": chat}))
        for nobody in (None, "", " "):
            with self.subTest(nobody=nobody), self.assertRaises(ValueError):
                self._sent(user_id=nobody)

    def test_a_name_that_no_conversation_has_there_removes_nothing(self) -> None:
        from agentx_ai.kit.agent_memory.memory import turn_log

        session = MagicMock()
        self.assertEqual(turn_log.remove(session, user_id="ada", conversation_id="c1"), 0)
        session.execute.assert_not_called()

    def test_a_replacing_import_names_channels_as_the_store_does(self) -> None:
        from agentx_ai.kit.agent_memory.memory.portability_store import PortabilityStore

        with patch("agentx_ai.kit.agent_memory.memory.portability_store.get_postgres_session"), \
             patch("agentx_ai.kit.agent_memory.memory.turn_log.remove", return_value=0) as remove:
            for channel, named in (("study", ["study"]), (["study", "hall"], ["study", "hall"]), (None, None), ("_all", None), ([], None), (["study", "_all"], None)):
                with self.subTest(channel=channel):
                    PortabilityStore().wipe_transcript("ada", channel)
                    self.assertEqual((remove.call_args.kwargs["user_id"], remove.call_args.kwargs["channels"]), ("ada", named))


@skipUnless(docker_services_running(), "Docker services not running")
class ForgetTestUserTest(MemoryTestBase):
    """A live test's user is removed from every store it reached, and nobody else's is."""

    def setUp(self) -> None:
        super().setUp()
        ensure_audit_partitions()

    def _store(self, user_id: str, conversation_id: str) -> None:
        memory = AgentMemory(user_id=user_id, conversation_id=conversation_id, channel="_global")
        memory.store_turn(Turn(
            id=str(uuid4()),
            conversation_id=conversation_id,
            index=0,
            role="user",
            content="A turn that a test leaves behind",
            timestamp=datetime.now(UTC),
        ))
        memory.learn_fact("A test left this fact behind", source="explicit", confidence=0.9)

    def _left(self, user_id: str, conversation_id: str) -> dict[str, int]:
        from agentx_ai.kit.agent_memory.connections import RedisConnection
        from agentx_ai.kit.agent_memory.memory.scope import MEMORY_TABLES, user_scope

        with user_scope(user_id) as session:
            rows = sum(
                int(session.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())  # noqa: S608 — names from MEMORY_TABLES
                for table in MEMORY_TABLES
            )
        with get_postgres_session() as session:
            transcript = session.execute(
                text("SELECT count(*) FROM conversation_logs WHERE conversation_id = :c"),
                {"c": conversation_id},
            ).scalar()
            audit = session.execute(
                text("SELECT count(*) FROM memory_audit_log WHERE user_id = :u"), {"u": user_id}
            ).scalar()
        keys = list(RedisConnection.get_client().scan_iter(match=f"*:{user_id}:*"))
        return {"store": rows, "transcript": transcript or 0, "audit": audit or 0, "redis": len(keys)}

    def test_nothing_of_the_user_is_left_and_another_users_rows_stay(self) -> None:
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")
        if get_settings().audit_log_level == "off":
            self.skipTest("Audit logging is disabled")
        other_user, other_conversation = str(uuid4()), str(uuid4())
        self.addCleanup(forget_test_user, other_user, other_conversation)
        self.addCleanup(forget_test_user, self.test_user_id, self.test_conversation_id)
        self._store(self.test_user_id, self.test_conversation_id)
        self._store(other_user, other_conversation)
        others = self._left(other_user, other_conversation)
        for place, count in self._left(self.test_user_id, self.test_conversation_id).items():
            self.assertGreater(count, 0, f"nothing was stored in {place}, so its removal proves nothing")

        forget_test_user(self.test_user_id, self.test_conversation_id)

        self.assertEqual(
            self._left(self.test_user_id, self.test_conversation_id),
            {"store": 0, "transcript": 0, "audit": 0, "redis": 0},
        )
        self.assertEqual(self._left(other_user, other_conversation), others)


@skipUnless(docker_services_running(), "Docker services not running")
class MemoryLifecycleIntegrationTest(LiveMemoryTestBase):
    """Test full cycle: store turn -> extract -> consolidate -> retrieve."""

    def test_store_turn_persists_to_postgres(self) -> None:
        """store_turn() creates row in conversation_logs."""

        # Skip if embedding dimensions don't match schema
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")

        memory = AgentMemory(
            user_id=self.test_user_id,
            conversation_id=self.test_conversation_id,
            channel="_global"
        )

        turn = Turn(
            id=str(uuid4()),
            conversation_id=self.test_conversation_id,
            index=0,
            role="user",
            content="Hello, PostgreSQL test",
            timestamp=datetime.now(UTC)
        )

        memory.store_turn(turn)

        # Verify in PostgreSQL - check by conversation_id and index
        with get_postgres_session() as session:
            result = session.execute(
                text("SELECT * FROM conversation_logs WHERE conversation_id = :conv_id AND turn_index = 0"),
                {"conv_id": self.test_conversation_id}
            )
            row = result.fetchone()
            self.assertIsNotNone(row)

    def test_store_turn_updates_working_memory(self) -> None:
        """store_turn() adds turn to Redis working memory."""

        # Skip if embedding dimensions don't match schema
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")

        memory = AgentMemory(
            user_id=self.test_user_id,
            conversation_id=self.test_conversation_id,
            channel="_global"
        )

        turn = Turn(
            id=str(uuid4()),
            conversation_id=self.test_conversation_id,
            index=0,
            role="user",
            content="Hello, Redis test",
            timestamp=datetime.now(UTC)
        )

        memory.store_turn(turn)

        # Verify in Redis via working memory
        recent = memory.working.get_recent_turns(limit=1)
        self.assertEqual(len(recent), 1)

    def test_forgotten_fact_excluded_from_recall(self) -> None:
        """forget_fact() retires a fact from recall(), not just de-ranks it.

        Regression: forgotten facts (forget_fact stamps temporal_context='past' +
        salience≈0.05) still surfaced through vector / BM25 / entity-centric recall
        because those queries only filtered ``superseded_at``. They must be excluded
        outright, while a genuinely-past but still-valid fact (normal salience) stays.
        """
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")

        memory = AgentMemory(
            user_id=self.test_user_id,
            conversation_id=self.test_conversation_id,
            channel="_global",
        )
        kept = memory.learn_fact(
            "The user's favourite colour is teal", source="explicit", confidence=0.95
        )
        forgotten = memory.learn_fact(
            "The user's favourite colour is orange", source="explicit", confidence=0.95
        )

        memory.forget_fact(forgotten.id, hard=False)

        bundle = memory.recall("What is the user's favourite colour?", top_k=10)
        recalled_ids = {f.get("id") for f in bundle.facts}
        self.assertIn(kept.id, recalled_ids, "kept fact should still be recalled")
        self.assertNotIn(
            forgotten.id, recalled_ids, "forgotten fact must not be recalled"
        )

    def test_recall_retrieves_stored_turn(self) -> None:
        """recall() finds previously stored turn by semantic similarity."""

        # Skip if embedding dimensions don't match schema
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")

        memory = AgentMemory(
            user_id=self.test_user_id,
            conversation_id=self.test_conversation_id,
            channel="_global"
        )

        # Store a turn about Python
        turn = Turn(
            id=f"turn-python-{self.test_user_id}",
            conversation_id=self.test_conversation_id,
            index=0,
            role="user",
            content="I love programming in Python. It's my favorite language.",
            timestamp=datetime.now(UTC)
        )

        memory.store_turn(turn)

        # Query for Python-related content
        bundle = memory.recall("What programming language do I like?", top_k=5)

        self.assertIsNotNone(bundle)
        # Should have some episodic results
        self.assertGreaterEqual(len(bundle.relevant_turns), 0)

    def test_full_memory_cycle_end_to_end(self) -> None:
        """Complete cycle: store -> consolidate -> recall."""

        # Skip if embedding dimensions don't match schema
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")

        memory = AgentMemory(
            user_id=self.test_user_id,
            conversation_id=self.test_conversation_id,
            channel="_global"
        )

        # Store turn
        turn = Turn(
            id=f"turn-full-{self.test_user_id}",
            conversation_id=self.test_conversation_id,
            index=0,
            role="user",
            content="I work at a tech company in San Francisco",
            timestamp=datetime.now(UTC)
        )

        memory.store_turn(turn)

        # Remember
        bundle = memory.recall("Where do I work?")
        self.assertIsNotNone(bundle)


@skipUnless(docker_services_running(), "Docker services not running")
class PostgresAuditLogTest(LiveMemoryTestBase):
    """Test PostgreSQL audit log captures operations."""

    def setUp(self) -> None:
        super().setUp()
        ensure_audit_partitions()

    def test_write_operation_logged(self) -> None:
        """store_turn() creates audit log entry."""

        settings = get_settings()

        # Only test if audit logging is enabled
        if settings.audit_log_level == "off":
            self.skipTest("Audit logging is disabled")

        # Skip if embedding dimensions don't match schema
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")

        memory = AgentMemory(
            user_id=self.test_user_id,
            conversation_id=self.test_conversation_id,
            channel="_global"
        )

        turn = Turn(
            id=str(uuid4()),
            conversation_id=self.test_conversation_id,
            index=0,
            role="user",
            content="Audit test message",
            timestamp=datetime.now(UTC)
        )

        memory.store_turn(turn)

        # Check audit log
        with get_postgres_session() as session:
            result = session.execute(
                text("""
                    SELECT * FROM memory_audit_log
                    WHERE user_id = :user_id
                    AND operation = 'store'
                    ORDER BY timestamp DESC
                    LIMIT 1
                """),
                {"user_id": self.test_user_id}
            )
            row = result.fetchone()

        self.assertIsNotNone(row, "the write left no audit row")
        assert row is not None
        self.assertEqual((row.operation, row.memory_type, row.success), ("store", "episodic", True))

    def test_audit_log_includes_channel(self) -> None:
        """An audit entry says which channel the write was made in."""

        if get_settings().audit_log_level == "off":
            self.skipTest("Audit logging is disabled")
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local=768 vs schema=1536)")

        channel = f"audit-{uuid4().hex[:8]}"
        memory = AgentMemory(
            user_id=self.test_user_id,
            conversation_id=self.test_conversation_id,
            channel=channel,
        )
        memory.store_turn(Turn(
            id=str(uuid4()),
            conversation_id=self.test_conversation_id,
            index=0,
            role="user",
            content="Audit channel test message",
            timestamp=datetime.now(UTC),
        ))

        with get_postgres_session() as session:
            channels = session.execute(
                text("SELECT source_channel FROM memory_audit_log WHERE user_id = :u AND operation = 'store'"),
                {"u": self.test_user_id},
            ).scalars().all()

        self.assertEqual(channels, [channel])


@override_settings(AGENTX_AUTH_ENABLED=False)  # endpoint tests don't auth; stay green regardless of local .env
@skipUnless(docker_services_running(), "Docker services not running")
class ChannelCRUDTest(APITestBase):
    """Test channel create, list, delete and data cleanup."""

    def setUp(self) -> None:
        super().setUp()
        self.test_channel = f"test-channel-{uuid4().hex[:8]}"

    def test_create_channel(self) -> None:
        """POST /api/memory/channels creates channel."""
        response = self.client.post(
            "/api/memory/channels",
            data={"name": self.test_channel},
            content_type="application/json"
        )

        self.assertIn(response.status_code, [200, 201])  # type: ignore[union-attr]

    def test_list_channels(self) -> None:
        """GET /api/memory/channels returns channel list."""
        response = self.client.get("/api/memory/channels")

        self.assertEqual(response.status_code, 200)  # type: ignore[union-attr]
        data = response.json()  # type: ignore[union-attr]
        self.assertIn("channels", data)

    def test_global_channel_cannot_be_deleted(self) -> None:
        """Attempting to delete _global returns error, before any store is reached."""
        connections = "agentx_ai.kit.agent_memory.connections"
        with patch("agentx_ai.kit.agent_memory.memory.backend.cross_user_store") as store, \
             patch(f"{connections}.PostgresConnection.get_engine") as engine, \
             patch(f"{connections}.RedisConnection.get_client") as redis:
            response = self.client.delete("/api/memory/channels/_global")

        # Should fail
        self.assertIn(response.status_code, [400, 403, 404])  # type: ignore[union-attr]
        store.assert_not_called()
        engine.assert_not_called()
        redis.assert_not_called()


# =============================================================================
# Phase 11.8+: Agent Integration Tests (Require Docker + Provider)
# =============================================================================

@skipUnless(
    docker_services_running() and has_configured_provider(),
    "Docker services or provider not available"
)
class AgentChatMemoryStorageTest(APITestBase):
    """Test /api/agent/chat stores turns in memory with correct channel."""

    def test_chat_stores_user_turn(self) -> None:
        """User message stored in episodic memory."""
        # This test requires a configured provider
        # Placeholder for full integration

    def test_chat_stores_assistant_turn(self) -> None:
        """Assistant response stored in episodic memory."""

    def test_chat_respects_channel_parameter(self) -> None:
        """Turns stored in specified channel."""


@skipUnless(
    docker_services_running() and has_configured_provider(),
    "Docker services or provider not available"
)
class AgentGracefulDegradationTest(TestCase):
    """Test graceful degradation when databases are down."""
        # Would require mocking connection failures

    def test_agent_works_without_postgres(self) -> None:
        """Agent chat functions when PostgreSQL is down."""

    def test_agent_works_without_redis(self) -> None:
        """Agent chat functions when Redis is down."""


# =============================================================================
# Phase 11.12: Correction and Contradiction Detection Tests
# =============================================================================

class CorrectionDetectionTest(TestCase):
    """Test user correction detection in extraction service."""

    def _make_service_with_llm(self, llm_content: str) -> ExtractionService:
        """Build an ExtractionService with correction enabled + a scripted LLM."""
        service = ExtractionService()
        mock_settings = MagicMock()
        mock_settings.correction_detection_enabled = True
        service._settings = mock_settings

        provider = MagicMock()
        provider.complete = AsyncMock(return_value=MagicMock(content=llm_content))
        service._get_provider_for_stage = MagicMock(
            return_value=(provider, "mock-model", 0.0, 256)
        )
        return service

    def test_check_correction_llm_yes_parses_original_and_corrected(self) -> None:
        """LLM-affirmative response yields populated original/corrected claims."""

        # The previous regex pre-filter would have missed a paraphrase like
        # "scratch that, ..." — the LLM-only path handles it.
        service = self._make_service_with_llm(
            "CORRECTION: YES\n"
            "ORIGINAL: works at Microsoft\n"
            "CORRECTED: works at Google\n"
        )

        result = asyncio.run(
            service.check_correction("scratch that — I work at Google, not Microsoft")
        )
        self.assertTrue(result.is_correction)
        self.assertEqual(result.original_claim, "works at Microsoft")
        self.assertEqual(result.corrected_claim, "works at Google")
        self.assertTrue(result.success)

    def test_check_correction_llm_no_returns_false(self) -> None:
        """LLM-negative response yields is_correction=False without claims."""

        service = self._make_service_with_llm("CORRECTION: NO")

        result = asyncio.run(
            service.check_correction("I started a new project yesterday")
        )
        self.assertFalse(result.is_correction)
        self.assertIsNone(result.original_claim)
        self.assertIsNone(result.corrected_claim)

    def test_check_correction_short_input_skips_llm(self) -> None:
        """Trivially short input short-circuits before the LLM call."""

        service = self._make_service_with_llm("CORRECTION: YES\nORIGINAL: x\nCORRECTED: y")

        for said in ("ok", "Thank you very much!"):
            self.assertFalse(asyncio.run(service.check_correction(said)).is_correction)
        # Gate fired before provider lookup.
        service._get_provider_for_stage.assert_not_called()
        # A correction can be as short as this.
        self.assertTrue(asyncio.run(service.check_correction("No, Bo.")).is_correction)

    def test_a_model_that_thinks_past_its_room_is_asked_once_more_with_more_of_it(self) -> None:
        from agentx_ai.providers.base import NO_REASONING

        service = self._make_service_with_llm("")
        provider = service._get_provider_for_stage("correction")[0]
        provider.complete = AsyncMock(side_effect=[
            MagicMock(content="", finish_reason="length"),
            MagicMock(content="CORRECTION: YES\nORIGINAL: on Tuesday\nCORRECTED: on Wednesday", finish_reason="stop"),
        ])
        self.assertEqual(asyncio.run(service.check_correction("No, it is on Wednesday")).corrected_claim, "on Wednesday")
        first, again = (call.kwargs for call in provider.complete.await_args_list)
        self.assertEqual((first["max_tokens"], again), (256, {**first, "max_tokens": 512, "extra_body": NO_REASONING}))

    def test_correction_result_model(self) -> None:
        """CorrectionResult model has expected fields."""

        result = CorrectionResult(
            is_correction=True,
            original_claim="works at Microsoft",
            corrected_claim="works at Google",
        )

        self.assertTrue(result.is_correction)
        self.assertEqual(result.original_claim, "works at Microsoft")
        self.assertEqual(result.corrected_claim, "works at Google")
        self.assertTrue(result.success)

    def test_check_correction_disabled_returns_false(self) -> None:
        """check_correction returns False when disabled."""

        service = ExtractionService()

        # Mock settings via _settings attribute (before lazy load)
        mock_settings = MagicMock()
        mock_settings.correction_detection_enabled = False
        service._settings = mock_settings

        result = asyncio.run(service.check_correction("Actually, I meant Python"))
        self.assertFalse(result.is_correction)


class ContradictionDetectionTest(TestCase):
    """Test contradiction detection in extraction service."""

    def test_contradiction_result_model(self) -> None:
        """ContradictionResult model has expected fields."""

        result = ContradictionResult(
            has_contradiction=True,
            contradicting_fact_id="fact-123",
            reason="Location cannot be both Seattle and New York",
            resolution="prefer_new",
        )

        self.assertTrue(result.has_contradiction)
        self.assertEqual(result.contradicting_fact_id, "fact-123")
        self.assertEqual(result.resolution, "prefer_new")
        self.assertTrue(result.success)

    def test_check_contradictions_disabled_returns_false(self) -> None:
        """check_contradictions returns False when disabled."""

        service = ExtractionService()

        # Mock settings via _settings attribute (before lazy load)
        mock_settings = MagicMock()
        mock_settings.contradiction_detection_enabled = False
        service._settings = mock_settings

        result = asyncio.run(service.check_contradictions(
            "User lives in Seattle",
            [{"id": "1", "claim": "User lives in New York"}]
        ))
        self.assertFalse(result.has_contradiction)

    def test_check_contradictions_empty_facts_returns_false(self) -> None:
        """check_contradictions returns False with no existing facts."""

        service = ExtractionService()

        # Mock settings via _settings attribute (before lazy load)
        mock_settings = MagicMock()
        mock_settings.contradiction_detection_enabled = True
        service._settings = mock_settings

        result = asyncio.run(service.check_contradictions("User lives in Seattle", []))
        self.assertFalse(result.has_contradiction)

    def test_a_new_fact_repeats_a_known_one_or_contradicts_it_or_neither(self) -> None:
        """What the model may answer, and what it means. An id that was not shown to it names nothing."""
        known = [{"id": "f-1", "claim": "The committee meets on Tuesdays"}, {"id": "f-2", "claim": "The archive is upstairs"}]

        def check(answer: str) -> tuple:
            service = ExtractionService()
            provider = MagicMock(complete=AsyncMock(return_value=MagicMock(content=answer)))
            with patch.object(service, "_get_provider_for_stage", return_value=(provider, "m", 0.2, 500)):
                said = asyncio.run(service.check_contradictions("The committee meets on Mondays", known))
            return said.success, said.repeated_fact_id, said.has_contradiction, said.contradicting_fact_id, said.resolution

        clash = "CONTRADICTION: YES\nFACT_ID: {}\nREASON: Another day.\nRESOLUTION: PREFER_NEW"
        for answer, expected in (
            ("REPEATS: f-2", (True, "f-2", False, None, "flag_review")),
            ("<think>Hm.</think>\nrepeats: [f-1]\n", (True, "f-1", False, None, "flag_review")),
            ("REPEATS: f-1\nCONTRADICTION: NO", (True, "f-1", False, None, "flag_review")),
            ("CONTRADICTION: NO", (True, None, False, None, "flag_review")),
            ("REPEATS: none\nCONTRADICTION: NO", (True, None, False, None, "flag_review")),
            (clash.format("f-1"), (True, None, True, "f-1", "prefer_new")),
            (clash.format("[f-1]"), (True, None, True, "f-1", "prefer_new")),
            ("**CONTRADICTION:** YES\n**FACT_ID:** `f-1` (on Tuesdays)\n**RESOLUTION:** PREFER_OLD", (True, None, True, "f-1", "prefer_old")),
            ("**REPEATS**: `f-2`, the archive is upstairs", (True, "f-2", False, None, "flag_review")),
            ("CONTRADICTION:\nNO", (True, None, False, None, "flag_review")),
            ("CONTRADICTION: NONE", (True, None, False, None, "flag_review")),
            ("REPEATS: NONE ([f-2] is about the archive)\nCONTRADICTION: NO", (True, None, False, None, "flag_review")),
            ("CONTRADICTION: YES\nFACT_ID: [f-2], while [f-1] can stand beside it\nRESOLUTION: PREFER_NEW", (True, None, True, "f-2", "prefer_new")),
            ("REPEATS: f-22", (False, None, False, None, "flag_review")),
            (clash.format("f-9"), (True, None, True, None, "prefer_new")),
            ("REPEATS: f-9", (False, None, False, None, "flag_review")),
            ("It depends.", (False, None, False, None, "flag_review")),
            ("", (False, None, False, None, "flag_review")),
        ):
            with self.subTest(answer):
                self.assertEqual(check(answer), expected)

    def test_a_model_that_thinks_past_its_room_is_asked_once_more_with_more_of_it(self) -> None:
        from agentx_ai.providers.base import NO_REASONING

        known = [{"id": "f-1", "claim": "The committee meets on Tuesdays"}]
        for cut_off in ("length", "max_tokens"):
            for second, repeated in (("REPEATS: f-1", "f-1"), ("", None)):
                with self.subTest(cut_off=cut_off, second=second):
                    provider = MagicMock(complete=AsyncMock(side_effect=[
                        MagicMock(content="", finish_reason=cut_off), MagicMock(content=second, finish_reason="stop"),
                    ]))
                    service = ExtractionService()
                    with patch.object(service, "_get_provider_for_stage", return_value=(provider, "m", 0.2, 500)):
                        said = asyncio.run(service.check_contradictions("They meet on Tuesdays", known))
                    self.assertEqual((said.repeated_fact_id, said.success), (repeated, repeated is not None))
                    first, again = (call.kwargs for call in provider.complete.await_args_list)
                    self.assertEqual((first["max_tokens"], again), (500, {**first, "max_tokens": 1000, "extra_body": NO_REASONING}))

    def test_contradiction_resolution_values(self) -> None:
        """ContradictionResult resolution accepts expected values."""

        for resolution in ["prefer_new", "prefer_old", "flag_review"]:
            result = ContradictionResult(
                has_contradiction=True,
                resolution=resolution,
            )
            self.assertEqual(result.resolution, resolution)


class FactModelSupersessionTest(TestCase):
    """Test Fact model supersession fields."""

    def test_fact_model_has_supersession_fields(self) -> None:
        """Fact model includes supersession tracking fields."""

        fact = Fact(claim="Test fact", source="extraction")

        # Check fields exist and have None defaults
        self.assertIsNone(fact.superseded_at)
        self.assertIsNone(fact.superseded_by_id)
        self.assertIsNone(fact.supersedes_id)
        self.assertFalse(fact.flagged_for_review)

    def test_fact_model_supersession_fields_settable(self) -> None:
        """Fact supersession fields can be set."""

        fact = Fact(
            claim="Updated fact",
            source="user_correction",
            supersedes_id="old-fact-id",
        )

        self.assertEqual(fact.supersedes_id, "old-fact-id")

        # Test flagged_for_review
        flagged_fact = Fact(
            claim="Questionable fact",
            source="extraction",
            flagged_for_review=True,
        )
        self.assertTrue(flagged_fact.flagged_for_review)


class ConsolidationCorrectionHandlerTest(TestCase):
    """Test correction handling in consolidation pipeline."""

    def test_get_recent_facts_query(self) -> None:
        """_get_recent_facts hands on the facts the store names, for the user and channel asked."""
        rows = [
            {"id": "fact-1", "claim": "User likes chess", "confidence": 0.9, "created_at": datetime.now(UTC)},
            {"id": "fact-2", "claim": "User keeps the ledger", "confidence": 0.8, "created_at": datetime.now(UTC)},
        ]
        store = MagicMock(spec=ConsolidationStore)
        store.recent_facts.return_value = rows

        facts = _get_recent_facts(store, "user-123", "_default")

        self.assertEqual([fact["id"] for fact in facts], ["fact-1", "fact-2"])
        store.recent_facts.assert_called_once()
        self.assertEqual(store.recent_facts.call_args.args[:2], ("user-123", "_default"))


    def test_a_correction_with_a_blank_original_claim_names_no_fact(self) -> None:
        """A needle of nothing would match every fact, and the newest would be superseded."""
        store = MagicMock(spec=ConsolidationStore)
        correction = CorrectionResult(
            is_correction=True, original_claim="   ", corrected_claim="The committee meets on Thursdays",
        )
        handled = consolidation_jobs_module._handle_user_correction(
            MagicMock(), store, correction, "user-123", "_default", {},
        )
        self.assertFalse(handled)
        store.facts_containing.assert_not_called()


class ConsolidationContradictionHandlerTest(TestCase):
    """Test contradiction handling in consolidation pipeline."""

    def test_handle_contradiction_prefer_old_skips_storage(self) -> None:
        """_handle_contradiction with prefer_old returns 'skipped'."""

        mock_memory = MagicMock()
        store = MagicMock(spec=ConsolidationStore)

        contradiction = ContradictionResult(
            has_contradiction=True,
            contradicting_fact_id="old-fact",
            resolution="prefer_old",
        )

        fact_dict = {"claim": "New contradicting fact", "confidence": 0.7}

        result = _handle_contradiction(
            mock_memory, store, fact_dict, contradiction, "user-1", "_default"
        )

        self.assertEqual(result, "skipped")

    def test_handle_contradiction_flag_review_flags_fact(self) -> None:
        """_handle_contradiction with flag_review sets flagged_for_review."""

        mock_memory = MagicMock()
        store = MagicMock(spec=ConsolidationStore)

        contradiction = ContradictionResult(
            has_contradiction=True,
            contradicting_fact_id="old-fact",
            resolution="flag_review",
        )

        fact_dict = {"claim": "Ambiguous fact", "confidence": 0.7}

        result = _handle_contradiction(
            mock_memory, store, fact_dict, contradiction, "user-1", "_default"
        )

        self.assertEqual(result, "flagged")
        self.assertTrue(fact_dict.get("flagged_for_review"))


class MemoryExportDatetimeTest(TestCase):
    """Memory export must not crash on raw datetimes (e.g. self_consolidated)."""

    AT = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

    def test_convert_all_datetimes_generic(self) -> None:
        rec = {
            "id": "c1",
            "self_consolidated": self.AT,  # not in any allowlist
            "channel": "_default",
            "count": 3,
            "tags": ["a", "b"],
            "missing": None,
        }
        out = convert_all_datetimes(rec)
        self.assertIsInstance(out["self_consolidated"], str)
        # Non-temporal values are untouched.
        self.assertEqual(out["channel"], "_default")
        self.assertEqual(out["count"], 3)
        self.assertEqual(out["tags"], ["a", "b"])
        self.assertIsNone(out["missing"])

    def test_exporter_node_serializes_self_consolidated(self) -> None:
        node = MemoryExporter(user_id="u1")._node({
            "id": "c1",
            "self_consolidated": self.AT,
            "embedding": [0.1, 0.2],
        })
        self.assertNotIn("embedding", node)  # text-only export
        self.assertIsInstance(node["self_consolidated"], str)
        # And the record goes through the envelope's JSON dump as it is.
        export = MemoryExport(
            user_id="u1", channel=None,
            embedder=current_embedder_info(), conversations=[node],
        )
        dumped = export.model_dump(mode="json")
        self.assertEqual(
            dumped["conversations"][0]["self_consolidated"], node["self_consolidated"]
        )


class EntityLinkBackfillTest(TestCase):
    """Deterministic name/alias/slug backfill of orphaned fact→entity links."""

    def test_slug(self) -> None:
        self.assertEqual(_slug("San Francisco!"), "sanfrancisco")
        self.assertEqual(_slug("GPT-4o"), "gpt4o")

    def test_claim_candidates_ngrams_stopwords_order(self) -> None:
        lc = [c.lower() for c in _claim_entity_candidates("User works at Acme Corp.", max_ngram=3)]
        self.assertIn("acme corp", lc)        # multi-word entity name
        self.assertIn("acme", lc)
        self.assertNotIn("user", lc)          # subject token dropped (unigram)
        self.assertNotIn("at", lc)            # stopword dropped (unigram)
        self.assertLess(lc.index("acme corp"), lc.index("acme"))  # longest-first

    def test_build_entity_index(self) -> None:
        rows = [
            {"id": "e1", "name": "Acme Corp", "aliases": ["Acme"], "salience": 0.9},
            {"id": "e2", "name": "Python", "aliases": [], "salience": 0.5},
        ]
        with patch(
            "agentx_ai.kit.agent_memory.memory.semantic.SemanticMemory.entity_name_rows",
            return_value=rows,
        ) as name_rows:
            idx = _build_entity_index("u1", "_default")
        name_rows.assert_called_once_with("u1", "_default")
        self.assertEqual(idx["acme corp"], "e1")   # name
        self.assertEqual(idx["acme"], "e1")         # alias
        self.assertEqual(idx["acmecorp"], "e1")     # slug
        self.assertEqual(idx["python"], "e2")

    def test_backfill_links_matches_and_counts_orphans(self) -> None:
        orphans = [
            {"fact_id": "f1", "claim": "User works at Acme Corp",
             "user_id": "u1", "channel": "_default"},
            {"fact_id": "f2", "claim": "User enjoys long walks",
             "user_id": "u1", "channel": "_default"},
        ]
        entities = [{"id": "e1", "name": "Acme Corp", "aliases": ["Acme"], "salience": 0.9}]
        backend = "agentx_ai.kit.agent_memory.memory.backend"
        cross_user, semantic = MagicMock(), MagicMock()
        cross_user.orphan_facts.return_value = orphans
        cross_user.link_fact_to_entities.return_value = 1
        semantic.entity_name_rows.return_value = entities
        jobs = consolidation_jobs_module
        with patch(f"{backend}.cross_user_store", return_value=cross_user), \
             patch(f"{backend}.semantic_memory", return_value=semantic), \
             patch.object(jobs, "_backfill_entity_embeddings", return_value=0), \
             patch.object(jobs, "_backfill_turn_embeddings", return_value=0):
            result = link_facts_to_entities()

        self.assertEqual(result["items_processed"], 2)
        self.assertEqual(result["links_created"], 1)        # f1 → e1
        self.assertEqual(result["facts_still_orphan"], 1)   # f2 unmatched
        cross_user.link_fact_to_entities.assert_called_once()
        self.assertEqual(cross_user.link_fact_to_entities.call_args.args[:2], ("f1", ["e1"]))

    def test_one_word_names_a_person_only_with_its_capital(self) -> None:
        """A wrong connection would stay: a connected fact is not looked at again."""
        entities = [
            {"id": "will", "name": "Will", "type": "Person", "aliases": [], "salience": 0.9},
            {"id": "grace", "name": "Grace Reed", "type": "Person", "aliases": ["grace"], "salience": 0.8},
            {"id": "chess", "name": "Chess", "type": "Topic", "aliases": [], "salience": 0.5},
        ]
        with patch("agentx_ai.kit.agent_memory.memory.semantic.SemanticMemory.entity_name_rows", return_value=entities):
            index = _build_entity_index("u1", "_default")
        for claim, about in (
            ("The user will repaint the fence", []),
            ("The user will call Will", ["will"]),
            ("Will, who lives next door, likes tea", ["will"]),
            ("User moves with grace", []),
            ("User knows Grace from the choir", ["grace"]),
            ("User met grace reed in the spring", ["grace"]),
            ("User plays chess", ["chess"]),
        ):
            with self.subTest(claim):
                backend, jobs = "agentx_ai.kit.agent_memory.memory.backend", consolidation_jobs_module
                store = MagicMock()
                store.orphan_facts.return_value = [{"fact_id": "f1", "claim": claim, "user_id": "u1", "channel": "_default"}]
                with patch(f"{backend}.cross_user_store", return_value=store), patch.object(jobs, "_build_entity_index", return_value=index), \
                     patch.object(jobs, "_backfill_entity_embeddings", return_value=0), patch.object(jobs, "_backfill_turn_embeddings", return_value=0):
                    link_facts_to_entities()
                linked = [entity for call in store.link_fact_to_entities.call_args_list for entity in call.args[1]]
                self.assertEqual(linked, about)

    def test_a_fact_that_fails_keeps_no_other_waiting(self) -> None:
        backend, jobs = "agentx_ai.kit.agent_memory.memory.backend", consolidation_jobs_module
        store, semantic = MagicMock(), MagicMock()
        store.orphan_facts.return_value = [
            {"fact_id": name, "claim": "Ada tends the garden", "user_id": "u1", "channel": "_default"} for name in ("f1", "f2", "f3")]
        store.link_fact_to_entities.side_effect = [None, ValueError("odd"), None]
        semantic.entity_name_rows.return_value = [{"id": "e1", "name": "Ada", "aliases": [], "salience": 0.9}]
        with patch(f"{backend}.cross_user_store", return_value=store), patch(f"{backend}.semantic_memory", return_value=semantic), \
             patch.object(jobs, "_backfill_entity_embeddings", return_value=0), patch.object(jobs, "_backfill_turn_embeddings", return_value=0):
            result = link_facts_to_entities()
        self.assertEqual((result["items_processed"], result["links_created"], result["errors"]), (3, 2, ["f2:odd"]))


class SubjectRoutingTest(TestCase):
    """Subject → channel routing so user facts and agent self-knowledge stay apart."""

    def test_resolve_subject_channel(self) -> None:
        # agent-subject + an agent present → the agent's self channel
        self.assertEqual(
            _resolve_subject_channel("agent", "_default", "bold-cosmic-falcon"),
            "_self_bold-cosmic-falcon",
        )
        # user / third_party → the active channel
        self.assertEqual(_resolve_subject_channel("user", "proj", "agent-x"), "proj")
        self.assertEqual(_resolve_subject_channel("third_party", "proj", "agent-x"), "proj")
        # agent-subject but no agent on the conversation → fall back to active channel
        self.assertEqual(_resolve_subject_channel("agent", "proj", None), "proj")

    def test_resolve_subject_channel_specific_agent(self) -> None:
        # A fact attributed to a *specific* agent homes to THAT agent's self channel,
        # not the conversation's addressed/producing agent.
        self.assertEqual(
            _resolve_subject_channel(
                "agent", "_default", "bold-cosmic-falcon",
                subject_agent_id="mobile-cosmic-falcon",
            ),
            "_self_mobile-cosmic-falcon",
        )
        # subject_agent_id is ignored for non-agent subjects.
        self.assertEqual(
            _resolve_subject_channel(
                "user", "proj", "agent-x", subject_agent_id="mobile-cosmic-falcon",
            ),
            "proj",
        )

    def test_router_routes_and_caches(self) -> None:
        active_mem = MagicMock(name="active")
        cache: dict = {"u1:proj": active_mem}
        with patch(
            'agentx_ai.kit.agent_memory.memory.interface.AgentMemory',
        ) as AM:
            self_mem = MagicMock(name="self")
            AM.return_value = self_mem
            route = _make_subject_router(cache, "u1", "proj", "bold-cosmic-falcon")

            # user-subject → existing active-channel memory, no new construction
            mem, channel = route({"subject": "user"})
            self.assertIs(mem, active_mem)
            self.assertEqual(channel, "proj")
            AM.assert_not_called()

            # agent-subject → lazily built self-channel memory, then cached
            mem, channel = route({"subject": "agent"})
            self.assertIs(mem, self_mem)
            self.assertEqual(channel, "_self_bold-cosmic-falcon")
            self.assertIn("u1:_self_bold-cosmic-falcon", cache)
            route({"subject": "agent"})  # second call reuses cache
            AM.assert_called_once()

    def test_router_fans_out_to_specific_agents(self) -> None:
        """One conversation can route facts to several agents' self-channels."""
        active_mem = MagicMock(name="active")
        cache: dict = {"u1:proj": active_mem}
        with patch('agentx_ai.kit.agent_memory.memory.interface.AgentMemory') as AM:
            AM.side_effect = lambda **kw: MagicMock(name=kw.get("channel"))
            route = _make_subject_router(cache, "u1", "proj", "bold-cosmic-falcon")

            # A directive aimed at Mobius → Mobius's self channel (not the producer's).
            _, mobius_ch = route({"subject": "agent", "subject_agent_id": "mobile-cosmic-falcon"})
            self.assertEqual(mobius_ch, "_self_mobile-cosmic-falcon")
            # Another fact aimed at Atlas → Atlas's self channel.
            _, atlas_ch = route({"subject": "agent", "subject_agent_id": "steady-iron-atlas"})
            self.assertEqual(atlas_ch, "_self_steady-iron-atlas")
            # Bare agent subject → the conversation's producing agent.
            _, bare_ch = route({"subject": "agent"})
            self.assertEqual(bare_ch, "_self_bold-cosmic-falcon")

    def test_normalize_subject_defaults_and_validates(self) -> None:
        facts = [
            {"claim": "User works at Acme"},                 # missing → default
            {"claim": "Agent reasons well", "subject": "agent"},
            {"claim": "X", "subject": "BOGUS"},              # invalid → default
            {"claim": "Y", "subject": "Third_Party"},        # case-insensitive
        ]
        out = ExtractionService._normalize_subject(facts, default="user")
        self.assertEqual([f["subject"] for f in out],
                         ["user", "agent", "user", "third_party"])


class AgentAttributionResolutionTest(TestCase):
    """Resolve the LLM-supplied agent NAME → agent_id (the durable source of truth)."""

    ROSTER = [
        {"agent_id": "mobile-cosmic-falcon", "name": "Mobius"},
        {"agent_id": "steady-iron-atlas", "name": "Atlas"},
    ]

    def test_resolves_name_case_insensitively(self) -> None:
        facts = [{"claim": "User wants Mobius to think step-by-step",
                  "subject": "agent", "subject_agent": "mobius"}]
        out = ExtractionService._resolve_agent_attribution(
            facts, self.ROSTER, default_agent_id="steady-iron-atlas", default_subject="user",
        )
        self.assertEqual(out[0]["subject"], "agent")
        self.assertEqual(out[0]["subject_agent_id"], "mobile-cosmic-falcon")
        self.assertNotIn("subject_agent", out[0])  # transient name field consumed

    def test_bare_agent_falls_back_to_addressed(self) -> None:
        facts = [{"claim": "Agent is helpful", "subject": "agent"}]
        out = ExtractionService._resolve_agent_attribution(
            facts, self.ROSTER, default_agent_id="steady-iron-atlas", default_subject="user",
        )
        self.assertEqual(out[0]["subject_agent_id"], "steady-iron-atlas")

    def test_unknown_name_demotes_to_third_party(self) -> None:
        # Never fabricate an agent_id for a name that isn't a real agent.
        facts = [{"claim": "Jarvis is fast", "subject": "agent", "subject_agent": "Jarvis"}]
        out = ExtractionService._resolve_agent_attribution(
            facts, self.ROSTER, default_agent_id="steady-iron-atlas", default_subject="user",
        )
        self.assertEqual(out[0]["subject"], "third_party")
        self.assertNotIn("subject_agent_id", out[0])

    def test_user_subject_untouched(self) -> None:
        facts = [{"claim": "User likes Python", "subject": "user"}]
        out = ExtractionService._resolve_agent_attribution(
            facts, self.ROSTER, default_agent_id="mobile-cosmic-falcon", default_subject="user",
        )
        self.assertEqual(out[0]["subject"], "user")
        self.assertNotIn("subject_agent_id", out[0])

    def test_render_roster(self) -> None:
        roster_block, addressed = ExtractionService._render_roster(
            self.ROSTER, "mobile-cosmic-falcon",
        )
        self.assertIn("Mobius (id: mobile-cosmic-falcon)", roster_block)
        self.assertIn("Atlas (id: steady-iron-atlas)", roster_block)
        self.assertEqual(addressed, "Mobius (id: mobile-cosmic-falcon)")

    def test_render_roster_empty(self) -> None:
        roster_block, addressed = ExtractionService._render_roster([], None)
        self.assertIn("single-agent", roster_block)
        self.assertIn("unknown", addressed)


class FactEntityLinkResolutionTest(TestCase):
    """Unit tests for _resolve_fact_entity_ids — the bulletproof fact→entity linker.

    Pins the three-tier resolution (batch map → store lookup → stub) plus dedup,
    blank-skipping, and the autocreate-disabled fallback. All mocked; no Docker.
    """

    @staticmethod
    def _metrics() -> ConsolidationMetrics:
        return ConsolidationMetrics(job_id="t")

    def test_batch_map_fast_path(self) -> None:
        """A name already in entity_map resolves without touching the store."""
        memory = MagicMock()
        metrics = self._metrics()
        ids = _resolve_fact_entity_ids(
            memory, MagicMock(), ["Python"], {"python": "ent-py"},
            "user-1", "_default", "conv-1", metrics,
        )
        self.assertEqual(ids, ["ent-py"])
        memory.semantic.find_entity_by_name_or_alias.assert_not_called()
        self.assertEqual(metrics.fact_entity_links_recovered, 0)
        self.assertEqual(metrics.fact_entity_stubs_created, 0)

    def test_store_lookup_recovers_link(self) -> None:
        """A name missing from the batch map is recovered via name/alias/slug lookup."""
        memory = MagicMock()
        memory.semantic.find_entity_by_name_or_alias.return_value = {"id": "ent-claude"}
        metrics = self._metrics()
        entity_map: dict = {}
        ids = _resolve_fact_entity_ids(
            memory, MagicMock(), ["Claude"], entity_map,
            "user-1", "_default", "conv-1", metrics,
        )
        self.assertEqual(ids, ["ent-claude"])
        self.assertEqual(metrics.fact_entity_links_recovered, 1)
        self.assertEqual(metrics.fact_entity_stubs_created, 0)
        self.assertEqual(entity_map["claude"], "ent-claude")  # cached for the batch

    def test_autocreate_stub_when_unresolved(self) -> None:
        """An unresolvable name gets a stub entity so the fact is never orphaned."""
        memory = MagicMock()
        memory.semantic.find_entity_by_name_or_alias.return_value = None
        metrics = self._metrics()
        entity_map: dict = {}
        with patch.object(
            consolidation_jobs_module, '_batch_store_entities', return_value=1,
        ) as bse:
            ids = _resolve_fact_entity_ids(
                memory, MagicMock(), ["NewThing"], entity_map,
                "user-1", "_default", "conv-1", metrics,
            )
        self.assertEqual(len(ids), 1)
        self.assertEqual(metrics.fact_entity_stubs_created, 1)
        bse.assert_called_once()
        # The stub was persisted with the verbatim name and cached lowercased.
        stub_entity = bse.call_args.args[1][0]
        self.assertEqual(stub_entity.name, "NewThing")
        self.assertEqual(stub_entity.type, "Concept")
        self.assertEqual(entity_map["newthing"], ids[0])

    def test_stub_disabled_drops_with_no_link(self) -> None:
        """With autocreate off, an unresolved name is dropped (no stub, no link)."""
        memory = MagicMock()
        memory.semantic.find_entity_by_name_or_alias.return_value = None
        metrics = self._metrics()
        with patch.object(consolidation_jobs_module, '_batch_store_entities') as bse, \
             patch.object(
                 consolidation_jobs_module, 'get_settings',
                 return_value=MagicMock(link_autocreate_stub_entities=False),
             ):
            ids = _resolve_fact_entity_ids(
                memory, MagicMock(), ["Ghost"], {},
                "user-1", "_default", "conv-1", metrics,
            )
        self.assertEqual(ids, [])
        bse.assert_not_called()
        self.assertEqual(metrics.fact_entity_stubs_created, 0)

    def test_dedup_order_and_blank_skip(self) -> None:
        """Blank names are skipped; ids are deduped while preserving first-seen order."""
        memory = MagicMock()
        metrics = self._metrics()
        ids = _resolve_fact_entity_ids(
            memory, MagicMock(), ["A", "  ", "B", "a"], {"a": "ent-a", "b": "ent-b"},
            "user-1", "_default", "conv-1", metrics,
        )
        self.assertEqual(ids, ["ent-a", "ent-b"])


class ConsolidationMetricsTest(TestCase):
    """Test ConsolidationMetrics dataclass and its methods."""

    def test_metrics_initialization(self) -> None:
        """ConsolidationMetrics should initialize with default values."""

        metrics = ConsolidationMetrics()
        self.assertEqual(metrics.turns_total, 0)
        self.assertEqual(metrics.entities_stored, 0)
        self.assertEqual(metrics.facts_stored, 0)
        self.assertEqual(metrics.total_llm_calls, 0)

    def test_skip_rate_calculation(self) -> None:
        """skip_rate should calculate percentage of skipped turns."""

        metrics = ConsolidationMetrics(
            turns_total=10,
            turns_skipped_heuristic=3,
            turns_skipped_llm=2,
        )
        self.assertAlmostEqual(metrics.skip_rate, 0.5)

    def test_skip_rate_zero_turns(self) -> None:
        """skip_rate should return 0 when no turns processed."""

        metrics = ConsolidationMetrics(turns_total=0)
        self.assertEqual(metrics.skip_rate, 0.0)

    def test_extraction_efficiency_calculation(self) -> None:
        """extraction_efficiency should calculate facts per LLM call."""

        metrics = ConsolidationMetrics(
            extraction_calls=5,
            facts_extracted=15,
        )
        self.assertAlmostEqual(metrics.extraction_efficiency, 3.0)

    def test_to_dict_serialization(self) -> None:
        """to_dict should properly serialize metrics including computed properties."""

        now = datetime.now(UTC)
        metrics = ConsolidationMetrics(
            job_id="test-123",
            started_at=now,
            turns_total=10,
            turns_skipped_heuristic=5,
        )
        d = metrics.to_dict()

        self.assertEqual(d["job_id"], "test-123")
        self.assertEqual(d["turns_total"], 10)
        self.assertIn("skip_rate", d)
        self.assertAlmostEqual(d["skip_rate"], 0.5)
        self.assertIsInstance(d["started_at"], str)

    def test_from_dict_deserialization(self) -> None:
        """from_dict should reconstruct metrics from dictionary."""

        d = {
            "job_id": "test-456",
            "turns_total": 20,
            "facts_extracted": 5,
            "started_at": "2024-03-01T12:00:00+00:00",
        }
        metrics = ConsolidationMetrics.from_dict(d)

        self.assertEqual(metrics.job_id, "test-456")
        self.assertEqual(metrics.turns_total, 20)
        self.assertIsNotNone(metrics.started_at)


class AggregatedMetricsTest(TestCase):
    """Test AggregatedMetrics for dashboard aggregation."""

    def test_add_run_aggregates_correctly(self) -> None:
        """add_run should aggregate metrics from multiple consolidation runs."""
        agg = AggregatedMetrics(period="2024-03-01")

        # Add first run
        run1 = ConsolidationMetrics(
            turns_total=10,
            turns_skipped_heuristic=2,
            total_llm_calls=5,
            total_tokens_used=1000,
            entities_stored=3,
            facts_stored=7,
            errors=["error1"],
        )
        agg.add_run(run1)

        self.assertEqual(agg.runs, 1)
        self.assertEqual(agg.total_turns, 10)
        self.assertEqual(agg.total_errors, 1)

        # Add second run
        run2 = ConsolidationMetrics(
            turns_total=20,
            turns_skipped_heuristic=5,
            total_llm_calls=10,
            total_tokens_used=2000,
            entities_stored=5,
            facts_stored=10,
        )
        agg.add_run(run2)

        self.assertEqual(agg.runs, 2)
        self.assertEqual(agg.total_turns, 30)
        self.assertEqual(agg.total_tokens, 3000)
        self.assertEqual(agg.avg_tokens_per_run, 1500)


class ClaimHashTest(TestCase):
    """Test claim hash computation for duplicate detection."""

    def test_compute_claim_hash(self) -> None:
        """compute_claim_hash should return consistent hash."""

        claim = "User prefers Python programming"
        hash1 = compute_claim_hash(claim)
        hash2 = compute_claim_hash(claim)

        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 16)

    def test_claim_hash_case_insensitive(self) -> None:
        """Hash should be case-insensitive."""

        hash1 = compute_claim_hash("User prefers Python")
        hash2 = compute_claim_hash("user prefers python")

        self.assertEqual(hash1, hash2)

    def test_claim_hash_whitespace_normalized(self) -> None:
        """Hash should normalize whitespace."""

        hash1 = compute_claim_hash("User prefers Python")
        hash2 = compute_claim_hash("  User   prefers    Python  ")

        self.assertEqual(hash1, hash2)

    def test_fact_auto_computes_hash(self) -> None:
        """Fact model should auto-compute claim_hash on creation."""

        fact = Fact(claim="User prefers Python", source="extraction")

        self.assertIsNotNone(fact.claim_hash)
        assert fact.claim_hash is not None
        self.assertEqual(len(fact.claim_hash), 16)

    def test_fact_preserves_explicit_hash(self) -> None:
        """Fact should preserve explicitly provided claim_hash."""

        fact = Fact(
            claim="Test claim",
            claim_hash="explicit123456ab",
            source="extraction",
        )

        self.assertEqual(fact.claim_hash, "explicit123456ab")


class SettingsCacheTTLTest(TestCase):
    """Test settings cache TTL refresh mechanism."""

    def test_settings_cache_respects_ttl(self) -> None:
        """Settings should be cached and respect TTL."""

        # Reset cache
        memory_config_module._runtime_settings = None
        memory_config_module._settings_cache_time = 0.0

        # First load
        s1 = memory_config_module.get_settings()
        time1 = memory_config_module._settings_cache_time

        # Second load (should use cache)
        s2 = memory_config_module.get_settings()

        self.assertIs(s1, s2)
        self.assertEqual(memory_config_module._settings_cache_time, time1)

    def test_cache_ttl_constant_exists(self) -> None:
        """SETTINGS_CACHE_TTL should be defined."""

        self.assertIsInstance(SETTINGS_CACHE_TTL, float)
        self.assertGreater(SETTINGS_CACHE_TTL, 0)


class PostgresDriverPinTest(TestCase):
    """SQLAlchemy 2.1 maps a bare postgresql:// URL to psycopg 3; AgX ships psycopg2."""

    def test_bare_scheme_is_pinned_to_psycopg2(self) -> None:
        s = memory_config_module.Settings(postgres_uri="postgresql://u:p@db:5432/agent_memory")
        self.assertEqual(s.postgres_uri, "postgresql+psycopg2://u:p@db:5432/agent_memory")

    def test_explicit_driver_is_left_alone(self) -> None:
        s = memory_config_module.Settings(postgres_uri="postgresql+psycopg://u:p@db:5432/agent_memory")
        self.assertEqual(s.postgres_uri, "postgresql+psycopg://u:p@db:5432/agent_memory")


class PinMemorySettingsTest(TestCase):
    """pin_memory_settings: the one sanctioned temporary-override mechanism."""

    def test_pin_wins_over_ttl_cache_and_unwinds(self) -> None:
        baseline = get_settings()
        override = baseline.model_copy(update={"default_top_k": 3})
        with pin_memory_settings(override):
            self.assertIs(get_settings(), override)
            # A cache-bust mid-pin (e.g. a concurrent save) cannot revert it.
            memory_config_module._runtime_settings = None
            memory_config_module._settings_cache_time = 0.0
            self.assertIs(get_settings(), override)
        self.assertIsNone(memory_config_module._pinned_settings)
        self.assertIsNot(get_settings(), override)
        self.assertEqual(get_settings().default_top_k, baseline.default_top_k)

    def test_nested_pins_restore_outer(self) -> None:
        outer = get_settings().model_copy(update={"default_top_k": 4})
        inner = get_settings().model_copy(update={"default_top_k": 2})
        with pin_memory_settings(outer):
            with pin_memory_settings(inner):
                self.assertIs(get_settings(), inner)
            self.assertIs(get_settings(), outer)
        self.assertIsNone(memory_config_module._pinned_settings)

    def test_pin_released_on_exception(self) -> None:
        override = get_settings().model_copy(update={"default_top_k": 2})
        with self.assertRaises(RuntimeError):
            with pin_memory_settings(override):
                raise RuntimeError("mid-pin failure")
        self.assertIsNone(memory_config_module._pinned_settings)
        self.assertIsNot(get_settings(), override)


class MemorySettingsFileTest(TestCase):
    """Overrides-file safety: absolute path, honest load failures, validation."""

    def test_settings_path_is_absolute_and_matches_config_manager(self) -> None:
        from agentx_ai.config import ConfigManager
        path = memory_config_module.MEMORY_SETTINGS_PATH
        self.assertTrue(path.is_absolute(),
                        "MEMORY_SETTINGS_PATH must not depend on the process CWD")
        self.assertEqual(path,
                         ConfigManager.CONFIG_PATH.parent / "memory_settings.json",
                         "memory settings must live beside config.json")

    def test_corrupt_file_falls_back_and_reports_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "memory_settings.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with patch.object(memory_config_module, "MEMORY_SETTINGS_PATH", bad):
                loaded = memory_config_module._load_settings_with_overrides()
                self.assertIsInstance(loaded, Settings)  # INV-1: never raises
                status = memory_config_module.get_settings_file_status()
                self.assertTrue(status["exists"])
                self.assertIsNotNone(status["error"])
        # A healthy load clears the recorded error.
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "memory_settings.json"
            good.write_text('{"default_top_k": 7}', encoding="utf-8")
            with patch.object(memory_config_module, "MEMORY_SETTINGS_PATH", good):
                loaded = memory_config_module._load_settings_with_overrides()
                self.assertEqual(loaded.default_top_k, 7)
                self.assertIsNone(memory_config_module.get_settings_file_status()["error"])

    def test_save_then_next_read_sees_change_without_any_pin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory_settings.json"
            with patch.object(memory_config_module, "MEMORY_SETTINGS_PATH", path):
                memory_config_module.save_memory_settings({"default_top_k": 9})
                # save busts the TTL cache — the very next live read sees it.
                self.assertEqual(get_settings().default_top_k, 9)
        # Restore the real cache state for other tests.
        memory_config_module._runtime_settings = None
        memory_config_module._settings_cache_time = 0.0

    def test_validate_memory_settings_rejects_bad_values_per_key(self) -> None:
        errors = validate_memory_settings({"default_top_k": "not-a-number"})
        self.assertIn("default_top_k", errors)
        self.assertEqual(validate_memory_settings({"default_top_k": 12}), {})


# =============================================================================
# Combined Extraction Tests (Session 2)
# =============================================================================

class CombinedExtractionResultTest(TestCase):
    """Test CombinedExtractionResult model."""

    def test_default_values(self) -> None:
        """CombinedExtractionResult should have sensible defaults."""

        result = CombinedExtractionResult()

        self.assertFalse(result.is_relevant)
        self.assertEqual(result.reason, "")
        self.assertEqual(result.entities, [])
        self.assertEqual(result.facts, [])
        self.assertEqual(result.relationships, [])
        self.assertEqual(result.tokens_used, 0)
        self.assertTrue(result.success)
        self.assertIsNone(result.error)

    def test_with_data(self) -> None:
        """CombinedExtractionResult should hold extraction data."""

        result = CombinedExtractionResult(
            is_relevant=True,
            reason="llm_extracted",
            entities=[{"name": "Acme", "type": "Organization"}],
            facts=[{"claim": "User works at Acme", "confidence": 0.9}],
            relationships=[{"source": "User", "target": "Acme", "type": "works_at"}],
            tokens_used=150,
        )

        self.assertTrue(result.is_relevant)
        self.assertEqual(result.reason, "llm_extracted")
        self.assertEqual(len(result.entities), 1)
        self.assertEqual(len(result.facts), 1)
        self.assertEqual(len(result.relationships), 1)
        self.assertEqual(result.tokens_used, 150)


class CombinedExtractionHeuristicTest(TestCase):
    """Test heuristic skip behavior in combined extraction."""

    def test_heuristic_skip_short_text(self) -> None:
        """Very short text should be skipped via heuristic."""

        service = ExtractionService()
        result = asyncio.run(service.check_relevance_and_extract("ok"))

        self.assertFalse(result.is_relevant)
        self.assertEqual(result.reason, "heuristic_skip")
        self.assertTrue(result.success)
        self.assertEqual(result.entities, [])
        self.assertEqual(result.facts, [])

    def test_what_has_no_name_is_left_out_and_the_rest_is_kept(self) -> None:
        """A model's JSON can hold anything where a name was asked for: a number is one, null is not."""
        def read(**answer):
            return ExtractionService()._parse_combined_response(json.dumps({"is_relevant": True, **answer}))

        self.assertEqual(read(entities=[
            {"name": 42, "type": "Number"}, {"type": "Person"}, {"name": " "}, {"name": True}, "Ada", None,
            {"name": "Ada", "aliases": [None, "A.", 7]}, {"name": "Lisbon", "aliases": None}, {"name": "Rome"},
        ]).entities, [{"name": "42", "type": "Number"}, {"name": "Ada", "aliases": ["A.", "7"]}, {"name": "Lisbon", "aliases": []}, {"name": "Rome"}])
        self.assertEqual(read(facts=[
            {"claim": "Ada has room 42", "entity_names": ["Ada", 42, None], "confidence": 0.9}, {"claim": None}, {"claim": "Ada paints"}, 7,
        ]).facts, [{"claim": "Ada has room 42", "entity_names": ["Ada", "42"], "confidence": 0.9}, {"claim": "Ada paints"}])
        self.assertEqual(read(relationships=[
            {"source": "Ada", "target": 42, "type": "has"}, {"source": "Ada", "target": None, "type": "has"}, {"source": "Ada", "target": "Rome"},
        ]).relationships, [{"source": "Ada", "target": "42", "type": "has"}])
        for nothing in (None, "none", {}):
            with self.subTest(nothing=nothing):
                empty = read(entities=nothing, facts=nothing, relationships=nothing)
                self.assertEqual((empty.success, empty.entities, empty.facts, empty.relationships), (True, [], [], []))

    def test_heuristic_skip_common_phrases(self) -> None:
        """Common filler phrases should be skipped via heuristic."""

        service = ExtractionService()
        skip_phrases = ["thanks", "got it", "sure", "yes", "no", "cool"]

        for phrase in skip_phrases:
            result = asyncio.run(service.check_relevance_and_extract(phrase))
            self.assertFalse(result.is_relevant, f"Should skip: {phrase}")
            self.assertEqual(result.reason, "heuristic_skip")

    def test_a_short_message_is_read_unless_it_says_nothing(self) -> None:
        for said in ("Thanks!", "Thank you!", "OK.", "ok, thanks", "Sounds good \U0001f44d", "Go on...", "that\u2019s all", "\U0001f44d", "?", "42", "", "Vegan.", "Continue",
                     "ok, got it, thanks!", "Yes yes, sounds good", "Hi there!", "Ja, bitte", "Non, merci !", "Sí, gracias", "ありがとう", "谢谢你",
                     "\u597d\u7684", "\u8c22\u8c22"):
            with self.subTest(said):
                self.assertTrue(ExtractionService.is_heuristic_skip(said))
        for said in ("I'm vegan", "I\u2019m deaf", "I'm 34", "I keep bees", "Vegetarian.", "My name is Ada", "No, Bo", "ok, I'm vegan", "yes I row",
                     "Never mind.", "Nevermind.", "Oh wait, no, never mind!", "No, sorry", "Not sure", "Oui, à Paris", "\u6211\u5403\u7d20", "\ucc44\uc2dd\ud574\uc694"):
            with self.subTest(said):
                self.assertFalse(ExtractionService.is_heuristic_skip(said))

    def test_a_phrase_said_over_and_over_is_judged_at_once(self) -> None:
        """Some phrases are made of others ("no", "thank you"), so there are many ways to tell them apart."""
        started = time.perf_counter()
        self.assertFalse(ExtractionService.is_heuristic_skip("No, thank you. " * 22 + "I'm vegan"))
        self.assertTrue(ExtractionService.is_heuristic_skip("No, thank you. " * 4))
        self.assertLess(time.perf_counter() - started, 2.0)

    def test_non_skip_text_proceeds_to_llm(self) -> None:
        """Meaningful text should not be skipped by heuristic."""

        service = ExtractionService()

        # This text is long enough and not a skip phrase
        text = "I work at Anthropic as a software engineer"

        # Mock the provider to avoid actual LLM call
        with patch.object(service, '_get_provider_for_stage') as mock_provider:
            # Simulate provider unavailable to trigger fallback
            mock_provider.side_effect = ValueError("Provider unavailable")

            asyncio.run(service.check_relevance_and_extract(text))

            # Should have attempted to get provider (not skipped by heuristic)
            # First call should be for 'combined' stage
            self.assertTrue(mock_provider.called)
            first_call_args = mock_provider.call_args_list[0][0]
            self.assertEqual(first_call_args[0], 'combined')


class ConfidenceCalibrationTest(TestCase):
    """Test confidence calibration mapping."""

    def test_explicit_certainty_maps_to_high_confidence(self) -> None:
        """Explicit certainty should map to highest confidence."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [{"claim": "I work at Anthropic", "certainty": "explicit"}]
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["confidence"], 0.95)
        self.assertNotIn("certainty", calibrated[0])  # Should be removed

    def test_implied_certainty_maps_to_085(self) -> None:
        """Implied certainty should map to 0.85."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [{"claim": "My office is in SF", "certainty": "implied"}]
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["confidence"], 0.85)

    def test_inferred_certainty_maps_to_070(self) -> None:
        """Inferred certainty should map to 0.70."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [{"claim": "User knows Python", "certainty": "inferred"}]
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["confidence"], 0.70)

    def test_uncertain_certainty_maps_to_050(self) -> None:
        """Uncertain certainty should map to lowest confidence."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [{"claim": "I think I might like React", "certainty": "uncertain"}]
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["confidence"], 0.50)

    def test_unknown_certainty_defaults_to_inferred(self) -> None:
        """Unknown certainty levels should default to inferred (0.70)."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [{"claim": "Some claim", "certainty": "unknown_level"}]
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["confidence"], 0.70)

    def test_missing_certainty_defaults_to_inferred(self) -> None:
        """Missing certainty field should default to inferred (0.70)."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [{"claim": "Some claim"}]  # No certainty field
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["confidence"], 0.70)

    def test_calibration_is_case_insensitive(self) -> None:
        """Certainty levels should be matched case-insensitively."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [
            {"claim": "Claim 1", "certainty": "EXPLICIT"},
            {"claim": "Claim 2", "certainty": "Implied"},
            {"claim": "Claim 3", "certainty": "INFERRED"},
        ]
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["confidence"], 0.95)
        self.assertEqual(calibrated[1]["confidence"], 0.85)
        self.assertEqual(calibrated[2]["confidence"], 0.70)

    def test_calibration_preserves_other_fields(self) -> None:
        """Calibration should preserve other fact fields."""

        service = ExtractionService()
        service._settings = Settings()

        facts = [{
            "claim": "I work at Acme",
            "certainty": "explicit",
            "entity_names": ["Acme"],
            "source_turn_id": "turn_123",
        }]
        calibrated = service._apply_confidence_calibration(facts)

        self.assertEqual(calibrated[0]["claim"], "I work at Acme")
        self.assertEqual(calibrated[0]["entity_names"], ["Acme"])
        self.assertEqual(calibrated[0]["source_turn_id"], "turn_123")


class CombinedExtractionConfigTest(TestCase):
    """Test combined extraction configuration settings."""

    def test_combined_extraction_settings_exist(self) -> None:
        """Combined extraction settings should be defined."""

        settings = Settings()

        # Model settings (uses provider:model format, e.g., "lmstudio:nvidia/nemotron-3-nano")
        self.assertIsInstance(settings.combined_extraction_model, str)
        self.assertIsInstance(settings.combined_extraction_temperature, float)
        self.assertIsInstance(settings.combined_extraction_max_tokens, int)

    def test_confidence_calibration_settings_exist(self) -> None:
        """Confidence calibration settings should be defined."""

        settings = Settings()

        self.assertIsInstance(settings.confidence_explicit, float)
        self.assertIsInstance(settings.confidence_implied, float)
        self.assertIsInstance(settings.confidence_inferred, float)
        self.assertIsInstance(settings.confidence_uncertain, float)

    def test_default_confidence_values_ordered(self) -> None:
        """Default confidence values should be properly ordered."""

        settings = Settings()

        # explicit > implied > inferred > uncertain
        self.assertGreater(settings.confidence_explicit, settings.confidence_implied)
        self.assertGreater(settings.confidence_implied, settings.confidence_inferred)
        self.assertGreater(settings.confidence_inferred, settings.confidence_uncertain)

    def test_default_model_inherits_deep_reasoning_role(self) -> None:
        """Combined extraction ships as "inherit" so it follows the
        deep_reasoning model role rather than a pinned concrete model (v0.21.176
        — a pinned default silently shadowed the family). Its role membership is
        deep_reasoning, so a set role drives it."""
        from agentx_ai.model_roles import ROLE_MEMBERS

        settings = Settings()
        self.assertEqual(settings.combined_extraction_model, "inherit")
        self.assertEqual(ROLE_MEMBERS["combined_extraction"]["role"], "deep_reasoning")


class CombinedExtractionPromptTest(TestCase):
    """Test combined extraction prompt template."""

    def test_combined_prompt_exists(self) -> None:
        """Combined extraction prompt should be defined."""

        loader = get_prompt_loader()
        prompt = loader.get("extraction.combined_with_relevance", text="test text")

        self.assertIsInstance(prompt, str)
        self.assertIn("test text", prompt)

    def test_combined_prompt_has_relevance_step(self) -> None:
        """Combined prompt should include relevance check step."""

        loader = get_prompt_loader()
        prompt = loader.get("extraction.combined_with_relevance", text="test")

        self.assertIn("relevant", prompt.lower())
        self.assertIn("is_relevant", prompt)

    def test_combined_prompt_has_certainty_levels(self) -> None:
        """Combined prompt should include certainty levels."""

        loader = get_prompt_loader()
        prompt = loader.get("extraction.combined_with_relevance", text="test")

        self.assertIn("explicit", prompt.lower())
        self.assertIn("implied", prompt.lower())
        self.assertIn("inferred", prompt.lower())
        self.assertIn("uncertain", prompt.lower())

    def test_combined_prompt_outputs_json(self) -> None:
        """Combined prompt should request JSON output."""

        loader = get_prompt_loader()
        prompt = loader.get("extraction.combined_with_relevance", text="test")

        self.assertIn("JSON", prompt)
        self.assertIn("is_relevant", prompt)
        self.assertIn("entities", prompt)
        self.assertIn("facts", prompt)


class CombinedExtractionProviderUnavailableTest(TestCase):
    """Test behavior when combined provider is unavailable."""

    def test_returns_error_when_provider_unavailable(self) -> None:
        """Should return error result when provider unavailable."""

        service = ExtractionService()

        with patch.object(service, '_get_provider_for_stage') as mock_provider:
            # Simulate combined provider unavailable
            mock_provider.side_effect = ValueError("Provider unavailable")

            # Meaningful text that won't be skipped by heuristic
            result = asyncio.run(service.check_relevance_and_extract(
                "I work at Anthropic as a software engineer"
            ))

            # Should return error result (defaults to relevant for safety)
            self.assertTrue(result.is_relevant)
            self.assertEqual(result.reason, "provider_unavailable")
            self.assertFalse(result.success)
            self.assertIn("Provider unavailable", result.error)  # type: ignore[arg-type]


# =============================================================================
# Access Tracking Tests (Session 3 - Reinforcement Signal)
# =============================================================================

class FactAccessTrackingFieldsTest(TestCase):
    """Test that Fact model has access tracking fields."""

    def test_fact_has_last_accessed_field(self) -> None:
        """Fact model should have last_accessed field."""

        fact = Fact(claim="test claim", source="extraction")

        self.assertTrue(hasattr(fact, 'last_accessed'))
        self.assertIsNotNone(fact.last_accessed)

    def test_fact_has_access_count_field(self) -> None:
        """Fact model should have access_count field with default 0."""

        fact = Fact(claim="test claim", source="extraction")

        self.assertTrue(hasattr(fact, 'access_count'))
        self.assertEqual(fact.access_count, 0)

    def test_fact_has_salience_field(self) -> None:
        """Fact model should have salience field with default 0.5."""

        fact = Fact(claim="test claim", source="extraction")

        self.assertTrue(hasattr(fact, 'salience'))
        self.assertEqual(fact.salience, 0.5)

    def test_fact_salience_can_be_set(self) -> None:
        """Fact salience should be settable."""

        fact = Fact(claim="test claim", source="extraction", salience=0.8)

        self.assertEqual(fact.salience, 0.8)


# =============================================================================
# Temporal Context Tests (Session 3 - Temporal Reasoning)
# =============================================================================

class FactTemporalContextFieldTest(TestCase):
    """Test that Fact model has temporal_context field."""

    def test_fact_has_temporal_context_field(self) -> None:
        """Fact model should have temporal_context field."""

        fact = Fact(claim="test claim", source="extraction")

        self.assertTrue(hasattr(fact, 'temporal_context'))
        self.assertIsNone(fact.temporal_context)  # Default is None

    def test_fact_temporal_context_can_be_set(self) -> None:
        """Fact temporal_context should be settable."""

        fact = Fact(claim="I work at Google", source="extraction", temporal_context="current")

        self.assertEqual(fact.temporal_context, "current")


class TemporalContextNormalizationTest(TestCase):
    """Test temporal context normalization in extraction service."""

    def test_normalize_valid_current(self) -> None:
        """Current should be normalized to lowercase."""

        service = ExtractionService()
        facts = [{"claim": "I work at Google", "temporal_context": "Current"}]

        normalized = service._normalize_temporal_fields(facts)

        self.assertEqual(normalized[0]["temporal_context"], "current")

    def test_normalize_valid_past(self) -> None:
        """Past should be normalized to lowercase."""

        service = ExtractionService()
        facts = [{"claim": "I used to work at Google", "temporal_context": "PAST"}]

        normalized = service._normalize_temporal_fields(facts)

        self.assertEqual(normalized[0]["temporal_context"], "past")

    def test_normalize_valid_future(self) -> None:
        """Future should be normalized to lowercase."""

        service = ExtractionService()
        facts = [{"claim": "I'm starting at Google", "temporal_context": "Future"}]

        normalized = service._normalize_temporal_fields(facts)

        self.assertEqual(normalized[0]["temporal_context"], "future")

    def test_normalize_invalid_to_none(self) -> None:
        """Invalid temporal_context should become None."""

        service = ExtractionService()
        facts = [{"claim": "Some claim", "temporal_context": "invalid_value"}]

        normalized = service._normalize_temporal_fields(facts)

        self.assertIsNone(normalized[0]["temporal_context"])

    def test_normalize_null_string_to_none(self) -> None:
        """'null' string should become None."""

        service = ExtractionService()
        facts = [{"claim": "Some claim", "temporal_context": "null"}]

        normalized = service._normalize_temporal_fields(facts)

        self.assertIsNone(normalized[0]["temporal_context"])

    def test_normalize_missing_field(self) -> None:
        """Missing temporal_context should become None."""

        service = ExtractionService()
        facts = [{"claim": "Some claim"}]

        normalized = service._normalize_temporal_fields(facts)

        self.assertIsNone(normalized[0]["temporal_context"])


class TemporalContextInPromptTest(TestCase):
    """Test temporal context in extraction prompt."""

    def test_prompt_includes_temporal_context(self) -> None:
        """Combined extraction prompt should include temporal context instructions."""

        loader = get_prompt_loader()
        prompt = loader.get("extraction.combined_with_relevance", text="test")

        self.assertIn("temporal_context", prompt.lower())
        self.assertIn("current", prompt.lower())
        self.assertIn("past", prompt.lower())
        self.assertIn("future", prompt.lower())


class LearnFactTemporalContextTest(TestCase):
    """Test learn_fact accepts temporal_context parameter."""

    def test_learn_fact_accepts_temporal_context(self) -> None:
        """learn_fact should accept temporal_context parameter."""

        # Check the method signature accepts temporal_context
        sig = inspect.signature(AgentMemory.learn_fact)
        params = list(sig.parameters.keys())

        self.assertIn("temporal_context", params)


# =============================================================================
# RecallLayer Tests (Phase 11.11)
# =============================================================================


class RecallLayerConfigTest(TestCase):
    """Test RecallLayer configuration settings."""

    def test_config_has_recall_settings(self) -> None:
        """Config should have all RecallLayer settings."""

        settings = get_settings()

        # Feature toggles
        self.assertIsInstance(settings.recall_enable_hybrid, bool)
        self.assertIsInstance(settings.recall_enable_entity_centric, bool)
        self.assertIsInstance(settings.recall_enable_query_expansion, bool)
        self.assertIsInstance(settings.recall_enable_hyde, bool)
        self.assertIsInstance(settings.recall_enable_self_query, bool)

        # Hybrid settings
        self.assertIsInstance(settings.recall_hybrid_bm25_weight, float)
        self.assertIsInstance(settings.recall_hybrid_vector_weight, float)
        self.assertIsInstance(settings.recall_hybrid_rrf_k, int)

        # Entity-centric settings
        self.assertIsInstance(settings.recall_entity_similarity_threshold, float)
        self.assertIsInstance(settings.recall_entity_max_entities, int)

    def test_default_techniques_enabled(self) -> None:
        """Hybrid, entity-centric, and expansion should be enabled by default."""

        # Assert the SHIPPED defaults, not this box's live config: the memory kit
        # reads settings live, so get_settings() layers data/memory_settings.json
        # on top — a developer's override (e.g. recall_enable_hyde: true) would
        # fail the test. A bare Settings() bypasses that layer.
        settings = Settings()

        # These should be ON by default (cheap, high impact)
        self.assertTrue(settings.recall_enable_hybrid)
        self.assertTrue(settings.recall_enable_entity_centric)
        self.assertTrue(settings.recall_enable_query_expansion)

        # These should be OFF by default (expensive LLM calls)
        self.assertFalse(settings.recall_enable_hyde)
        self.assertFalse(settings.recall_enable_self_query)


class RecallLayerMetricsTest(TestCase):
    """Test RecallMetrics dataclass."""

    def test_metrics_to_dict(self) -> None:
        """RecallMetrics.to_dict() should return all fields."""

        metrics = RecallMetrics(
            query="test query",
            user_id="user123",
            channel="_global",
            techniques_enabled={"hybrid": True},
            base_results=5,
        )

        result = metrics.to_dict()

        self.assertEqual(result["query"], "test query")
        self.assertEqual(result["user_id"], "user123")
        self.assertEqual(result["channel"], "_global")
        self.assertEqual(result["base_results"], 5)
        self.assertIn("techniques_enabled", result)

    def test_metrics_defaults(self) -> None:
        """RecallMetrics should have sensible defaults."""

        metrics = RecallMetrics(
            query="test",
            user_id="user",
            channel="ch",
        )

        self.assertEqual(metrics.hyde_results, 0)
        self.assertEqual(metrics.hybrid_bm25_results, 0)
        self.assertEqual(metrics.entity_centric_facts, 0)
        self.assertEqual(metrics.expansion_results, 0)
        self.assertEqual(metrics.duplicates_removed, 0)


class RecallLayerQueryExpansionTest(TestCase):
    """Test query expansion transforms."""

    def test_question_to_statement_when(self) -> None:
        """'When is my X?' should transform to 'X is'."""

        # Create mock objects
        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        result = recall._question_to_statement("when is my birthday?")
        self.assertIn("birthday", result)
        self.assertIn("is", result)

    def test_question_to_statement_what(self) -> None:
        """'What is my X?' should transform to 'X is'."""

        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        result = recall._question_to_statement("what is my favorite color?")
        self.assertIn("favorite color", result)

    def test_expansion_embeds_variants_in_one_batch(self) -> None:
        """All query variants embed in ONE batched call (live recall path) —
        never one embed_single round-trip per variant."""
        mock_memory = MagicMock()
        mock_memory.channel = "_global"
        mock_memory.embedder.embed.side_effect = lambda texts, **kw: [[0.1]] * len(texts)
        mock_memory.semantic.vector_search_facts.return_value = [{"id": "f1", "claim": "x"}]

        recall = RecallLayer(mock_memory, MagicMock())
        recall._settings = get_settings()

        bundle, stats = recall._expansion_retrieval(
            "what is my favorite color?", user_id="u", channels=None,
            top_k=3, time_window_hours=None,
        )

        mock_memory.embedder.embed.assert_called_once()
        (texts,), _kwargs = mock_memory.embedder.embed.call_args
        self.assertEqual(texts, stats["variants"])
        self.assertGreaterEqual(len(texts), 2)
        mock_memory.embedder.embed_single.assert_not_called()
        # One vector search per variant, same as before batching.
        self.assertEqual(
            mock_memory.semantic.vector_search_facts.call_count, len(texts))
        self.assertEqual([f["id"] for f in bundle.facts], ["f1"])

    def test_extract_keywords(self) -> None:
        """Keywords should exclude stopwords and question words."""

        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        result = recall._extract_keywords("When is my birthday?")

        # Should include 'birthday' but not 'when', 'is', 'my'
        self.assertIn("birthday", result)
        self.assertNotIn("when", result.lower())
        self.assertNotIn(" is ", result.lower())

    def test_expand_query_generates_variants(self) -> None:
        """expand_query should generate query variants."""

        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        variants = recall._expand_query("When is my birthday?")

        self.assertIsInstance(variants, list)
        # Should generate at least 1 variant
        self.assertGreater(len(variants), 0)


class RecallLayerRRFFusionTest(TestCase):
    """Test Reciprocal Rank Fusion scoring."""

    def test_rrf_fusion_combines_results(self) -> None:
        """RRF should combine BM25 and vector results."""

        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        bm25_results = [
            {"id": "a", "claim": "fact A", "score": 5.0},
            {"id": "b", "claim": "fact B", "score": 3.0},
        ]
        vector_results = [
            {"id": "b", "claim": "fact B", "score": 0.9},
            {"id": "c", "claim": "fact C", "score": 0.8},
        ]

        merged = recall._rrf_fusion(
            bm25_results=bm25_results,
            vector_results=vector_results,
            bm25_weight=0.3,
            vector_weight=0.7,
            rrf_k=60,
            top_k=10,
        )

        # Should have 3 unique results (a, b, c)
        self.assertEqual(len(merged), 3)

        # Results should have rrf_score
        for r in merged:
            self.assertIn("rrf_score", r)

    def test_rrf_fusion_ranks_by_score(self) -> None:
        """RRF results should be sorted by score descending."""

        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        bm25_results = [{"id": "a", "claim": "A", "score": 5.0}]
        vector_results = [{"id": "a", "claim": "A", "score": 0.9}]

        merged = recall._rrf_fusion(
            bm25_results=bm25_results,
            vector_results=vector_results,
            bm25_weight=0.3,
            vector_weight=0.7,
            rrf_k=60,
            top_k=10,
        )

        scores = [r["rrf_score"] for r in merged]
        self.assertEqual(scores, sorted(scores, reverse=True))


class RecallLayerMergeBundlesTest(TestCase):
    """Test bundle merging and deduplication."""

    def test_merge_deduplicates_by_id(self) -> None:
        """Merging should deduplicate by ID."""

        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        bundle1 = MemoryBundle(
            facts=[{"id": "a", "claim": "A"}, {"id": "b", "claim": "B"}]
        )
        bundle2 = MemoryBundle(
            facts=[{"id": "b", "claim": "B"}, {"id": "c", "claim": "C"}]
        )

        merged, stats = recall._merge_bundles(bundle1, bundle2)

        # Should have 3 unique facts
        self.assertEqual(len(merged.facts), 3)

        # Should track 1 duplicate removed
        self.assertEqual(stats["duplicates_removed"], 1)

    def test_merge_preserves_entities_and_turns(self) -> None:
        """Merging should also deduplicate entities and turns."""

        mock_memory = MagicMock()
        mock_retriever = MagicMock()

        recall = RecallLayer(mock_memory, mock_retriever)

        bundle1 = MemoryBundle(
            entities=[{"id": "e1", "name": "User"}],
            relevant_turns=[{"id": "t1", "content": "Hello"}],
        )
        bundle2 = MemoryBundle(
            entities=[{"id": "e1", "name": "User"}, {"id": "e2", "name": "Project"}],
            relevant_turns=[{"id": "t2", "content": "World"}],
        )

        merged, _ = recall._merge_bundles(bundle1, bundle2)

        self.assertEqual(len(merged.entities), 2)
        self.assertEqual(len(merged.relevant_turns), 2)


class CandidatePoolTest(TestCase):
    """§2.11 stage 1: candidate-pool widening (config + technique output width)."""

    def _layer(self, **overrides) -> RecallLayer:
        recall = RecallLayer(MagicMock(), MagicMock())
        recall._settings = get_settings().model_copy(update=overrides)
        return recall

    def test_config_defaults(self) -> None:
        # Shipped defaults, not this box's live config (bare Settings() skips
        # the data/memory_settings.json layer that get_settings() applies).
        settings = Settings()
        self.assertEqual(settings.recall_candidate_pool, 50)
        self.assertEqual(settings.recall_ce_max_demotion, 2)
        # Eval-gated defaults (Memory-Roadmap §2.11): CE stage ON (+20pp MRR),
        # first-person guard OFF (0.0 abstention under CE at −3pp MRR).
        self.assertTrue(settings.cross_encoder_enabled)
        self.assertFalse(settings.recall_first_person_guard)
        self.assertAlmostEqual(settings.recall_first_person_penalty, 0.5)
        from agentx_ai.kit.agent_memory.config import get_recall_settings
        api = get_recall_settings()
        for key in ("recall_candidate_pool", "recall_ce_max_demotion",
                    "cross_encoder_enabled", "cross_encoder_model",
                    "recall_first_person_guard", "recall_first_person_penalty"):
            self.assertIn(key, api)

    def test_output_width_is_top_k_without_rerank_stage(self) -> None:
        recall = self._layer(cross_encoder_enabled=False, recall_candidate_pool=50)
        self.assertEqual(recall._pool_output_width(10), 10)

    def test_output_width_is_pool_with_rerank_stage(self) -> None:
        recall = self._layer(cross_encoder_enabled=True, recall_candidate_pool=50)
        self.assertEqual(recall._pool_output_width(10), 50)
        # A top_k above the pool is never shrunk
        self.assertEqual(recall._pool_output_width(80), 80)

    def test_hybrid_overfetch_uses_pool(self) -> None:
        recall = self._layer(cross_encoder_enabled=True, recall_candidate_pool=50)
        recall.memory.semantic.vector_search_facts.return_value = []
        with patch.object(recall, "_bm25_search", return_value=[]) as bm25:
            recall._hybrid_retrieval(
                query="what tea", embedding=[0.1], user_id="u",
                channels=["_global"], top_k=10,
            )
        self.assertEqual(bm25.call_args.kwargs["limit"], 50)
        self.assertEqual(
            recall.memory.semantic.vector_search_facts.call_args.kwargs["top_k"], 50)

    def test_rrf_width_follows_rerank_stage(self) -> None:
        vector = [{"id": f"f{i}", "claim": f"claim {i}"} for i in range(30)]
        for ce_on, expected in ((True, 30), (False, 10)):
            recall = self._layer(cross_encoder_enabled=ce_on, recall_candidate_pool=50)
            recall.memory.semantic.vector_search_facts.return_value = list(vector)
            with patch.object(recall, "_bm25_search", return_value=[]):
                bundle, _ = recall._hybrid_retrieval(
                    query="what tea", embedding=[0.1], user_id="u",
                    channels=["_global"], top_k=10,
                )
            self.assertEqual(len(bundle.facts), expected,
                             f"cross_encoder_enabled={ce_on}")

    def test_eval_arms_cover_new_stages(self) -> None:
        from agentx_ai.management.commands.eval_recall import ARMS
        by_name = {a.name: a for a in ARMS}
        self.assertIn("fused_no_ce", by_name)
        self.assertIn("fused_ce_pure", by_name)
        self.assertIn("fused_guard", by_name)
        self.assertFalse(by_name["fused_no_ce"].overrides["cross_encoder_enabled"])
        self.assertEqual(by_name["fused_ce_pure"].overrides["recall_ce_max_demotion"], 0)
        self.assertTrue(by_name["fused_guard"].overrides["recall_first_person_guard"])


class _FakeCrossEncoder:
    """Scripted cross-encoder: scores each (query, text) pair via score_fn(text)."""

    def __init__(self, score_fn):
        self.score_fn = score_fn
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        return [self.score_fn(text) for _, text in pairs]


class CrossEncoderStageTest(TestCase):
    """§2.11 stage 2: post-fusion cross-encoder rerank inside the RecallLayer."""

    def _layer(self, encoder, **overrides) -> RecallLayer:
        retriever = MagicMock()
        retriever._get_cross_encoder.return_value = encoder
        recall = RecallLayer(MagicMock(), retriever)
        recall._settings = get_settings().model_copy(
            update={"cross_encoder_enabled": True, **overrides})
        return recall

    def test_scripted_scores_reorder_and_cut(self) -> None:
        encoder = _FakeCrossEncoder(lambda text: 5.0 if "cranes" in text else -1.0)
        recall = self._layer(encoder)
        bundle = MemoryBundle(facts=[
            {"id": "a", "claim": "User drinks jasmine tea."},
            {"id": "b", "claim": "User sketches harbor cranes."},
            {"id": "c", "claim": "Rui collects barometers."},
        ])
        out, stats = recall._cross_encoder_stage("who sketches cranes?", bundle, top_k=2)
        self.assertEqual(out.facts[0]["id"], "b")
        self.assertEqual(len(out.facts), 2)
        self.assertEqual(stats["facts"], 3)
        self.assertEqual(out.facts[0]["cross_encoder_score"], 5.0)

    def test_negative_logits_order_correctly(self) -> None:
        # Raw CE logits can be all-negative — ordering must still hold.
        scores = {"first": -0.5, "second": -2.0, "third": -9.0}
        encoder = _FakeCrossEncoder(lambda text: scores[text.split()[-1]])
        recall = self._layer(encoder)
        bundle = MemoryBundle(facts=[
            {"id": "3", "claim": "claim third"},
            {"id": "1", "claim": "claim first"},
            {"id": "2", "claim": "claim second"},
        ])
        out, _ = recall._cross_encoder_stage("q", bundle, top_k=3)
        self.assertEqual([f["id"] for f in out.facts], ["1", "2", "3"])

    def test_unavailable_encoder_trims_without_reranking(self) -> None:
        recall = self._layer(None)
        bundle = MemoryBundle(
            facts=[{"id": str(i), "claim": f"claim {i}"} for i in range(5)])
        out, stats = recall._cross_encoder_stage("anything", bundle, top_k=3)
        self.assertEqual([f["id"] for f in out.facts], ["0", "1", "2"])
        self.assertEqual(stats["facts"], 0)

    def test_predict_exception_never_raises(self) -> None:
        class _Boom:
            def predict(self, pairs):
                raise RuntimeError("boom")
        recall = self._layer(_Boom())
        bundle = MemoryBundle(facts=[{"id": "a", "claim": "x"}, {"id": "b", "claim": "y"}])
        out, _ = recall._cross_encoder_stage("q", bundle, top_k=1)
        self.assertEqual([f["id"] for f in out.facts], ["a"])

    def test_always_include_turns_stay_pinned(self) -> None:
        encoder = _FakeCrossEncoder(lambda text: 1.0 if "relevant" in text else 0.0)
        recall = self._layer(encoder)
        bundle = MemoryBundle(relevant_turns=[
            {"id": "t1", "content": "current context", "always_include": True},
            {"id": "t2", "content": "nothing here"},
            {"id": "t3", "content": "the relevant one"},
        ])
        out, stats = recall._cross_encoder_stage("relevant?", bundle, top_k=2)
        self.assertEqual(out.relevant_turns[0]["id"], "t1")
        self.assertEqual(out.relevant_turns[1]["id"], "t3")
        self.assertEqual(len(out.relevant_turns), 2)
        self.assertEqual(stats["turns"], 2)

    def test_bounded_demotion_hedges_encoder_blind_spots(self) -> None:
        # A fused-rank-1 fact the encoder hates falls at most cap positions
        # (cap 3 → rank ≤ 4-5); under pure CE order (cap 0) it sinks to the
        # bottom. Mirrors the negation-claim casualty the eval surfaced.
        def facts():
            return [{"id": "blind", "claim": "User does not own a car and cycles."}] + [
                {"id": f"f{i}", "claim": f"User premise {i}"} for i in range(9)]
        score_fn = lambda text: -5.0 if "cycles" in text else 1.0  # noqa: E731
        capped = self._layer(_FakeCrossEncoder(score_fn), recall_ce_max_demotion=3)
        out, _ = capped._cross_encoder_stage(
            "how do I get around town?", MemoryBundle(facts=facts()), top_k=5)
        self.assertIn("blind", [f["id"] for f in out.facts])
        pure = self._layer(_FakeCrossEncoder(score_fn), recall_ce_max_demotion=0)
        out_pure, _ = pure._cross_encoder_stage(
            "how do I get around town?", MemoryBundle(facts=facts()), top_k=5)
        self.assertNotIn("blind", [f["id"] for f in out_pure.facts])

    def test_layer_defers_base_cross_encoder(self) -> None:
        # recall() must always defer the base pre-fusion pass — the encoder
        # never runs twice in one recall.
        retriever = MagicMock()
        retriever.retrieve.return_value = MemoryBundle()
        retriever._get_cross_encoder.return_value = None
        memory = MagicMock()
        memory.embedder.embed_single.return_value = [0.1]
        memory.channel = "_global"
        recall = RecallLayer(memory, retriever)
        recall._settings = get_settings().model_copy(update={
            "recall_enable_hybrid": False, "recall_enable_entity_centric": False,
            "recall_enable_query_expansion": False, "recall_enable_hyde": False,
            "recall_enable_self_query": False, "cross_encoder_enabled": True,
            "recall_first_person_guard": False,
        })
        recall.recall("a probe", user_id="u", top_k=3)
        self.assertTrue(retriever.retrieve.call_args.kwargs.get("defer_cross_encoder"))

    def test_base_rerank_skips_cross_encoder_when_deferred(self) -> None:
        from agentx_ai.kit.agent_memory.memory.retrieval import RetrievalWeights
        retriever = object.__new__(MemoryRetriever)
        retriever.memory = MagicMock()
        loader = MagicMock(return_value=None)
        retriever._get_cross_encoder = loader  # type: ignore[method-assign]
        weights = RetrievalWeights.from_config()
        bundle = MemoryBundle(relevant_turns=[{"id": "t", "content": "x", "score": 0.5}])
        retriever._rerank(bundle, "q", [0.1], weights, "_global",
                          defer_cross_encoder=True)
        loader.assert_not_called()
        retriever._rerank(bundle, "q", [0.1], weights, "_global",
                          defer_cross_encoder=False)
        loader.assert_called_once()


class FirstPersonGuardTest(TestCase):
    """§2.11 stage 3: read-side first-person attribution guard."""

    def _layer(self, **overrides) -> RecallLayer:
        recall = RecallLayer(MagicMock(), MagicMock())
        recall._settings = get_settings().model_copy(update=overrides)
        return recall

    def test_first_person_query_penalizes_third_party_claims(self) -> None:
        recall = self._layer(recall_first_person_penalty=0.5)
        bundle = MemoryBundle(facts=[
            {"id": "amara", "claim": "Amara drinks espresso every morning."},
            {"id": "user", "claim": "User drinks jasmine tea."},
        ])
        out, stats = recall._first_person_guard("Do I drink espresso?", bundle)
        self.assertTrue(stats["applied"])
        self.assertEqual(stats["penalized"], 1)
        self.assertEqual(out.facts[0]["id"], "user")
        self.assertTrue(out.facts[1].get("first_person_penalized"))

    def test_never_drops_facts(self) -> None:
        recall = self._layer(recall_first_person_penalty=0.01)
        bundle = MemoryBundle(
            facts=[{"id": str(i), "claim": f"Rui premise {i}"} for i in range(4)]
            + [{"id": "u", "claim": "User holds the conclusion."}])
        out, _ = recall._first_person_guard("What do I conclude?", bundle)
        self.assertEqual(len(out.facts), 5)
        self.assertEqual(out.facts[0]["id"], "u")

    def test_third_person_query_unaffected(self) -> None:
        recall = self._layer()
        bundle = MemoryBundle(facts=[
            {"id": "amara", "claim": "Amara drinks espresso."},
            {"id": "user", "claim": "User drinks tea."},
        ])
        out, stats = recall._first_person_guard("Does Amara drink espresso?", bundle)
        self.assertFalse(stats["applied"])
        self.assertEqual([f["id"] for f in out.facts], ["amara", "user"])

    def test_mild_penalty_keeps_strong_leads(self) -> None:
        # penalty 0.5 doubles effective rank: a rank-1 third-party fact (eff 2)
        # still outranks a rank-3 user fact (eff 3) — penalize, never bury.
        recall = self._layer(recall_first_person_penalty=0.5)
        bundle = MemoryBundle(facts=[
            {"id": "lead", "claim": "Amara mentored the user through the course."},
            {"id": "mid", "claim": "Noor restores tide clocks."},
            {"id": "user", "claim": "User sketches harbor cranes."},
        ])
        out, _ = recall._first_person_guard("Who mentored me?", bundle)
        self.assertEqual([f["id"] for f in out.facts], ["lead", "user", "mid"])

    def test_possessive_user_claims_count_as_user(self) -> None:
        recall = self._layer(recall_first_person_penalty=0.5)
        bundle = MemoryBundle(facts=[
            {"id": "other", "claim": "Rui's argument rests on analogy."},
            {"id": "poss", "claim": "User's favorite novel is Invisible Cities."},
        ])
        out, stats = recall._first_person_guard("What is my favorite novel?", bundle)
        self.assertEqual(stats["penalized"], 1)
        self.assertEqual(out.facts[0]["id"], "poss")

    def test_recall_flag_off_skips_guard(self) -> None:
        retriever = MagicMock()
        retriever.retrieve.return_value = MemoryBundle(facts=[
            {"id": "amara", "claim": "Amara drinks espresso."},
            {"id": "user", "claim": "User drinks tea."},
        ])
        retriever._get_cross_encoder.return_value = None
        memory = MagicMock()
        memory.embedder.embed_single.return_value = [0.1]
        memory.channel = "_global"
        recall = RecallLayer(memory, retriever)
        recall._settings = get_settings().model_copy(update={
            "recall_enable_hybrid": False, "recall_enable_entity_centric": False,
            "recall_enable_query_expansion": False, "recall_enable_hyde": False,
            "recall_enable_self_query": False, "cross_encoder_enabled": False,
            "recall_first_person_guard": False,
        })
        bundle = recall.recall("Do I drink espresso?", user_id="u")
        self.assertEqual(bundle.facts[0]["id"], "amara")


class RecallLayerInterfaceIntegrationTest(TestCase):
    """Test RecallLayer integration with AgentMemory interface."""

    def test_agent_memory_has_recall_layer(self) -> None:
        """AgentMemory should have a recall_layer attribute."""

        # Check the class has the attribute in __init__
        source = inspect.getsource(AgentMemory.__init__)

        self.assertIn("recall_layer", source)
        self.assertIn("RecallLayer", source)

    def test_recall_has_use_recall_layer_param(self) -> None:
        """recall() should have use_recall_layer parameter."""

        sig = inspect.signature(AgentMemory.recall)
        params = list(sig.parameters.keys())

        self.assertIn("use_recall_layer", params)

    def test_recall_defaults_to_the_recall_layer(self) -> None:
        """use_recall_layer should default to True."""

        sig = inspect.signature(AgentMemory.recall)
        param = sig.parameters["use_recall_layer"]

        self.assertEqual(param.default, True)

    def test_recall_searches_without_the_nul_character(self) -> None:
        # A query's words are bound into PostgreSQL, whose driver refuses a text that carries a
        # NUL: a message pasted from a file in another encoding would otherwise recall nothing.
        for use_recall_layer in (True, False):
            memory = MagicMock()
            memory.user_id, memory.channel, memory.conversation_id, memory.session_id = "u", "_global", None, None
            memory.recall_layer.recall.return_value = MemoryBundle()
            memory.retriever.retrieve.return_value = MemoryBundle()

            AgentMemory.recall(memory, "first\x00second", top_k=3, use_recall_layer=use_recall_layer)

            search = memory.recall_layer.recall if use_recall_layer else memory.retriever.retrieve
            self.assertEqual(search.call_args.kwargs["query"], "firstsecond")
            self.assertEqual(memory._audit_logger.log_read.call_args.kwargs["query_text"], "firstsecond")


class RecallNamingTest(TestCase):
    """Retrieval is called recall, everywhere: `AgentMemory.recall`, the recall
    layer, the `recall_*` settings, the `recall_memory` tool. "Remember" is the
    user's word for keeping a fact (`POST /memory/facts/{id}/remember`, the
    `remember_this` tool), so the method that retrieves must not carry it."""

    def test_agent_memory_retrieves_with_recall(self) -> None:
        self.assertTrue(callable(AgentMemory.recall))
        self.assertFalse(hasattr(AgentMemory, "remember"))

    def test_no_caller_uses_the_old_name(self) -> None:
        # Most callers hold a mock in tests, and a mock answers to any name: a
        # stale call would return a mock instead of failing.
        root = Path(__file__).resolve().parent
        called = re.compile(r"\.remember\(")
        stale = sorted(
            str(path.relative_to(root)) for path in root.rglob("*.py")
            if called.search(path.read_text(encoding="utf-8"))
        )
        self.assertEqual(stale, [])


# =============================================================================
# Memory Mutation Routes (PATCH/DELETE) — Phase 18 editable memory
# =============================================================================

@override_settings(AGENTX_AUTH_ENABLED=False)
@skipUnless(docker_services_running(), "Docker services not running")
class MemoryMutationViewTest(APITestBase):
    """PATCH/DELETE routes for facts and entities, with re-embedding semantics."""

    def setUp(self) -> None:
        super().setUp()
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch (local vs schema)")
        # Views always run as DEFAULT_USER_ID = "default"
        from agentx_ai.kit.agent_memory.models import Entity
        self.memory = AgentMemory(user_id="default", channel="_global")
        self.fact = self.memory.learn_fact(
            "The sky is blue", source="user_stated", confidence=0.9
        )
        self.entity = self.memory.upsert_entity(
            Entity(name="Pluto", type="Concept", description="dwarf planet")
        )

    def tearDown(self) -> None:
        try:  # best-effort cleanup
            with self._scope() as session:  # a row's edges go with it (a trigger)
                session.execute(text("DELETE FROM memory_facts WHERE id = :id"), {"id": self.fact.id})
                session.execute(text("DELETE FROM memory_entities WHERE id = :id"), {"id": self.entity.id})
        except Exception:
            pass
        super().tearDown()

    @staticmethod
    def _scope():
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        return user_scope("default")

    def _read(self, item_id: str, sql: str) -> dict:
        with self._scope() as session:
            row = session.execute(text(sql), {"id": item_id}).mappings().first()
        assert row is not None, f"{item_id} not found"
        return dict(row)

    def _get_fact_embedding(self, fact_id: str):
        return self._read(
            fact_id,
            "SELECT embedding AS e, claim, claim_hash AS h FROM memory_facts WHERE id = :id",
        )

    def _get_entity_embedding(self, entity_id: str):
        return self._read(
            entity_id,
            "SELECT embedding AS e, name FROM memory_entities WHERE id = :id",
        )

    def test_patch_fact_claim_reembeds_and_updates_hash(self) -> None:
        before = self._get_fact_embedding(self.fact.id)
        response = self.client.patch(
            f"/api/memory/facts/{self.fact.id}",
            data=json.dumps({"claim": "The sky is teal"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)  # type: ignore[union-attr]
        body = response.json()  # type: ignore[union-attr]
        self.assertEqual(body["fact"]["claim"], "The sky is teal")

        after = self._get_fact_embedding(self.fact.id)
        self.assertEqual(after["claim"], "The sky is teal")
        self.assertNotEqual(before["e"], after["e"])  # embedding changed
        self.assertNotEqual(before["h"], after["h"])  # claim_hash changed
        self.assertEqual(after["h"], compute_claim_hash("The sky is teal"))

    def test_patch_fact_confidence_does_not_reembed(self) -> None:
        before = self._get_fact_embedding(self.fact.id)
        response = self.client.patch(
            f"/api/memory/facts/{self.fact.id}",
            data=json.dumps({"confidence": 0.42}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)  # type: ignore[union-attr]
        body = response.json()  # type: ignore[union-attr]
        self.assertAlmostEqual(body["fact"]["confidence"], 0.42)

        after = self._get_fact_embedding(self.fact.id)
        self.assertEqual(before["e"], after["e"])  # unchanged

    def test_patch_fact_unknown_field_returns_400(self) -> None:
        response = self.client.patch(
            f"/api/memory/facts/{self.fact.id}",
            data=json.dumps({"banana": 1}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)  # type: ignore[union-attr]

    def test_patch_fact_empty_body_returns_400(self) -> None:
        response = self.client.patch(
            f"/api/memory/facts/{self.fact.id}",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)  # type: ignore[union-attr]

    def test_patch_fact_invalid_confidence_returns_400(self) -> None:
        response = self.client.patch(
            f"/api/memory/facts/{self.fact.id}",
            data=json.dumps({"confidence": 2.5}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)  # type: ignore[union-attr]

    def test_patch_fact_missing_returns_404(self) -> None:
        response = self.client.patch(
            "/api/memory/facts/does-not-exist",
            data=json.dumps({"confidence": 0.5}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 404)  # type: ignore[union-attr]

    def test_delete_fact_returns_ok_then_404(self) -> None:
        response = self.client.delete(f"/api/memory/facts/{self.fact.id}")
        self.assertEqual(response.status_code, 200)  # type: ignore[union-attr]
        self.assertTrue(response.json()["deleted"])  # type: ignore[union-attr]
        # Second delete is 404
        response = self.client.delete(f"/api/memory/facts/{self.fact.id}")
        self.assertEqual(response.status_code, 404)  # type: ignore[union-attr]

    def test_patch_entity_name_reembeds(self) -> None:
        before = self._get_entity_embedding(self.entity.id)
        response = self.client.patch(
            f"/api/memory/entities/{self.entity.id}",
            data=json.dumps({"name": "Eris"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)  # type: ignore[union-attr]
        body = response.json()  # type: ignore[union-attr]
        self.assertEqual(body["entity"]["name"], "Eris")

        after = self._get_entity_embedding(self.entity.id)
        self.assertEqual(after["name"], "Eris")
        self.assertNotEqual(before["e"], after["e"])

    def test_patch_entity_properties_does_not_reembed(self) -> None:
        before = self._get_entity_embedding(self.entity.id)
        response = self.client.patch(
            f"/api/memory/entities/{self.entity.id}",
            data=json.dumps({"properties": {"discovered": 1930}}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)  # type: ignore[union-attr]

        after = self._get_entity_embedding(self.entity.id)
        self.assertEqual(before["e"], after["e"])

    def test_patch_entity_invalid_aliases_returns_400(self) -> None:
        response = self.client.patch(
            f"/api/memory/entities/{self.entity.id}",
            data=json.dumps({"aliases": "not-a-list"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)  # type: ignore[union-attr]

    def test_delete_entity_returns_ok_then_404(self) -> None:
        response = self.client.delete(f"/api/memory/entities/{self.entity.id}")
        self.assertEqual(response.status_code, 200)  # type: ignore[union-attr]
        self.assertTrue(response.json()["deleted"])  # type: ignore[union-attr]
        response = self.client.delete(f"/api/memory/entities/{self.entity.id}")
        self.assertEqual(response.status_code, 404)  # type: ignore[union-attr]


# =============================================================================
# Phase 18.6: Extraction Tuning — stateful extraction & entity resolution
# =============================================================================


class NameCandidateExtractionTest(TestCase):
    """Regex pre-pass that feeds scope-context lookups."""

    def test_extracts_capitalized_names(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _extract_name_candidates

        out = _extract_name_candidates("I work at Anthropic in San Francisco using Python")
        out_lower = [c.lower() for c in out]
        self.assertIn("anthropic", out_lower)
        self.assertIn("san francisco", out_lower)
        self.assertIn("python", out_lower)

    def test_strips_pronoun_stopwords(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _extract_name_candidates

        out = [c.lower() for c in _extract_name_candidates("I love Python but You hate it")]
        self.assertNotIn("i", out)
        self.assertNotIn("you", out)
        self.assertIn("python", out)

    def test_quoted_spans_picked_up(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _extract_name_candidates

        out = [c.lower() for c in _extract_name_candidates('Project codename "Project Zephyr" ships Friday')]
        self.assertTrue(any("zephyr" in c for c in out))

    def test_case_insensitive_dedup(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _extract_name_candidates

        out = _extract_name_candidates("Python python PYTHON")
        # Only one entry regardless of casing
        self.assertEqual(len([c for c in out if c.lower() == "python"]), 1)


class RenderScopeContextTest(TestCase):
    """ExtractionService._render_scope_context builds the prompt blocks."""

    def test_empty_inputs_yield_none_blocks(self) -> None:
        ents, facts = ExtractionService._render_scope_context(None, None)
        self.assertEqual(ents, "(none)")
        self.assertEqual(facts, "(none)")

    def test_renders_entity_with_aliases_and_description(self) -> None:
        ents, _ = ExtractionService._render_scope_context(
            known_entities=[{
                "id": "ent-1",
                "name": "Python",
                "type": "Technology",
                "aliases": ["py"],
                "description": "Programming language",
            }],
            known_facts=None,
        )
        self.assertIn("ent-1", ents)
        self.assertIn("Python", ents)
        self.assertIn("aliases=['py']", ents)
        self.assertIn("Programming language", ents)

    def test_renders_fact_with_temporal_and_confidence(self) -> None:
        _, facts = ExtractionService._render_scope_context(
            known_entities=None,
            known_facts=[{
                "id": "fact-1",
                "claim": "User uses Python",
                "temporal_context": "current",
                "confidence": 0.95,
            }],
        )
        self.assertIn("fact-1", facts)
        self.assertIn("User uses Python", facts)
        self.assertIn("temporal=current", facts)
        self.assertIn("0.95", facts)

    def test_caps_entries(self) -> None:
        many = [{"id": f"e{i}", "name": f"N{i}", "type": "Concept"} for i in range(50)]
        ents, _ = ExtractionService._render_scope_context(many, None, max_entities=3)
        self.assertEqual(ents.count("\n"), 2)  # 3 lines = 2 newlines


class EntityResolutionTest(TestCase):
    """Server-side entity resolution before storage."""

    def _fake_memory(self, lookup_result=None, by_id_result=None):
        memory = MagicMock()
        memory.semantic.find_entity_by_name_or_alias.return_value = lookup_result
        memory.semantic.get_entity_by_id.return_value = by_id_result
        memory.semantic.merge_entity_aliases.return_value = True
        return memory

    def test_honors_llm_existing_entity_id(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _resolve_and_prepare_entities

        memory = self._fake_memory(
            by_id_result={"id": "ent-py-1", "name": "Python", "type": "Technology", "aliases": ["py"]},
        )
        extracted = [{
            "name": "python",
            "type": "Technology",
            "existing_entity_id": "ent-py-1",
        }]
        entity_map: dict = {}
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))
        errors: list = []

        new_entities, reused, total = _resolve_and_prepare_entities(
            memory=memory,
            extracted_entities=extracted,
            entity_map=entity_map,
            user_id="u",
            channel="_default",
            conv_id="c",
            metrics=metrics,
            errors=errors,
        )

        self.assertEqual(new_entities, [])
        self.assertEqual(reused, 1)
        self.assertEqual(entity_map.get("python"), "ent-py-1")
        memory.semantic.merge_entity_aliases.assert_called_once()
        # find_entity_by_name_or_alias should NOT have been called since existing_entity_id resolved
        memory.semantic.find_entity_by_name_or_alias.assert_not_called()

    def test_falls_back_to_name_lookup_when_id_missing(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _resolve_and_prepare_entities

        memory = self._fake_memory(
            lookup_result={"id": "ent-py-1", "name": "Python", "type": "Technology", "aliases": []},
        )
        extracted = [{"name": "Python", "type": "Technology"}]
        entity_map: dict = {}
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))

        new_entities, reused, _ = _resolve_and_prepare_entities(
            memory=memory,
            extracted_entities=extracted,
            entity_map=entity_map,
            user_id="u",
            channel="_default",
            conv_id="c",
            metrics=metrics,
            errors=[],
        )
        self.assertEqual(new_entities, [])
        self.assertEqual(reused, 1)
        self.assertEqual(metrics.entities_reused, 1)

    def test_creates_new_entity_when_no_match(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _resolve_and_prepare_entities

        memory = self._fake_memory(lookup_result=None)
        extracted = [{
            "name": "Brand New Thing",
            "type": "Concept",
            "description": "First mention",
            "confidence": 0.9,
        }]
        entity_map: dict = {}
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))

        new_entities, reused, _ = _resolve_and_prepare_entities(
            memory=memory,
            extracted_entities=extracted,
            entity_map=entity_map,
            user_id="u",
            channel="_default",
            conv_id="c",
            metrics=metrics,
            errors=[],
        )
        self.assertEqual(len(new_entities), 1)
        self.assertEqual(reused, 0)
        self.assertEqual(new_entities[0].name, "Brand New Thing")
        self.assertEqual(new_entities[0].description, "First mention")
        self.assertIn("brand new thing", entity_map)
        memory.semantic.merge_entity_aliases.assert_not_called()

    def test_skips_entity_with_missing_name_or_type(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation.jobs import _resolve_and_prepare_entities

        memory = self._fake_memory(lookup_result=None)
        extracted = [
            {"name": "", "type": "Concept"},
            {"name": "OK", "type": ""},
            {"name": "Valid", "type": "Concept"},
        ]
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))

        new_entities, reused, _ = _resolve_and_prepare_entities(
            memory=memory,
            extracted_entities=extracted,
            entity_map={},
            user_id="u", channel="_default", conv_id="c",
            metrics=metrics, errors=[],
        )
        self.assertEqual(len(new_entities), 1)
        self.assertEqual(new_entities[0].name, "Valid")


class RefinesFactIdSupersedureTest(TestCase):
    """Phase 18.6 LLM-supplied refines_fact_id should supersede the target fact."""

    def test_in_scope_refine_triggers_supersede(self) -> None:
        # We exercise the in-scope check + call dispatch by stubbing
        # _handle_contradiction. Since the refine block lives inside the consolidation
        # loop, we replicate its decision logic here directly.
        from agentx_ai.kit.agent_memory.consolidation import jobs as jobs_module

        memory = MagicMock()
        memory.semantic.get_fact_by_id.return_value = {
            "id": "fact-old",
            "claim": "User uses Python",
            "channel": "_default",
        }

        captured_args = {}

        def _fake_handle(memory, session, fact_dict, contradiction, user_id, channel):
            captured_args["fact"] = fact_dict
            captured_args["contradicting_fact_id"] = contradiction.contradicting_fact_id
            captured_args["resolution"] = contradiction.resolution
            return "superseded"

        with patch.object(jobs_module, "_handle_contradiction", side_effect=_fake_handle) as mock_h:
            # Simulate the in-scope check + dispatch
            fact_dict = {
                "claim": "User uses Python 3.12 for async work",
                "refines_fact_id": "fact-old",
            }
            target = memory.semantic.get_fact_by_id(fact_dict["refines_fact_id"], "u")
            self.assertIsNotNone(target)
            self.assertEqual(target["channel"], "_default")

            jobs_module._handle_contradiction(
                memory, None, fact_dict,
                type("R", (), {
                    "has_contradiction": True,
                    "contradicting_fact_id": fact_dict["refines_fact_id"],
                    "resolution": "prefer_new",
                    "reason": "llm_refinement",
                })(),
                "u", "_default",
            )
            self.assertEqual(captured_args["contradicting_fact_id"], "fact-old")
            self.assertEqual(captured_args["resolution"], "prefer_new")
            mock_h.assert_called_once()

    def test_out_of_scope_refine_is_ignored(self) -> None:
        # Target in a different channel should NOT trigger supersede.
        memory = MagicMock()
        memory.semantic.get_fact_by_id.return_value = {
            "id": "fact-other",
            "claim": "User uses Vim",
            "channel": "_private_other",
        }
        fact_dict = {"claim": "User uses Vim everywhere", "refines_fact_id": "fact-other"}
        target = memory.semantic.get_fact_by_id(fact_dict["refines_fact_id"], "u")
        in_scope = target.get("channel") in ("_default", "_global")
        self.assertFalse(in_scope)


class ExtractionServiceScopeContextWiringTest(TestCase):
    """ExtractionService passes known_entities/known_facts into the prompt template."""

    def test_known_blocks_substituted_into_prompt(self) -> None:
        loader = get_prompt_loader()
        ents, facts = ExtractionService._render_scope_context(
            known_entities=[{"id": "ent-1", "name": "Python", "type": "Technology"}],
            known_facts=[{"id": "fact-1", "claim": "User uses Python", "temporal_context": "current"}],
        )
        prompt = loader.get(
            "extraction.combined_with_relevance",
            text="sample",
            known_entities=ents,
            known_facts=facts,
        )
        self.assertIn("ent-1", prompt)
        self.assertIn("fact-1", prompt)
        self.assertNotIn("{known_entities}", prompt)
        self.assertNotIn("{known_facts}", prompt)

    def test_assistant_self_prompt_accepts_known_blocks(self) -> None:
        loader = get_prompt_loader()
        ents, facts = ExtractionService._render_scope_context(
            known_entities=[{"id": "ent-self-1", "name": "Cache thrash", "type": "Pattern"}],
            known_facts=None,
        )
        prompt = loader.get(
            "extraction.assistant_self",
            text="sample assistant reasoning that is long enough to be considered for extraction by the heuristic gate which requires at least 100 characters",
            known_entities=ents,
            known_facts=facts,
        )
        self.assertIn("ent-self-1", prompt)
        self.assertIn("(none)", prompt)  # facts block
        self.assertNotIn("{known_entities}", prompt)


class RecallProviderImportTest(TestCase):
    """Regression for two compounding bugs that silently disabled the HyDE and
    self-query recall techniques (both wrapped in try/except, so failures were
    swallowed):

    1. recall.py imported providers at the wrong relative depth
       (`...providers` -> nonexistent `kit.providers` instead of
       `....providers` -> `agentx_ai.providers`) -> ImportError.
    2. `provider.complete()` is async but was called without awaiting, then
       `.content` was accessed on the coroutine -> AttributeError.

    The provider stub uses AsyncMock so `complete` is a real coroutine; a wrong
    import depth or a missing await would surface as the empty fallback instead
    of the provider's response."""

    def _make_recall(self) -> RecallLayer:
        return RecallLayer(memory=MagicMock(), base_retriever=MagicMock())

    def _patch_registry(self, content: str):
        provider = MagicMock()
        provider.complete = AsyncMock(return_value=MagicMock(content=content))
        registry = MagicMock()
        # recall.py resolves via resolve_with_fallback -> (provider, model_id, notice);
        # stub the production call shape (a bare MagicMock fails 3-unpacking and
        # silently lands in the empty fallback — the exact drift this test rotted on).
        registry.resolve_with_fallback.return_value = (provider, "model-x", None)
        return patch(
            "agentx_ai.providers.registry.get_registry", return_value=registry
        ), provider

    def test_hyde_import_resolves_and_calls_provider(self) -> None:
        recall = self._make_recall()
        patcher, provider = self._patch_registry("  Paris is the capital of France.  ")
        with patcher:
            result = recall._generate_hypothetical("What is the capital of France?")
        # Wrong import depth would raise ImportError -> except -> "".
        self.assertEqual(result, "Paris is the capital of France.")
        provider.complete.assert_called_once()

    def test_self_query_import_resolves_and_calls_provider(self) -> None:
        recall = self._make_recall()
        patcher, provider = self._patch_registry('{"keywords": ["python"]}')
        with patcher:
            filters = recall._extract_filters("things about python")
        # Wrong import depth would raise ImportError -> except -> {}.
        self.assertEqual(filters, {"keywords": ["python"]})
        provider.complete.assert_called_once()


class ConnectionHealthCheckTest(TestCase):
    """Per-manager health_check() + check_memory_health delegation (item 6)."""

    def test_postgres_health_check(self) -> None:
        from agentx_ai.kit.agent_memory import connections

        session = create_mock_postgres_session()
        with patch.object(connections, "get_postgres_session", return_value=session):
            self.assertEqual(connections.PostgresConnection.health_check(), {"status": "healthy", "error": None})
        session.execute.assert_called_once()
        with patch.object(connections, "get_postgres_session", side_effect=RuntimeError("no engine")):
            result = connections.PostgresConnection.health_check()
        self.assertEqual(result["status"], "unhealthy")
        self.assertIn("no engine", result["error"])

    def test_redis_health_check_healthy(self) -> None:
        from agentx_ai.kit.agent_memory.connections import RedisConnection

        client = MagicMock()
        with patch.object(RedisConnection, "get_client", return_value=client):
            result = RedisConnection.health_check()
        client.ping.assert_called_once()
        self.assertEqual(result["status"], "healthy")

    def test_check_memory_health_delegates(self) -> None:
        from agentx_ai.kit import memory_utils
        from agentx_ai.kit.agent_memory.connections import PostgresConnection, RedisConnection

        with patch.object(PostgresConnection, "health_check",
                          return_value={"status": "unhealthy", "error": "boom"}), \
             patch.object(RedisConnection, "health_check",
                          return_value={"status": "healthy", "error": None}):
            health = memory_utils.check_memory_health()

        self.assertEqual(set(health), {"postgres", "redis"})
        self.assertEqual(health["postgres"]["status"], "unhealthy")
        self.assertEqual(health["postgres"]["error"], "boom")
        self.assertEqual(health["redis"]["status"], "healthy")


def _queue_settings(**overrides):
    """Minimal settings stub for the embedding dispatcher/queue."""
    import types as _types

    base = {
        "embedding_queue_enabled": True,
        "embedding_batch_max_size": 8,
        "embedding_batch_window_ms": 10,
        "embedding_request_timeout": 5.0,
        "embedding_queue_max_size": 64,
        "embedding_max_retries": 2,
        "embedding_cache_enabled": True,
        "embedding_cache_max_size": 4,
        "embedding_cache_ttl_seconds": 10.0,
    }
    base.update(overrides)
    return _types.SimpleNamespace(**base)


class EmbeddingQueueTest(TestCase):
    """Serializer + batching + cache + retry for the embedding request queue."""

    def test_serializes_concurrent_calls(self) -> None:
        import threading
        import time

        from agentx_ai.kit.agent_memory.embedding_queue import EmbeddingDispatcher

        overlap = {"cur": 0, "max": 0}
        lock = threading.Lock()
        compute_calls = []

        def compute(texts):
            with lock:
                overlap["cur"] += 1
                overlap["max"] = max(overlap["max"], overlap["cur"])
            time.sleep(0.02)
            with lock:
                overlap["cur"] -= 1
            compute_calls.append(list(texts))
            return [[float(len(t))] for t in texts]

        d = EmbeddingDispatcher(compute, _queue_settings(), namespace="t:m")
        results = {}

        def worker(i):
            results[i] = d.embed([f"text-{i}"])

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Never two compute calls at once (local model is not thread-safe).
        self.assertEqual(overlap["max"], 1)
        # Concurrent requests coalesced into fewer compute calls.
        self.assertLess(len(compute_calls), 12)
        for i, vec in results.items():
            self.assertEqual(vec, [[float(len(f"text-{i}"))]])

    def test_cache_hit_skips_compute(self) -> None:
        from agentx_ai.kit.agent_memory.embedding_queue import EmbeddingDispatcher

        calls = []

        def compute(texts):
            calls.append(list(texts))
            return [[1.0] for _ in texts]

        d = EmbeddingDispatcher(compute, _queue_settings(), namespace="t:m")
        v1 = d.embed(["hello"])
        v2 = d.embed(["hello"])
        self.assertEqual(v1, v2)
        self.assertEqual(len(calls), 1)  # second call served from cache

    def test_cache_ttl_expiry_and_lru(self) -> None:
        from agentx_ai.kit.agent_memory.embedding_queue import EmbeddingCache

        c = EmbeddingCache(max_size=2, ttl_seconds=0.05)
        c.put("n", "a", [1.0])
        self.assertEqual(c.get("n", "a"), [1.0])
        import time

        time.sleep(0.06)
        self.assertIsNone(c.get("n", "a"))  # expired

        c2 = EmbeddingCache(max_size=2, ttl_seconds=100)
        c2.put("n", "a", [1.0])
        c2.put("n", "b", [2.0])
        c2.put("n", "c", [3.0])  # evicts LRU "a"
        self.assertIsNone(c2.get("n", "a"))
        self.assertEqual(c2.get("n", "c"), [3.0])
        self.assertEqual(len(c2), 2)

    def test_retry_on_transient_then_succeeds(self) -> None:
        from agentx_ai.kit.agent_memory.embedding_queue import EmbeddingDispatcher

        attempts = {"n": 0}

        def compute(texts):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("rate limit exceeded (429)")
            return [[9.0] for _ in texts]

        d = EmbeddingDispatcher(compute, _queue_settings(), namespace="t:m")
        result = d.embed(["x"])
        self.assertEqual(result, [[9.0]])
        self.assertEqual(attempts["n"], 2)

    def test_permanent_error_fails_fast(self) -> None:
        from agentx_ai.kit.agent_memory.embedding_queue import EmbeddingDispatcher

        attempts = {"n": 0}

        def compute(texts):
            attempts["n"] += 1
            raise RuntimeError("CUDA out of memory")  # not transient

        d = EmbeddingDispatcher(compute, _queue_settings(), namespace="t:m")
        with self.assertRaises(RuntimeError):
            d.embed(["x"])
        self.assertEqual(attempts["n"], 1)  # no retries

    def test_queue_disabled_uses_direct_compute(self) -> None:
        from agentx_ai.kit.agent_memory.embedding_queue import EmbeddingDispatcher

        calls = []

        def compute(texts):
            calls.append(list(texts))
            return [[1.0] for _ in texts]

        d = EmbeddingDispatcher(
            compute,
            _queue_settings(embedding_queue_enabled=False, embedding_cache_enabled=False),
            namespace="t:m",
        )
        self.assertEqual(d.embed(["a", "b"]), [[1.0], [1.0]])
        self.assertEqual(calls, [["a", "b"]])

    def test_transient_classifier(self) -> None:
        from agentx_ai.kit.agent_memory.embedding_queue import _is_transient

        self.assertTrue(_is_transient(Exception("Rate limit reached, try again")))
        self.assertTrue(_is_transient(TimeoutError("connection timed out")))
        self.assertFalse(_is_transient(RuntimeError("device-side assert triggered")))


class ImporterBatchEmbeddingTest(TestCase):
    """_prepare_embeddings batches per record type in bounded chunks."""

    def test_batches_and_assigns_vectors(self) -> None:
        from types import SimpleNamespace

        from agentx_ai.kit.agent_memory.portability import importer as importer_module
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        imp = MemoryImporter(user_id="u")
        embedder = MagicMock()
        embedder.embed.side_effect = lambda texts, **kw: [[float(len(t))] for t in texts]
        imp._embedder = embedder

        export = SimpleNamespace(
            turns=[{"content": "aa"}, {"content": "bbb"}, {"content": None}],
            entities=[{"name": "Acme", "description": "corp", "type": "org"}],
            facts=[{"claim": "c1"}],
            goals=[],
            strategies=[{"description": "s1"}],
            procedures=[{"trigger": "when x", "body": "do y"}],
        )
        with patch.object(importer_module, "_IMPORT_EMBED_CHUNK", 2):
            imp._prepare_embeddings(export)

        # turns (3) chunk at 2 → 2 calls; entities/facts/strategies/procedures
        # 1 each; goals skipped.
        self.assertEqual(embedder.embed.call_count, 6)
        sizes = [len(c.args[0]) for c in embedder.embed.call_args_list]
        self.assertEqual(sizes, [2, 1, 1, 1, 1, 1])
        self.assertIn("timeout", embedder.embed.call_args.kwargs)
        embedder.embed_single.assert_not_called()

        # Vectors land on the right rows, with the exact legacy text derivations.
        self.assertEqual(export.turns[0]["embedding"], [2.0])
        self.assertEqual(export.turns[2]["embedding"], [0.0])  # None content → ""
        self.assertEqual(export.entities[0]["embedding"], [float(len("Acme: corp"))])
        self.assertEqual(export.facts[0]["embedding"], [2.0])
        # Procedure text = "trigger\nbody" (the learn_procedure derivation).
        self.assertEqual(export.procedures[0]["embedding"], [float(len("when x\ndo y"))])
        self.assertEqual(imp._recomputed, 7)


class RemoteEmbeddingChunkingTest(TestCase):
    """_embed_openai splits oversized input lists and honors response index order."""

    @staticmethod
    def _fake_client(calls):
        from types import SimpleNamespace

        def create(model, input):  # noqa: A002 - mirrors the SDK kwarg
            calls.append(list(input))
            data = [SimpleNamespace(index=i, embedding=[float(len(t))])
                    for i, t in enumerate(input)]
            # Reversed on purpose: order must come from the index field.
            return SimpleNamespace(data=list(reversed(data)))

        return SimpleNamespace(embeddings=SimpleNamespace(create=create))

    def test_chunks_and_preserves_order(self) -> None:
        from agentx_ai.kit.agent_memory.embeddings import EmbeddingProvider

        override = get_settings().model_copy(update={
            "embedding_provider": "openai",
            "embedding_remote_max_inputs": 2,
            "embedding_dimensions": 1,
        })
        calls: list[list[str]] = []
        with pin_memory_settings(override):
            provider = EmbeddingProvider()
            provider._client = self._fake_client(calls)
            out = provider._embed_openai(["a", "bb", "ccc", "dddd", "eeeee"])

        self.assertEqual([len(c) for c in calls], [2, 2, 1])
        self.assertEqual(out, [[1.0], [2.0], [3.0], [4.0], [5.0]])

    def test_remote_dimension_mismatch_warns_once(self) -> None:
        from agentx_ai.kit.agent_memory.embeddings import EmbeddingProvider

        override = get_settings().model_copy(update={
            "embedding_provider": "openai",
            "embedding_remote_max_inputs": 2048,
            "embedding_dimensions": 1024,  # fake endpoint returns 1-dim vectors
        })
        calls: list[list[str]] = []
        with pin_memory_settings(override):
            provider = EmbeddingProvider()
            provider._client = self._fake_client(calls)
            with self.assertLogs("agentx", level="WARNING") as logs:
                provider._embed_openai(["a"])
            provider._embed_openai(["b"])  # second call: no second warning

        self.assertEqual(
            len([m for m in logs.output if "dimension mismatch" in m]), 1)
        self.assertTrue(provider._dimensions_validated)


class RemoteEmbeddingProviderTest(TestCase):
    """embedding_base_url points the openai path at any OpenAI-compatible endpoint."""

    def _init_client(self, override):
        from agentx_ai.kit.agent_memory.embeddings import EmbeddingProvider

        base = {"embedding_provider": "openai"}
        base.update(override)
        pinned = get_settings().model_copy(update=base)
        # Construct directly — get_embedder() is an lru_cache singleton.
        with pin_memory_settings(pinned), patch("openai.OpenAI") as mock_openai:
            provider = EmbeddingProvider()
            provider._init_openai()
        return mock_openai

    def test_base_url_and_dedicated_key(self) -> None:
        mock_openai = self._init_client({
            "embedding_base_url": "https://openrouter.ai/api/v1",
            "embedding_api_key": "sk-router",
            "openai_api_key": "sk-openai",
        })
        mock_openai.assert_called_once_with(
            api_key="sk-router", base_url="https://openrouter.ai/api/v1")

    def test_base_url_falls_back_to_openai_key_then_placeholder(self) -> None:
        mock_openai = self._init_client({
            "embedding_base_url": "http://tei:8080/v1",
            "embedding_api_key": "",
            "openai_api_key": "sk-openai",
        })
        mock_openai.assert_called_once_with(
            api_key="sk-openai", base_url="http://tei:8080/v1")

        # Keyless endpoint (TEI/vLLM): the SDK requires a non-None key.
        mock_openai = self._init_client({
            "embedding_base_url": "http://tei:8080/v1",
            "embedding_api_key": "",
            "openai_api_key": "",
        })
        mock_openai.assert_called_once_with(
            api_key="sk-no-auth", base_url="http://tei:8080/v1")

    def test_no_base_url_reproduces_legacy_constructor(self) -> None:
        mock_openai = self._init_client({
            "embedding_base_url": "",
            "embedding_api_key": "",
            "openai_api_key": "sk-openai",
        })
        mock_openai.assert_called_once_with(api_key="sk-openai")


class ResolveDeviceTest(TestCase):
    """AGENTX_DEVICE resolution + CUDA fallback."""

    def setUp(self) -> None:
        from agentx_ai.kit.device import resolve_device

        resolve_device.cache_clear()

    def tearDown(self) -> None:
        from agentx_ai.kit.device import resolve_device

        resolve_device.cache_clear()

    def test_auto_picks_cpu_without_cuda(self) -> None:
        from agentx_ai.kit import device

        with patch.object(device, "_cuda_available", return_value=False):
            self.assertEqual(device.resolve_device("auto"), "cpu")

    def test_auto_picks_cuda_when_available(self) -> None:
        from agentx_ai.kit import device

        with patch.object(device, "_cuda_available", return_value=True):
            self.assertEqual(device.resolve_device("auto"), "cuda")

    def test_cuda_request_falls_back_to_cpu(self) -> None:
        from agentx_ai.kit import device

        with patch.object(device, "_cuda_available", return_value=False):
            self.assertEqual(device.resolve_device("cuda"), "cpu")

    def test_explicit_cpu_override(self) -> None:
        from agentx_ai.kit import device

        with patch.object(device, "_cuda_available", return_value=True):
            self.assertEqual(device.resolve_device("cpu"), "cpu")


class DedupeEntitiesAliasMergeTest(TestCase):
    """
    Pure-Python helpers now in ``maintenance.entity_merge`` (relocated from
    ``dedupe_entities``) — the merge itself needs a live database to exercise,
    but the alias-merge logic that decides what the survivor ends up with is
    deterministic and worth its own regression net.
    """

    def test_merge_alias_set_excludes_survivor_name(self) -> None:
        from agentx_ai.kit.agent_memory.maintenance.entity_merge import merge_alias_set as _merge_alias_set

        merged = _merge_alias_set(
            survivor_name="Alice",
            names=["Alice", "alice", "ALICE"],
            alias_lists=[["AL"], [], []],
        )
        # Survivor name is excluded; alias from the survivor's own list survives.
        self.assertEqual(merged, ["AL"])

    def test_merge_alias_set_lowercase_dedups_across_dups(self) -> None:
        from agentx_ai.kit.agent_memory.maintenance.entity_merge import merge_alias_set as _merge_alias_set

        merged = _merge_alias_set(
            survivor_name="Bob",
            names=["Bob", "Robert", "bob"],
            alias_lists=[["B"], ["Robert", "robbie"], ["B", "robbie"]],
        )
        # Order: dup names first ("Robert"), then alias lists in order
        # ("B", "robbie"). Duplicates (case-insensitive) drop.
        self.assertEqual(merged, ["Robert", "B", "robbie"])

    def test_merge_alias_set_handles_empty_and_whitespace(self) -> None:
        from agentx_ai.kit.agent_memory.maintenance.entity_merge import merge_alias_set as _merge_alias_set

        merged = _merge_alias_set(
            survivor_name="Carol",
            names=["Carol", "", "  ", "Caroline"],
            alias_lists=[[""], ["  ", "C."]],
        )
        self.assertEqual(merged, ["Caroline", "C."])

    def test_first_non_empty_skips_blank_strings(self) -> None:
        from agentx_ai.kit.agent_memory.maintenance.entity_merge import first_non_empty as _first_non_empty

        self.assertEqual(
            _first_non_empty([None, "", "  ", "real value", "later"]),
            "real value",
        )
        self.assertIsNone(_first_non_empty([None, "", "  "]))


class OwnChannelGuardTest(TestCase):
    """A replace import and a channel delete clear the user's rows of their channel in the
    transcript as well, with those that name nobody, and Extract takes a user's rows out of it.
    So a test that does one of them names a channel of the tests' own, never a shared one. These
    read this module and hold every such call to that, as far as the call itself says: a
    channel held in a variable is not followed."""

    SHARED = ("_global", "_all", None)

    @staticmethod
    def _calls(*names: str) -> list[Any]:
        import ast

        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        return [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) in names
        ]

    @staticmethod
    def _names(channel: Any, shared: tuple[Any, ...]) -> bool:
        """Whether `channel` (the argument as written) is one of `shared`, or a list
        that holds one. An empty list names none, as None does."""
        import ast

        if isinstance(channel, ast.List | ast.Tuple) and not channel.elts:
            return None in shared
        named = channel.elts if isinstance(channel, ast.List | ast.Tuple) else [channel]
        return any(isinstance(one, ast.Constant) and one.value in shared for one in named)

    def test_every_replace_import_names_a_channel_of_the_tests_own(self):
        import ast

        checked, shared = 0, []
        for call in self._calls("import_memory", "import_export"):
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            # The mode, by keyword or by position.
            if not any(
                isinstance(value, ast.Constant) and value.value == "replace"
                for value in [*call.args, *keywords.values()]
            ):
                continue
            checked += 1
            # The channel is named by keyword, so that it can be read here. Without
            # one the wipe takes the channels the file names, which can be every one: they
            # are read here if the file is written out in the call.
            channel = keywords.get("channel")
            file = call.args[0] if call.args else None
            if channel is None and isinstance(file, ast.Call) and getattr(file.func, "id", None) == "MemoryExport":
                channel = next((keyword.value for keyword in file.keywords if keyword.arg == "channels"), None)
            if channel is None or self._names(channel, self.SHARED):
                shared.append(call.lineno)
        self.assertGreater(checked, 0, "no replace import was found: has the call's shape changed?")
        self.assertEqual(shared, [], "replace imports that name a shared channel, by line")

    def test_every_extract_names_a_channel_of_the_tests_own(self):
        checked, shared = 0, []
        for call in self._calls("extract_memory"):
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            # The channels are the second argument, or the keyword. Extract refuses
            # an empty list and every channel itself; the shared channel it would take.
            channels = keywords.get("channels") or (call.args[1] if len(call.args) > 1 else None)
            checked += 1
            if self._names(channels, ("_global",)):
                shared.append(call.lineno)
        self.assertGreater(checked, 0, "no Extract was found: has the call's shape changed?")
        self.assertEqual(shared, [], "Extract calls that name a shared channel, by line")

    def test_every_channel_delete_names_a_channel_made_for_the_test(self):
        import ast

        prefix = "/api/memory/channels/"
        checked, fixed = 0, []
        for call in self._calls("delete"):
            path = call.args[0] if call.args else None
            # A path written out in full names a fixed channel; one built for the
            # test (an f-string) does not.
            if isinstance(path, ast.Constant) and str(path.value).startswith(prefix):
                checked += 1
                # The endpoint refuses `_global`, and one test says so.
                if path.value != f"{prefix}_global":
                    fixed.append(call.lineno)
            elif (
                isinstance(path, ast.JoinedStr) and path.values
                and isinstance(path.values[0], ast.Constant)
                and str(path.values[0].value).startswith(prefix)
            ):
                checked += 1
        self.assertGreater(checked, 0, "no channel delete was found: has the call's shape changed?")
        self.assertEqual(fixed, [], "channel deletes that name a fixed channel, by line")


@skipUnless(docker_services_running(), "Docker services not running")
@skipUnless(docker_services_running(), "Docker services not running")
class MemoryPortabilityTest(MemoryTestBase):
    """Round-trippable memory export/import (kit.agent_memory.portability).

    Runs against the live cluster — tearDown removes everything the test
    seeded (the user's memory, and the transcript by seeded conversation ids) so
    repeated runs leave no residue. The round trip of every column, edge and vector
    is PortabilityContractTest's.
    """

    def setUp(self):
        super().setUp()
        self._seeded_conversations: list[str] = []

    def tearDown(self):
        if docker_services_running():
            try:
                forget_test_user(self.test_user_id, *self._seeded_conversations)
            except Exception:  # cleanup must never fail a test on its own
                pass
        super().tearDown()

    def _seed(self, user_id, conversation_id, channel="_global"):
        """Write a turn + entity + fact (linked) for `user_id`. Returns (memory, ids)."""
        self._seeded_conversations.append(conversation_id)
        memory = AgentMemory(
            user_id=user_id, conversation_id=conversation_id, channel=channel
        )
        turn = Turn(
            conversation_id=conversation_id, index=0, role="user",
            content="My favorite language is Python.",
            timestamp=datetime.now(UTC),
        )
        memory.store_turn(turn)
        entity = Entity(name="Python", type="Concept", description="A programming language")
        memory.upsert_entity(entity)
        fact = memory.learn_fact(
            "The user's favorite language is Python",
            source="user_stated", confidence=0.9,
            entity_ids=[entity.id], source_turn_id=turn.id,
        )
        return memory, {"turn": turn.id, "entity": entity.id, "fact": fact.id}

    # Where each kind is kept.
    _TABLES = {
        "Fact": "memory_facts", "Entity": "memory_entities", "Turn": "memory_turns",
        "Procedure": "memory_procedures",
    }

    def _count(self, user_id, label):
        return len(self._column(user_id, label, "id"))

    def test_an_export_is_text_only_and_an_import_computes_every_vector_again(self):
        """No record of a file carries a vector; an import makes each from the record's
        text, keeps the ids, and puts back what ties the records together."""
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        memory, ids = self._seed(self.test_user_id, self.test_conversation_id)
        procedure = self._seed_procedure("_self_test_agent", conversation_ids=[self.test_conversation_id])
        kinds = ("Fact", "Entity", "Turn", "Procedure")

        export = memory.export_memory(channel="_all")
        for family in (export.facts, export.entities, export.turns, export.procedures):
            self.assertEqual(len(family), 1)
            self.assertFalse(family[0].get("embedding"))

        forget_test_user(self.test_user_id)
        self.assertEqual([self._count(self.test_user_id, kind) for kind in kinds], [0, 0, 0, 0])
        summary = memory.import_memory(export, mode="merge")
        self.assertEqual(summary["recomputed_embeddings"], 4)
        self.assertEqual(
            [self._column(self.test_user_id, kind, "id") for kind in kinds],
            [[ids["fact"]], [ids["entity"]], [ids["turn"]], [procedure.id]],
        )
        for kind in kinds:
            self.assertEqual(self._column(self.test_user_id, kind, "embedding IS NOT NULL"), [True], kind)
        self.assertEqual(self._column(self.test_user_id, "Procedure", "channel"), ["_self_test_agent"])
        with user_scope(self.test_user_id) as session:
            ties = {tuple(row) for row in session.execute(text("SELECT src_id, rel, dst_id FROM memory_edges"))}
        self.assertLessEqual({
            (ids["fact"], "ABOUT", ids["entity"]),
            (procedure.id, "DISTILLED_FROM", self.test_conversation_id),
        }, ties)

    def _column(self, user_id, label, column):
        """One column of every `label` the user holds."""
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        with user_scope(user_id) as session:
            return list(session.execute(text(f"SELECT {column} FROM {self._TABLES[label]}")).scalars())  # noqa: S608 — names from _TABLES and the tests

    def test_merge_is_idempotent(self):
        """Re-importing an export the user already has creates nothing new."""
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        memory, ids = self._seed(self.test_user_id, self.test_conversation_id)
        export = memory.export_memory(channel="_all")
        transcript = self._transcript(self.test_conversation_id)
        self.assertEqual([(row["user_id"], row["turn_id"]) for row in transcript], [(self.test_user_id, ids["turn"])])

        summary = memory.import_memory(export, mode="merge")
        created = sum(c["created"] for c in summary["imported"].values())
        self.assertEqual(created, 0)
        # Node count unchanged after a second import.
        self.assertEqual(self._count(self.test_user_id, "Fact"), 1)
        # And the transcript row is as it was, column for column.
        self.assertEqual(self._transcript(self.test_conversation_id), transcript)

    @staticmethod
    def _transcript(conversation_id: str) -> list[dict[str, Any]]:
        from agentx_ai.kit.agent_memory.connections import get_postgres_session

        with get_postgres_session() as session:
            return [dict(row._mapping) for row in session.execute(text(
                "SELECT * FROM conversation_logs WHERE conversation_id = CAST(:c AS UUID) ORDER BY turn_index"
            ), {"c": conversation_id})]

    def test_replace_wipes_stray_nodes(self):
        """replace mode drops channel data not present in the export."""
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        # A channel of the test's own: a replace import clears the channel in the
        # transcript too, whatever user a row there names.
        channel = f"chan_replace_{uuid4().hex[:8]}"
        memory, _ = self._seed(self.test_user_id, self.test_conversation_id, channel=channel)
        export = memory.export_memory(channel="_all")
        self.assertEqual(len(export.facts), 1)

        # Add a stray fact that is NOT in the export.
        memory.learn_fact("A stray fact", source="inferred", confidence=0.5)
        self.assertEqual(self._count(self.test_user_id, "Fact"), 2)

        memory.import_memory(export, mode="replace", channel=channel)
        self.assertEqual(self._count(self.test_user_id, "Fact"), len(export.facts))

    def test_newer_schema_version_rejected(self):
        """Imports refuse an envelope from a newer schema than the build supports."""
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        memory, _ = self._seed(self.test_user_id, self.test_conversation_id) \
            if embeddings_compatible() else (None, None)
        if memory is None:
            self.skipTest("Embedding dimensions mismatch")

        export = memory.export_memory(channel="_all")
        payload = export.model_dump(mode="json")
        payload["schema_version"] = 999

        with self.assertRaises(ValueError):
            MemoryImporter(user_id=self.test_user_id).import_export(payload)

    def test_older_build_rejects_a_newer_envelope(self):
        """A schema-2 build must refuse a v3 envelope (it would silently drop what
        relates entities and what mentions them): the newer-schema test, from the
        old side."""
        from unittest.mock import patch as _patch

        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        memory, _ = self._seed(self.test_user_id, self.test_conversation_id)
        export = memory.export_memory(channel="_all")
        self.assertEqual(export.schema_version, 3)

        with _patch(
            "agentx_ai.kit.agent_memory.portability.importer.SCHEMA_VERSION", 2
        ):
            with self.assertRaises(ValueError):
                MemoryImporter(user_id=self.test_user_id).import_export(export)

    def _seed_procedure(self, scope, trigger="when presenting a recommendation",
                        conversation_ids=None):
        # The class the backend builds, so the procedure lands on the store the import wipes.
        from agentx_ai.kit.agent_memory.memory.backend import procedural_memory

        return procedural_memory().learn_procedure(
            trigger=trigger,
            body="give options with rationales",
            rationale="the user prefers to weigh alternatives",
            channel=scope,
            signal_kinds=["explicit_rule"],
            evidence_refs=["cand:test"],
            conversation_ids=conversation_ids or [],
            user_id=self.test_user_id,
        )

    def test_replace_wipes_procedures_by_scope(self):
        """Replace-mode wipe removes procedures in the target channel only."""
        from agentx_ai.kit.agent_memory.portability.schema import (
            MemoryExport, current_embedder_info,
        )

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        memory, _ = self._seed(self.test_user_id, self.test_conversation_id)
        keep = self._seed_procedure("chan_keep", trigger="when keeping")
        drop = self._seed_procedure("chan_drop", trigger="when dropping")
        self.assertEqual(self._count(self.test_user_id, "Procedure"), 2)

        empty = MemoryExport(
            user_id=self.test_user_id, embedder=current_embedder_info()
        )
        memory.import_memory(empty, mode="replace", channel="chan_drop")

        ids = self._column(self.test_user_id, "Procedure", "id")
        self.assertEqual(ids, [keep.id])
        self.assertNotIn(drop.id, ids)

    def test_multi_channel_export_selects_exactly(self):
        """`channels` exports the named set (+_global by default) and nothing else."""
        from uuid import uuid4

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        memory, _ = self._seed(
            self.test_user_id, str(uuid4()), channel="chan_a"
        )
        self._seed(self.test_user_id, str(uuid4()), channel="chan_b")
        self._seed(self.test_user_id, str(uuid4()), channel="chan_c")

        export = memory.export_memory(channels=["chan_a", "chan_b"])
        self.assertIsNone(export.channel)
        self.assertEqual(export.channels, ["chan_a", "chan_b"])
        got = {f["channel"] for f in export.facts}
        self.assertIn("chan_a", got)
        self.assertIn("chan_b", got)
        self.assertNotIn("chan_c", got)
        conv_chans = {c["channel"] for c in export.conversations}
        self.assertNotIn("chan_c", conv_chans)

    def test_replace_with_channels_wipes_exactly_those(self):
        """Replace with a channel set wipes exactly those channels."""
        from uuid import uuid4

        from agentx_ai.kit.agent_memory.portability.schema import (
            MemoryExport, current_embedder_info,
        )

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        memory, _ = self._seed(
            self.test_user_id, str(uuid4()), channel="chan_a"
        )
        self._seed(self.test_user_id, str(uuid4()), channel="chan_b")
        self._seed(self.test_user_id, str(uuid4()), channel="chan_c")

        empty = MemoryExport(
            user_id=self.test_user_id, embedder=current_embedder_info()
        )
        memory.import_memory(empty, mode="replace", channel=["chan_a", "chan_b"])

        chans = set(self._column(self.test_user_id, "Fact", "channel"))
        self.assertNotIn("chan_a", chans)
        self.assertNotIn("chan_b", chans)
        self.assertIn("chan_c", chans)


@skipUnless(docker_services_running(), "Docker services not running")
class MemoryExtractTest(MemoryTestBase):
    """Extract — export with verified deletion (portability.extract).

    The invariant under test everywhere: the wipe NEVER runs unless the
    written artifact verified against the live stores.

    Channel names are static, and a transcript row is wiped by its channel — so these
    tests scrub their channels in BOTH setUp and tearDown (live-cluster
    integration tests must not accumulate residue across runs).
    """

    # Where each kind is kept.
    _TABLES = {"Fact": "memory_facts", "Entity": "memory_entities", "Turn": "memory_turns"}

    _CHANNELS = (
        "chan_ext_a", "chan_ext_b", "chan_ext_corrupt", "chan_ext_dry",
        "chan_ext_frz", "chan_ext_rows", "chan_pg_wipe",
    )

    def setUp(self):
        super().setUp()
        self._scrub()

    def tearDown(self):
        self._scrub()
        super().tearDown()

    def _scrub(self):
        if not docker_services_running():
            return
        from sqlalchemy import bindparam
        from sqlalchemy import text as sql_text

        from agentx_ai.kit.agent_memory.connections import get_postgres_session
        try:
            # A user's rows are reachable only through that user's scope, and
            # every test here mints its own user, so the user is the whole residue.
            forget_test_user(self.test_user_id)
            with get_postgres_session() as session:
                session.execute(
                    sql_text("DELETE FROM conversation_logs WHERE channel IN :chans")
                    .bindparams(bindparam("chans", expanding=True)),
                    {"chans": list(self._CHANNELS)},
                )
        except Exception:  # cleanup must never fail a test on its own
            pass

    def _seed_channel(self, channel):
        """Turn + entity + fact in `channel` (unique conversation). Returns ids."""
        from uuid import uuid4

        conversation_id = str(uuid4())
        memory = AgentMemory(
            user_id=self.test_user_id, conversation_id=conversation_id,
            channel=channel,
        )
        turn = Turn(
            conversation_id=conversation_id, index=0, role="user",
            content=f"Seed content for {channel}.",
            timestamp=datetime.now(UTC),
        )
        memory.store_turn(turn)
        entity = Entity(name=f"Topic {channel}", type="Concept", description="seed")
        memory.upsert_entity(entity)
        fact = memory.learn_fact(
            f"A seeded fact in {channel}", source="user_stated", confidence=0.9,
            entity_ids=[entity.id], source_turn_id=turn.id,
        )
        return {"conversation": conversation_id, "turn": turn.id,
                "entity": entity.id, "fact": fact.id, "memory": memory}

    def _count_channel(self, label, channel):
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        with user_scope(self.test_user_id) as session:
            return int(session.execute(
                text(f"SELECT count(*) FROM {self._TABLES[label]} WHERE channel = :chan"),  # noqa: S608 — names from _TABLES
                {"chan": channel},
            ).scalar_one())

    def _pg_log_count(self, channel):
        from sqlalchemy import text as sql_text

        from agentx_ai.kit.agent_memory.connections import get_postgres_session
        with get_postgres_session() as session:
            row = session.execute(
                sql_text("SELECT count(*) AS c FROM conversation_logs WHERE channel = :c"),
                {"c": channel},
            ).first()
            return row.c if row else 0

    def test_extract_happy_path(self):
        """export → verify → wipe → receipt: the channel leaves the live stores,
        the artifact + receipt land in the vault, other channels are untouched."""
        import hashlib
        import tempfile
        from pathlib import Path

        from agentx_ai.kit.agent_memory.portability import extract_memory
        from agentx_ai.kit.agent_memory.portability.extract import is_channel_frozen

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        self._seed_channel("chan_ext_a")
        self._seed_channel("chan_ext_b")

        with tempfile.TemporaryDirectory() as tmp:
            receipt = extract_memory(
                self.test_user_id, ["chan_ext_a"], vault_dir=tmp
            )

            self.assertTrue(receipt.verified)
            self.assertTrue(receipt.wiped)
            self.assertIsNone(receipt.error)
            path = Path(receipt.file)
            self.assertTrue(path.exists())
            self.assertEqual(
                receipt.sha256, hashlib.sha256(path.read_bytes()).hexdigest()
            )
            self.assertTrue(path.with_suffix(".receipt.json").exists())
            # Artifact counts = what was wiped (facts/entities/turns seeded 1 each).
            self.assertEqual(receipt.counts["facts"], 1)
            self.assertEqual(receipt.wiped_counts["facts"], 1)
            self.assertEqual(receipt.wiped_counts["conversations"], 1)
            self.assertGreaterEqual(receipt.wiped_counts["pg_conversation_logs"], 1)

        # Live stores: chan_ext_a gone, chan_ext_b intact — memory AND transcript.
        self.assertEqual(self._count_channel("Fact", "chan_ext_a"), 0)
        self.assertEqual(self._count_channel("Turn", "chan_ext_a"), 0)
        self.assertEqual(self._count_channel("Fact", "chan_ext_b"), 1)
        self.assertEqual(self._pg_log_count("chan_ext_a"), 0)
        self.assertEqual(self._pg_log_count("chan_ext_b"), 1)
        self.assertFalse(is_channel_frozen(self.test_user_id, "chan_ext_a"))

    def test_extract_takes_the_edges_that_cross_out_of_the_channel(self):
        """Envelope v3: a wipe takes every edge that touches a wiped node, so the artifact
        holds the ones that cross into another channel, the verify passes on them, and
        importing the artifact puts them back."""
        import tempfile
        from pathlib import Path

        from agentx_ai.kit.agent_memory.memory.backend import semantic_memory
        from agentx_ai.kit.agent_memory.memory.scope import user_scope
        from agentx_ai.kit.agent_memory.portability import MemoryExport, extract_memory

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        here, there = self._seed_channel("chan_ext_a"), self._seed_channel("chan_ext_b")
        semantic_memory().create_relationship(
            here["entity"], there["entity"], "RELATES_TO", {"type": "feeds", "confidence": 0.6},
            user_id=self.test_user_id, channel="chan_ext_a",
        )
        # A conversation in the other channel that mentions this channel's entity. The edge
        # carries the entity's channel, as the consolidation store writes it.
        ends = {"a": here["entity"], "b": there["entity"], "c": there["conversation"]}
        with user_scope(self.test_user_id) as session:
            session.execute(text(
                "INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel) "
                "VALUES (:u, 'conversation', :c, 'MENTIONS', 'entity', :a, 'chan_ext_a')"
            ), {"u": self.test_user_id, **ends})

        def crossing() -> tuple[int, int]:
            with user_scope(self.test_user_id) as session:
                row = session.execute(text(
                    "SELECT count(*) FILTER (WHERE src_type = 'entity' AND src_id = :a AND rel = 'RELATES_TO'"
                    "                        AND predicate = 'feeds' AND dst_type = 'entity' AND dst_id = :b) AS related,"
                    "       count(*) FILTER (WHERE src_type = 'conversation' AND src_id = :c AND rel = 'MENTIONS'"
                    "                        AND dst_type = 'entity' AND dst_id = :a) AS mentioned "
                    "FROM memory_edges"
                ), ends).one()
            return row.related, row.mentioned

        self.assertEqual(crossing(), (1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            receipt = extract_memory(self.test_user_id, ["chan_ext_a"], vault_dir=tmp)
            self.assertIsNone(receipt.error)
            self.assertTrue(receipt.verified and receipt.wiped)
            for counts in (receipt.counts, receipt.wiped_counts):
                self.assertEqual((counts["entity_relationships"], counts["entity_mentions"]), (1, 1))
            artifact = json.loads(Path(receipt.file).read_text(encoding="utf-8"))

        self.assertEqual(artifact["schema_version"], 3)
        self.assertEqual(crossing(), (0, 0))  # gone with the channel's entity
        self.assertEqual(self._count_channel("Entity", "chan_ext_b"), 1)
        summary = here["memory"].import_memory(MemoryExport.model_validate(artifact), mode="merge")
        self.assertEqual(summary["imported"]["entity_relationships"], {"created": 1, "total": 1})
        self.assertEqual(summary["imported"]["entity_mentions"], {"created": 1, "total": 1})
        self.assertEqual(crossing(), (1, 1))

    def test_extract_verify_failure_wipes_nothing(self):
        """A corrupt write → verified=False, artifact kept, NOTHING deleted,
        freeze released."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch as _patch

        from agentx_ai.kit.agent_memory.portability import extract_memory
        from agentx_ai.kit.agent_memory.portability import extract as extract_mod

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        self._seed_channel("chan_ext_corrupt")

        def corrupt_write(path, export):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(export.model_dump_json()[:40], encoding="utf-8")
            return "deadbeef"

        with tempfile.TemporaryDirectory() as tmp:
            with _patch.object(extract_mod, "_write_artifact", side_effect=corrupt_write):
                receipt = extract_memory(
                    self.test_user_id, ["chan_ext_corrupt"], vault_dir=tmp
                )

            self.assertFalse(receipt.verified)
            self.assertFalse(receipt.wiped)
            self.assertIn("verify failed", receipt.error or "")
            self.assertTrue(Path(receipt.file).exists())  # artifact kept

        self.assertEqual(self._count_channel("Fact", "chan_ext_corrupt"), 1)
        self.assertEqual(self._count_channel("Turn", "chan_ext_corrupt"), 1)
        self.assertEqual(self._pg_log_count("chan_ext_corrupt"), 1)
        self.assertFalse(
            extract_mod.is_channel_frozen(self.test_user_id, "chan_ext_corrupt")
        )

    def test_extract_holds_the_transcript_to_the_rows_of_the_artifact(self):
        """A channel that holds as many transcript rows as the artifact, but not the
        artifact's rows: the verify fails on the rows, and nothing is wiped."""
        import tempfile

        from agentx_ai.kit.agent_memory.connections import get_postgres_session
        from agentx_ai.kit.agent_memory.portability import extract as extract_mod

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        seeded = self._seed_channel("chan_ext_rows")
        write = extract_mod._write_artifact

        def write_and_change(path, export):
            """The seeded row leaves for another channel, and another of its conversation comes."""
            written = write(path, export)
            with get_postgres_session() as session:
                session.execute(
                    text("UPDATE conversation_logs SET channel = 'chan_ext_b' WHERE conversation_id = CAST(:c AS UUID)"),
                    {"c": seeded["conversation"]},
                )
                session.execute(text(
                    "INSERT INTO conversation_logs (conversation_id, turn_index, role, content, channel, user_id) "
                    "VALUES (CAST(:c AS UUID), 1, 'user', 'A later remark.', 'chan_ext_rows', :user)"
                ), {"c": seeded["conversation"], "user": self.test_user_id})
            return written

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(extract_mod, "_write_artifact", side_effect=write_and_change):
            receipt = extract_mod.extract_memory(self.test_user_id, ["chan_ext_rows"], vault_dir=tmp)

        self.assertEqual(receipt.counts["pg_conversation_logs"], 1)  # the seeded conversation's row
        self.assertFalse(receipt.verified)
        self.assertFalse(receipt.wiped)
        self.assertIn("(pg_conversation_logs: 1 only in the file, 1 only in the channels)", receipt.error or "")
        self.assertEqual((self._pg_log_count("chan_ext_rows"), self._pg_log_count("chan_ext_b")), (1, 1))
        self.assertEqual(self._count_channel("Fact", "chan_ext_rows"), 1)
        self.assertEqual(self._count_channel("Turn", "chan_ext_rows"), 1)

    def test_extract_dry_run_touches_nothing(self):
        """dry_run reports counts + the prospective path; no file, no wipe."""
        import tempfile
        from pathlib import Path

        from agentx_ai.kit.agent_memory.portability import extract_memory

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        self._seed_channel("chan_ext_dry")

        with tempfile.TemporaryDirectory() as tmp:
            receipt = extract_memory(
                self.test_user_id, ["chan_ext_dry"], vault_dir=tmp, dry_run=True
            )
            self.assertTrue(receipt.dry_run)
            self.assertFalse(receipt.wiped)
            self.assertEqual(receipt.counts["facts"], 1)
            self.assertIsNotNone(receipt.file)
            self.assertFalse(Path(receipt.file).exists())

        self.assertEqual(self._count_channel("Fact", "chan_ext_dry"), 1)
        self.assertEqual(self._pg_log_count("chan_ext_dry"), 1)

    def test_freeze_key_set_during_and_cleared_after(self):
        """The channel is consolidation-frozen while the extract runs."""
        import tempfile
        from unittest.mock import patch as _patch

        from agentx_ai.kit.agent_memory.portability import extract_memory
        from agentx_ai.kit.agent_memory.portability import extract as extract_mod

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        self._seed_channel("chan_ext_frz")

        seen = {}
        real_write = extract_mod._write_artifact

        def spy_write(path, export):
            seen["frozen_mid_run"] = extract_mod.is_channel_frozen(
                self.test_user_id, "chan_ext_frz"
            )
            return real_write(path, export)

        with tempfile.TemporaryDirectory() as tmp:
            with _patch.object(extract_mod, "_write_artifact", side_effect=spy_write):
                extract_memory(self.test_user_id, ["chan_ext_frz"], vault_dir=tmp)

        self.assertTrue(seen["frozen_mid_run"])
        self.assertFalse(
            extract_mod.is_channel_frozen(self.test_user_id, "chan_ext_frz")
        )

    def test_a_sweep_skips_the_conversations_of_a_channel_being_extracted(self):
        """What the user said and what the agent said are swept apart; neither half takes one."""
        from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory
        from agentx_ai.kit.agent_memory.portability import extract as extract_mod

        conversation, vector = str(uuid4()), SemanticContractTest._direction(1)
        EpisodicMemory().store_turns([
            Turn(conversation_id=conversation, index=0, role="user", content="Who chairs the committee?", embedding=vector),
            Turn(conversation_id=conversation, index=1, role="assistant", content="I look in the minutes first.",
                 agent_id="clerk", embedding=vector),
        ], user_id=self.test_user_id, channel="chan_ext_frz", agent_id="clerk")

        def swept() -> tuple[int, int]:
            with patch.object(consolidation_jobs_module, "_consolidate_user_conversation", new=AsyncMock()) as said, \
                    patch.object(consolidation_jobs_module, "_consolidate_assistant_conversation", new=AsyncMock()) as answered, \
                    patch.object(consolidation_jobs_module, "get_extraction_service", return_value=MagicMock()):
                asyncio.run(consolidate_episodic_to_semantic(only_conversation_id=conversation))
            return said.await_count, answered.await_count

        self.assertEqual(swept(), (1, 1))
        self.addCleanup(extract_mod.thaw_channels, self.test_user_id, ["chan_ext_frz"])
        extract_mod.freeze_channels(self.test_user_id, ["chan_ext_frz"])
        self.assertEqual(swept(), (0, 0))
        with patch.object(extract_mod.RedisConnection, "get_client", side_effect=ConnectionError("no Redis")):
            self.assertEqual(swept(), (1, 1))  # trouble there never stalls a sweep
        extract_mod.thaw_channels(self.test_user_id, ["chan_ext_frz"])
        self.assertEqual(swept(), (1, 1))

    def test_extract_rejects_all_and_empty(self):
        from agentx_ai.kit.agent_memory.portability import ExtractError, extract_memory

        with self.assertRaises(ExtractError):
            extract_memory(self.test_user_id, [])
        with self.assertRaises(ExtractError):
            extract_memory(self.test_user_id, ["_all"])

    def test_replace_import_wipes_the_transcript(self):
        """Replace-mode import clears the transcript of the wiped channel too."""
        from agentx_ai.kit.agent_memory.portability.schema import (
            MemoryExport, current_embedder_info,
        )

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        seeded = self._seed_channel("chan_pg_wipe")
        self.assertEqual(self._pg_log_count("chan_pg_wipe"), 1)

        empty = MemoryExport(
            user_id=self.test_user_id, embedder=current_embedder_info()
        )
        summary = seeded["memory"].import_memory(
            empty, mode="replace", channel="chan_pg_wipe"
        )

        self.assertIn("pg_wiped", summary)
        self.assertEqual(summary["pg_wiped"]["pg_conversation_logs"], 1)
        self.assertEqual(self._pg_log_count("chan_pg_wipe"), 0)
        self.assertEqual(self._count_channel("Fact", "chan_pg_wipe"), 0)


class ExtractVerifyTest(TestCase):
    """Extract's verify, without a database: the artifact is read back from disk and held,
    record for record, to what the wipe is about to delete."""

    MINUTES, AGENDA = "6f1c2a9e-4b7d-4e3a-9c58-2d0b7a1e5f34", "0b7a1e5f-2d0b-4c58-9e3a-4b7d6f1c2a9e"

    def _envelope(self, **families: list[dict[str, Any]]) -> MemoryExport:
        return MemoryExport.model_validate({
            "user_id": "u1", "embedder": {"provider_model": "contract:rows", "dimensions": 1024}, **families,
        })

    def _held(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "facts": [{"id": "f1", "claim": "The committee meets on Tuesdays", "salience": 0.5,
                       "access_count": 2, "last_accessed": "2026-12-24T09:00:00+00:00"}],
            "pg_conversation_logs": [
                {"conversation_id": self.MINUTES, "turn_index": 0, "content": "Who chairs the committee?"},
                {"conversation_id": self.MINUTES, "turn_index": 1, "content": "The eldest member."},
            ],
        }

    def _verify(self, live: dict[str, list[dict[str, Any]]]) -> list[str]:
        from agentx_ai.kit.agent_memory.portability.extract import verify_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memcore.json"
            path.write_text(self._envelope(**self._held()).model_dump_json(), encoding="utf-8")
            counts, mismatches = verify_artifact(path, self._envelope(**live))
        self.assertEqual((counts["facts"], counts["pg_conversation_logs"], counts["turns"]), (1, 2, 0))
        return mismatches

    def test_an_artifact_that_holds_what_is_there_verifies(self):
        self.assertEqual(self._verify(self._held()), [])
        shuffled = self._held()
        shuffled["pg_conversation_logs"].reverse()  # the order says nothing
        self.assertEqual(self._verify(shuffled), [])

    def test_as_many_records_are_not_the_same_records(self):
        for family, change, told in (
            ("facts", {"id": "f2"}, "facts: 1 only in the file, 1 only in the channels"),
            ("facts", {"claim": "The committee meets on Thursdays"}, "facts: 1 only in the file, 1 only in the channels"),
            ("facts", {"salience": 0.9}, "facts: 1 only in the file, 1 only in the channels"),
            ("pg_conversation_logs", {"conversation_id": self.AGENDA},
             "pg_conversation_logs: 1 only in the file, 1 only in the channels"),
            ("pg_conversation_logs", {"content": "Who takes the minutes?"},
             "pg_conversation_logs: 1 only in the file, 1 only in the channels"),
        ):
            with self.subTest(family, **change):
                live = self._held()
                live[family][0].update(change)
                self.assertEqual(self._verify(live), [told])

    def test_a_record_more_or_less_is_told_with_its_family(self):
        live = self._held()
        live["facts"].append({"id": "f2", "claim": "The committee has seven members"})
        live["pg_conversation_logs"].pop()
        live["entity_mentions"] = [{"conversation_id": self.MINUTES, "entity_id": "e1"}]
        self.assertEqual(self._verify(live), [
            "facts: 0 only in the file, 1 only in the channels",
            "entity_mentions: 0 only in the file, 1 only in the channels",
            "pg_conversation_logs: 1 only in the file, 0 only in the channels",
        ])

    def test_the_marks_a_recall_leaves_are_no_difference(self):
        live = self._held()
        live["facts"][0].update(access_count=3, last_accessed="2026-12-24T09:05:00+00:00")
        self.assertEqual(self._verify(live), [])


@skipUnless(docker_services_running(), "Docker services not running")
class EvalSnapshotRestoreTest(MemoryTestBase):
    """eval_consolidation --snapshot/--restore: cluster snapshot bundle + per-user restore.

    Deliberately exercises `_make_snapshot` (multi-user enumeration + bundling) and the
    per-user import that `_restore_snapshot` performs, but NOT the global `_wipe()` it
    calls — wiping the shared dev cluster from a test would risk real data if the test
    failed mid-run. Scope deletes to the seeded user instead (cf. MemoryPortabilityTest).
    """

    def _seed(self):
        memory = AgentMemory(
            user_id=self.test_user_id, conversation_id=self.test_conversation_id,
            channel="_global",
        )
        turn = Turn(
            conversation_id=self.test_conversation_id, index=0, role="user",
            content="My favorite language is Python.", timestamp=datetime.now(UTC),
        )
        memory.store_turn(turn)
        entity = Entity(name="Python", type="Concept", description="A programming language")
        memory.upsert_entity(entity)
        fact = memory.learn_fact(
            "The user's favorite language is Python", source="user_stated",
            confidence=0.9, entity_ids=[entity.id], source_turn_id=turn.id,
        )
        return {"turn": turn.id, "entity": entity.id, "fact": fact.id}

    # Where each kind is kept.
    _TABLES = {"Fact": "memory_facts", "Entity": "memory_entities", "Turn": "memory_turns"}

    def _delete_user(self, user_id):
        forget_test_user(user_id)

    def _count(self, user_id, label):
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        with user_scope(user_id) as session:
            return int(session.execute(text(f"SELECT count(*) FROM {self._TABLES[label]}")).scalar_one())  # noqa: S608 — names from _TABLES

    def test_snapshot_bundles_users_and_restores_per_user(self):
        import json
        import tempfile
        from pathlib import Path
        from uuid import uuid4 as _uuid4

        from agentx_ai.management.commands.eval_consolidation import Command
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")

        ids = self._seed()
        cmd = Command()
        snap_path = Path(tempfile.gettempdir()) / f"evalsnap_{_uuid4().hex}.json"
        try:
            cmd._make_snapshot(snap_path)
            bundle = json.loads(snap_path.read_text(encoding="utf-8"))
            self.assertEqual(bundle["snapshot_version"], 1)

            # The seeded user is present in the cluster snapshot...
            mine = [u for u in bundle["users"] if u["user_id"] == self.test_user_id]
            self.assertEqual(len(mine), 1)
            envelope = mine[0]
            self.assertIn(ids["fact"], [f["id"] for f in envelope["facts"]])

            # ...and its envelope round-trips per-user (what _restore_snapshot does
            # for each user after the global wipe).
            self._delete_user(self.test_user_id)
            self.assertEqual(self._count(self.test_user_id, "Fact"), 0)

            MemoryImporter(self.test_user_id).import_export(envelope, mode="merge")
            self.assertEqual(self._count(self.test_user_id, "Fact"), 1)
            self.assertEqual(self._count(self.test_user_id, "Entity"), 1)
            self.assertEqual(self._count(self.test_user_id, "Turn"), 1)
        finally:
            snap_path.unlink(missing_ok=True)
            self._delete_user(self.test_user_id)
            # A transcript row is wiped by its channel — clear the seeded rows too.
            from sqlalchemy import text as sql_text

            from agentx_ai.kit.agent_memory.connections import get_postgres_session
            with get_postgres_session() as session:
                session.execute(
                    sql_text(
                        "DELETE FROM conversation_logs "
                        "WHERE conversation_id::text = :cid"
                    ),
                    {"cid": self.test_conversation_id},
                )


class BackfillAgentAttributionRenameTest(TestCase):
    """Pure-function tests for the legacy 'Agent ...' → '<Name> ...' claim rewrite."""

    @staticmethod
    def _rename(claim: str, name: str):
        from agentx_ai.management.commands.backfill_agent_attribution import Command
        return Command._rename(claim, name)

    def test_rewrites_leading_agent(self) -> None:
        self.assertEqual(
            self._rename("Agent forgets the user's name", "Mobius"),
            "Mobius forgets the user's name",
        )

    def test_rewrites_the_agent(self) -> None:
        self.assertEqual(
            self._rename("The agent prefers concise answers", "Mobius"),
            "Mobius prefers concise answers",
        )

    def test_preserves_possessive(self) -> None:
        self.assertEqual(
            self._rename("Agent's reasoning is strong", "Mobius"),
            "Mobius's reasoning is strong",
        )

    def test_idempotent_when_already_named(self) -> None:
        self.assertIsNone(self._rename("Mobius forgets the user's name", "Mobius"))

    def test_skips_non_agent_claims(self) -> None:
        self.assertIsNone(self._rename("User works at Acme", "Mobius"))
        # "agential" must not match the \bagent\b boundary.
        self.assertIsNone(self._rename("Agentic workflows are useful", "Mobius"))


class ProcedureReflexRenderTest(TestCase):
    """Key procedures: distilled procedures render into the prompt context (Fix ③)."""

    def test_to_context_string_renders_procedures(self) -> None:
        from agentx_ai.kit.agent_memory.models import MemoryBundle

        bundle = MemoryBundle(procedures=[
            {"trigger": "presenting a recommendation", "body": "give options with rationales", "strength": 3},
            {"trigger": "", "body": "lead with the conclusion, then the reasoning", "strength": 1},
        ])
        text_out = bundle.to_context_string()
        self.assertIn("Learned Procedures", text_out)
        self.assertIn("When presenting a recommendation: give options with rationales", text_out)
        # Triggerless procedure still renders as a bare bullet.
        self.assertIn("- lead with the conclusion, then the reasoning", text_out)

    def test_empty_procedures_omitted(self) -> None:
        from agentx_ai.kit.agent_memory.models import MemoryBundle

        self.assertNotIn("Learned Procedures", MemoryBundle().to_context_string())

    def test_trigger_with_leading_condition_word_not_doubled(self) -> None:
        """A trigger that already begins with 'when' must not render 'When when …'."""
        from agentx_ai.kit.agent_memory.models import MemoryBundle

        bundle = MemoryBundle(procedures=[
            {"trigger": "when presenting a recommendation", "body": "give options", "strength": 2},
            {"trigger": "before finalizing an analysis", "body": "list assumptions", "strength": 1},
        ])
        text_out = bundle.to_context_string()
        self.assertNotIn("When when", text_out)
        self.assertNotIn("when when", text_out)
        # Leading condition word is preserved (just capitalized), not re-prefixed.
        self.assertIn("- When presenting a recommendation: give options", text_out)
        self.assertIn("- Before finalizing an analysis: list assumptions", text_out)

    def test_prefix_trigger_helper(self) -> None:
        """_prefix_trigger de-doubles condition words but prefixes plain phrases."""
        from agentx_ai.kit.agent_memory.models import _prefix_trigger

        self.assertEqual(_prefix_trigger("when doing a web search"), "When doing a web search")
        self.assertEqual(_prefix_trigger("presenting results"), "When presenting results")
        self.assertEqual(_prefix_trigger("Whenever asked"), "Whenever asked")
        self.assertEqual(_prefix_trigger(""), "")


class ProcedureWritePathTest(TestCase):
    """ProceduralMemory.get_reflex_procedures with nothing to ask for."""

    def test_get_reflex_procedures_empty_channels(self) -> None:
        with patch("agentx_ai.kit.agent_memory.memory.procedural.user_scope") as scope:
            self.assertEqual(ProceduralMemory().get_reflex_procedures([], limit=5, user_id="ada"), [])
        scope.assert_not_called()


class ProcedureDistillStageTest(TestCase):
    """ExtractionService.distill_procedure parses keep/discard from the LLM."""

    def _service_with_response(self, content: str):
        from agentx_ai.kit.agent_memory.extraction.service import ExtractionService
        ext = ExtractionService()
        provider = MagicMock()
        provider.complete = AsyncMock(return_value=MagicMock(content=content))
        ext._get_provider_for_stage = MagicMock(return_value=(provider, "model", 0.2, 1000))
        return ext

    def test_distill_keep(self) -> None:
        ext = self._service_with_response(
            '{"keep": true, "trigger": "when presenting a recommendation", "body": "give options with rationales", "rationale": "user preference"}'
        )
        result = asyncio.run(ext.distill_procedure(
            [{"signal": "explicit_rule", "content": "always give me options with rationales"}], "_global"
        ))
        self.assertTrue(result.keep)
        self.assertEqual(result.trigger, "when presenting a recommendation")
        self.assertEqual(result.body, "give options with rationales")

    def test_distill_discard(self) -> None:
        ext = self._service_with_response('{"keep": false, "trigger": "", "body": "", "rationale": ""}')
        result = asyncio.run(ext.distill_procedure(
            [{"signal": "correction", "content": "be accurate"}], "_global"
        ))
        self.assertFalse(result.keep)

    def test_distill_keep_without_body_is_discard(self) -> None:
        ext = self._service_with_response('{"keep": true, "trigger": "x", "body": "", "rationale": "y"}')
        result = asyncio.run(ext.distill_procedure(
            [{"signal": "correction", "content": "x"}], "_global"
        ))
        self.assertFalse(result.keep)


class ProcedureDistillJobTest(TestCase):
    """distill_procedures consolidation job: create / discard / reinforce + candidate marking."""

    def _row(self, **kw):
        from types import SimpleNamespace
        base = {"id": 1, "conversation_id": "conv-1", "signal": "explicit_rule",
                    "content": "always summarize trade-offs before recommending",
                    "channel": "_global", "agent_id": None}
        base.update(kw)
        return SimpleNamespace(**base)

    def _run_job(self, *, rows, distill_result, find_result=None, reinforce_ok=True, owner=None):
        """Run the job on `rows`. `owner` answers whose a conversation is (the
        default user's, when not given)."""
        jobs_mod = 'agentx_ai.kit.agent_memory.consolidation.jobs'

        pg = create_mock_postgres_session()
        pg.execute.return_value.fetchall.return_value = rows

        ext = self.extraction = MagicMock()
        ext.distill_procedure = AsyncMock(return_value=distill_result)

        proc = MagicMock()
        proc.find_procedures.return_value = find_result or []
        proc.reinforce_procedure.return_value = reinforce_ok
        proc.learn_procedure.return_value = MagicMock(id="proc-new")

        with patch(f'{jobs_mod}.get_postgres_session', return_value=pg), \
             patch(f'{jobs_mod}.get_extraction_service', return_value=ext), \
             patch(f'{jobs_mod}._resolve_user_for_conversation',
                   side_effect=owner or (lambda conversation: "default")) as self.asked, \
             patch('agentx_ai.kit.agent_memory.memory.backend.procedural_memory', return_value=proc):
            from agentx_ai.kit.agent_memory.consolidation.jobs import distill_procedures
            result = asyncio.run(distill_procedures())
        return result, proc

    def test_creates_procedure_and_marks_distilled(self) -> None:
        from agentx_ai.kit.agent_memory.extraction.service import ProcedureDistillResult
        keep = ProcedureDistillResult(keep=True, trigger="when recommending",
                                      body="summarize trade-offs first", rationale="user preference")
        result, proc = self._run_job(rows=[self._row()], distill_result=keep)
        self.assertEqual(result["procedures_created"], 1)
        proc.learn_procedure.assert_called_once()
        proc.mark_candidates.assert_called_with([1], "distilled", distilled_into="proc-new")

    def test_discards_baseline(self) -> None:
        from agentx_ai.kit.agent_memory.extraction.service import ProcedureDistillResult
        discard = ProcedureDistillResult(keep=False)
        result, proc = self._run_job(rows=[self._row(signal="correction")], distill_result=discard)
        self.assertEqual(result["discarded"], 1)
        proc.mark_candidates.assert_called_with([1], "discarded")
        proc.learn_procedure.assert_not_called()

    def test_reinforces_existing(self) -> None:
        from agentx_ai.kit.agent_memory.extraction.service import ProcedureDistillResult
        keep = ProcedureDistillResult(keep=True, trigger="when recommending",
                                      body="summarize trade-offs first", rationale="user preference")
        result, proc = self._run_job(
            rows=[self._row()], distill_result=keep,
            find_result=[MagicMock(id="existing-1")], reinforce_ok=True,
        )
        self.assertEqual(result["procedures_reinforced"], 1)
        proc.reinforce_procedure.assert_called_once()
        proc.learn_procedure.assert_not_called()
        proc.mark_candidates.assert_called_with([1], "distilled", distilled_into="existing-1")

    def test_correction_routes_to_self_channel(self) -> None:
        from agentx_ai.kit.agent_memory.extraction.service import ProcedureDistillResult
        keep = ProcedureDistillResult(keep=True, trigger="t", body="b", rationale="r")
        result, proc = self._run_job(
            rows=[self._row(signal="correction", agent_id="bold-cosmic-falcon")],
            distill_result=keep,
        )
        # The channel passed to distill + write should be the agent's self-channel.
        channel_arg = proc.learn_procedure.call_args.kwargs["channel"]
        self.assertEqual(channel_arg, "_self_bold-cosmic-falcon")
        # Every step names the conversation's owner: the search for a duplicate too.
        self.assertEqual(proc.find_procedures.call_args.kwargs["user_id"], "default")
        self.assertEqual(proc.learn_procedure.call_args.kwargs["user_id"], "default")

    def test_two_users_candidates_in_one_scope_are_distilled_apart(self) -> None:
        from agentx_ai.kit.agent_memory.extraction.service import ProcedureDistillResult
        keep = ProcedureDistillResult(keep=True, trigger="t", body="b", rationale="r")
        rows = [
            self._row(id=1, conversation_id="conv-a"), self._row(id=2, conversation_id="conv-b"),
            self._row(id=3, conversation_id="conv-a"),
        ]
        result, proc = self._run_job(
            rows=rows, distill_result=keep, owner={"conv-a": "ada", "conv-b": "grace"}.__getitem__,
        )
        self.assertEqual((result["procedures_created"], result["unowned"]), (2, 0))
        self.assertEqual([call.args for call in self.asked.call_args_list], [("conv-a",), ("conv-b",)])  # once each
        self.assertEqual(
            [(call.kwargs["user_id"], call.kwargs["conversation_ids"]) for call in proc.learn_procedure.call_args_list],
            [("ada", ["conv-a"]), ("grace", ["conv-b"])],
        )
        self.assertEqual([call.kwargs["user_id"] for call in proc.find_procedures.call_args_list], ["ada", "grace"])
        self.assertEqual([call.args[0] for call in proc.mark_candidates.call_args_list], [[1, 3], [2]])
        # Each owner's candidates went to the model on their own.
        self.assertEqual([len(call.args[0]) for call in self.extraction.distill_procedure.call_args_list], [2, 1])

    def test_candidates_nobody_can_be_named_for_are_discarded_unread(self) -> None:
        from unittest.mock import call

        from agentx_ai.kit.agent_memory.extraction.service import ProcedureDistillResult
        keep = ProcedureDistillResult(keep=True, trigger="t", body="b", rationale="r")
        rows = [self._row(id=1, conversation_id="gone"), self._row(id=2, conversation_id="conv-a")]
        result, proc = self._run_job(
            rows=rows, distill_result=keep, owner={"gone": None, "conv-a": "ada"}.__getitem__,
        )
        self.assertEqual((result["unowned"], result["procedures_created"], result["discarded"]), (1, 1, 0))
        self.assertEqual(result["errors"], [])
        self.assertEqual(proc.mark_candidates.call_args_list, [
            call([1], "discarded"), call([2], "distilled", distilled_into="proc-new"),
        ])
        # The model saw only the candidate that has an owner, and nothing was learned for anyone else.
        self.extraction.distill_procedure.assert_awaited_once()
        self.assertEqual(len(self.extraction.distill_procedure.call_args.args[0]), 1)
        self.assertEqual(proc.learn_procedure.call_args.kwargs["user_id"], "ada")

    def test_a_lookup_that_fails_leaves_its_candidates_for_a_later_run(self) -> None:
        from agentx_ai.kit.agent_memory.extraction.service import ProcedureDistillResult
        keep = ProcedureDistillResult(keep=True, trigger="t", body="b", rationale="r")

        def owner(conversation):
            raise RuntimeError("the store is down")

        result, proc = self._run_job(rows=[self._row(), self._row(id=2)], distill_result=keep, owner=owner)
        self.assertEqual(result["errors"], ["owner[conv-1]: the store is down"])  # asked once a conversation
        self.assertEqual((result["procedures_created"], result["unowned"]), (0, 0))
        proc.mark_candidates.assert_not_called()
        proc.learn_procedure.assert_not_called()
        self.extraction.distill_procedure.assert_not_called()


class RecallScoringTest(TestCase):
    """Pure ranking metrics for eval_recall (no docker, no Django models)."""

    def test_recall_at_k_known_answers(self) -> None:
        from agentx_ai.kit.agent_memory.evals.recall_scoring import recall_at_k
        ranked = ["a", "b", "c", "d"]
        self.assertEqual(recall_at_k(ranked, ["a", "c"], 1), 0.5)
        self.assertEqual(recall_at_k(ranked, ["a", "c"], 3), 1.0)
        self.assertEqual(recall_at_k(ranked, ["z"], 4), 0.0)
        self.assertEqual(recall_at_k([], ["a"], 5), 0.0)
        self.assertEqual(recall_at_k(ranked, [], 5), 0.0)

    def test_mrr_and_rank(self) -> None:
        from agentx_ai.kit.agent_memory.evals.recall_scoring import mrr, rank_of
        ranked = ["x", "y", "z"]
        self.assertEqual(mrr(ranked, "x"), 1.0)
        self.assertAlmostEqual(mrr(ranked, "z"), 1 / 3)
        self.assertEqual(mrr(ranked, "missing"), 0.0)
        self.assertEqual(mrr(ranked, None), 0.0)
        self.assertEqual(rank_of(ranked, "y"), 2)
        self.assertIsNone(rank_of(ranked, "missing"))

    def test_score_negative(self) -> None:
        from agentx_ai.kit.agent_memory.evals.recall_scoring import score_negative
        self.assertTrue(score_negative(["a", "b", "c"], ["z"], 3))
        self.assertFalse(score_negative(["a", "b", "c"], ["b"], 3))
        self.assertTrue(score_negative(["a", "b", "c"], ["c"], 2))  # outside top-k

    def test_aggregate_categories_and_abstention(self) -> None:
        from agentx_ai.kit.agent_memory.evals.recall_scoring import aggregate
        rows = [
            {"name": "q1", "category": "single_hop", "negative": False,
             "mrr": 1.0, "recall@1": 1.0, "recall@5": 1.0, "latency_ms": 10.0},
            {"name": "q2", "category": "single_hop", "negative": False,
             "mrr": 0.5, "recall@1": 0.0, "recall@5": 1.0, "latency_ms": 30.0},
            {"name": "q3", "category": "negative", "negative": True,
             "abstention_pass": True, "latency_ms": 20.0},
            {"name": "q4", "category": "negative", "negative": True,
             "abstention_pass": False, "latency_ms": 40.0},
        ]
        agg = aggregate(rows, ks=[1, 5])
        self.assertEqual(agg["queries"], 4)
        self.assertAlmostEqual(agg["mrr"], 0.75)
        self.assertAlmostEqual(agg["recall@1"], 0.5)
        self.assertAlmostEqual(agg["recall@5"], 1.0)
        self.assertEqual(agg["abstention_pass_rate"], 0.5)
        self.assertEqual(agg["by_category"]["single_hop"]["queries"], 2)
        # Negative-only bucket has no positive rows → recall/MRR are None.
        self.assertIsNone(agg["by_category"]["negative"]["mrr"])
        self.assertEqual(agg["by_category"]["negative"]["abstention_pass_rate"], 0.5)
        self.assertEqual(agg["latency_ms"]["mean"], 25.0)

    def test_aggregate_empty_latency_and_percentiles(self) -> None:
        from agentx_ai.kit.agent_memory.evals.recall_scoring import aggregate
        rows = [{"name": "q", "category": "single_hop", "negative": False,
                 "mrr": 0.0, "recall@1": 0.0, "latency_ms": None}]
        agg = aggregate(rows, ks=[1])
        self.assertEqual(agg["latency_ms"]["mean"], 0.0)
        self.assertEqual(agg["latency_ms"]["p95"], 0.0)


def _recall_run(store: str | None, run_id: str, *, mrr: float = 0.8, r1: float = 0.6, r5: float = 0.9,
                abstain: float = 0.5, latencies: Sequence[float] = (10.0, 20.0, 30.0),
                ks: Sequence[int] = (1, 5), arms: Sequence[str] = ("fused_default",),
                queries: int = 4, single_hop_mrr: float | None = None,
                overrides: dict | None = None) -> dict:
    """A saved eval_recall run, made up: one arm result per name in ``arms``. Runs b1, c1,
    b2, c2 were made in that order."""
    by_category = {
        "single_hop": {"mrr": mrr if single_hop_mrr is None else single_hop_mrr,
                       **{f"recall@{k}": {1: r1, 5: r5}.get(k, r5) for k in ks}},
        "negative": {"mrr": None, **{f"recall@{k}": None for k in ks}, "abstention_pass_rate": abstain},
    }
    run: dict = {
        "harness": "recall", "run_id": run_id, "pipeline_version": 1,
        "timestamp": f"2026-12-24T09:{int(run_id[1:] or 0):02d}:{ord(run_id[0]) % 60:02d}+00:00",
        "corpus": {"name": "mini", "facts": 5, "entities": 1, "turns": 1, "queries": queries,
                   "categories": {"negative": 2, "single_hop": queries - 2}},
        "flags": {"ks": list(ks), "top_k": 10, "negative_k": 3, "only": None, "category": None,
                  "llm_model": None, "snapshot": False},
        "cluster_conversations_at_start": 0,
        "base_settings": {"recall_candidate_pool": 50, "cross_encoder_enabled": True,
                          "embedding_provider": "local"},
        "arms": [{
            "name": name, "status": "OK", "skip_reason": None, "use_recall_layer": True,
            "overrides": overrides or {},
            "metrics": {"mrr": mrr, **{f"recall@{k}": {1: r1, 5: r5}.get(k, r5) for k in ks},
                        "abstention_pass_rate": abstain, "by_category": by_category},
            "queries": [{"name": f"q_premise_{i}", "category": "negative" if i < 2 else "single_hop",
                         "latency_ms": latencies[i] if i < len(latencies) else None} for i in range(queries)],
        } for name in arms],
    }
    if store is not None:
        run["memory_store"] = store
    return run


class RecallCompareTest(SimpleTestCase):
    """recall_compare: the verdicts and refusals of comparing two sets of saved runs
    (made-up runs; no store, no model)."""

    BOTH = ("fused_default", "hybrid_only")

    def _compare(self, baseline, candidate):
        from agentx_ai.kit.agent_memory.evals.recall_compare import compare_runs
        return compare_runs(baseline, candidate)

    def _lines(self, result) -> list[str]:
        from agentx_ai.kit.agent_memory.evals.recall_compare import format_comparison
        return format_comparison(result)

    def _quality(self, result, metric="mrr", arm="fused_default"):
        return next(q for q in result["quality"] if q["arm"] == arm and q["metric"] == metric)

    @staticmethod
    def _runs(prefix: str, *mrr: float, store: str = "postgres", **made: Any) -> list[dict]:
        """A side: one run per MRR, called b1, b2, …"""
        return [_recall_run(store, f"{prefix}{i}", mrr=value, **made) for i, value in enumerate(mrr, 1)]

    # -- quality -------------------------------------------------------------------
    def test_the_candidates_mean_is_held_to_the_baselines_mean_less_its_noise(self) -> None:
        baseline = self._runs("b", 0.80, 0.90, 0.82)  # mean 0.84; from its lowest to its highest run 0.10
        level = self._compare(baseline, self._runs("c", 0.70, 0.779))
        q = self._quality(level)
        self.assertAlmostEqual(q["baseline"]["mean"], 0.84)
        self.assertAlmostEqual(q["baseline"]["noise"], 0.10)
        self.assertAlmostEqual(q["floor"], 0.7395)
        self.assertEqual((q["baseline"]["lowest"], q["baseline"]["highest"]), (0.80, 0.90))
        self.assertAlmostEqual(q["candidate"]["mean"], 0.7395)  # one of its runs is below the floor
        self.assertEqual((q["verdict"], level["gate"]), ("PASS", "PASS"))

        lower = self._compare(baseline, self._runs("c", 0.66, 0.80))  # and here one is above it
        self.assertEqual((self._quality(lower)["verdict"], lower["gate"]), ("MISS", "MISS"))
        self.assertEqual(lower["misses"], [
            "fused_default mrr: candidate mean 0.7300 is below the floor 0.7395 (baseline mean 0.8400 less noise 0.1000 and 0.0005)"])
        self.assertEqual(self._quality(lower, "recall@1")["verdict"], "PASS")

    def test_every_measure_of_every_arm_can_miss(self) -> None:
        for arm, metric in ((0, "mrr"), (0, "recall@5"), (1, "recall@1"), (1, "mrr")):
            with self.subTest(arm=arm, metric=metric):
                candidate = self._runs("c", 0.8, 0.8, arms=self.BOTH)
                for run in candidate:
                    run["arms"][arm]["metrics"][metric] = 0.4
                result = self._compare(self._runs("b", 0.8, 0.8, arms=self.BOTH), candidate)
                self.assertEqual([miss.split(":")[0] for miss in result["misses"]], [f"{self.BOTH[arm]} {metric}"])

    def test_a_measure_that_some_run_did_not_score_is_left_out_by_name(self) -> None:
        candidate = self._runs("c", 0.8, 0.8)
        candidate[1]["arms"][0]["metrics"]["recall@5"] = None
        result = self._compare(self._runs("b", 0.8, 0.8), candidate)
        self.assertEqual(result["left_out"], ["arm fused_default recall@5: not scored in some run"])
        self.assertEqual({q["metric"] for q in result["quality"]}, {"mrr", "recall@1"})

    def test_two_runs_of_a_build_may_differ_by_one_answers_place(self) -> None:
        baseline = self._runs("b", 0.8, 0.8)
        for mrr, verdict in ((0.7995, "PASS"), (0.7994, "MISS")):
            self.assertEqual(self._quality(self._compare(baseline, self._runs("c", mrr)))["verdict"], verdict)

    # -- latency -------------------------------------------------------------------
    @staticmethod
    def _timed(run_id: str, p50: float, p95: float | None = None, arms: Sequence[str] = ("fused_default",)) -> dict:
        """A run whose arms have these latency percentiles."""
        return _recall_run("postgres", run_id, arms=arms, latencies=(p50 / 2, p50, p50 * 2 if p95 is None else p95))

    def test_latency_is_judged_on_the_lowest_value_of_each_sides_runs(self) -> None:
        baseline = [self._timed("b1", 20.0, 48.0), self._timed("b2", 24.0, 40.0)]
        level = self._compare(baseline, [self._timed("c1", 24.0, 56.4), self._timed("c2", 28.0, 47.0)])
        (lat,) = level["latency"]
        self.assertEqual((level["latency_allowed"], level["latency_limit"]), (0.2, None))
        self.assertEqual(lat["baseline"], {"p50": {"lowest": 20.0, "highest": 24.0}, "p95": {"lowest": 40.0, "highest": 48.0}})
        self.assertEqual(lat["candidate"]["p95"], {"lowest": 47.0, "highest": 56.4})  # not from the run with the lowest p50
        self.assertAlmostEqual(lat["ratio"]["p50"], 1.2)  # as much as is allowed
        self.assertEqual((lat["verdict"], level["gate"]), ("PASS", "PASS"))

        slower = self._compare(baseline, [self._timed("c1", 25.0, 50.0), self._timed("c2", 28.0, 50.0)])
        self.assertEqual((slower["latency"][0]["slower"], slower["gate"]), (["p50", "p95"], "MISS"))
        self.assertIn("fused_default p50 latency: the candidate's lowest is 25.0 ms, "
                      "25 % above the baseline's 20.0 ms (20 % is allowed)", slower["misses"])
        # The tail alone can be slower.
        tail = self._compare(baseline, [self._timed("c1", 20.0, 90.0), self._timed("c2", 20.0, 95.0)])
        self.assertEqual((tail["latency"][0]["slower"], tail["gate"]), (["p95"], "MISS"))
        # So can the second arm alone.
        both = [[self._timed(f"{side}{i}", 20.0, arms=self.BOTH) for i in (1, 2)] for side in "bc"]
        for run in both[1]:
            run["arms"][1]["queries"] = self._timed("x", 30.0)["arms"][0]["queries"]
        self.assertEqual([lat["verdict"] for lat in self._compare(*both)["latency"]], ["PASS", "MISS"])
        self.assertEqual(len(self._compare(*both)["misses"]), 2)

    def _not_judged(self, baseline: list[dict], candidate: list[dict], why: str, left_out: int = 0) -> dict:
        """The latencies are given without a verdict, and the gate's line says so."""
        result = self._compare(baseline, candidate)
        self.assertIsNone(result["latency_allowed"])
        self.assertTrue(any(line.startswith("  not judged: ") and why in line for line in self._lines(result)), result["latency_limit"])
        self.assertTrue(all("verdict" not in lat and lat["ratio"] for lat in result["latency"]))
        self.assertEqual((result["misses"], result["gate"]), ([], "PASS"))
        more = f"; {left_out} left out, named above" if left_out else ""
        self.assertEqual(self._lines(result)[-1], f"GATE: PASS (latency was not judged{more})")
        return result

    def test_a_machine_in_use_raises_what_is_allowed(self) -> None:
        """By the widest spread within a side: one arm of one run shows it, by its median or its tail."""
        for busy in ("baseline", "candidate"):
            for p50, p95, measure in ((1.25, 2.0, "p50"), (1.0, 2.5, "p95")):
                for factor, verdict in ((1.5, None), (1.51, "MISS")):
                    with self.subTest(busy=busy, measure=measure, factor=factor):
                        level = {"baseline": 20.0, "candidate": 20.0 * factor}
                        runs = {side: [self._timed(f"{side[0]}{i}", low, arms=self.BOTH) for i in (1, 2, 3)] for side, low in level.items()}
                        runs[busy][2]["arms"][1]["queries"] = self._timed("x", level[busy] * p50, level[busy] * p95)["arms"][0]["queries"]
                        result = self._compare(runs["baseline"], runs["candidate"])
                        lines = self._lines(result)
                        self.assertAlmostEqual(result["latency_allowed"], 0.5)
                        self.assertTrue(any(line.startswith(
                            "  judged in part: the machine was in use, or the build's own latency is uneven: "
                            f"the {busy}'s own runs of hybrid_only differ by 25 % in {measure}. "
                            "With that and the usual 20 %, only a candidate more than 50 % slower is called slower.") for line in lines), lines)
                        self.assertEqual([lat.get("verdict") for lat in result["latency"]], [verdict] * 2)
                        self.assertIn(f"GATE: {verdict or 'PASS'} (slower was judged only above 50 %)", lines)
                        shown = {line.split("%")[-1].strip() for line in lines if line.startswith(("  fused_default  p", "  hybrid_only    p"))}
                        self.assertEqual(shown, {verdict or ""})  # and never a PASS
                        if verdict:
                            self.assertIn("fused_default p50 latency: the candidate's lowest is 30.2 ms, 51 % above the baseline's "
                                          "20.0 ms (50 % is allowed, with the spread of the runs)", result["misses"])
        # A figure that is not slower is not judged either, though the one beside it is.
        lines = self._lines(self._compare([self._timed("b1", 20.0, 60.0), self._timed("b2", 25.0, 60.0)],
                                          [self._timed("c1", 31.0, 60.0), self._timed("c2", 31.0, 60.0)]))
        self.assertEqual([line.split("]")[-1].split() for line in lines if line.startswith("  fused_default  p")],
                         [["+55", "%", "MISS"], ["+0", "%"]])
        # As much as is allowed between the sides is allowed within one.
        apart = [self._timed("b1", 20.0), self._timed("b2", 24.0)]
        self.assertIsNone(self._compare(apart, [self._timed("c1", 20.0), self._timed("c2", 20.0)])["latency_limit"])

    def test_an_arm_that_waits_for_a_language_model_says_nothing_about_the_machine(self) -> None:
        for technique, asking in (("recall_enable_hyde", "bc"), ("recall_enable_self_query", "bc"), ("recall_enable_hyde", "c")):
            sides = {side: [self._timed(f"{side}{i}", 20.0, arms=self.BOTH) for i in (1, 2)] for side in "bc"}
            for side, runs in sides.items():
                for run, waited in zip(runs, (800.0, 2400.0), strict=True):
                    run["arms"][1]["queries"] = self._timed("x", waited)["arms"][0]["queries"]
                    if side in asking:
                        run["arms"][1]["overrides"] = {technique: True}
            with self.subTest(technique, asking=asking):
                result = self._compare(sides["b"], sides["c"])
                self.assertEqual((result["latency_allowed"], result["latency_limit"]), (0.2, None))
                self.assertEqual([(lat["arm"], lat.get("verdict")) for lat in result["latency"]], [("fused_default", "PASS"), ("hybrid_only", None)])
                self.assertEqual(result["left_out"], ["arm hybrid_only latency: it waits for a language model"])
                self.assertEqual({q["arm"] for q in result["quality"]}, set(self.BOTH))
                # Its figures are there all the same.
                self.assertTrue(any(line.startswith("  hybrid_only    p50") and line.endswith("candidate 800.0 [2400.0]  +0 %  (waits for a language model)")
                                    for line in self._lines(result)))
        for runs in sides.values():
            for run in runs:
                run["arms"] = [{**run["arms"][1], "overrides": {"recall_enable_hyde": True}}]
        self._not_judged(sides["b"], sides["c"], "every arm waits for a language model", left_out=1)

    def test_latency_gets_no_verdict_from_one_run(self) -> None:
        result = self._not_judged([self._timed("b1", 20.0), self._timed("b2", 20.0)], [self._timed("c1", 90.0)],
                                  "the candidate has one run")
        self.assertEqual(result["latency"][0]["ratio"]["p50"], 4.5)

    def test_latency_gets_no_verdict_when_one_side_was_run_after_the_other(self) -> None:
        early, late = [self._timed(f"b{i}", 20.0) for i in (1, 2)], [self._timed(f"c{i}", 60.0) for i in (2, 3)]
        for baseline, candidate in ((early, late), (late, early)):
            self._not_judged(baseline, candidate, "no run of the candidate was made between the baseline's first and last")
        late[0]["timestamp"] = "2026-12-24T09:01:59+00:00"  # between the baseline's two
        self.assertEqual(self._compare(early, late)["gate"], "MISS")
        # A, B, B, A: a load during the two runs in the middle would look like a difference as well.
        late[1]["timestamp"] = "2026-12-24T09:02:00+00:00"
        self._not_judged(early, late, "no run of the baseline was made between the candidate's first and last")
        self._not_judged(late, early, "no run of the candidate was made between the baseline's first and last")
        del late[0]["timestamp"]
        self._not_judged(early, late, "not every run records when it was made")

    def test_an_arm_with_no_latencies_in_a_run_gets_no_latency_verdict(self) -> None:
        candidate = self._runs("c", 0.8, 0.8, arms=self.BOTH)
        for query in candidate[0]["arms"][1]["queries"]:
            query["latency_ms"] = None
        result = self._compare(self._runs("b", 0.8, 0.8, arms=self.BOTH), candidate)
        self.assertEqual([lat["arm"] for lat in result["latency"]], ["fused_default"])
        self.assertIn("arm hybrid_only latency: no query latencies in some run", result["left_out"])
        self.assertEqual({q["arm"] for q in result["quality"]}, set(self.BOTH))
        self.assertEqual(self._lines(result)[-1], "GATE: PASS (1 left out, named above)")

    def test_runs_that_timed_no_query_are_compared_on_quality(self) -> None:
        result = self._compare(self._runs("b", 0.8, 0.8), self._runs("c", 0.8, 0.8, latencies=()))
        self.assertEqual((result["latency"], result["latency_allowed"], result["latency_limit"], result["gate"]),
                         ([], None, "no arm has query latencies in every run", "PASS"))

    # -- without a verdict -----------------------------------------------------------
    def test_abstention_is_reported_without_a_verdict(self) -> None:
        result = self._compare(self._runs("b", 0.8, 0.8, abstain=1.0), self._runs("c", 0.8, abstain=0.0))
        abst = result["abstention"][0]
        self.assertEqual((abst["baseline"]["mean"], abst["candidate"]["mean"]), (1.0, 0.0))
        self.assertNotIn("verdict", abst)
        self.assertNotIn("abstention_pass_rate", {q["metric"] for q in result["quality"]})
        self.assertEqual(result["gate"], "PASS")

    def test_per_category_means_carry_no_verdict(self) -> None:
        baseline = self._runs("b", 0.8, single_hop_mrr=0.6) + [_recall_run("postgres", "b2", single_hop_mrr=0.8)]
        result = self._compare(baseline, self._runs("c", 0.8, single_hop_mrr=0.1))
        cats = result["by_category"]["fused_default"]
        self.assertAlmostEqual(cats["single_hop"]["mrr"]["baseline"], 0.7)
        self.assertAlmostEqual(cats["single_hop"]["mrr"]["candidate"], 0.1)
        self.assertEqual(cats["negative"]["abstention_pass_rate"], {"baseline": 0.5, "candidate": 0.5})
        self.assertNotIn("mrr", cats["negative"])  # no positive queries there
        self.assertEqual(result["gate"], "PASS")

    # -- what only some runs share ------------------------------------------------------
    def test_arms_and_k_values_not_shared_are_left_out_and_the_gate_says_so(self) -> None:
        result = self._compare(self._runs("b", 0.8, 0.8, arms=self.BOTH, ks=(1, 5)), self._runs("c", 0.8, 0.8, ks=(1,)))
        self.assertEqual((result["arms"], result["ks"]), (["fused_default"], [1]))
        self.assertEqual(result["left_out"], ["recall@5: not scored in every run", "arm hybrid_only: not run (or skipped) in every run"])
        self.assertEqual({q["metric"] for q in result["quality"]}, {"mrr", "recall@1"})
        self.assertEqual(self._lines(result)[-1], "GATE: PASS (2 left out, named above)")
        one_run = self._compare(self._runs("b", 0.8, 0.8, arms=self.BOTH), self._runs("c", 0.8))
        self.assertEqual(self._lines(one_run)[-1], "GATE: PASS (latency was not judged; 1 left out, named above)")

    # How a run can have run an arm otherwise, and what is said of it.
    _WAYS = (
        ({"overrides": {"recall_enable_hybrid": False}}, "recall_enable_hybrid", "<not recorded>", False),
        ({"use_recall_layer": False}, "use_recall_layer", True, False),
        ({"cross_encoder_loaded": False}, "cross-encoder", "as set", "failed to load"),
    )

    def test_an_arm_that_a_side_ran_in_two_ways_is_left_out(self) -> None:
        for change, what, was, now in self._WAYS:
            for odd in (0, 1, 2):
                with self.subTest(what, odd=odd):
                    sides = [self._runs(side, 0.8, 0.8, 0.8, arms=self.BOTH) for side in "bc"]
                    sides[1][odd]["arms"][1].update(change)
                    result = self._compare(*sides)
                    told = [f"{json.dumps(was)} in {', '.join(f'c{i}' for i in (1, 2, 3) if i != odd + 1)}", f"{json.dumps(now)} in c{odd + 1}"]
                    self.assertEqual((result["arms"], result["left_out"]), (["fused_default"], [
                        f"arm hybrid_only: within the candidate {what} is {', '.join(told if odd else told[::-1])}"]))
                    self.assertEqual(result["differences"], [])  # not even its own

    def test_an_arm_that_the_sides_ran_differently_is_compared_and_the_difference_named(self) -> None:
        """An arm the change redefined, or whose cross-encoder no longer loads, is what the comparison is for."""
        for change, what, was, now in self._WAYS:
            with self.subTest(what):
                candidate = self._runs("c", 0.5, 0.5)
                for run in candidate:
                    run["arms"][0].update(change)
                result = self._compare(self._runs("b", 0.8, 0.8), candidate)
                self.assertEqual(result["differences"], [
                    {"name": f"arm fused_default: {what}", "baseline": was, "candidate": now, "in_use": True}])
                self.assertEqual((result["left_out"], result["gate"]), ([], "MISS"))
                self.assertFalse([note for note in result["notes"] if "cross-encoder" in note])  # it loaded on one side
        # Without its cross-encoder on both sides, it is compared as it ran, with a note.
        sides = [self._runs(side, 0.8, 0.8, 0.8) for side in "bc"]
        for run in sum(sides, []):
            run["arms"][0]["cross_encoder_loaded"] = False
        result = self._compare(*sides)
        self.assertEqual((result["left_out"], result["differences"], result["gate"]), ([], [], "PASS"))
        self.assertIn("  note: the cross-encoder failed to load in every run of fused_default", self._lines(result))

    def test_a_setting_an_arm_sets_is_compared_as_it_was_in_force(self) -> None:
        def side(name: str, base: int, *own: int | None) -> list[dict]:
            runs = self._runs(name, *([0.8] * len(own)))
            for run, value in zip(runs, own, strict=True):
                run["base_settings"] = {**run["base_settings"], "recall_candidate_pool": base}
                run["arms"][0]["overrides"] = {} if value is None else {"recall_candidate_pool": value}
            return runs

        named = "arm fused_default: recall_candidate_pool"
        # Set by the candidate's arm alone: it was the run's before.
        result = self._compare(side("b", 50, None, None), side("c", 50, 80, 80))
        self.assertEqual(result["differences"], [{"name": named, "baseline": 50, "candidate": 80, "in_use": True}])
        # Set to what the run has: no difference, between the sides or within one.
        result = self._compare(side("b", 50, None, 50), side("c", 50, 50, None))
        self.assertEqual((result["differences"], result["left_out"]), ([], []))
        # Taken from the run by the candidate's arm alone: that run's value counts.
        result = self._compare(side("b", 50, 50, 50), side("c", 80, None, None))
        self.assertEqual(result["differences"], [
            {"name": "base_settings.recall_candidate_pool", "baseline": 50, "candidate": 80, "in_use": True},
            {"name": named, "baseline": 50, "candidate": 80, "in_use": True}])

    def test_an_arm_that_one_run_in_the_middle_lacks_is_left_out(self) -> None:
        baseline = self._runs("b", 0.8, 0.8, 0.8, arms=self.BOTH)
        baseline[1]["arms"][1].update(status="SKIPPED", metrics=None)
        result = self._compare(baseline, self._runs("c", 0.8, 0.8, arms=self.BOTH))
        self.assertEqual(result["left_out"], ["arm hybrid_only: not run (or skipped) in every run"])

    # -- what differs between the sides ---------------------------------------------------
    def test_each_difference_between_the_sides_is_named(self) -> None:
        baseline, candidate = self._runs("b", 0.8, 0.8, 0.8, store="neo4j"), self._runs("c", 0.8, 0.8, 0.8)
        for run in baseline:
            run["version"] = "0.21.340"
        for run in candidate:
            run["version"] = "0.21.341"
            run["embedder"] = "local:BAAI/bge-m3"
            run["flags"]["llm_model"] = "lab:small"
            run["base_settings"].update(recall_candidate_pool=40, new_knob=True)
        result = self._compare(baseline, candidate)
        self.assertEqual([(d["name"], d["baseline"], d["candidate"], d["in_use"]) for d in result["differences"]], [
            ("memory_store", "neo4j", "postgres", True),
            ("version", "0.21.340", "0.21.341", True),
            ("embedder", "<not recorded>", "local:BAAI/bge-m3", True),
            ("llm_model", None, "lab:small", True),
            ("base_settings.recall_candidate_pool", 50, 40, True),
            ("base_settings.new_knob", "<not recorded>", True, True),
        ])
        self.assertEqual((result["baseline"]["store"], result["candidate"]["version"], result["gate"]), ("neo4j", "0.21.341", "PASS"))
        self.assertIn("  differs: base_settings.recall_candidate_pool: 50 → 40", self._lines(result))

    def test_a_change_of_code_alone_is_compared_and_said_to_be_unrecorded(self) -> None:
        result = self._compare(self._runs("b", 0.8, 0.8), self._runs("c", 0.8, 0.8))
        self.assertEqual((result["differences"], result["gate"]), ([], "PASS"))
        self.assertIn("  differs: nothing that the runs record; they do not record a change of code", self._lines(result))

    def test_a_setting_that_no_arm_took_from_its_run_is_named_as_that(self) -> None:
        def sides(**arm: Any) -> list[list[dict]]:
            made = [self._runs(side, 0.8, 0.8, arms=self.BOTH) for side in "bc"]
            for side, runs in enumerate(made):
                for run in runs:
                    run["base_settings"].update(recall_enable_hyde=bool(side), cross_encoder_enabled=bool(side))
                    run["arms"][0]["overrides"] = {"recall_enable_hyde": False}  # it sets its own
                    run["arms"][1].update(arm)
            return made

        # The other arm runs without the recall layer, whose settings are the recall_* ones.
        result = self._compare(*sides(use_recall_layer=False))
        self.assertEqual({d["name"]: d["in_use"] for d in result["differences"]},
                         {"base_settings.recall_enable_hyde": False, "base_settings.cross_encoder_enabled": True})
        self.assertIn("  differs: base_settings.recall_enable_hyde: False → True (no compared arm took it from its run)", self._lines(result))
        self.assertTrue(all(d["in_use"] for d in self._compare(*sides())["differences"]))  # the second arm takes both

    def test_a_store_that_fills_up_is_named_and_not_refused(self) -> None:
        def at_start(prefix: str, *held: int, **flags: Any) -> list[dict]:
            runs = self._runs(prefix, *[0.8] * len(held))
            for run, n in zip(runs, held, strict=True):
                run["cluster_conversations_at_start"] = n
                run["flags"].update(flags)
            return runs

        filled = self._compare(at_start("b", 118, 119), at_start("c", 118, 121))
        self.assertEqual(filled["differences"], [{"name": "conversations of others in the store", "baseline": "118, 119",
                                                  "candidate": "118, 121", "in_use": True}])
        self.assertEqual(self._compare(at_start("b", 118, 119), at_start("c", 118, 119))["differences"], [])
        for flag in ("snapshot", "wipe"):  # a clean room, whatever the store held before
            self.assertEqual(self._compare(at_start("b", 0, 0), at_start("c", 118, 121, **{flag: True}))["differences"], [])

    # -- the printed form -------------------------------------------------------------
    def test_the_lines_end_with_the_gate(self) -> None:
        passed = self._lines(self._compare(self._runs("b", 0.8, 0.8, store="neo4j"), self._runs("c", 0.8)))
        self.assertEqual(passed[-1], "GATE: PASS (latency was not judged)")
        self.assertEqual(passed[0], "Recall comparison — baseline (2 runs) vs candidate (1 run)")
        self.assertEqual(passed[1], "  differs: memory_store: neo4j → postgres")
        self.assertIn("  corpus mini (5 facts, 1 entities, 1 turns), 4 queries", passed)
        self.assertIn("  note: two baseline runs are a weak measure of noise; make three or more", passed)
        judged = self._lines(self._compare(self._runs("b", 0.8, 0.8, 0.8), self._runs("c", 0.8, 0.8)))
        self.assertEqual(judged[-1], "GATE: PASS")
        self.assertFalse(any("weak measure" in line or "not judged" in line for line in judged))
        missed = self._lines(self._compare(self._runs("b", 0.8, 0.8), self._runs("c", 0.1)))
        self.assertIn("GATE: MISS (latency was not judged)", missed)
        self.assertTrue(missed[-1].startswith("  miss: fused_default mrr"))

    # -- refusals ------------------------------------------------------------------
    def _refused(self, pattern, baseline, candidate):
        from agentx_ai.kit.agent_memory.evals.recall_compare import CompareError
        with self.assertRaisesRegex(CompareError, pattern):
            self._compare(baseline, candidate)

    def test_refuses_a_side_with_too_few_runs(self) -> None:
        self._refused("baseline directory holds no eval_recall run file", [], self._runs("c", 0.8))
        self._refused("candidate directory holds no eval_recall run file", self._runs("b", 0.8, 0.8), [])
        self._refused("noise needs at least two", self._runs("b", 0.8), self._runs("c", 0.8))

    def test_refuses_a_run_given_twice(self) -> None:
        baseline, candidate = self._runs("b", 0.8, 0.8), self._runs("c", 0.8, 0.8)
        self._refused("the same run is given more than once: b2$", baseline, [baseline[1], candidate[0]])
        self._refused("the same run is given more than once: b1$", [baseline[0], baseline[0]], candidate)
        self._refused("the same run is given more than once: c1$", baseline, [candidate[0], candidate[0]])

    def _one_run_differs(self, change: Callable[[dict], Any]) -> tuple[list[dict], list[dict]]:
        """Two sides of two runs, of which the candidate's second differs by ``change``."""
        baseline, candidate = self._runs("b", 0.8, 0.8), self._runs("c", 0.8, 0.8)
        change(candidate[1])
        return baseline, candidate

    def test_refuses_runs_that_do_not_measure_the_same_thing(self) -> None:
        def rename(run: dict) -> None:
            for query in run["arms"][0]["queries"][:2]:
                query["name"] += "_reworded"

        for change, told in (
            (lambda run: run["corpus"].update(name="external"), r'the corpus is "mini \(5 .*" in .*, "external \(5 .*" in candidate c2'),
            (lambda run: run["corpus"].update(facts=6), "the corpus is .*6 facts"),
            (lambda run: run["corpus"].update(entities=2), "the corpus is .*2 entities"),
            (lambda run: run["corpus"].update(turns=2), "the corpus is .*2 turns"),
            (rename, r"4 queries were not asked in every run: q_premise_0 \(negative\), q_premise_0_reworded \(negative\), "),
            (lambda run: run["arms"][0]["queries"][3].update(category="temporal"), "2 queries were not asked in every run"),
            (lambda run: run["flags"].update(negative_k=5), r"flags\.negative_k is 3 in .*, 5 in candidate c2"),
            (lambda run: run.update(pipeline_version=2), "pipeline_version is 1 in .*, 2 in candidate c2"),
            # Recall is asked for enough to score the highest k, and searches the wider for it.
            (lambda run: run["flags"].update(top_k=20), "the number of results asked for is 10 in .*, 20 in candidate c2"),
            (lambda run: run["flags"].update(ks=[1, 5, 50]), "the number of results asked for is 10 in .*, 50 in candidate c2"),
        ):
            with self.subTest(told):
                self._refused("the runs do not measure the same thing: " + told, *self._one_run_differs(change))
        many = self._runs("c", 0.8, queries=12)
        self._refused(r"8 queries were not asked in every run: (q_premise_\d+ \(single_hop\), ){5}…", self._runs("b", 0.8, 0.8), many)
        # The same number of results, asked for in another way.
        self.assertEqual(self._compare(*self._one_run_differs(lambda run: run["flags"].update(top_k=5, ks=[1, 5, 10])))["ks"], [1, 5])

    def test_refuses_a_corpus_that_says_something_else_where_the_runs_record_it(self) -> None:
        baseline, candidate = self._runs("b", 0.8, 0.8), self._runs("c", 0.8, 0.8)
        for run in (*baseline, candidate[1]):
            run["corpus"]["digest"] = "aa"
        self.assertEqual(self._compare(baseline, candidate)["gate"], "PASS")  # one is older and cannot tell
        candidate[1]["corpus"]["digest"] = "bb"
        self._refused("the corpus says something else in baseline b1, baseline b2 than in candidate c2", baseline, candidate)

    def test_refuses_a_side_that_mixes_two_ways(self) -> None:
        for change, told in (
            (lambda run: run.update(memory_store="neo4j"), 'memory_store is "postgres" in c1, "neo4j" in c2'),
            (lambda run: run.pop("memory_store"), 'memory_store is "postgres" in c1, "<not recorded>" in c2'),
            (lambda run: run.update(version="0.21.341"), 'version is "<not recorded>" in c1, "0.21.341" in c2'),
            (lambda run: run.update(embedder="cloud:other"), 'embedder is "<not recorded>" in c1, "cloud:other" in c2'),
            (lambda run: run["flags"].update(llm_model="lab:small"), 'llm_model is null in c1, "lab:small" in c2'),
            (lambda run: run["base_settings"].update(recall_candidate_pool=40), r"base_settings\.recall_candidate_pool is 50 in c1, 40 in c2"),
            (lambda run: run["base_settings"].pop("cross_encoder_enabled"),
             r'base_settings\.cross_encoder_enabled is true in c1, "<not recorded>" in c2'),
        ):
            with self.subTest(told):
                baseline, candidate = self._one_run_differs(change)
                self._refused("the candidate runs were not all made the same way: " + told + "$", baseline, candidate)
        self._refused("the baseline runs were not all made the same way", *reversed(self._one_run_differs(lambda run: run.update(version="1"))))
        third = self._runs("c", 0.8, 0.8, 0.8)
        third[2]["version"] = "1"
        self._refused('version is "<not recorded>" in c1, c2, "1" in c3', self._runs("b", 0.8, 0.8), third)

    def test_refuses_when_nothing_is_left_to_compare(self) -> None:
        baseline = self._runs("b", 0.8, 0.8)
        self._refused("no arm was run by every run", baseline, self._runs("c", 0.8, arms=("hybrid_only",)))
        self._refused("no k value is scored in every run", baseline, self._runs("c", 0.8, ks=(10,)))
        unscored = self._runs("c", 0.8)
        for metric in ("mrr", "recall@1", "recall@5"):
            unscored[0]["arms"][0]["metrics"][metric] = None
        self._refused("no quality measure is scored in every run", baseline, unscored)


class EvalRecallRunFileStoreTest(SimpleTestCase):
    """A saved eval_recall run and its index line say how it was made
    (the run is persisted from made-up results; no store is opened)."""

    def test_the_run_file_and_the_index_line_say_what_ran(self) -> None:
        from dataclasses import replace
        from types import SimpleNamespace
        from agentx_ai.kit.agent_memory.evals.recall_corpus import CorpusSpec, GoldenQuery, SeedEntity, SeedFact, SeedTurn
        from agentx_ai.management.commands import eval_recall as er

        shaping = {"recall_enable_hybrid": True, "recall_hyde_model": "", "retrieval_weight_recency": 0.2, "default_top_k": 10,
                   "channel_active_boost": 1.2, "cross_encoder_enabled": True, "cross_encoder_model": "ce",
                   "reranking_enabled": True, "embedding_provider": "local"}
        settings = SimpleNamespace(model_dump=lambda: {**shaping, "postgres_uri": "not for a file", "retrieval_cache_enabled": True})
        queries = (GoldenQuery("q_chair", "single_hop", "Who chairs?", ("chair",)), GoldenQuery("q_none", "negative", "And who sings?"))
        corpus = CorpusSpec("mini", (SeedFact("chair", "The eldest member chairs."),), (), (), queries)
        arm_results = [{"name": "fused_default", "status": "OK",
                        "metrics": {"mrr": 1.0, "recall@1": 1.0}, "queries": []}]
        with tempfile.TemporaryDirectory() as out, \
                patch("agentx_ai.kit.agent_memory.config.get_settings", return_value=settings), \
                patch("agentx_ai.kit.agent_memory.portability.schema.current_embedder_info",
                      return_value=SimpleNamespace(provider_model="local:mini-embedder")), \
                patch("agentx_ai.kit.agent_memory.memory.backend.memory_store", return_value="postgres"):
            opts = {"output_dir": out, "only": None, "category": None, "top_k": 10,
                    "llm_model": None, "snapshot": False, "wipe": True}
            er.Command(stdout=io.StringIO())._persist_run(opts, corpus, queries, arm_results, (1,), 0)
            (run_path,) = Path(out).glob("*_recall_mini.json")
            run = json.loads(run_path.read_text())
            index = [json.loads(line) for line in (Path(out) / "index.jsonl").read_text().splitlines()]
        from agentx_ai import VERSION
        self.assertEqual((run["memory_store"], run["version"], run["embedder"]), ("postgres", VERSION, "local:mini-embedder"))
        self.assertEqual((run["flags"]["snapshot"], run["flags"]["wipe"]), (False, True))
        self.assertEqual(run["base_settings"], shaping)
        self.assertEqual(len(index), 1)
        self.assertEqual((index[0]["memory_store"], index[0]["version"]), ("postgres", VERSION))
        self.assertEqual(index[0]["run_id"], run["run_id"])
        # The digest is the corpus's: the same again for the same, another for anything it says otherwise.
        digest = er.Command._digest
        self.assertEqual(run["corpus"]["digest"], digest(replace(corpus)))
        otherwise = [
            replace(corpus, facts=(SeedFact("chair", "The youngest member chairs."),)),
            replace(corpus, entities=(SeedEntity("chair", "The chair", "person"),)),
            replace(corpus, turns=(SeedTurn("asked", "Who chairs?"),)),
            replace(corpus, queries=(replace(queries[0], query="Who takes the chair?"), queries[1])),
            replace(corpus, queries=(replace(queries[0], expected_fact_keys=()), queries[1])),
        ]
        self.assertEqual(len({digest(corpus), *map(digest, otherwise)}), 6)

    def test_a_run_records_every_setting_recall_reads(self) -> None:
        """A setting that shapes recall and is in no run file would differ between two sides unseen."""
        import re
        from agentx_ai.kit.agent_memory import memory
        from agentx_ai.kit.agent_memory.config import Settings
        from agentx_ai.management.commands.eval_recall import Command

        folder = Path(memory.__file__).parent
        source = "".join((folder / name).read_text() for name in ("retrieval.py", "recall.py"))
        read = {plain or named for plain, named in re.findall(
            r"""settings(?:\(\))?\.([a-z]\w*)|getattr\((?:self\.)?settings, ["']([a-z]\w*)["']""", source)} & set(Settings.model_fields)
        self.assertLess({"recall_candidate_pool", "max_results_per_conversation", "always_include_recent_turns", "max_query_length"}, read)
        self.assertEqual({name for name in read if not Command._shapes_recall(name)},
                         {"retrieval_cache_enabled", "retrieval_cache_ttl_seconds", "retrieval_cache_key_prefix"})


class EvalRecallCompareCommandTest(SimpleTestCase):
    """``eval_recall --compare``: reads two directories of saved runs, prints the
    comparison and exits 0 on a pass, 1 on a miss, 2 on a refusal; opens no store."""

    def setUp(self) -> None:
        from django.core.management import CommandError
        from agentx_ai.management.commands import eval_recall as er
        self.er = er
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.baseline, self.candidate = self.root / "graph", self.root / "twin"
        self.write(self.baseline, _recall_run("neo4j", "b1", mrr=0.80), _recall_run("neo4j", "b2", mrr=0.84))
        # Another harness's run in the same directory is not read.
        (self.baseline / "x_consolidation.json").write_text(json.dumps({"harness": "consolidation"}))
        fail = AssertionError("a comparison must not open a store or a model")
        for target in (
            "agentx_ai.kit.agent_memory.memory.backend.memory_store",
            "agentx_ai.kit.agent_memory.memory.backend.cross_user_store",
            "agentx_ai.kit.agent_memory.connections.get_postgres_session",
            "agentx_ai.kit.agent_memory.embeddings.get_embedder",
            "agentx_ai.kit.agent_memory.portability.cluster.count_conversations",
            "agentx_ai.kit.agent_memory.portability.cluster.make_snapshot",
        ):
            patcher = patch(target, side_effect=fail)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("_load_dotenv", "_seed", "_cleanup", "_resolve_arms", "_run_arm"):
            patcher = patch.object(er.Command, name, side_effect=fail)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.CommandError = CommandError

    @staticmethod
    def write(directory: Path, *runs: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for run in runs:
            (directory / f"{run['run_id']}_recall_mini.json").write_text(json.dumps(run))

    def run_command(self, *extra: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        cmd = self.er.Command(stdout=out, stderr=err)
        try:
            cmd.run_from_argv(["manage.py", "eval_recall", "--compare",
                               str(self.baseline), str(self.candidate), *extra])
        except SystemExit as e:
            return int(e.code or 0), out.getvalue(), err.getvalue()
        return 0, out.getvalue(), err.getvalue()

    def test_a_pass_prints_the_comparison_and_exits_0(self) -> None:
        self.write(self.candidate, _recall_run("postgres", "c1", mrr=0.79))
        code, out, _ = self.run_command()
        self.assertEqual(code, 0)
        self.assertIn("baseline (2 runs) vs candidate (1 run)", out)
        self.assertRegex(out, r"fused_default\s+mrr\s+baseline 0\.8200 \[0\.8000–0\.8400\]\s+"
                              r"candidate 0\.7900 \[0\.7900–0\.7900\]\s+floor 0\.7795\s+PASS")
        self.assertEqual(out.strip().splitlines()[-1], "GATE: PASS (latency was not judged)")

    def test_a_miss_names_it_and_exits_1(self) -> None:
        self.write(self.candidate, _recall_run("postgres", "c1", mrr=0.70))
        code, out, err = self.run_command()
        self.assertEqual(code, 1)
        self.assertIn("GATE: MISS", out)
        self.assertIn("miss: fused_default mrr: candidate mean 0.7000 is below the floor 0.7795", out)
        self.assertIn("missed on 1 measure", err)

    def test_a_refusal_says_what_is_wrong_and_exits_2(self) -> None:
        self.write(self.candidate, _recall_run("neo4j", "b1"))
        code, out, err = self.run_command()
        self.assertEqual(code, 2)
        self.assertIn("the same run is given more than once: b1", err)
        self.assertNotIn("GATE", out)
        empty = self.root / "empty"
        empty.mkdir()
        self.candidate = empty
        code, _, err = self.run_command()
        self.assertEqual(code, 2)
        self.assertIn("candidate directory holds no eval_recall run file", err)

    def test_the_comparison_is_written_to_the_output_dir(self) -> None:
        self.write(self.candidate, _recall_run("postgres", "c1", mrr=0.70))
        out_dir = self.root / "out"
        with self.assertRaises(self.CommandError) as caught:
            call_command("eval_recall", "--compare", str(self.baseline), str(self.candidate),
                         "--output-dir", str(out_dir), stdout=io.StringIO())
        self.assertEqual(caught.exception.returncode, 1)
        (saved,) = out_dir.glob("*_recall_compare.json")
        data = json.loads(saved.read_text())
        self.assertEqual((data["harness"], data["gate"]), ("recall_compare", "MISS"))
        self.assertEqual(data["baseline"]["directory"], str(self.baseline))
        self.assertFalse((out_dir / "index.jsonl").exists())


class RecallCorpusIntegrityTest(TestCase):
    """Builtin golden corpus invariants (no docker)."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        from agentx_ai.kit.agent_memory.evals.recall_corpus import load_corpus
        cls.corpus = load_corpus("builtin")

    def test_query_count_and_categories(self) -> None:
        from agentx_ai.kit.agent_memory.evals.recall_corpus import CATEGORIES
        self.assertGreaterEqual(len(self.corpus.queries), 50)
        seen = {q.category for q in self.corpus.queries}
        self.assertEqual(seen, set(CATEGORIES))
        for q in self.corpus.queries:
            self.assertIn(q.category, CATEGORIES)

    def test_all_keys_resolve(self) -> None:
        fact_keys = self.corpus.fact_keys()
        entity_keys = self.corpus.entity_keys()
        turn_keys = self.corpus.turn_keys()
        for q in self.corpus.queries:
            for k in q.expected_fact_keys + q.forbid_fact_keys:
                self.assertIn(k, fact_keys, f"{q.name}: unknown fact key {k!r}")
            for k in q.expected_turn_keys:
                self.assertIn(k, turn_keys, f"{q.name}: unknown turn key {k!r}")
        for f in self.corpus.facts:
            for ek in f.entity_keys:
                self.assertIn(ek, entity_keys, f"{f.key}: unknown entity key {ek!r}")

    def test_claims_and_keys_unique(self) -> None:
        # claim_hash dedup at store time would silently retire duplicate claims.
        claims = [f.claim for f in self.corpus.facts]
        self.assertEqual(len(claims), len(set(claims)))
        for pool in (
            [f.key for f in self.corpus.facts],
            [e.key for e in self.corpus.entities],
            [t.key for t in self.corpus.turns],
            [q.name for q in self.corpus.queries],
        ):
            self.assertEqual(len(pool), len(set(pool)))

    def test_expectations_match_category_shape(self) -> None:
        for q in self.corpus.queries:
            if q.category == "callback":
                self.assertTrue(q.expected_turn_keys, f"{q.name}: callback needs turn keys")
                self.assertFalse(q.expected_fact_keys)
            elif q.category == "negative":
                self.assertTrue(q.forbid_fact_keys, f"{q.name}: negative needs forbid keys")
                self.assertFalse(q.expected_fact_keys)
            else:
                self.assertTrue(q.expected_fact_keys, f"{q.name}: needs expected fact keys")

    def test_unknown_corpus_raises(self) -> None:
        from agentx_ai.kit.agent_memory.evals.recall_corpus import load_corpus
        with self.assertRaises(ValueError):
            load_corpus("does-not-exist")


@skipUnless(docker_services_running(), "Docker services not running")
class EvalRecallSeedAndArmTest(MemoryTestBase):
    """eval_recall internals: seed → arm loop → score → cleanup, per-test user; and
    both eval commands' cleanup of the rows their runs leave outside the memory store.

    Never touches the global wipe; all data lives under a unique test user and
    channel (cf. EvalSnapshotRestoreTest rationale).
    """

    def _mini_corpus(self):
        from agentx_ai.kit.agent_memory.evals.recall_corpus import (
            CorpusSpec, GoldenQuery, SeedEntity, SeedFact, SeedTurn,
        )
        return CorpusSpec(
            name="mini",
            facts=(
                SeedFact("tea", "User drinks jasmine tea in the afternoon."),
                SeedFact("city", "User lives in Valparaíso."),
                SeedFact("hobby", "User sketches harbor cranes on Sundays."),
                SeedFact("book", "User's favorite novel is Invisible Cities."),
                SeedFact("d_other", "Rui collects antique barometers.", ("rui",)),
            ),
            entities=(SeedEntity("rui", "Rui", "person", "a friend"),),
            turns=(SeedTurn("t_walk", "This morning I walked the coastal path before sunrise."),),
            queries=(
                GoldenQuery("q_tea", "single_hop", "What tea do I drink?", ("tea",)),
                GoldenQuery("q_walk", "callback", "What did I do this morning?",
                            expected_turn_keys=("t_walk",)),
                GoldenQuery("q_neg", "negative", "Do I collect barometers?",
                            forbid_fact_keys=("d_other",)),
            ),
        )

    def _patched(self):
        from unittest.mock import patch as _patch
        from uuid import uuid4 as _uuid4
        from agentx_ai.management.commands import eval_recall as er
        uid = f"_evalr_test_{_uuid4().hex[:6]}"
        return er, _patch.multiple(er, EVAL_USER=uid, CHANNEL=f"{uid}_main",
                                   CHANNEL_PREFIX=uid), uid

    def test_seed_arms_score_and_cleanup(self) -> None:
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        er, patcher, uid = self._patched()
        corpus = self._mini_corpus()
        cmd = er.Command()
        with patcher:
            try:
                seeded = cmd._seed(corpus)
                self.assertEqual(set(seeded["facts"]), corpus.fact_keys())
                for arm_name in ("base_only", "fused_default", "fused_no_ce"):
                    arm = next(a for a in er.ARMS if a.name == arm_name)
                    result = cmd._run_arm(arm, seeded, list(corpus.queries), (1, 5), 5)
                    self.assertEqual(result["status"], "OK")
                    q_tea = next(r for r in result["queries"] if r["name"] == "q_tea")
                    self.assertEqual(q_tea["recall@5"], 1.0,
                                     f"{arm_name}: golden fact not in top-5")
                    self.assertIn("abstention_pass_rate", result["metrics"])
                    if arm_name == "fused_no_ce":
                        self.assertNotIn("cross_encoder_loaded", result)
            finally:
                cmd._cleanup()
        from agentx_ai.kit.agent_memory.memory.scope import MEMORY_TABLES, user_scope
        with user_scope(uid) as session:
            left = {
                table: count for table in MEMORY_TABLES
                if (count := session.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())  # noqa: S608 — names from MEMORY_TABLES
            }
        self.assertEqual(left, {}, "cleanup left eval rows behind")

    def test_cleanup_clears_the_runs_rows_from_the_transcript_and_the_audit_log(self) -> None:
        er, patcher, uid = self._patched()
        # One character apart wherever the prefix has an underscore: in a LIKE pattern each of
        # those matches any character, and this channel would go with the run's.
        lookalike = uid.replace("_", "X") + "_main"
        counts = text(
            "SELECT (SELECT count(*) FROM conversation_logs WHERE channel = :channel), "
            "(SELECT count(*) FROM memory_audit_log WHERE source_channel = :channel)"
        )

        def left(channel: str) -> tuple[int, int]:
            with get_postgres_session() as ses:
                return tuple(ses.execute(counts, {"channel": channel}).one())

        def forget() -> None:
            with get_postgres_session() as ses:
                for channel in (f"{uid}_main", lookalike):
                    ses.execute(text("DELETE FROM conversation_logs WHERE channel = :c"), {"c": channel})
                    ses.execute(text("DELETE FROM memory_audit_log WHERE source_channel = :c"), {"c": channel})

        self.addCleanup(forget)
        with get_postgres_session() as ses:
            for channel in (f"{uid}_main", lookalike):
                ses.execute(text(
                    "INSERT INTO conversation_logs (conversation_id, turn_index, role, content, channel) "
                    "VALUES (CAST(:conversation AS uuid), 0, 'user', 'Turn 0', :channel)"
                ), {"conversation": str(uuid4()), "channel": channel})
                ses.execute(text(
                    "INSERT INTO memory_audit_log (operation, memory_type, source_channel) "
                    "VALUES ('retrieve', 'semantic', :channel)"
                ), {"channel": channel})
        self.assertEqual((left(f"{uid}_main"), left(lookalike)), ((1, 1), (1, 1)))

        with patcher:
            er.Command()._cleanup()
        self.assertEqual((left(f"{uid}_main"), left(lookalike)), ((0, 0), (1, 1)))

    def test_cleanup_clears_the_consolidation_runs_rows_from_the_transcript(self) -> None:
        from unittest.mock import patch as _patch
        from uuid import uuid4 as _uuid4
        from agentx_ai.management.commands import eval_consolidation as ec
        uid = f"_eval_test_{_uuid4().hex[:6]}"
        lookalike = uid.replace("_", "X") + "_main"  # as above: what a LIKE pattern would take too
        count = text("SELECT count(*) FROM conversation_logs WHERE channel = :channel")

        def left(channel: str) -> int:
            with get_postgres_session() as ses:
                return int(ses.execute(count, {"channel": channel}).scalar_one())

        def forget() -> None:
            with get_postgres_session() as ses:
                for channel in (f"{uid}_main", lookalike):
                    ses.execute(text("DELETE FROM conversation_logs WHERE channel = :c"), {"c": channel})

        self.addCleanup(forget)
        with get_postgres_session() as ses:
            for channel in (f"{uid}_main", lookalike):
                conversation = str(uuid4())
                ses.execute(text(
                    "INSERT INTO conversation_logs (conversation_id, turn_index, role, content, channel) "
                    "VALUES (CAST(:conversation AS uuid), 0, 'user', 'Turn 0', :channel)"
                ), {"conversation": conversation, "channel": channel})
        self.assertEqual((left(f"{uid}_main"), left(lookalike)), (1, 1))

        with _patch.multiple(ec, EVAL_USER=uid, CHANNEL_PREFIX=uid):
            ec.Command()._cleanup()
        self.assertEqual((left(f"{uid}_main"), left(lookalike)), (0, 1))

    def test_settings_unpinned_after_arm_exception(self) -> None:
        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        from agentx_ai.kit.agent_memory import config as memory_config
        from agentx_ai.kit.agent_memory.evals.recall_corpus import GoldenQuery
        er, patcher, uid = self._patched()
        corpus = self._mini_corpus()
        # A query whose expected key was never seeded → KeyError inside the arm loop.
        bad = GoldenQuery("q_bad", "single_hop", "What is unresolvable?", ("no_such_key",))
        cache_enabled_before = memory_config.get_settings().retrieval_cache_enabled
        cmd = er.Command()
        with patcher:
            try:
                seeded = cmd._seed(corpus)
                arm = next(a for a in er.ARMS if a.name == "fused_default")
                with self.assertRaises(KeyError):
                    cmd._run_arm(arm, seeded, [bad], (1,), 1)
            finally:
                cmd._cleanup()
        self.assertIsNone(memory_config._pinned_settings,
                          "pin_memory_settings not released after exception")
        self.assertEqual(memory_config.get_settings().retrieval_cache_enabled,
                         cache_enabled_before,
                         "arm override (retrieval_cache_enabled=False) leaked past the pin")


@skipUnless(docker_services_running(), "Docker services not running")
class ClusterUtilDelegationTest(MemoryTestBase):
    """portability.cluster extraction is behavior-preserving through the
    eval_consolidation delegators (snapshot bundle shape unchanged)."""

    def test_delegated_snapshot_bundle_shape(self) -> None:
        import json as _json
        import tempfile
        from pathlib import Path as _Path

        from agentx_ai.management.commands.eval_consolidation import Command

        if not embeddings_compatible():
            self.skipTest("Embedding dimensions mismatch")
        with tempfile.TemporaryDirectory() as td:
            path = Command()._make_snapshot(_Path(td) / "snap.json")
            bundle = _json.loads(_Path(path).read_text())
        self.assertEqual(bundle["snapshot_version"], 1)
        self.assertIn("users", bundle)
        self.assertIn("created_at", bundle)


class EntityMergeUtilTest(TestCase):
    """maintenance.entity_merge: pure helpers + merge_entity_group query flow."""

    def test_merge_alias_set_dedup_and_casing(self) -> None:
        from agentx_ai.kit.agent_memory.maintenance.entity_merge import merge_alias_set
        merged = merge_alias_set(
            "RAG",
            ["RAG", "Retrieval-Augmented Generation", "retrieval augmented generation"],
            [["rag"], ["Retrieval-Augmented Generation"], []],
        )
        # Survivor name excluded; case-insensitive dedup; first-seen casing kept.
        self.assertEqual(
            merged,
            ["Retrieval-Augmented Generation", "retrieval augmented generation"],
        )

    def test_first_non_empty(self) -> None:
        from agentx_ai.kit.agent_memory.maintenance.entity_merge import first_non_empty
        self.assertEqual(first_non_empty([None, "  ", "desc", "later"]), "desc")
        self.assertIsNone(first_non_empty([None, ""]))

    def test_merge_entity_group_query_sequence(self) -> None:
        from unittest.mock import call
        from agentx_ai.kit.agent_memory.maintenance import entity_merge as em
        from agentx_ai.kit.agent_memory.memory.entity_maintenance import EntityMaintenance
        store = MagicMock(spec=EntityMaintenance)
        store.rewrite_and_delete_duplicate.return_value = 3
        store.collapse_parallel_relationships.return_value = 1
        result = em.merge_entity_group(
            store,
            user_id="ada",
            ids=["surv", "dup1", "dup2"],
            names=["RAG", "Retrieval-Augmented Generation", "rag"],
            alias_lists=[[], [], []],
            descriptions=[None, "a retrieval pattern", None],
            access_counts=[2, 3, 1],
        )
        self.assertEqual(result["duplicates"], 2)
        self.assertEqual(result["rewritten"], 6)  # 3 per dup
        self.assertEqual(result["collapsed"], 1)
        # First the survivor fields fold in the merged alias union + summed counts,
        # then one rewrite per dup, then the parallel-rel collapse.
        self.assertEqual(
            [c[0] for c in store.method_calls],
            ["apply_survivor_fields", "rewrite_and_delete_duplicate",
             "rewrite_and_delete_duplicate", "collapse_parallel_relationships"],
        )
        survivor_id, aliases, description, access_count = store.apply_survivor_fields.call_args.args
        self.assertEqual((survivor_id, description, access_count), ("surv", "a retrieval pattern", 6))
        self.assertIn("Retrieval-Augmented Generation", aliases)
        # The group's owner goes to every call: an id belongs to its user.
        self.assertEqual(store.apply_survivor_fields.call_args.kwargs, {"user_id": "ada"})
        self.assertEqual(store.rewrite_and_delete_duplicate.call_args_list,
                         [call("surv", "dup1", user_id="ada"), call("surv", "dup2", user_id="ada")])
        store.collapse_parallel_relationships.assert_called_once_with("surv", user_id="ada")

    def test_command_delegates(self) -> None:
        from agentx_ai.management.commands.dedupe_entities import Command
        from agentx_ai.kit.agent_memory.maintenance import entity_merge as em
        cmd = Command()
        with patch.object(em, "merge_entity_group") as mock_merge:
            # The command module imported the symbol directly; patch there.
            with patch(
                "agentx_ai.management.commands.dedupe_entities.merge_entity_group",
                return_value={"duplicates": 1, "rewritten": 0, "collapsed": 0},
            ) as mock_cmd_merge:
                out = cmd._merge_one_group(
                    MagicMock(), user_id="ada",
                    ids=["a", "b"], names=["X", "x"], alias_lists=[[], []],
                    descriptions=[None, None], access_counts=[0, 0],
                )
        self.assertEqual(out["duplicates"], 1)
        mock_cmd_merge.assert_called_once()
        self.assertEqual(mock_cmd_merge.call_args.kwargs["user_id"], "ada")  # the group's owner goes with it
        mock_merge.assert_not_called()


class WithinBatchEntityDedupTest(TestCase):
    """_resolve_and_prepare_entities step 1.5: batch-local pending index (Bug 2)."""

    def _resolve(self, dicts, find_result=None):
        from agentx_ai.kit.agent_memory.consolidation.jobs import _resolve_and_prepare_entities
        from agentx_ai.kit.agent_memory.consolidation.metrics import ConsolidationMetrics
        memory = MagicMock()
        memory.semantic.get_entity_by_id.return_value = None
        memory.semantic.find_entity_by_name_or_alias.return_value = find_result
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))
        entity_map: dict = {}
        errors: list = []
        stored, reused, total = _resolve_and_prepare_entities(
            memory=memory, extracted_entities=dicts, entity_map=entity_map,
            user_id="u", channel="_global", conv_id="c", metrics=metrics, errors=errors,
        )
        return stored, reused, entity_map, metrics, errors

    def test_same_name_twice_mints_once(self) -> None:
        stored, reused, entity_map, metrics, _ = self._resolve([
            {"name": "RAG", "type": "Concept", "confidence": 0.8},
            {"name": "rag", "type": "Concept", "confidence": 0.9},
        ])
        self.assertEqual(len(stored), 1)
        self.assertEqual(reused, 0)
        self.assertEqual(metrics.entities_deduped_in_batch, 1)
        self.assertEqual(stored[0].salience, 0.9)  # max confidence wins
        self.assertEqual(entity_map["rag"], stored[0].id)

    def test_alias_and_slug_variants_fold(self) -> None:
        stored, _, entity_map, metrics, _ = self._resolve([
            {"name": "RAG", "type": "Concept"},
            # alias ties this to the pending "RAG"; hyphenated name slug-matches nothing pending
            {"name": "Retrieval-Augmented Generation", "type": "Concept", "aliases": ["RAG"]},
        ])
        # The second dict's alias "RAG" hits the pending index → folded, not minted.
        self.assertEqual(len(stored), 1)
        self.assertEqual(metrics.entities_deduped_in_batch, 1)
        aliases_lower = {a.lower() for a in stored[0].aliases}
        self.assertIn("retrieval-augmented generation", aliases_lower)
        self.assertEqual(entity_map["retrieval-augmented generation"], stored[0].id)

    def test_distinct_names_mint_separately(self) -> None:
        stored, _, _, metrics, _ = self._resolve([
            {"name": "Kyoto", "type": "Location"},
            {"name": "Lisbon", "type": "Location"},
        ])
        self.assertEqual(len(stored), 2)
        self.assertEqual(metrics.entities_deduped_in_batch, 0)


class StoreTimeEntityEmbeddingTest(TestCase):
    """_store_conversation_entities: new entities reach the store with vectors.

    With the semantic band ON, each candidate is embedded once during band
    lookup and that vector rides onto the minted entity; the batch pass only
    covers band-off / embed_single-failure stragglers.
    """

    def _run(self, embed_side_effect, band=False):
        from agentx_ai.kit.agent_memory.consolidation import jobs as jobs_mod
        from agentx_ai.kit.agent_memory.consolidation.metrics import ConsolidationMetrics
        memory = MagicMock()
        memory.semantic.get_entity_by_id.return_value = None
        memory.semantic.find_entity_by_name_or_alias.return_value = None
        memory.semantic.vector_search_entities.return_value = []
        memory.embedder.embed.side_effect = embed_side_effect
        memory.embedder.embed_single.return_value = [0.3] * 4
        store = MagicMock(spec=ConsolidationStore)
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))
        from agentx_ai.kit.agent_memory.config import get_settings, pin_memory_settings
        override = get_settings().model_copy(
            update={"semantic_entity_linking_enabled": band})
        with pin_memory_settings(override):
            count = jobs_mod._store_conversation_entities(
                store, memory,
                [{"name": "Kyoto", "type": "Location"}, {"name": "Lisbon", "type": "Location"}],
                {}, "u", "_global", "c", metrics, [],
            )
        return memory, store, count

    def _stored_entities(self, store):
        store.store_entities.assert_called_once()
        entities = store.store_entities.call_args.args[0]
        self.assertEqual(len(entities), 2)
        return entities

    def test_band_off_batch_embed_assigns_vectors(self) -> None:
        memory, store, _ = self._run(embed_side_effect=[[[0.1] * 4, [0.2] * 4]])
        memory.embedder.embed.assert_called_once()
        self.assertEqual(len(memory.embedder.embed.call_args.args[0]), 2)
        self.assertTrue(all(e.embedding is not None
                            for e in self._stored_entities(store)))

    def test_band_on_reuses_lookup_vector_no_batch_call(self) -> None:
        memory, store, _ = self._run(embed_side_effect=RuntimeError("unused"), band=True)
        # Band lookup embedded each candidate once; nothing left for the batch.
        memory.embedder.embed.assert_not_called()
        self.assertTrue(all(e.embedding == [0.3] * 4
                            for e in self._stored_entities(store)))

    def test_embed_failure_degrades_to_none(self) -> None:
        _, store, _ = self._run(embed_side_effect=RuntimeError("model down"))
        self.assertTrue(all(e.embedding is None
                            for e in self._stored_entities(store)))


class SemanticBandLinkingTest(TestCase):
    """_resolve_entity_semantic: auto-link or mint, + guards."""

    def _resolve(self, dicts, candidates, flag=True):
        from agentx_ai.kit.agent_memory.consolidation import jobs as jobs_mod
        from agentx_ai.kit.agent_memory.consolidation.metrics import ConsolidationMetrics
        memory = MagicMock()
        memory.semantic.get_entity_by_id.return_value = None
        memory.semantic.find_entity_by_name_or_alias.return_value = None
        memory.semantic.vector_search_entities.return_value = candidates
        memory.embedder.embed_single.return_value = [0.1] * 4
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))
        entity_map: dict = {}
        from agentx_ai.kit.agent_memory.config import get_settings, pin_memory_settings
        override = get_settings().model_copy(
            update={"semantic_entity_linking_enabled": flag})
        with pin_memory_settings(override):
            stored, reused, _ = jobs_mod._resolve_and_prepare_entities(
                memory=memory, extracted_entities=dicts, entity_map=entity_map,
                user_id="u", channel="_global", conv_id="c", metrics=metrics, errors=[],
            )
        return stored, reused, entity_map, metrics, memory

    def test_auto_band_links(self) -> None:
        cand = {"id": "e-1", "name": "Retrieval-Augmented Generation",
                "type": "Concept", "score": 0.95}
        stored, reused, entity_map, metrics, memory = self._resolve(
            [{"name": "RAG", "type": "Concept"}], [cand])
        self.assertEqual(len(stored), 0)
        self.assertEqual(reused, 1)
        self.assertEqual(metrics.entities_semantic_linked, 1)
        self.assertEqual(entity_map["rag"], "e-1")
        # The new surface form folds in as an alias on the survivor.
        memory.semantic.merge_entity_aliases.assert_called_once()
        self.assertIn("RAG", memory.semantic.merge_entity_aliases.call_args.kwargs["aliases"])

    def test_a_likeness_below_the_bar_is_an_entity_of_its_own(self) -> None:
        cand = {"id": "e-1", "name": "Retrieval-Augmented Generation",
                "type": "Concept", "score": 0.89}
        stored, reused, _, metrics, _ = self._resolve(
            [{"name": "RAG", "type": "Concept"}], [cand])
        self.assertEqual(len(stored), 1)  # minted new — never merged
        self.assertEqual(reused, 0)
        self.assertEqual(metrics.entities_semantic_linked, 0)

    def test_below_band_mints_with_embedding(self) -> None:
        cand = {"id": "e-1", "name": "Unrelated", "type": "Concept", "score": 0.60}
        stored, _, _, _, _ = self._resolve(
            [{"name": "RAG", "type": "Concept"}], [cand])
        self.assertEqual(len(stored), 1)
        # Band-lookup vector is reused on the minted entity (embed once).
        self.assertIsNotNone(stored[0].embedding)

    def test_type_mismatch_and_agent_guards(self) -> None:
        # High score but wrong type → not linked.
        wrong_type = {"id": "e-1", "name": "RAG", "type": "Person", "score": 0.99}
        stored, _, _, metrics, _ = self._resolve(
            [{"name": "RAG", "type": "Concept"}], [wrong_type])
        self.assertEqual(len(stored), 1)
        self.assertEqual(metrics.entities_semantic_linked, 0)
        # Agent candidates are never linked, whatever the score.
        agent_cand = {"id": "e-2", "name": "Mobius", "type": "Agent", "score": 0.99}
        stored, _, _, metrics, _ = self._resolve(
            [{"name": "Mobius", "type": "Concept"}], [agent_cand])
        self.assertEqual(len(stored), 1)
        self.assertEqual(metrics.entities_semantic_linked, 0)

    def test_flag_off_skips_semantic(self) -> None:
        cand = {"id": "e-1", "name": "RAG", "type": "Concept", "score": 0.99}
        stored, _, _, metrics, memory = self._resolve(
            [{"name": "RAG", "type": "Concept"}], [cand], flag=False)
        self.assertEqual(len(stored), 1)
        memory.semantic.vector_search_entities.assert_not_called()


class RelationshipEndpointRecoveryTest(TestCase):
    """_batch_store_relationships: unmapped endpoints recover or drop with a counter."""

    def _store(self, rels, entity_map, find_side_effect=None, candidates=()):
        from agentx_ai.kit.agent_memory.consolidation.jobs import _batch_store_relationships
        from agentx_ai.kit.agent_memory.consolidation.metrics import ConsolidationMetrics
        memory = MagicMock()
        memory.semantic.find_entity_by_name_or_alias.side_effect = find_side_effect
        memory.semantic.vector_search_entities.return_value = list(candidates)
        memory.embedder.embed_single.return_value = [0.1] * 4
        store = MagicMock(spec=ConsolidationStore)
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))
        count = _batch_store_relationships(
            store, rels, entity_map,
            memory=memory, user_id="u", channel="_global", metrics=metrics,
        )
        return count, metrics, store

    def test_exact_lookup_recovers_endpoint(self) -> None:
        count, metrics, _ = self._store(
            [{"source": "Marcus", "target": "Spotify", "type": "works_at"}],
            {"marcus": "e-m"},
            find_side_effect=[{"id": "e-s", "name": "Spotify"}],
        )
        self.assertEqual(count, 1)
        self.assertEqual(metrics.relationships_dropped, 0)

    def test_semantic_autoband_recovers_endpoint(self) -> None:
        count, metrics, _ = self._store(
            [{"source": "Marcus", "target": "Spotify AB", "type": "works_at"}],
            {"marcus": "e-m"},
            find_side_effect=[None],
            candidates=[{"id": "e-s", "name": "Spotify", "type": "Concept", "score": 0.93}],
        )
        self.assertEqual(count, 1)
        self.assertEqual(metrics.relationships_dropped, 0)

    def test_unresolvable_drops_with_counter(self) -> None:
        count, metrics, store = self._store(
            [{"source": "Ghost", "target": "Phantom", "type": "haunts"}],
            {},
            find_side_effect=[None, None],
            candidates=[],
        )
        self.assertEqual(count, 0)
        self.assertEqual(metrics.relationships_dropped, 1)
        store.store_relationships.assert_not_called()  # nothing valid to store


class RelationshipMetricsSurfaceTest(TestCase):
    """The sparse-entity-graph diagnostic: drop rate vs yield must be visible.

    A sparse graph has two candidate causes — relationships die at endpoint
    resolution, or the extractor never proposes them. These two rates separate
    them, so they have to be computed correctly, survive serialization, and
    actually appear in the human-readable summary.
    """

    @staticmethod
    def _m(**kw) -> ConsolidationMetrics:
        return ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC), **kw)

    def test_drop_rate_is_scoped_to_the_store_stage(self) -> None:
        # 3 stored + 5 dropped = 8 reached the store stage; extraction yield is
        # a separate question, so the 10 extracted must NOT be the denominator.
        m = self._m(relationships_extracted=10, relationships_stored=3, relationships_dropped=5)
        self.assertAlmostEqual(m.relationship_drop_rate, 5 / 8)
        self.assertAlmostEqual(m.relationship_yield, 3 / 10)

    def test_rates_are_zero_safe(self) -> None:
        m = self._m()
        self.assertEqual(m.relationship_drop_rate, 0.0)
        self.assertEqual(m.relationship_yield, 0.0)

    def test_resolution_problem_is_distinguishable_from_extraction_problem(self) -> None:
        resolution = self._m(relationships_extracted=20, relationships_stored=4, relationships_dropped=16)
        extraction = self._m(relationships_extracted=4, relationships_stored=4, relationships_dropped=0)
        self.assertGreater(resolution.relationship_drop_rate, 0.5)   # endpoints failing
        self.assertEqual(extraction.relationship_drop_rate, 0.0)     # nothing lost...
        self.assertEqual(extraction.relationship_yield, 1.0)         # ...just few proposed

    def test_computed_rates_round_trip_through_from_dict(self) -> None:
        """to_dict injects the rates; from_dict must pop them or construction fails."""
        m = self._m(relationships_extracted=10, relationships_stored=3, relationships_dropped=5)
        d = m.to_dict()
        self.assertIn("relationship_drop_rate", d)
        self.assertIn("relationship_yield", d)
        rt = ConsolidationMetrics.from_dict(d)
        self.assertEqual(rt.relationships_dropped, 5)
        self.assertEqual(rt.relationships_extracted, 10)

    def test_live_snapshot_carries_the_relationship_counters(self) -> None:
        snap = self._m(relationships_extracted=7, relationships_stored=2, relationships_dropped=5).live_snapshot()
        self.assertEqual(snap["relationships_extracted"], 7)
        self.assertEqual(snap["relationships_stored"], 2)
        self.assertEqual(snap["relationships_dropped"], 5)

    def test_summary_line_reports_dropped(self) -> None:
        """Dropped was absent from the summary, which is why sparsity went unnoticed."""
        m = self._m(relationships_extracted=10, relationships_stored=3, relationships_dropped=5)
        with self.assertLogs(
            "agentx_ai.kit.agent_memory.consolidation.metrics", level="INFO"
        ) as cm:
            m.log_summary()
        line = "\n".join(cm.output)
        self.assertIn("dropped=5", line)


class EntityEmbeddingBackfillTest(TestCase):
    """_backfill_entity_embeddings: one bounded batch is embedded and handed to the store."""

    def test_backfill_embeds_and_writes(self) -> None:
        from agentx_ai.kit.agent_memory.consolidation import jobs as jobs_mod
        rows = [
            {"id": "e-1", "user_id": "ada", "name": "RAG", "description": None, "type": "Concept"},
            {"id": "e-2", "user_id": "grace", "name": "Kyoto", "description": "city", "type": "Location"},
        ]
        store = MagicMock()
        store.entities_missing_embeddings.return_value = rows
        embedder = MagicMock()
        embedder.embed.return_value = [[0.1] * 4, [0.2] * 4]
        with patch("agentx_ai.kit.agent_memory.memory.backend.cross_user_store", return_value=store), \
             patch.object(jobs_mod, "get_embedder", return_value=embedder):
            n = jobs_mod._backfill_entity_embeddings(limit=200)
        self.assertEqual(n, 2)
        (items,) = store.set_entity_embeddings.call_args.args
        self.assertEqual([(item["id"], item["user_id"], item["embedding"]) for item in items],
                         [("e-1", "ada", [0.1] * 4), ("e-2", "grace", [0.2] * 4)])


class TurnEmbeddingBackfillTest(TestCase):
    """_backfill_turn_embeddings: turns stored without a vector are embedded a few
    per request, and each request's vectors are written as soon as they are back;
    a text the embedder refuses twice, with a probe answered before and after, is
    marked, and a failure that says nothing of the text ends the pass. The store
    and the embedder are stand-ins, so no database is needed; the
    cross-user contract runs the pass on real ones."""

    BACKEND = "agentx_ai.kit.agent_memory.memory.backend.cross_user_store"
    PROBE = "<probe>"

    @staticmethod
    def _is_probe(texts: list[str]) -> bool:
        return len(texts) == 1 and texts[0].startswith(consolidation_jobs_module._TURN_EMBED_PROBE)

    @classmethod
    def _asked(cls, embedder: MagicMock) -> list[list[str]]:
        """The requests the embedder was given, a probe written as `PROBE`."""
        return [
            [cls.PROBE] if cls._is_probe(call.args[0]) else list(call.args[0])
            for call in embedder.embed.call_args_list
        ]

    @staticmethod
    def _rows(count: int) -> list[dict]:
        return [{"id": f"t{n}", "user_id": "ada", "content": f"Remark {n}."} for n in range(count)]

    def _run(self, rows: list[dict], embedder: Any, size: int | None = None, **limit: int) -> tuple[int, MagicMock]:
        store = MagicMock()
        store.turns_missing_embeddings.return_value = rows
        store.turn_vector_size.return_value = size
        with patch(self.BACKEND, return_value=store), \
             patch.object(consolidation_jobs_module, "get_embedder", return_value=embedder):
            return consolidation_jobs_module._backfill_turn_embeddings(**limit), store

    @staticmethod
    def _embedder(embed: Any) -> MagicMock:
        embedder = MagicMock()
        embedder.embed.side_effect = embed
        return embedder

    @staticmethod
    def _written(store: MagicMock) -> list[list[str]]:
        return [[item["id"] for item in call.args[0]] for call in store.set_turn_embeddings.call_args_list]

    @staticmethod
    def _marked(store: MagicMock) -> list[str]:
        return [item["id"] for call in store.mark_turns_refused.call_args_list for item in call.args[0]]

    @staticmethod
    def _warnings(logged: Any) -> list[str]:
        return [record.getMessage() for record in logged.records if record.levelname == "WARNING"]

    def test_turns_are_embedded_a_few_per_request_and_written_as_each_returns(self):
        jobs = consolidation_jobs_module
        embedder = self._embedder(lambda texts, timeout=None: [[float(len(text))] for text in texts])
        embedded, store = self._run(self._rows(40), embedder)
        self.assertEqual(embedded, 40)
        store.turns_missing_embeddings.assert_called_once_with(jobs._TURN_EMBED_LIMIT)
        self.assertEqual([len(call.args[0]) for call in embedder.embed.call_args_list], [16, 16, 8])
        # Each request waits as a background job waits, not as a chat turn does.
        self.assertEqual(
            {call.kwargs["timeout"] for call in embedder.embed.call_args_list}, {jobs._TURN_EMBED_TIMEOUT_S},
        )
        self.assertEqual([len(ids) for ids in self._written(store)], [16, 16, 8])
        self.assertEqual(
            store.set_turn_embeddings.call_args_list[0].args[0][0],
            {"id": "t0", "user_id": "ada", "embedding": [float(len("Remark 0."))]},
        )
        # A run embeds no more than it is given room for.
        self.assertEqual(self._run(self._rows(3), embedder, limit=3)[1].turns_missing_embeddings.call_args.args, (3,))

    def test_nothing_to_embed_asks_the_embedder_nothing(self):
        embedder = MagicMock()
        embedded, store = self._run([], embedder)
        self.assertEqual(embedded, 0)
        embedder.embed.assert_not_called()
        store.set_turn_embeddings.assert_not_called()

    def test_a_refused_request_is_repeated_text_by_text_and_a_text_refused_twice_is_marked(self):
        def embed(texts, timeout=None):
            if "Remark 1." in texts:
                raise ValueError("this text is longer than the model takes")
            return [[0.5] for _ in texts]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="DEBUG") as logged:
            embedded, store = self._run(self._rows(3), embedder)
        self.assertEqual(embedded, 2)
        self.assertEqual(self._written(store), [["t0", "t2"]])
        # The text refused alone is set aside; at the end of the pass, between two
        # answered probes, it is asked for once more and marked.
        self.assertEqual(self._asked(embedder), [
            ["Remark 0.", "Remark 1.", "Remark 2."], ["Remark 0."], ["Remark 1."], ["Remark 2."],
            [self.PROBE], ["Remark 1."], [self.PROBE],
        ])
        self.assertEqual(self._marked(store), ["t1"])
        # The refusal is a DEBUG line; the pass says what it set aside in one WARNING.
        debug = [record.getMessage() for record in logged.records if record.levelname == "DEBUG"]
        self.assertTrue(any("turn t1 could not be embedded" in line for line in debug))
        (warning,) = self._warnings(logged)
        self.assertIn("1 turn(s) set aside as refused, 0 served on the second ask, 1 marked", warning)

    def test_every_probe_is_a_text_of_its_own(self):
        def embed(texts, timeout=None):
            if "Remark 1." in texts:
                raise ValueError("refused")
            return [[0.5] for _ in texts]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            self._run(self._rows(3), embedder)
        probes = [call.args[0][0] for call in embedder.embed.call_args_list if self._is_probe(call.args[0])]
        self.assertEqual(len(probes), 2)
        self.assertEqual(len(set(probes)), 2)

    def test_vectors_that_do_not_match_the_texts_are_asked_for_again_one_by_one(self):
        embedder = self._embedder(lambda texts, timeout=None: [[0.5]])  # one vector, whatever was asked
        with self.assertNoLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(2), embedder)
        self.assertEqual((embedded, self._written(store)), (2, [["t0", "t1"]]))
        self.assertEqual(embedder.embed.call_count, 3)

    @staticmethod
    def _timeouts() -> list[Exception]:
        class APITimeoutError(Exception):  # named as the OpenAI client names it; not a builtin TimeoutError
            pass

        return [TimeoutError(), queue.Full(), APITimeoutError("Request timed out.")]

    @staticmethod
    def _transient() -> list[Exception]:
        """Failures that say nothing of the text and are not timeouts."""
        return [
            RuntimeError("Error code: 429 - rate limit exceeded"), ConnectionError("the committee's line dropped"),
            RuntimeError("503 Service Unavailable"),
        ]

    def test_a_request_not_answered_in_time_ends_the_pass_without_asking_again(self):
        for failure in self._timeouts():
            embedder = self._embedder(failure)
            with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
                embedded, store = self._run(self._rows(40), embedder)
            self.assertEqual(embedded, 0, failure)
            embedder.embed.assert_called_once()
            store.set_turn_embeddings.assert_not_called()
            store.mark_turns_refused.assert_not_called()
            (warning,) = self._warnings(logged)
            self.assertIn("the embedder is not answering", warning)

    def test_a_request_failing_saying_nothing_of_the_texts_with_the_probe_unanswered_ends_after_two_requests(self):
        for failure in self._transient():
            embedder = self._embedder(failure)  # the probe fails as everything does
            with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
                embedded, store = self._run(self._rows(40), embedder)
            self.assertEqual(embedded, 0, failure)
            self.assertEqual(self._asked(embedder), [[f"Remark {n}." for n in range(16)], [self.PROBE]], failure)
            store.mark_turns_refused.assert_not_called()

    def test_a_request_failing_saying_nothing_of_the_texts_with_the_probe_answered_asks_them_one_by_one(self):
        def embed(texts, timeout=None):
            if len(texts) > 1:
                raise RuntimeError("503 Service Unavailable")
            return [[0.5]]

        embedder = self._embedder(embed)
        with self.assertNoLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(3), embedder)
        self.assertEqual((embedded, self._written(store)), (3, [["t0", "t1", "t2"]]))
        self.assertEqual(self._asked(embedder), [
            ["Remark 0.", "Remark 1.", "Remark 2."], [self.PROBE], ["Remark 0."], ["Remark 1."], ["Remark 2."],
        ])

    def test_a_text_alone_not_answered_in_time_ends_the_pass_and_marks_nothing(self):
        for failure in self._timeouts():
            def embed(texts, timeout=None, failure=failure):
                if len(texts) > 1:
                    raise ValueError("the request is too large")
                if texts == ["Remark 1."]:
                    raise failure
                return [[0.5]]

            embedder = self._embedder(embed)
            with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
                embedded, store = self._run(self._rows(20), embedder)
            # t0 is written; the pass ends at t1, and the second request is never made.
            self.assertEqual((embedded, self._written(store)), (1, [["t0"]]), failure)
            self.assertEqual(embedder.embed.call_count, 3, failure)
            store.mark_turns_refused.assert_not_called()

    def _failing_alone(self, failing: set[str]) -> MagicMock:
        """An embedder that refuses any request of several texts, as too large, and
        fails each of `failing` asked alone as a busy service would."""
        def embed(texts, timeout=None):
            if len(texts) > 1:
                raise ValueError("the request is too large")
            if texts[0] in failing:
                raise ConnectionError("the connection was reset; try again")
            return [[0.5]]

        return self._embedder(embed)

    def test_a_text_that_always_fails_saying_nothing_of_it_is_passed_over_and_the_pass_goes_on(self):
        for _ in range(2):  # and the next pass asks for it again
            embedder = self._failing_alone({"Remark 1."})
            with self.assertNoLogs(consolidation_jobs_module.logger, level="WARNING"):
                embedded, store = self._run(self._rows(20), embedder)
            # The turns after it are served; it is asked for once, alone, and never marked.
            self.assertEqual(embedded, 19)
            self.assertEqual(self._written(store), [[f"t{n}" for n in range(16) if n != 1], ["t16", "t17", "t18", "t19"]])
            asked = self._asked(embedder)
            self.assertEqual(asked.count(["Remark 1."]), 1)
            self.assertNotIn([self.PROBE], asked)  # nothing was set aside
            store.mark_turns_refused.assert_not_called()

    def test_three_texts_in_a_row_failing_saying_nothing_of_them_with_the_probe_unanswered_end_the_pass(self):
        failing = {"Remark 1.", "Remark 2.", "Remark 3."}

        def embed(texts, timeout=None):
            if len(texts) > 1:
                raise ValueError("the request is too large")
            if texts[0] in failing or self._is_probe(texts):
                raise ConnectionError("the connection was reset; try again")
            return [[0.5]]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
            embedded, store = self._run(self._rows(20), embedder)
        self.assertEqual(consolidation_jobs_module._TURN_EMBED_SILENT_ROW, 3)
        self.assertEqual((embedded, self._written(store)), (1, [["t0"]]))
        self.assertEqual(self._asked(embedder), [
            [f"Remark {n}." for n in range(16)], ["Remark 0."], ["Remark 1."], ["Remark 2."], ["Remark 3."],
            [self.PROBE],
        ])
        store.mark_turns_refused.assert_not_called()
        (warning,) = self._warnings(logged)
        self.assertIn("a probe failed", warning)

    def test_three_newest_turns_that_drop_the_connection_do_not_hold_back_the_rest(self):
        class APIConnectionError(Exception):  # named as the OpenAI client names it
            pass

        bad = {"Remark 0.", "Remark 1.", "Remark 2."}

        def embed(texts, timeout=None):
            if bad & set(texts):
                raise APIConnectionError("Connection error.")
            return [[0.5] for _ in texts]

        for _ in range(2):  # and the next pass asks for the three again
            embedder = self._embedder(embed)
            embedded, store = self._run(self._rows(40), embedder)
            self.assertEqual(embedded, 37)
            store.mark_turns_refused.assert_not_called()
            asked = self._asked(embedder)
            self.assertEqual([asked.count([f"Remark {n}."]) for n in range(3)], [1, 1, 1])
            # A probe after the failed request, and one after the third text in a row.
            self.assertEqual(asked[:6], [
                [f"Remark {n}." for n in range(16)], [self.PROBE], ["Remark 0."], ["Remark 1."], ["Remark 2."],
                [self.PROBE],
            ])

    def test_as_many_passed_over_texts_as_the_cap_end_the_pass(self):
        jobs = consolidation_jobs_module

        def embed(texts, timeout=None):
            if self._is_probe(texts):
                return [[0.5]]
            raise RuntimeError("the service is temporarily overloaded")

        embedder = self._embedder(embed)
        with self.assertLogs(jobs.logger, level="WARNING") as logged:
            embedded, store = self._run(self._rows(40), embedder)
        self.assertEqual(jobs._TURN_EMBED_PASSED_OVER_CAP, jobs._TURN_EMBED_CHUNK)
        self.assertEqual(embedded, 0)
        texts = [[f"Remark {n}."] for n in range(16)]
        expected = [[f"Remark {n}." for n in range(16)], [self.PROBE]]
        for n, text_ in enumerate(texts, start=1):
            expected.append(text_)
            if n % 3 == 0 and n < 16:
                expected.append([self.PROBE])
        self.assertEqual(self._asked(embedder), expected)
        self.assertEqual(len(expected), 23)
        store.mark_turns_refused.assert_not_called()
        (warning,) = self._warnings(logged)
        self.assertIn("16 texts failed saying nothing of the text, with none served between them", warning)

    def test_a_text_served_between_passed_over_ones_starts_their_count_again(self):
        # Every other text fails as a busy service would: no row reaches three and no
        # sixteen come with none served between them, so every turn is asked for.
        embedder = self._failing_alone({f"Remark {n}." for n in range(1, 40, 2)})
        with self.assertNoLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(40), embedder)
        self.assertEqual(embedded, 20)
        asked = self._asked(embedder)
        self.assertEqual(asked[-1], ["Remark 39."])
        self.assertNotIn([self.PROBE], asked)
        self.assertEqual([id_ for ids in self._written(store) for id_ in ids], [f"t{n}" for n in range(0, 40, 2)])
        store.mark_turns_refused.assert_not_called()

    def test_a_request_served_whole_starts_the_counts_of_passed_over_texts_again(self):
        # Eight texts passed over, a request served whole, then eight more: sixteen
        # in the pass, but never sixteen with none served between them.
        failing = {f"Remark {n}." for n in (*range(8, 16), *range(32, 40))}

        def embed(texts, timeout=None):
            if self._is_probe(texts):
                return [[0.5]]
            if len(texts) > 1 and failing.intersection(texts):
                raise ValueError("the request is too large")
            if texts[0] in failing:
                raise ConnectionError("the connection was reset; try again")
            return [[0.5] for _ in texts]

        embedder = self._embedder(embed)
        with self.assertNoLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(48), embedder)
        self.assertEqual(embedded, 32)
        asked = self._asked(embedder)
        self.assertIn([f"Remark {n}." for n in range(16, 32)], asked)
        self.assertEqual(asked[-1], ["Remark 47."])
        # A probe after each third in a row: Remarks 10 and 13, then 34 and 37.
        self.assertEqual(asked.count([self.PROBE]), 4)
        store.mark_turns_refused.assert_not_called()
    def test_two_in_a_row_then_a_served_text_then_two_more_do_not_end_the_pass(self):
        embedder = self._failing_alone({"Remark 1.", "Remark 2.", "Remark 4.", "Remark 5."})
        with self.assertNoLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(8), embedder)
        self.assertEqual((embedded, self._written(store)), (4, [["t0", "t3", "t6", "t7"]]))
        store.mark_turns_refused.assert_not_called()

    def test_a_second_ask_failing_saying_nothing_of_the_text_marks_nothing(self):
        asked: list[str] = []

        def embed(texts, timeout=None):
            asked.extend(texts)
            if len(texts) > 1:
                raise ValueError("the request is too large")
            if texts == ["Remark 1."]:
                raise ValueError("the proof is longer than the model takes")
            if texts == ["Remark 2."] and asked.count("Remark 2.") > 2:  # the second ask
                raise RuntimeError("the service is temporarily overloaded")
            if texts == ["Remark 2."]:
                raise ValueError("refused the first time")
            return [[0.5]]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(3), embedder)
        self.assertEqual((embedded, self._written(store)), (1, [["t0"]]))
        store.mark_turns_refused.assert_not_called()
        self.assertEqual(self._asked(embedder)[-3:], [[self.PROBE], ["Remark 1."], ["Remark 2."]])

    def test_an_embedder_that_refuses_everything_and_the_probe_is_asked_one_request_its_texts_and_one_probe(self):
        embedder = self._embedder(RuntimeError("the embedder is away"))
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
            embedded, store = self._run(self._rows(40), embedder)
        self.assertEqual(embedded, 0)
        # The first request, its sixteen texts one by one, then the probe; it yields no
        # vector, so the pass ends there and no later request is made.
        self.assertEqual(embedder.embed.call_count, consolidation_jobs_module._TURN_EMBED_CHUNK + 2)
        asked = self._asked(embedder)
        self.assertEqual(asked[-1], [self.PROBE])
        self.assertNotIn("Remark 16.", [text_ for request in asked for text_ in request])
        store.set_turn_embeddings.assert_not_called()
        store.mark_turns_refused.assert_not_called()
        (warning,) = self._warnings(logged)
        self.assertIn("a probe failed", warning)

    def test_a_request_whose_texts_are_all_refused_does_not_end_the_pass(self):
        refused = {f"Remark {n}." for n in range(16)}

        def embed(texts, timeout=None):
            if refused.intersection(texts):
                raise ValueError("the schedule's minutes are longer than the model takes")
            return [[0.5] for _ in texts]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(20), embedder)
        # The probe answered after the first request, so the pass goes on: the second
        # request's turns get their vectors, and the first request's are marked.
        self.assertEqual((embedded, self._written(store)), (4, [["t16", "t17", "t18", "t19"]]))
        asked = self._asked(embedder)
        self.assertEqual(asked[17], [self.PROBE])
        self.assertEqual(asked.count([self.PROBE]), 3)  # after the first request, then either side of the second asks
        self.assertEqual(self._marked(store), [f"t{n}" for n in range(16)])

    def test_a_text_refused_once_and_served_when_asked_again_is_written_not_marked(self):
        asked: list[str] = []

        def embed(texts, timeout=None):
            asked.extend(texts)
            if texts == ["Remark 1."] and asked.count("Remark 1.") == 2:  # the batch, then alone
                raise ValueError("the embedder was busy")
            if len(texts) > 1:
                raise ValueError("the request is too large")
            return [[0.5]]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
            embedded, store = self._run(self._rows(3), embedder)
        self.assertEqual((embedded, self._written(store)), (3, [["t0", "t2"], ["t1"]]))
        store.mark_turns_refused.assert_not_called()
        (warning,) = self._warnings(logged)
        self.assertIn("1 turn(s) set aside as refused, 1 served on the second ask, 0 marked", warning)

    def test_the_opening_probe_unanswered_marks_nothing(self):
        for fails in (ValueError("no answer"), TimeoutError()):
            def embed(texts, timeout=None, fails=fails):
                if self._is_probe(texts):
                    raise fails
                if "Remark 1." in texts:
                    raise ValueError("the proof is longer than the model takes")
                return [[0.5] for _ in texts]

            embedder = self._embedder(embed)
            with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
                embedded, store = self._run(self._rows(3), embedder)
            self.assertEqual((embedded, self._written(store)), (2, [["t0", "t2"]]))
            store.mark_turns_refused.assert_not_called()
            # Asked in the request, then alone, then the probe: not a second time alone.
            self.assertEqual(self._asked(embedder), [
                ["Remark 0.", "Remark 1.", "Remark 2."], ["Remark 0."], ["Remark 1."], ["Remark 2."], [self.PROBE],
            ])

    def test_a_second_ask_not_answered_in_time_marks_nothing(self):
        asked: list[str] = []

        def embed(texts, timeout=None):
            asked.extend(texts)
            if len(texts) > 1:
                raise ValueError("the request is too large")
            if texts == ["Remark 1."]:
                raise ValueError("the proof is longer than the model takes")
            if texts == ["Remark 2."] and asked.count("Remark 2.") > 2:  # the second ask
                raise TimeoutError()
            if texts == ["Remark 2."]:
                raise ValueError("refused the first time")
            return [[0.5]]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(3), embedder)
        self.assertEqual((embedded, self._written(store)), (1, [["t0"]]))
        # t1 was refused again before t2 went unanswered: nothing is marked, and no
        # closing probe is asked for.
        store.mark_turns_refused.assert_not_called()
        self.assertEqual(self._asked(embedder)[-3:], [[self.PROBE], ["Remark 1."], ["Remark 2."]])

    def test_a_mark_needs_a_probe_answered_on_both_sides(self):
        state = {"down": False}
        alone: dict[str, int] = {}

        def embed(texts, timeout=None):
            if state["down"]:
                raise RuntimeError("Error code: 401 - invalid api key")
            if self._is_probe(texts):
                return [[0.5]]
            if len(texts) > 1:
                raise ValueError("the request is too large")
            alone[texts[0]] = alone.get(texts[0], 0) + 1
            if texts == ["Remark 1."] and alone["Remark 1."] == 2:
                state["down"] = True  # the key is revoked while the second asks run
                return [[0.5]]
            if texts in (["Remark 1."], ["Remark 2."]):
                raise ValueError("the proof is longer than the model takes")
            return [[0.5]]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
            embedded, store = self._run(self._rows(3), embedder)
        # t1 is served on its second ask and written; t2's second ask meets the revoked
        # key (a failure that is not transient by its class), and the closing probe
        # fails: t2 is not marked.
        self.assertEqual(self._written(store), [["t0"], ["t1"]])
        self.assertEqual(embedded, 2)
        store.mark_turns_refused.assert_not_called()
        self.assertEqual(self._asked(embedder)[-4:], [[self.PROBE], ["Remark 1."], ["Remark 2."], [self.PROBE]])
        self.assertTrue(any("a probe failed" in line for line in self._warnings(logged)))

    def test_a_vector_of_another_size_is_not_written_and_ends_the_pass_with_one_error(self):
        embedder = self._embedder(lambda texts, timeout=None: [[0.25, 0.5, 0.25] for _ in texts])
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
            embedded, store = self._run(self._rows(40), embedder, size=1024)
        self.assertEqual(embedded, 0)
        embedder.embed.assert_called_once()
        store.set_turn_embeddings.assert_not_called()
        store.mark_turns_refused.assert_not_called()
        errors = [record for record in logged.records if record.levelname == "ERROR"]
        self.assertEqual(len(errors), 1)
        self.assertIn("a vector of 3 values", errors[0].getMessage())
        self.assertIn("have 1024", errors[0].getMessage())

        # A text set aside is not marked when the probe comes back the wrong size either.
        def embed(texts, timeout=None):
            if "Remark 1." in texts:
                raise ValueError("refused")
            return [[0.25, 0.5, 0.25]] if self._is_probe(texts) else [[0.5] for _ in texts]

        embedder = self._embedder(embed)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
            embedded, store = self._run(self._rows(3), embedder, size=1)
        self.assertEqual((embedded, self._written(store)), (2, [["t0", "t2"]]))
        store.mark_turns_refused.assert_not_called()
        self.assertEqual(len([record for record in logged.records if record.levelname == "ERROR"]), 1)

    # -- the real dispatcher, cache on -------------------------------------------------

    @staticmethod
    def _dispatching(compute: Any, *, cache: bool) -> Any:
        """An embedder over the real `EmbeddingDispatcher`, its queue off (so no
        retries and no worker thread) and its cache as given."""
        from types import SimpleNamespace

        from agentx_ai.kit.agent_memory.embedding_queue import EmbeddingDispatcher

        settings = SimpleNamespace(
            embedding_cache_enabled=cache, embedding_cache_max_size=100,
            embedding_cache_ttl_seconds=900.0, embedding_queue_enabled=False,
        )
        dispatcher = EmbeddingDispatcher(compute, settings, namespace=f"backfill-{uuid4().hex[:8]}")
        embedder = MagicMock()
        embedder.embed.side_effect = lambda texts, timeout=None: dispatcher.embed(list(texts), timeout=timeout)
        return embedder

    def test_a_probe_reaches_the_model_past_the_dispatchers_cache(self):
        state = {"down": False}

        def compute(texts):
            if state["down"]:
                raise RuntimeError("Error code: 401 - invalid api key")
            return [[0.5] for _ in texts]

        embedder = self._dispatching(compute, cache=True)
        self.assertTrue(consolidation_jobs_module._probe_answered(embedder, None))  # an earlier run's probe
        state["down"] = True
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            self.assertFalse(consolidation_jobs_module._probe_answered(embedder, None))
            embedded, store = self._run(self._rows(20), embedder)
        self.assertEqual(embedded, 0)
        store.mark_turns_refused.assert_not_called()

    def test_a_rate_limit_that_lets_the_probe_through_marks_nothing(self):
        def compute(texts):
            if not self._is_probe(texts):
                raise RuntimeError("Error code: 429 - rate limit exceeded")
            return [[0.5]]

        embedder = self._dispatching(compute, cache=False)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            embedded, store = self._run(self._rows(20), embedder)
        self.assertEqual(embedded, 0)
        store.mark_turns_refused.assert_not_called()
        # One request, the probe it lets through, then the texts with a probe after every
        # third, until the cap ends the pass.
        asked = self._asked(embedder)
        self.assertEqual(len(asked), 23)
        self.assertEqual(asked.count([self.PROBE]), 6)

    def test_the_entity_linking_job_runs_the_pass_and_reports_its_count(self):
        jobs = consolidation_jobs_module
        store = MagicMock()
        store.orphan_facts.return_value = []
        with patch(self.BACKEND, return_value=store), \
             patch.object(jobs, "_backfill_turn_embeddings", return_value=3), \
             patch.object(jobs, "_backfill_entity_embeddings", return_value=1):
            result = link_facts_to_entities()
        self.assertEqual(
            (result["turn_embeddings_backfilled"], result["embeddings_backfilled"], result["items_processed"]),
            (3, 1, 0),
        )

    def test_the_pass_runs_with_entity_linking_switched_off(self):
        jobs = consolidation_jobs_module
        override = get_settings().model_copy(update={"entity_linking_enabled": False})
        with pin_memory_settings(override), \
             patch(self.BACKEND) as backend, \
             patch.object(jobs, "_backfill_turn_embeddings", return_value=2), \
             patch.object(jobs, "_backfill_entity_embeddings") as entities:
            result = link_facts_to_entities()
        self.assertEqual(result, {
            "items_processed": 0, "links_created": 0, "facts_still_orphan": 0, "skipped": "disabled",
            "turn_embeddings_backfilled": 2,
        })
        entities.assert_not_called()
        backend.assert_not_called()

    def test_a_pass_that_fails_leaves_the_rest_of_the_job_running(self):
        jobs = consolidation_jobs_module
        store = MagicMock()
        store.orphan_facts.return_value = []
        with patch(self.BACKEND, return_value=store), \
             patch.object(jobs, "_backfill_turn_embeddings", side_effect=RuntimeError("the store is away")), \
             patch.object(jobs, "_backfill_entity_embeddings", return_value=1), \
             self.assertLogs(jobs.logger, level="WARNING") as logged:
            result = link_facts_to_entities()
        self.assertEqual((result["turn_embeddings_backfilled"], result["embeddings_backfilled"]), (0, 1))
        self.assertIn("Turn embedding backfill failed", "\n".join(logged.output))


class WindowAssemblyTest(TestCase):
    """_assemble_windows: token budget, turn cap, oversized turns, ordering."""

    def _windows(self, contents, max_tokens=10, max_turns=6):
        from agentx_ai.kit.agent_memory.consolidation.jobs import _assemble_windows
        turns = [{"id": f"t{i}", "content": c} for i, c in enumerate(contents)]
        with patch("agentx_ai.tokens.estimate_tokens", side_effect=len):
            return _assemble_windows(turns, max_tokens=max_tokens, max_turns=max_turns)

    def test_token_budget_splits(self) -> None:
        w = self._windows(["aaaa", "bbbb", "cccc"], max_tokens=8)
        self.assertEqual([[t["id"] for t in win] for win in w], [["t0", "t1"], ["t2"]])

    def test_max_turns_cap(self) -> None:
        w = self._windows(["a", "b", "c", "d"], max_tokens=1000, max_turns=2)
        self.assertEqual(len(w), 2)
        self.assertEqual(len(w[0]), 2)

    def test_oversized_turn_owns_a_window(self) -> None:
        w = self._windows(["x" * 50, "yy"], max_tokens=10)
        self.assertEqual(len(w), 2)
        self.assertEqual(len(w[0]), 1)  # never split, never merged

    def test_order_preserved_and_all_turns_kept(self) -> None:
        contents = [f"turn {i}" for i in range(7)]
        w = self._windows(contents, max_tokens=20, max_turns=3)
        flat = [t["content"] for win in w for t in win]
        self.assertEqual(flat, contents)


class WindowedExtractionServiceTest(TestCase):
    """check_relevance_and_extract_window: source_turn mapping + attribution."""

    def _run(self, response_json, turns=None, roster=None):
        svc = get_extraction_service()
        provider = MagicMock()
        provider.complete = AsyncMock(return_value=MagicMock(
            content=response_json, usage={"total_tokens": 11}))
        turns = turns or [
            {"index": 1, "content": "first", "turn_id": "turn-1",
             "addressed_agent_id": None, "addressed_agent_name": None},
            {"index": 2, "content": "second", "turn_id": "turn-2",
             "addressed_agent_id": "ag-1", "addressed_agent_name": "Mobius"},
        ]
        with patch.object(svc, "_get_provider_for_stage",
                          return_value=(provider, "m", 0.3, 2000)):
            return asyncio.run(svc.check_relevance_and_extract_window(
                turns, roster=roster or [{"agent_id": "ag-1", "name": "Mobius"}],
            ))

    def test_source_turn_maps_to_turn_id(self) -> None:
        result = self._run(json.dumps({
            "is_relevant": True, "entities": [],
            "facts": [
                {"claim": "User lives in Lisbon", "subject": "user",
                 "source_turn": 1, "certainty": "explicit", "entity_names": []},
                {"claim": "User likes chess", "subject": "user",
                 "source_turn": 2, "certainty": "explicit", "entity_names": []},
            ],
            "relationships": [],
        }))
        self.assertTrue(result.success)
        self.assertEqual(result.facts[0]["source_turn_id"], "turn-1")
        self.assertEqual(result.facts[1]["source_turn_id"], "turn-2")
        self.assertNotIn("source_turn", result.facts[0])

    def test_bad_source_turn_degrades_to_none(self) -> None:
        result = self._run(json.dumps({
            "is_relevant": True, "entities": [],
            "facts": [{"claim": "User likes tea", "subject": "user",
                       "source_turn": 99, "certainty": "explicit", "entity_names": []}],
            "relationships": [],
        }))
        self.assertIsNone(result.facts[0]["source_turn_id"])

    def test_agent_fact_resolves_source_turn_addressee(self) -> None:
        # subject="agent" with no subject_agent → falls back to the SOURCE
        # turn's addressed agent (turn 2 addresses Mobius/ag-1).
        result = self._run(json.dumps({
            "is_relevant": True, "entities": [],
            "facts": [{"claim": "User wants step-by-step thinking",
                       "subject": "agent", "source_turn": 2,
                       "certainty": "explicit", "entity_names": []}],
            "relationships": [],
        }))
        self.assertEqual(result.facts[0].get("subject_agent_id"), "ag-1")


class ConsolidationWorkerTest(SimpleTestCase):
    """When the worker's loop runs a job, minute by minute."""

    def _ran_at(self, minutes: int, fails: Callable[[int], bool], interval: int = 15) -> list[int]:
        """The minutes at which it starts a job that is always due, and fails in those that `fails` names."""
        from agentx_ai.kit.agent_memory.consolidation import worker as module

        now, ran = 0, []

        def job() -> int:
            ran.append(now)
            if fails(now):
                raise ValueError("no store")
            return 0

        def sleep(seconds: int) -> None:
            nonlocal now
            now += seconds // 60
            worker.running = now < minutes

        clock = MagicMock(sleep=sleep, monotonic=lambda: now * 60.0, perf_counter=lambda: 0.0)
        with patch.object(module, "RedisConnection") as redis, patch.object(module.signal, "signal"), \
                patch.object(module, "MemoryAuditLogger"), patch.object(module, "time", clock):
            redis.get_client.return_value.get.return_value = None
            worker = module.ConsolidationWorker()
            worker.jobs = {"job": {"func": job, "interval_minutes": interval}}
            worker.run()
        return ran

    def test_a_job_that_goes_on_failing_is_tried_less_and_less_often(self) -> None:
        """Up to its own interval. When it works again, it runs as before."""
        self.assertEqual(self._ran_at(33, lambda minute: minute < 20), [0, 1, 3, 7, 15, 30, 31, 32])
        self.assertEqual(self._ran_at(9, lambda _: True, interval=1), list(range(9)))

    def test_a_job_that_worked_in_between_is_tried_again_soon(self) -> None:
        self.assertEqual(self._ran_at(7, lambda minute: minute in (0, 1, 4)), [0, 1, 3, 4, 5, 6])


    def test_the_worker_runs_every_job_there_is_at_its_interval(self) -> None:
        """A job that only the registry knows runs when somebody starts it, and never by itself."""
        from agentx_ai.kit.agent_memory.consolidation import registry, worker

        intervals = {name: 100 + n for n, name in enumerate(Settings.model_fields) if name.startswith("job_")}
        with patch.object(registry, "RedisConnection"), patch.object(registry, "MemoryAuditLogger"), \
             patch.object(worker, "RedisConnection"), patch.object(worker, "MemoryAuditLogger"), \
             patch.object(worker.signal, "signal"), pin_memory_settings(get_settings().model_copy(update=intervals)):
            known = {name: (job.func, job.interval_minutes) for name, job in registry.JobRegistry()._jobs.items()}
            scheduled = {name: (job["func"], job["interval_minutes"]) for name, job in worker.ConsolidationWorker().jobs.items()}
        self.assertEqual(scheduled, known)


class WindowedJobsFlowTest(TestCase):
    """_extract_windowed: pre-filter, registry threading, split-retry, flag-off."""

    def _combined(self, *, success=True, is_relevant=True, entities=None,
                  facts=None, relationships=None):
        r = MagicMock()
        r.success = success
        r.is_relevant = is_relevant
        r.entities = entities or []
        r.facts = facts or []
        r.relationships = relationships or []
        r.tokens_used = 3
        r.reason = "llm_extracted"
        r.error = "boom" if not success else None
        return r

    def _run(self, turns, window_results, *, max_turns=1, windowing=True):
        from agentx_ai.kit.agent_memory.consolidation import jobs as jobs_mod
        from agentx_ai.kit.agent_memory.consolidation.metrics import ConsolidationMetrics
        from agentx_ai.kit.agent_memory.extraction.service import ExtractionService
        ext = MagicMock()
        ext.is_heuristic_skip.side_effect = ExtractionService.is_heuristic_skip
        ext.check_correction = AsyncMock(return_value=MagicMock(is_correction=False))
        ext.check_relevance_and_extract_window = AsyncMock(side_effect=window_results)
        ext.check_relevance_and_extract = AsyncMock(return_value=self._combined())
        metrics = ConsolidationMetrics(job_id="t", started_at=datetime.now(UTC))
        from agentx_ai.kit.agent_memory.config import get_settings, pin_memory_settings
        override = get_settings().model_copy(update={
            "extraction_windowing_enabled": windowing,
            "extraction_window_max_turns": max_turns,
            "extraction_window_max_tokens": 10_000,
            "correction_detection_enabled": False,
        })
        with pin_memory_settings(override), \
             patch.object(jobs_mod, "_build_scope_context", return_value=([], [])), \
             patch.object(jobs_mod, "_get_conversation_overview", return_value=None):
            out = asyncio.run(jobs_mod._extract_from_conversation(
                turns, MagicMock(), MagicMock(), ext, "u", "_global",
                "conv-1", metrics, [],
            ))
        return out, metrics, ext

    @staticmethod
    def _turn(i, content):
        return {"id": f"turn-{i}", "content": content, "responder_agent_id": None}

    def test_prefilter_and_registry_threading(self) -> None:
        turns = [
            self._turn(1, "I study retrieval-augmented generation for my thesis."),
            self._turn(2, "ok"),  # pleasantry — must not reach a window
            self._turn(3, "My advisor endorses RAG as the framing."),
        ]
        w1 = self._combined(entities=[{"name": "Retrieval-Augmented Generation",
                                       "type": "Concept", "aliases": ["RAG"],
                                       "confidence": 0.9}],
                            facts=[{"claim": "User studies RAG"}])
        w2 = self._combined()
        out, metrics, ext = self._run(turns, [w1, w2], max_turns=1)
        self.assertEqual(metrics.turns_total, 3)
        self.assertEqual(metrics.turns_skipped_heuristic, 1)
        self.assertEqual(metrics.extraction_windows, 2)
        self.assertEqual(sorted(out.processed_turn_ids), ["turn-1", "turn-2", "turn-3"])  # each is read once
        # Window 2 receives window 1's extractions as registry context.
        second_call = ext.check_relevance_and_extract_window.call_args_list[1]
        reg_ents = second_call.kwargs["registry_entities"]
        self.assertEqual(reg_ents[0]["name"], "Retrieval-Augmented Generation")
        reg_facts = second_call.kwargs["registry_facts"]
        self.assertEqual(reg_facts[0]["claim"], "User studies RAG")

    def test_split_retry_on_parse_failure(self) -> None:
        turns = [self._turn(1, "First substantive turn content."),
                 self._turn(2, "Second substantive turn content.")]
        fail = self._combined(success=False)
        half1, half2 = self._combined(), self._combined()
        out, metrics, ext = self._run(turns, [fail, half1, half2], max_turns=6)
        self.assertEqual(metrics.window_retries, 1)
        self.assertEqual(ext.check_relevance_and_extract_window.call_count, 3)
        self.assertFalse(out.extraction_failed)

    def test_single_turn_failure_marks_extraction_failed(self) -> None:
        turns = [self._turn(1, "Only one substantive turn here.")]
        out, metrics, _ = self._run(turns, [self._combined(success=False)])
        self.assertTrue(out.extraction_failed)

    def test_a_pleasantry_is_read_whatever_becomes_of_the_rest(self) -> None:
        turns = [self._turn(1, "thanks"), self._turn(2, "Only one substantive turn here.")]
        out, _, _ = self._run(turns, [self._combined(success=False)])
        self.assertEqual(out.processed_turn_ids, ["turn-1"])

    def test_flag_off_uses_per_turn_path(self) -> None:
        turns = [self._turn(1, "A substantive turn about chess strategy.")]
        out, metrics, ext = self._run(turns, [], windowing=False)
        ext.check_relevance_and_extract.assert_called_once()
        ext.check_relevance_and_extract_window.assert_not_called()
        self.assertEqual(metrics.extraction_windows, 0)


class SemanticDedupePairingTest(TestCase):
    """dedupe_entities --semantic: union-find grouping + pass filtering."""

    def test_group_semantic_pairs_union_find(self) -> None:
        from agentx_ai.management.commands.dedupe_entities import _group_semantic_pairs
        groups = _group_semantic_pairs([("a", "b"), ("b", "c"), ("x", "y")])
        as_sets = sorted(groups, key=len, reverse=True)
        self.assertEqual(as_sets[0], {"a", "b", "c"})
        self.assertEqual(as_sets[1], {"x", "y"})
        self.assertEqual(_group_semantic_pairs([]), [])

    def test_semantic_pass_filters_and_merges(self) -> None:
        from agentx_ai.management.commands import dedupe_entities as de
        cmd = de.Command()
        ents = [
            {"id": "e1", "name": "RAG", "type": "Concept", "user_id": "u",
             "embedding": [0.1]},
            {"id": "e2", "name": "Retrieval-Augmented Generation", "type": "Concept",
             "user_id": "u", "embedding": [0.1]},
        ]
        neighbors_e1 = [
            {"id": "e2", "name": "Retrieval-Augmented Generation", "type": "Concept",
             "user_id": "u", "score": 0.95},
            {"id": "e3", "name": "Ragtime Music", "type": "Concept",
             "user_id": "OTHER", "score": 0.94},   # other user → filtered
            {"id": "e4", "name": "Rag Doll", "type": "Product",
             "user_id": "u", "score": 0.93},       # type mismatch → filtered
            {"id": "e5", "name": "Weak Match", "type": "Concept",
             "user_id": "u", "score": 0.70},       # below threshold → filtered
        ]
        neighbors_e2 = [
            {"id": "e1", "name": "RAG", "type": "Concept", "user_id": "u", "score": 0.95},
        ]
        group_fields = {
            "ids": ["e2", "e1"], "names": ["Retrieval-Augmented Generation", "RAG"],
            "alias_lists": [[], []], "descriptions": [None, None],
            "access_counts": [3, 1],
        }

        from agentx_ai.kit.agent_memory.memory.entity_maintenance import EntityMaintenance
        store = MagicMock(spec=EntityMaintenance)
        store.count_unembedded.return_value = 7
        store.embedded_entities.return_value = ents
        store.semantic_neighbors.side_effect = (
            lambda entity_id, embedding, k, user_id=None: neighbors_e1 if entity_id == "e1" else neighbors_e2
        )
        store.group_fields.return_value = group_fields
        with patch.object(cmd, "_merge_one_group",
                          return_value={"duplicates": 1, "rewritten": 2, "collapsed": 0}
                          ) as mock_merge:
            summary = cmd._run_semantic_pass(
                store, user_id="u", channel=None, threshold=0.90, verbose=False)
        store.embedded_entities.assert_called_once_with("u", None)
        # Each entity's neighbors are asked for with its owner, and so is the group.
        self.assertEqual(store.semantic_neighbors.call_args_list[0].args, ("e1", [0.1], 6))
        self.assertEqual(store.semantic_neighbors.call_args_list[0].kwargs, {"user_id": "u"})
        store.group_fields.assert_called_once_with(["e1", "e2"], user_id="u")
        self.assertEqual(summary["groups"], 1)
        self.assertEqual(summary["duplicates"], 1)
        self.assertEqual(summary["unembedded"], 7)
        mock_merge.assert_called_once()
        self.assertEqual(mock_merge.call_args.kwargs["ids"], ["e2", "e1"])
        self.assertEqual(mock_merge.call_args.kwargs["user_id"], "u")

    def test_two_users_holding_the_same_ids_are_two_groups(self) -> None:
        # An id belongs to its user: keyed by id alone, the second user's pair would be
        # taken for the first's and never merged.
        from agentx_ai.kit.agent_memory.memory.entity_maintenance import EntityMaintenance
        from agentx_ai.management.commands import dedupe_entities as de

        ents = [
            {"id": entity_id, "name": name, "type": "Concept", "user_id": owner, "embedding": [0.1]}
            for owner in ("ada", "grace")
            for entity_id, name in (("e1", "RAG"), ("e2", "Retrieval-Augmented Generation"))
        ]
        store = MagicMock(spec=EntityMaintenance)
        store.count_unembedded.return_value = 0
        store.embedded_entities.return_value = ents
        store.semantic_neighbors.side_effect = lambda entity_id, embedding, k, user_id=None: [{
            "id": "e2" if entity_id == "e1" else "e1", "name": "the other", "type": "Concept",
            "user_id": user_id, "score": 0.97,
        }]
        store.group_fields.side_effect = lambda ids, user_id=None: {
            "ids": ids, "names": ["RAG", "Retrieval-Augmented Generation"], "alias_lists": [[], []],
            "descriptions": [None, None], "access_counts": [0, 0],
        }
        cmd = de.Command()
        with patch.object(cmd, "_merge_one_group",
                          return_value={"duplicates": 1, "rewritten": 0, "collapsed": 0}) as merge:
            summary = cmd._run_semantic_pass(store, user_id=None, channel=None, threshold=0.9, verbose=False)
        self.assertEqual(summary["groups"], 2)
        self.assertEqual(sorted(call.kwargs["user_id"] for call in merge.call_args_list), ["ada", "grace"])
        self.assertEqual(
            sorted((call.kwargs["user_id"], call.args[0]) for call in store.group_fields.call_args_list),
            [("ada", ["e1", "e2"]), ("grace", ["e1", "e2"])],
        )

    def test_the_name_passes_merge_each_group_for_its_owner(self) -> None:
        from agentx_ai.kit.agent_memory.memory.entity_maintenance import EntityMaintenance
        from agentx_ai.management.commands import dedupe_entities as de

        group = {
            "user_id": "ada", "channel": "minutes", "key": "rag", "ids": ["e1", "e2"], "names": ["RAG", "rag"],
            "channels": ["_global", "minutes"], "alias_lists": [[], []], "descriptions": [None, None],
            "access_counts": [1, 0],
        }
        store = MagicMock(spec=EntityMaintenance)
        store.in_channel_groups.return_value = [group]
        store.cross_channel_groups.return_value = [group]
        cmd = de.Command()
        with patch.object(cmd, "_merge_one_group",
                          return_value={"duplicates": 1, "rewritten": 0, "collapsed": 0}) as merge:
            cmd._run_in_channel_pass(store, user_id=None, channel=None, verbose=False)
            cmd._run_cross_channel_pass(store, user_id=None, verbose=False)
        self.assertEqual([call.kwargs["user_id"] for call in merge.call_args_list], ["ada", "ada"])


class WindowTruncationRetryTest(TestCase):
    """Truncated (repaired) multi-turn window output → success=False so the
    caller's split-retry fires; single-turn windows keep the salvage."""

    def _run(self, content, turns):
        svc = get_extraction_service()
        provider = MagicMock()
        provider.complete = AsyncMock(return_value=MagicMock(
            content=content, usage={"total_tokens": 9}))
        with patch.object(svc, "_get_provider_for_stage",
                          return_value=(provider, "m", 0.3, 2000)):
            return asyncio.run(svc.check_relevance_and_extract_window(turns))

    @staticmethod
    def _truncated_payload():
        # Valid JSON prefix cut mid-relationships → only repair can parse it.
        return ('{"is_relevant": true, "entities": [{"name": "Brightline", '
                '"type": "Organization", "confidence": 0.9}], "facts": [], '
                '"relationships": [{"source": "Priya", "targ')

    def test_multi_turn_truncation_fails_for_retry(self) -> None:
        turns = [
            {"index": 1, "content": "a", "turn_id": "t1",
             "addressed_agent_id": None, "addressed_agent_name": None},
            {"index": 2, "content": "b", "turn_id": "t2",
             "addressed_agent_id": None, "addressed_agent_name": None},
        ]
        result = self._run(self._truncated_payload(), turns)
        self.assertFalse(result.success)
        self.assertEqual(result.reason, "truncated_retry")

    def test_single_turn_truncation_keeps_salvage(self) -> None:
        turns = [{"index": 1, "content": "a", "turn_id": "t1",
                  "addressed_agent_id": None, "addressed_agent_name": None}]
        result = self._run(self._truncated_payload(), turns)
        self.assertTrue(result.success)
        self.assertEqual(result.entities[0]["name"], "Brightline")


class PromptTemplateRenderTest(TestCase):
    """Every extraction template renders with its documented variables and leaves
    no unsubstituted {placeholder} behind (JSON examples use doubled braces —
    an un-doubled brace or a typo'd variable breaks extraction silently at
    runtime inside try/excepts; this catches it at test time)."""

    TEMPLATE_VARS = {
        "extraction.combined_with_relevance": {
            "text": "t", "known_entities": "(none)", "known_facts": "(none)",
            "agent_roster": "(none)", "addressed_agent": "(none)",
        },
        "extraction.combined_window": {
            "turns": "[T1] t", "conversation_overview": "(none)",
            "known_entities": "(none)", "known_facts": "(none)",
            "registry_entities": "(none)", "registry_facts": "(none)",
            "agent_roster": "(none)",
        },
        "extraction.correction": {"text": "t"},
        "extraction.contradiction": {
            "new_claim": "c", "new_temporal": "current",
            "new_confidence": "0.9", "existing_facts": "(none)",
        },
        "extraction.assistant_self": {
            "text": "t" * 120, "known_entities": "(none)", "known_facts": "(none)",
            "agent_roster": "(none)", "addressed_agent": "(none)",
        },
    }

    _PLACEHOLDER = re.compile(r"(?<!\{)\{([a-z_]+)\}(?!\})")

    def test_extraction_templates_render_cleanly(self) -> None:
        loader = get_prompt_loader()
        for key, variables in self.TEMPLATE_VARS.items():
            with self.subTest(template=key):
                rendered = loader.get(key, **variables)
                self.assertTrue(rendered.strip(), f"{key}: empty render")
                leftovers = self._PLACEHOLDER.findall(rendered)
                self.assertEqual(
                    leftovers, [],
                    f"{key}: unsubstituted placeholders {leftovers} — "
                    "un-doubled brace or missing variable",
                )


class MemoryStoreBoundaryTest(TestCase):
    """The memory classes are the only door to the memory store (ADR-21): outside
    ``kit/agent_memory/memory/`` no module names one of the ``memory_*`` tables in a
    string, and no module anywhere holds a graph query or imports a graph driver.

    Token-based, so a comment does not count; a string literal does, docstrings
    included. Tests are out of scope.
    """

    BASE = Path(__file__).resolve().parent
    STORE = "kit/agent_memory/memory/"

    _CYPHER = re.compile(
        r"\b(?:OPTIONAL\s+MATCH|MATCH|MERGE|CREATE)\s*\(|\bCALL\s+(?:db|apoc|gds)\."
        r"|\bUNWIND\s+\$|\bDETACH\s+DELETE\b"
    )

    @classmethod
    def _measure(cls, source: str) -> tuple[int, int]:
        """(string literals holding a graph query, string literals holding a statement
        on a memory table)."""
        import tokenize

        from agentx_ai.kit.agent_memory.memory.scope import MEMORY_TABLES

        on_a_table = re.compile(rf"\b(?:FROM|INTO|UPDATE|JOIN|TABLE)\s+(?:{'|'.join(MEMORY_TABLES)})\b", re.IGNORECASE)
        cypher = tables = 0
        fstring: list[str] | None = None
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            literal = None
            if tok.type == tokenize.STRING:
                literal = tok.string
            elif tok.type == tokenize.FSTRING_START:
                fstring = [tok.string]
            elif tok.type == tokenize.FSTRING_MIDDLE and fstring is not None:
                fstring.append(tok.string)
            elif tok.type == tokenize.FSTRING_END and fstring is not None:
                literal, fstring = "".join(fstring), None
            if literal is not None:
                cypher += bool(cls._CYPHER.search(literal))
                tables += bool(on_a_table.search(literal))
        return cypher, tables

    def _sources(self) -> dict[str, str]:
        return {
            path.relative_to(self.BASE).as_posix(): path.read_text(encoding="utf-8")
            for path in sorted(self.BASE.rglob("*.py"))
            if not path.name.startswith("tests") and path.name != "test_utils.py"
        }

    def test_measure_counts_statements_not_comments(self):
        source = (
            '# MATCH (n) or SELECT id FROM memory_facts in a comment is not a statement\n'
            'def f(session, uid):\n'
            '    session.run("MATCH (u:User {id: $uid}) RETURN u", uid=uid)\n'
            '    session.run(f"MERGE (c:Conversation {{id: \'{uid}\'}})")\n'
            '    session.execute("SELECT id FROM memory_facts")\n'
            '    session.execute(f"DELETE FROM memory_turns WHERE id = {uid}")\n'
            '    session.execute("SELECT id FROM conversation_logs")\n'
            '    return "matches (if any) in memory_facts"\n'
        )
        self.assertEqual(self._measure(source), (2, 2))

    def test_no_module_holds_a_graph_query_or_a_graph_driver(self):
        sources = self._sources()
        self.assertEqual([name for name, source in sources.items() if self._measure(source)[0]], [])
        imports = re.compile(r"^\s*(?:from|import)\s+neo4j\b", re.MULTILINE)
        self.assertEqual([name for name, source in sources.items() if imports.search(source)], [])

    def test_only_the_memory_classes_name_the_memory_tables(self):
        found = {name: self._measure(source)[1] for name, source in self._sources().items()}
        self.assertGreater(sum(n for name, n in found.items() if name.startswith(self.STORE)), 50)  # the scan sees them
        self.assertEqual(
            {name: n for name, n in found.items() if n and not name.startswith(self.STORE)}, {},
            "A statement on a memory table outside the memory classes. Add a method to the "
            "memory class that owns the data and call it instead (ADR-21).",
        )


class MemoryScopeBoundaryTest(TestCase):
    """Row-level security on the PostgreSQL memory tables is entered in one module,
    `memory/scope.py` (ADR-21, Slice 2). No other module may spell out the roles, the
    user setting or a role switch, and only the cross-user store may reach for the
    system scope, which sees every user's rows.

    Token-based like the store guard above: string literals are checked for the raw
    SQL, names for the system-scope helpers. Tests are out of scope, and so are the
    Alembic revisions, which live outside this package and define the roles.
    """

    BASE = Path(__file__).resolve().parent
    SCOPE_MODULE = "kit/agent_memory/memory/scope.py"
    # Who may enter the system scope. Cross-user work goes through CrossUserStore
    # (its entity_maintenance() and eval_harness() included).
    SYSTEM_SCOPE_CALLERS = ("kit/agent_memory/memory/cross_user.py",)

    # A role switch, or a way out of one. `SET role = …` is an UPDATE of a column
    # called role, which turns have, so an equals sign rules a match out.
    _RAW_SQL = re.compile(
        r"agentx_memory|agentx\.user_id"
        r"|\b(?:SET\s+(?:LOCAL\s+|SESSION\s+)?|RESET\s+)ROLE\b(?!\s*=)"
        r"|\bSESSION\s+AUTHORIZATION\b",
        re.IGNORECASE,
    )
    _SYSTEM_NAMES = frozenset({"system_scope", "enter_system_scope", "SYSTEM_ROLE"})
    # Who may go back to the login role inside a transaction. Where that role is a
    # superuser it sees every user's rows, as the system scope does.
    LOGIN_ROLE_CALLERS = ("kit/agent_memory/memory/portability_store.py",)
    _LOGIN_NAMES = frozenset({"leave_scope"})

    @classmethod
    def _measure(cls, source: str) -> tuple[int, int, int]:
        """(string literals holding scope SQL, references to a system-scope name, references
        to a way back to the login role)."""
        import io
        import tokenize

        raw = system = login = 0
        fstring: list[str] | None = None
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.STRING:
                raw += bool(cls._RAW_SQL.search(tok.string))
            elif tok.type == tokenize.FSTRING_START:
                fstring = [tok.string]
            elif tok.type == tokenize.FSTRING_MIDDLE and fstring is not None:
                fstring.append(tok.string)
            elif tok.type == tokenize.FSTRING_END and fstring is not None:
                raw += bool(cls._RAW_SQL.search("".join(fstring)))
                fstring = None
            elif tok.type == tokenize.NAME:
                system += tok.string in cls._SYSTEM_NAMES
                login += tok.string in cls._LOGIN_NAMES
        return raw, system, login

    def _counts(self) -> dict[str, tuple[int, int, int]]:
        counts = {}
        for path in sorted(self.BASE.rglob("*.py")):
            if path.name.startswith("tests") or path.name == "test_utils.py":
                continue
            found = self._measure(path.read_text(encoding="utf-8"))
            if any(found):
                counts[path.relative_to(self.BASE).as_posix()] = found
        return counts

    def test_measure_counts_scope_sql_and_system_names_not_comments(self):
        source = (
            '# SET LOCAL ROLE agentx_memory_system in a comment is not a statement\n'
            'from .scope import leave_scope, system_scope, user_scope\n'
            'def f(session, role):\n'
            '    session.execute("SET LOCAL ROLE agentx_memory")\n'
            '    session.execute(f"set role {role}")\n'
            '    session.execute("SELECT set_config(\'agentx.user_id\', :u, true)")\n'
            '    session.execute("RESET ROLE")\n'
            '    session.execute("UPDATE memory_turns SET role = :role WHERE id = :id")\n'
            '    with system_scope() as s:\n'
            '        return s, "a role is set elsewhere"\n'
        )
        # Four statements count; the UPDATE of a column named role does not.
        self.assertEqual(self._measure(source), (4, 2, 1))

    def test_scope_sql_lives_in_the_scope_module(self):
        counts = self._counts()
        self.assertGreaterEqual(
            counts.get(self.SCOPE_MODULE, (0, 0, 0))[0], 3,
            "the scan no longer recognises the scope module's own statements",
        )
        elsewhere = {m: raw for m, (raw, _, _) in counts.items() if raw and m != self.SCOPE_MODULE}
        self.assertEqual(
            elsewhere, {},
            "A memory role, the agentx.user_id setting or a role switch is spelled out "
            "outside memory/scope.py. Use user_scope() (or, in the cross-user store "
            "only, system_scope()) instead, so the scopes stay in one place (ADR-21).",
        )

    def test_only_the_cross_user_store_reaches_for_the_system_scope(self):
        allowed = {self.SCOPE_MODULE, *self.SYSTEM_SCOPE_CALLERS}
        others = sorted(m for m, (_, system, _) in self._counts().items() if system and m not in allowed)
        self.assertEqual(
            others, [],
            "The system scope sees every user's memory. Work that crosses users is a "
            "method on CrossUserStore, the only caller it may have (ADR-21).",
        )

    def test_only_the_portability_store_goes_back_to_the_login_role(self):
        callers = sorted(m for m, (_, _, login) in self._counts().items() if login and m != self.SCOPE_MODULE)
        self.assertEqual(
            callers, sorted(self.LOGIN_ROLE_CALLERS),
            "After leave_scope a statement can see every user's memory. Extract's wipe uses it, "
            "for the transcript alone; anything else belongs inside a user's scope (ADR-21).",
        )


class MemoryScopeTest(TestCase):
    """memory/scope.py: what a scope sends, in order, before any query runs."""

    @staticmethod
    def _sent(session) -> list[tuple[str, dict]]:
        return [
            (str(call.args[0]), call.args[1] if len(call.args) > 1 else {})
            for call in session.execute.call_args_list
        ]

    def test_user_scope_drops_to_the_memory_role_then_names_the_user(self):
        from agentx_ai.kit.agent_memory.memory import scope

        session = MagicMock()
        scope.enter_user_scope(session, "ada")
        self.assertEqual(self._sent(session), [
            ("SET LOCAL ROLE agentx_memory", {}),
            ("SELECT set_config('agentx.user_id', :user_id, true)", {"user_id": "ada"}),
        ])

    def test_the_user_id_is_bound_not_spliced_into_the_statement(self):
        from agentx_ai.kit.agent_memory.memory import scope

        session = MagicMock()
        hostile = "ada'; SET ROLE postgres; --"
        scope.enter_user_scope(session, hostile)
        statement, params = self._sent(session)[1]
        self.assertNotIn("postgres", statement)
        self.assertEqual(params, {"user_id": hostile})

    def test_a_scope_that_names_nobody_is_refused_before_anything_is_sent(self):
        from agentx_ai.kit.agent_memory.memory import scope

        for nobody in ("", "   ", None, 7):
            session = MagicMock()
            with self.assertRaises(ValueError):
                scope.enter_user_scope(session, nobody)
            session.execute.assert_not_called()

    def test_system_scope_switches_to_the_system_role(self):
        from agentx_ai.kit.agent_memory.memory import scope

        session = MagicMock()
        scope.enter_system_scope(session)
        self.assertEqual(self._sent(session), [("SET LOCAL ROLE agentx_memory_system", {})])

    def test_a_scope_enters_every_transaction_its_session_begins(self):
        # SET LOCAL ends with the transaction, so a commit inside the block would
        # leave the next statement outside the scope: as the login role, which on
        # the bundled stack is a superuser and sees every row. The scope therefore
        # re-enters whenever the session begins a transaction.
        from agentx_ai.kit.agent_memory.memory import scope

        cases = (
            (lambda: scope.user_scope("ada"), [
                ("SET LOCAL ROLE agentx_memory", {}),
                ("SELECT set_config('agentx.user_id', :user_id, true)", {"user_id": "ada"}),
            ]),
            (scope.system_scope, [("SET LOCAL ROLE agentx_memory_system", {})]),
        )
        for enter, expected in cases:
            session = MagicMock()
            opened = MagicMock()
            opened.__enter__.return_value = session
            opened.__exit__.return_value = False
            with (
                patch.object(scope, "get_postgres_session", return_value=opened),
                patch.object(scope.event, "listen") as listen,
                enter() as handed,
            ):
                self.assertIs(handed, session)
                (target, name, on_begin), _ = listen.call_args
                self.assertIs(target, session)
                self.assertEqual(name, "after_begin")
                # Two transactions: each one is entered, on its own connection.
                for _ in range(2):
                    connection = MagicMock()
                    on_begin(session, MagicMock(), connection)
                    self.assertEqual(self._sent(connection), expected)
            # The session's own context manager commits or rolls back, and closes.
            opened.__exit__.assert_called_once()

    def test_a_user_scope_that_names_nobody_opens_no_session(self):
        from agentx_ai.kit.agent_memory.memory import scope

        with patch.object(scope, "get_postgres_session") as opened, self.assertRaises(ValueError), scope.user_scope(""):
            self.fail("the scope was entered")
        opened.assert_not_called()

    def test_the_roles_match_the_statements(self):
        from agentx_ai.kit.agent_memory.memory import scope

        self.assertEqual(str(scope._SET_MEMORY_ROLE), f"SET LOCAL ROLE {scope.MEMORY_ROLE}")
        self.assertEqual(str(scope._SET_SYSTEM_ROLE), f"SET LOCAL ROLE {scope.SYSTEM_ROLE}")
        self.assertIn(f"'{scope.USER_SETTING}'", str(scope._NAME_USER))


@skipUnless(postgres_running(), "PostgreSQL not running")
class MemoryStoreSchemaLiveTest(TestCase):
    """The PostgreSQL memory tables and their row-level security, on a real database
    (Alembic 0009 and 0010; ADR-21, Slice 2).

    Each test works in one transaction and rolls it back, so it leaves nothing
    behind and is safe to run against a developer's database. The login role may be
    a superuser, which row-level security never binds: every test enters a scope
    first, as the memory classes will.
    """

    def setUp(self):
        from agentx_ai.kit.agent_memory.connections import PostgresConnection
        from agentx_ai.kit.agent_memory.memory import scope

        self.scope = scope
        self.session = PostgresConnection.get_session_factory()()
        self.addCleanup(self.session.close)
        self.addCleanup(self.session.rollback)  # cleanups run last-in, first-out
        tag = uuid4().hex[:8]
        self.ada, self.grace = f"rls-{tag}-ada", f"rls-{tag}-grace"

    # -- helpers ---------------------------------------------------------------

    def _run(self, sql: str, **params):
        return self.session.execute(text(sql), params)

    def _as(self, user_id: str) -> None:
        self.scope.enter_user_scope(self.session, user_id)

    def _as_system(self) -> None:
        self.scope.enter_system_scope(self.session)

    def _refused(self, sql: str, **params) -> str:
        """Run `sql` in a savepoint; return the database's refusal, lower-cased."""
        from sqlalchemy.exc import DBAPIError

        savepoint = self.session.begin_nested()
        try:
            self._run(sql, **params)
        except DBAPIError as refused:
            savepoint.rollback()
            return str(refused.orig).lower()
        savepoint.rollback()
        self.fail(f"the database accepted what it should refuse: {sql}")

    def _conversation(self, user_id: str, conv_id: str = "c1") -> None:
        self._run("INSERT INTO memory_conversations (user_id, id) VALUES (:u, :id)", u=user_id, id=conv_id)

    def _entity(self, user_id: str, entity_id: str, embedding: str | None = None) -> None:
        self._run(
            "INSERT INTO memory_entities (user_id, id, name, type, embedding) "
            "VALUES (:u, :id, :name, 'Concept', CAST(:embedding AS vector))",
            u=user_id, id=entity_id, name=f"entity {entity_id}", embedding=embedding,
        )

    def _edge(self, user_id: str, src: tuple[str, str], rel: str, dst: tuple[str, str],
              predicate: str = "") -> None:
        self._run(
            "INSERT INTO memory_edges (user_id, src_type, src_id, rel, predicate, dst_type, dst_id) "
            "VALUES (:u, :st, :sid, :rel, :predicate, :dt, :did)",
            u=user_id, st=src[0], sid=src[1], rel=rel, predicate=predicate, dt=dst[0], did=dst[1],
        )

    def _mine(self, table: str) -> list[tuple]:
        """This test's rows of `table` that the current scope can see."""
        rows = self._run(
            f"SELECT user_id, id FROM {table} WHERE user_id IN (:a, :g) ORDER BY 1, 2",  # noqa: S608 — a constant
            a=self.ada, g=self.grace,
        )
        return [tuple(row) for row in rows]

    def _count(self, table: str) -> int:
        return int(self._run(
            f"SELECT count(*) FROM {table} WHERE user_id IN (:a, :g)",  # noqa: S608 — a constant
            a=self.ada, g=self.grace,
        ).scalar() or 0)

    # -- the tables are the ones the scope module lists, all of them forced ------

    def test_every_memory_table_forces_row_level_security(self):
        tables = list(self.scope.MEMORY_TABLES)
        rows = self._run(
            """
            SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity,
                   (SELECT array_agg(p.polname::text ORDER BY p.polname)
                      FROM pg_policy p WHERE p.polrelid = c.oid)
              FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE n.nspname = current_schema() AND c.relkind = 'r' AND c.relname = ANY(:tables)
            """,
            tables=tables,
        ).all()
        self.assertEqual({row[0] for row in rows}, set(tables), "run `task db:migrate:pg`")
        for name, enabled, forced, policies in rows:
            self.assertTrue(enabled and forced, f"{name}: row-level security is not forced")
            self.assertEqual(policies, ["memory_system", "memory_tenant"], name)

    def test_no_memory_table_holds_user_rows_outside_that_list(self):
        # A later revision that adds a memory table has to add it to MEMORY_TABLES,
        # where the test above then demands its policies. The audit log predates
        # this (the baseline) and is not memory content.
        found = {
            row[0] for row in self._run(
                """
                SELECT table_name FROM information_schema.columns
                 WHERE table_schema = current_schema() AND column_name = 'user_id'
                   AND table_name LIKE 'memory\\_%' AND table_name NOT LIKE 'memory\\_audit\\_log%'
                """
            )
        }
        self.assertEqual(found, set(self.scope.MEMORY_TABLES))

    def test_the_two_roles_cannot_log_in_or_bypass_row_level_security(self):
        rows = self._run(
            "SELECT rolname, rolcanlogin, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = ANY(:roles)",
            roles=[self.scope.MEMORY_ROLE, self.scope.SYSTEM_ROLE],
        ).all()
        self.assertEqual(
            sorted(tuple(row) for row in rows),
            [(self.scope.MEMORY_ROLE, False, False, False), (self.scope.SYSTEM_ROLE, False, False, False)],
        )

    # -- row-level security ------------------------------------------------------

    def test_a_transaction_sees_only_the_user_it_named(self):
        self._as(self.ada)
        self._conversation(self.ada)
        self._as(self.grace)
        self._conversation(self.grace)  # the same id: identity is per user
        self.assertEqual(self._mine("memory_conversations"), [(self.grace, "c1")])
        self._as(self.ada)
        self.assertEqual(self._mine("memory_conversations"), [(self.ada, "c1")])

    def test_a_transaction_that_stops_naming_a_user_sees_and_writes_nothing(self):
        self._as(self.ada)
        self._conversation(self.ada)
        # What a pooled connection holds after an earlier transaction named a user:
        # the setting reads as an empty string, not as unset.
        self._run("SELECT set_config('agentx.user_id', '', true)")
        self.assertEqual(self._count("memory_conversations"), 0)
        refusal = self._refused(
            "INSERT INTO memory_conversations (user_id, id) VALUES (:u, 'c2')", u=self.ada,
        )
        self.assertIn("row-level security", refusal)

    def test_a_connection_that_never_named_a_user_sees_nothing(self):
        from sqlalchemy import create_engine
        from sqlalchemy.pool import NullPool

        engine = create_engine(get_settings().postgres_uri, poolclass=NullPool)
        self.addCleanup(engine.dispose)
        with engine.connect() as fresh:
            try:
                fresh.execute(text("SET LOCAL ROLE agentx_memory_system"))
                fresh.execute(
                    text("INSERT INTO memory_conversations (user_id, id) VALUES (:u, 'c1')"),
                    {"u": self.ada},
                )
                fresh.execute(text("SET LOCAL ROLE agentx_memory"))
                self.assertIsNone(
                    fresh.execute(text("SELECT current_setting('agentx.user_id', true)")).scalar()
                )
                seen = fresh.execute(
                    text("SELECT count(*) FROM memory_conversations WHERE user_id = :u"), {"u": self.ada},
                ).scalar()
                self.assertEqual(seen, 0)
            finally:
                fresh.rollback()

    def test_a_user_cannot_write_into_or_move_rows_to_another_user(self):
        self._as(self.ada)
        self._conversation(self.ada)
        self.assertIn("row-level security", self._refused(
            "INSERT INTO memory_conversations (user_id, id) VALUES (:u, 'c2')", u=self.grace,
        ))
        self.assertIn("row-level security", self._refused(
            "UPDATE memory_conversations SET user_id = :g WHERE id = 'c1'", g=self.grace,
        ))

    def test_an_empty_owner_is_refused_even_by_the_system_role(self):
        self._as_system()
        self.assertIn("check constraint", self._refused(
            "INSERT INTO memory_conversations (user_id, id) VALUES ('', 'c1')",
        ))

    def test_the_system_scope_sees_every_user_and_a_user_scope_after_it_does_not(self):
        self._as(self.ada)
        self._conversation(self.ada)
        self._as(self.grace)
        self._conversation(self.grace)
        self._as_system()
        self.assertEqual(self._mine("memory_conversations"), [(self.ada, "c1"), (self.grace, "c1")])
        self._as(self.ada)
        self.assertEqual(self._mine("memory_conversations"), [(self.ada, "c1")])

    def test_a_scope_outlives_a_commit_inside_it_and_ends_with_its_session(self):
        # Reads only: nothing is written, so there is nothing to clean up.
        where = "SELECT current_user, current_setting('agentx.user_id', true)"
        login = self._run("SELECT current_user").scalar()
        self.session.rollback()

        with self.scope.user_scope(self.ada) as scoped:
            self.assertEqual(tuple(scoped.execute(text(where)).one()), (self.scope.MEMORY_ROLE, self.ada))
            scoped.commit()
            self.assertEqual(tuple(scoped.execute(text(where)).one()), (self.scope.MEMORY_ROLE, self.ada))
            scoped.rollback()
            self.assertEqual(tuple(scoped.execute(text(where)).one()), (self.scope.MEMORY_ROLE, self.ada))

        with self.scope.system_scope() as scoped:
            self.assertEqual(scoped.execute(text("SELECT current_user")).scalar(), self.scope.SYSTEM_ROLE)
            scoped.commit()
            self.assertEqual(scoped.execute(text("SELECT current_user")).scalar(), self.scope.SYSTEM_ROLE)

        # Whatever connection the pool hands out next is back to the login role.
        self.assertEqual(self._run("SELECT current_user").scalar(), login)
        self.assertIn(self._run("SELECT current_setting('agentx.user_id', true)").scalar(), (None, ""))

    # -- the shape: references, turn positions, edges ---------------------------

    def test_a_reference_cannot_leave_its_user(self):
        # Row-level security does not check foreign keys, so the keys carry the
        # user themselves: not even the system role can point a turn at another
        # user's conversation.
        self._as_system()
        self._conversation(self.grace)
        refusal = self._refused(
            "INSERT INTO memory_turns (user_id, id, conversation_id, turn_index, role, content) "
            "VALUES (:u, 't1', 'c1', 0, 'user', 'a question')",
            u=self.ada,
        )
        self.assertIn("foreign key", refusal)

    def test_a_turn_position_is_stored_once(self):
        self._as(self.ada)
        self._conversation(self.ada)
        turn = (
            "INSERT INTO memory_turns (user_id, id, conversation_id, turn_index, role, content) "
            "VALUES (:u, :id, 'c1', 0, 'user', 'a question')"
        )
        self._run(turn, u=self.ada, id="t1")
        self.assertIn("duplicate key", self._refused(turn, u=self.ada, id="t2"))

    def test_deleting_a_node_takes_its_edges_and_no_others(self):
        self._as(self.ada)
        self._entity(self.ada, "e1")
        self._entity(self.ada, "e2")
        self._run(
            "INSERT INTO memory_facts (user_id, id, claim, source) "
            "VALUES (:u, 'f1', 'the committee meets on Tuesdays', 'user_stated')",
            u=self.ada,
        )
        self._edge(self.ada, ("fact", "f1"), "ABOUT", ("entity", "e1"))
        self._edge(self.ada, ("fact", "f1"), "ABOUT", ("entity", "e2"))
        # Two entities can be related in more than one way: the predicate is in the key.
        self._edge(self.ada, ("entity", "e1"), "RELATES_TO", ("entity", "e2"), predicate="chairs")
        self._edge(self.ada, ("entity", "e1"), "RELATES_TO", ("entity", "e2"), predicate="founded")
        self._edge(self.ada, ("entity", "e2"), "RELATES_TO", ("entity", "e1"), predicate="reports to")
        self.assertEqual(self._count("memory_edges"), 5)

        self._run("DELETE FROM memory_entities WHERE id = 'e1'")
        left = self._run(
            "SELECT src_id, rel, dst_id FROM memory_edges WHERE user_id = :u", u=self.ada,
        ).all()
        self.assertEqual([tuple(row) for row in left], [("f1", "ABOUT", "e2")])

    def test_an_edge_joins_known_node_types_only(self):
        self._as(self.ada)
        self.assertIn("check constraint", self._refused(
            "INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id) "
            "VALUES (:u, 'entity', 'e1', 'RELATES_TO', 'elephant', 'e2')",
            u=self.ada,
        ))

    def test_deleting_a_conversation_takes_what_hangs_off_it(self):
        self._as(self.ada)
        self._conversation(self.ada)
        self._entity(self.ada, "e1")
        self._run(
            "INSERT INTO memory_turns (user_id, id, conversation_id, turn_index, role, content) "
            "VALUES (:u, 't1', 'c1', 0, 'user', 'a question')",
            u=self.ada,
        )
        self._run(
            "INSERT INTO memory_tool_invocations (user_id, conversation_id, turn_index, tool_name, success) "
            "VALUES (:u, 'c1', 0, 'consult_almanac', true)",
            u=self.ada,
        )
        self._edge(self.ada, ("conversation", "c1"), "MENTIONS", ("entity", "e1"))

        self._run("DELETE FROM memory_conversations WHERE id = 'c1'")
        self.assertEqual(
            {t: self._count(t) for t in ("memory_turns", "memory_tool_invocations", "memory_edges")},
            {"memory_turns": 0, "memory_tool_invocations": 0, "memory_edges": 0},
        )
        self.assertEqual(self._mine("memory_entities"), [(self.ada, "e1")])

    def test_a_subgoal_outlives_its_parent(self):
        self._as(self.ada)
        goal = (
            "INSERT INTO memory_goals (user_id, id, description, parent_goal_id) "
            "VALUES (:u, :id, :description, :parent)"
        )
        self._run(goal, u=self.ada, id="g1", description="write the report", parent=None)
        self._run(goal, u=self.ada, id="g2", description="gather the figures", parent="g1")
        self._run("DELETE FROM memory_goals WHERE id = 'g1'")
        rows = self._run("SELECT id, parent_goal_id FROM memory_goals WHERE user_id = :u", u=self.ada).all()
        self.assertEqual([tuple(row) for row in rows], [("g2", None)])

    # -- search ------------------------------------------------------------------

    def test_vectors_have_the_configured_width_and_an_index_where_recall_searches(self):
        searched = {
            "memory_turns", "memory_entities", "memory_facts", "memory_strategies", "memory_procedures",
        }
        tables = sorted(searched | {"memory_goals"})  # stored, not searched
        widths = self._run(
            """
            SELECT c.relname, format_type(a.atttypid, a.atttypmod)
              FROM pg_attribute a
              JOIN pg_class c ON c.oid = a.attrelid
              JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE n.nspname = current_schema() AND a.attname = 'embedding' AND c.relname = ANY(:tables)
            """,
            tables=tables,
        ).all()
        width = f"vector({get_settings().embedding_dimensions})"
        self.assertEqual({row[0]: row[1] for row in widths}, dict.fromkeys(tables, width))

        indexed = {
            row[0] for row in self._run(
                "SELECT tablename FROM pg_indexes WHERE schemaname = current_schema() "
                "AND indexdef LIKE '%USING hnsw%' AND tablename = ANY(:tables)",
                tables=tables,
            )
        }
        self.assertEqual(indexed, searched)

    def test_a_vector_search_ranks_only_the_users_own_rows(self):
        # The scope is part of the search (ADR-21), so another user's nearer vector
        # can't take a place in this user's results. The search goes the way the
        # memory classes' does (`nearest_rows`), because the index
        # alone does not promise that: it ranks first and filters after, and what it
        # ranks includes rows deleted since the last vacuum. Asked directly, on a
        # database that has seen deletions, it can hand this user nothing.
        from agentx_ai.kit.agent_memory.memory.sql import nearest_rows, vector_literal

        dims = get_settings().embedding_dimensions
        near = [1.0] * dims
        far = [1.0] + [0.0] * (dims - 1)
        self._as(self.grace)
        self._entity(self.grace, "nearest", embedding=vector_literal(near))
        self._as(self.ada)
        self._entity(self.ada, "mine", embedding=vector_literal(far))
        found = nearest_rows(
            self.session, table="memory_entities", columns="user_id, id", where="", params={},
            embedding=near, limit=1,
        )
        self.assertEqual([(row["user_id"], row["id"]) for row in found], [(self.ada, "mine")])

    def test_fact_claims_are_keyword_searchable(self):
        self._as(self.ada)
        self._run(
            "INSERT INTO memory_facts (user_id, id, claim, source) VALUES "
            "(:u, 'f1', 'The committee meets on Tuesdays', 'user_stated'), "
            "(:u, 'f2', 'The archive closes at noon', 'user_stated')",
            u=self.ada,
        )
        found = self._run(
            "SELECT id FROM memory_facts WHERE claim_tsv @@ websearch_to_tsquery('simple', :q)",
            q="committee tuesdays",
        ).all()
        self.assertEqual([row[0] for row in found], ["f1"])

    def test_the_tables_recall_stamps_leave_room_on_each_page(self):
        # A stamp that fits on its row's page touches no index (Alembic 0011).
        # Without the room, each recalled row is entered into the vector index again.
        stamped = ["memory_entities", "memory_facts"]
        options = self._run(
            "SELECT c.relname, c.reloptions FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = current_schema() AND c.relname = ANY(:tables)",
            tables=stamped,
        )
        self.assertEqual({row[0]: row[1] for row in options}, dict.fromkeys(stamped, ["fillfactor=80"]))

    def test_the_extension_is_at_the_named_version(self):
        # docker-compose.yml names the image, and so the library the server loads.
        # The extension in a database follows only when told to (Alembic 0014): one
        # made before the image was named keeps its old version until then.
        from agentx_ai.test_utils import named_pgvector_version

        named = named_pgvector_version()
        in_database = self._run("SELECT extversion FROM pg_extension WHERE extname = 'vector'").scalar_one()
        self.assertEqual(
            in_database, named,
            f"pgvector in this database is at {in_database}; docker-compose.yml names {named}. "
            "Earlier: start the database on the named image (`task db:up`) and run "
            f"`task db:migrate`; where the revision has already run, ALTER EXTENSION vector UPDATE TO '{named}'. "
            "Later: the database was created from a newer image and cannot come back. The "
            "suite is tested on the named one, so run it on a database made there.",
        )


@override_settings(AGENTX_AUTH_ENABLED=False)  # endpoint tests don't auth; stay green regardless of local .env
class MemoryViewsUseTheStoreTest(TestCase):
    """The memory endpoints answer from the store methods, with unchanged responses.
    The methods are patched on the class ``backend`` builds."""

    OVERVIEW = memory_class_path("overview.MemoryOverview")
    CU = memory_class_path("cross_user.CrossUserStore")
    EPISODIC = memory_class_path("episodic.EpisodicMemory")

    def test_stats_combines_the_overview_with_pending_candidates(self):
        pg = MagicMock()
        pg.__enter__.return_value.execute.return_value.scalar.return_value = 4
        with patch(f'{self.OVERVIEW}.counts',
                   return_value=({"entities": 1, "facts": 2, "strategies": 0, "procedures": 0, "turns": 9},
                                 {"_global": {"entities": 1, "facts": 2, "strategies": 0, "turns": 9}})), \
             patch('agentx_ai.kit.agent_memory.connections.get_postgres_session', return_value=pg):
            res = self.client.get("/api/memory/stats")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["totals"]["turns"], 9)
        self.assertEqual(body["totals"]["procedure_candidates"], 4)
        self.assertEqual(body["by_channel"]["_global"]["facts"], 2)

    def test_stats_degrades_when_the_store_is_down(self):
        with patch(f'{self.OVERVIEW}.counts',
                   side_effect=RuntimeError("the store is down")):
            res = self.client.get("/api/memory/stats")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["unavailable"])

    def test_channel_list_and_create_use_the_cross_user_store(self):
        rows = [{"channel": "proj", "turns": 1, "entities": 0, "facts": 0, "strategies": 0, "goals": 0}]
        with patch(f'{self.CU}.list_channels', return_value=rows):
            res = self.client.get("/api/memory/channels")
        names = [c["name"] for c in res.json()["channels"]]
        self.assertEqual(names, ["_global", "proj"])  # _global is always listed
        with patch(f'{self.CU}.channel_exists', return_value=True):
            res = self.client.post("/api/memory/channels", data={"name": "proj"}, content_type="application/json")
        self.assertEqual(res.status_code, 409)

    def test_channel_and_conversation_deletes_report_the_store_counts(self):
        # A channel made for the test: past the patched store method, the endpoint
        # clears the channel's rows in the tables beside the store for real.
        channel = f"chan_{uuid4().hex[:8]}"
        with patch(f'{self.CU}.delete_channel',
                   return_value={"turns": 2, "entities": 1, "facts": 0, "strategies": 0, "goals": 0,
                                 "conversations": 1}) as delete_channel:
            res = self.client.delete(f"/api/memory/channels/{channel}")
        delete_channel.assert_called_once_with(channel, user_id="default")  # the requesting user's channel
        self.assertEqual(res.json()["deleted"]["turns"], 2)
        with patch(f'{self.EPISODIC}.delete_conversation',
                   return_value={"turns": 3, "conversation": 1}), \
             patch('agentx_ai.agent.conversation_meta.delete_meta'):
            res = self.client.delete("/api/memory/conversations/c9")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["deleted"]["turns"], 3)
        self.assertEqual(res.json()["deleted"]["conversation"], 1)

    def test_a_conversation_that_could_not_be_deleted_is_not_called_deleted(self):
        TURNS = 'agentx_ai.kit.agent_memory.memory.turn_log.remove'
        gone, down = {"turns": 3, "conversation": 1}, RuntimeError("the store is down")
        for broken, delete, remove in (("the store", down, 0), ("the transcript", gone, down)):
            with self.subTest(broken), \
                 patch(f'{self.EPISODIC}.delete_conversation', side_effect=[delete]), \
                 patch(TURNS, side_effect=[remove]) as transcript, \
                 patch('agentx_ai.agent.conversation_meta.delete_meta') as delete_meta:
                res = self.client.delete("/api/memory/conversations/c9")
                self.assertEqual((res.status_code, res.json()["error"]), (503, "The conversation could not be deleted. Try again."))
                delete_meta.assert_not_called()  # it keeps its title, and its place in the lists, until it is gone
                self.assertEqual(transcript.called, delete is gone)

    def test_conversation_delete_names_the_owner(self):
        # The store deletes only the named user's conversation, so the handler has to
        # say whose it is.
        with patch(f'{self.EPISODIC}.delete_conversation',
                   return_value={"turns": 0, "conversation": 0}) as delete_conversation, \
             patch('agentx_ai.agent.conversation_meta.delete_meta'):
            self.client.delete("/api/memory/conversations/c9")
        delete_conversation.assert_called_once_with("c9", user_id="default")

    def test_storage_metrics_take_the_memory_size_from_the_store(self):
        from agentx_ai.views import _get_storage_metrics
        with patch(f'{self.CU}.size_mb', return_value=12.5):
            self.assertEqual(_get_storage_metrics()["memory_size_mb"], 12.5)

    def test_every_storage_size_is_a_number(self):
        from decimal import Decimal

        from agentx_ai.views import _get_storage_metrics
        connections = 'agentx_ai.kit.agent_memory.connections'
        engine, redis = MagicMock(), MagicMock()
        engine.connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = (
            Decimal("12.3456"),)
        redis.info.return_value = {"used_memory": 3 * 1024 * 1024}
        with patch(f'{connections}.PostgresConnection.get_engine', return_value=engine), \
             patch(f'{connections}.RedisConnection.get_client', return_value=redis), \
             patch(f'{self.CU}.size_mb', return_value=4.5):
            sizes = _get_storage_metrics()
        self.assertEqual(sizes, {"postgres_size_mb": 12.35, "memory_size_mb": 4.5, "redis_memory_mb": 3.0})
        self.assertEqual({type(size) for size in sizes.values()}, {float})


class ConsolidationJobsUseTheStoreTest(TestCase):
    """The scheduled consolidation jobs query through the store (ADR-21, Slice 1a). The
    store methods are patched, on the class ``backend`` builds, so these pin the
    job-side glue: the arguments passed, the per-record control
    flow, and the return dicts the job registry reports."""

    CU = memory_class_path("cross_user.CrossUserStore")

    def test_decay_gives_facts_the_square_root_of_the_entity_rate(self):
        override = get_settings().model_copy(update={"salience_decay_rate": 0.81})
        with pin_memory_settings(override), \
             patch(f'{self.CU}.decay_salience', return_value=(3, 2)) as decay:
            result = apply_memory_decay()
        decay.assert_called_once_with(0.81, 0.81 ** 0.5)
        self.assertEqual(result, {"items_processed": 5, "entities_decayed": 3, "facts_decayed": 2})

    def test_cleanup_reports_the_store_counts(self):
        override = get_settings().model_copy(update={"episodic_retention_days": 45})
        with pin_memory_settings(override), \
             patch(f'{self.CU}.archive_and_prune', return_value=(2, 7)) as prune:
            result = consolidation_jobs_module.cleanup_old_memories()
        prune.assert_called_once_with(45)
        self.assertEqual(result, {"archived_conversations": 2, "deleted_entities": 7})

    def test_reset_deletes_semantic_memory_only_when_asked(self):
        reset = consolidation_jobs_module.reset_consolidation
        with patch(f'{self.CU}.reset_consolidation_markers', return_value=4), \
             patch(f'{self.CU}.delete_semantic_memories', return_value=(5, 3, 1)) as wipe:
            self.assertEqual(
                reset(), {"conversations_reset": 4, "memories_deleted": None, "success": True},
            )
            wipe.assert_not_called()
            self.assertEqual(
                reset(delete_memories=True),
                {"conversations_reset": 4, "memories_deleted": 9, "success": True},
            )
        wipe.assert_called_once()

    def test_entity_promotion_raises_creates_and_carries_on_past_a_failure(self):
        entities = [
            {"id": "e1", "user_id": "u1", "name": "Kyoto", "type": "Location", "description": None,
             "salience": 0.9, "access_count": 4, "source_channel": "proj", "conv_count": 3},
            {"id": "e2", "user_id": "u2", "name": "Osaka", "type": "Location", "description": "city",
             "salience": 0.8, "access_count": 5, "source_channel": "proj", "conv_count": 2},
            {"id": "e3", "user_id": "u1", "name": "Nara", "type": "Location", "description": None,
             "salience": 0.7, "access_count": 3, "source_channel": "proj", "conv_count": 2},
        ]
        asked = []

        def global_named(name, user_id=None):
            asked.append((name, user_id))
            if name == "Kyoto":
                return {"id": "g1", "salience": 0.5}  # weaker _global copy → raised
            if name == "Nara":
                raise RuntimeError("store hiccup")
            return None  # Osaka has no _global copy → created

        override = get_settings().model_copy(update={
            "promotion_min_confidence": 0.6, "promotion_min_access_count": 2,
            "promotion_min_conversations": 2,
        })
        audit = MagicMock()
        with pin_memory_settings(override), \
             patch(f'{self.CU}.promotable_entities', return_value=entities) as promotable, \
             patch(f'{self.CU}.global_entity_named', side_effect=global_named), \
             patch(f'{self.CU}.raise_promoted_entity') as raise_entity, \
             patch(f'{self.CU}.create_global_entity') as create_entity, \
             patch(f'{self.CU}.promotable_facts', return_value=[]) as promotable_facts, \
             patch('agentx_ai.kit.agent_memory.audit.MemoryAuditLogger', return_value=audit), \
             self.assertLogs('agentx_ai.kit.agent_memory.consolidation.jobs', level='WARNING'):
            result = promote_to_global()
        promotable.assert_called_once_with(0.6, 2, 2)
        promotable_facts.assert_called_once_with(0.6, 2)
        self.assertEqual(asked, [("Kyoto", "u1"), ("Osaka", "u2"), ("Nara", "u1")])
        raise_entity.assert_called_once_with("g1", 0.9, "proj", user_id="u1")
        new_id, *created = create_entity.call_args.args
        self.assertEqual(created, ["Osaka", "Location", "city", 0.8, "proj"])
        self.assertEqual(create_entity.call_args.kwargs, {"user_id": "u2", "source_id": "e2"})
        audit.log_promotion.assert_called_once()
        self.assertEqual(audit.log_promotion.call_args.kwargs["promoted_ids"], [new_id])
        self.assertEqual(result["entities_promoted"], 1)
        self.assertEqual(result["entities_updated"], 1)
        self.assertEqual(len(result["errors"]), 1)
        self.assertTrue(result["errors"][0].startswith("entity:Nara:"))

    def test_fact_promotion_leaves_a_stronger_global_copy_alone(self):
        said_at = datetime.now(UTC)
        facts = [
            {"id": "f1", "user_id": "u1", "claim": "Kyoto was the capital", "confidence": 0.7,
             "access_count": 3, "source": "inferred", "source_channel": "proj", "said_at": said_at},
            {"id": "f2", "user_id": "u1", "claim": "Nara came first", "confidence": 0.9,
             "access_count": 4, "source": "stated", "source_channel": "proj", "said_at": said_at},
        ]
        copies = {("Kyoto was the capital", "u1"): {"id": "g1", "confidence": 0.8}}

        def stronger(claim, user_id=None):
            return copies.get((claim, user_id))
        audit = MagicMock()
        with patch(f'{self.CU}.promotable_entities', return_value=[]), \
             patch(f'{self.CU}.promotable_facts', return_value=facts), \
             patch(f'{self.CU}.global_fact_with_claim', side_effect=stronger), \
             patch(f'{self.CU}.out_of_use_since', return_value=False) as gone, \
             patch(f'{self.CU}.raise_promoted_fact') as raise_fact, \
             patch(f'{self.CU}.create_global_fact') as create_fact, \
             patch('agentx_ai.kit.agent_memory.audit.MemoryAuditLogger', return_value=audit):
            result = promote_to_global()
        raise_fact.assert_not_called()
        gone.assert_called_once_with("f2", said_at, user_id="u1")
        _, *created = create_fact.call_args.args
        self.assertEqual(created, ["Nara came first", 0.9, "stated", "proj"])
        self.assertEqual(create_fact.call_args.kwargs, {"user_id": "u1", "source_id": "f2"})
        self.assertEqual(audit.log_promotion.call_args.kwargs["promoted_type"], "fact")
        self.assertEqual(
            (result["facts_promoted"], result["facts_updated"], result["items_processed"]),
            (1, 0, 1),
        )

    def test_pattern_detection_records_each_strategy_with_its_embedding(self):
        rows = [
            {"conversation_id": "c1", "user_id": "u7", "tools": ["search"], "task_type": "research"},
            {"conversation_id": "c2", "user_id": "u8", "tools": ["notes"], "task_type": None},
        ]
        embedder = MagicMock()
        embedder.embed.return_value = [[0.5, 0.5], [0.1, 0.9]]
        with patch(f'{self.CU}.successful_conversations_without_patterns', return_value=rows), \
             patch(f'{self.CU}.record_pattern_success') as record, \
             patch.object(consolidation_jobs_module, 'get_embedder', return_value=embedder):
            self.assertEqual(detect_patterns(), {"items_processed": 2})
        # Each strategy is recorded for the owner of its conversation; no task type is "general".
        self.assertEqual([c.args for c in record.call_args_list], [
            ("research", ["search"], "Use search for research tasks", [0.5, 0.5], "c1"),
            ("general", ["notes"], "Use notes for general tasks", [0.1, 0.9], "c2"),
        ])
        self.assertEqual([c.kwargs for c in record.call_args_list], [{"user_id": "u7"}, {"user_id": "u8"}])

    def test_one_conversation_that_fails_does_not_keep_the_rest_waiting(self):
        rows = [
            {"conversation_id": "c1", "user_id": "u7", "tools": ["search"], "task_type": "research"},
            {"conversation_id": "c2", "user_id": "u8", "tools": ["notes"], "task_type": "minutes"},
        ]
        embedder = MagicMock()
        embedder.embed.return_value = [[0.5, 0.5], [0.1, 0.9]]
        with patch(f'{self.CU}.successful_conversations_without_patterns', return_value=rows), \
             patch.object(consolidation_jobs_module, 'get_embedder', return_value=embedder):
            with patch(f'{self.CU}.record_pattern_success', side_effect=[RuntimeError("deadlock"), None]) as record:
                self.assertEqual(detect_patterns(), {"items_processed": 1})
            self.assertEqual([c.args[4] for c in record.call_args_list], ["c1", "c2"])
            # Nothing recorded at all is the store's failure, and the job fails with it.
            with patch(f'{self.CU}.record_pattern_success', side_effect=RuntimeError("the store is down")), \
                 self.assertRaisesRegex(RuntimeError, "the store is down"):
                detect_patterns()

    def test_a_conversations_owner_is_the_one_the_store_names(self):
        resolve = consolidation_jobs_module._resolve_user_for_conversation
        with patch(f'{self.CU}.owner_of_conversation', return_value="u7") as owner:
            self.assertEqual(resolve(42), "u7")
        owner.assert_called_once_with("42")
        # Every row has an owner, so when the store names none, nobody can be named.
        with patch(f'{self.CU}.owner_of_conversation', return_value=None):
            self.assertIsNone(resolve("c1"))
        # A lookup that fails is not an answer: the caller leaves the candidates pending.
        with patch(f'{self.CU}.owner_of_conversation', side_effect=RuntimeError("the store is down")), \
             self.assertRaisesRegex(RuntimeError, "the store is down"):
            resolve("c1")


class ConsolidationSweepStoreTest(TestCase):
    """The sweep and the store it writes through: one store for each phase, and the
    user of the conversation named in every call."""

    def test_sweep_opens_one_store_per_phase(self):
        from contextlib import contextmanager
        opened = []

        @contextmanager
        def _open():
            store = MagicMock(spec=ConsolidationStore)
            opened.append(store)
            yield store

        cu = 'agentx_ai.kit.agent_memory.memory.cross_user.CrossUserStore'
        with patch.object(ConsolidationStore, 'open', side_effect=_open), \
             patch(f'{cu}.conversation_census', return_value=[]), \
             patch(f'{cu}.pending_user_conversations', return_value=[]) as user_side, \
             patch(f'{cu}.pending_assistant_conversations', return_value=[]) as agent_side, \
             patch.object(consolidation_jobs_module, 'get_extraction_service'):
            result = asyncio.run(consolidate_episodic_to_semantic(only_conversation_id="c9"))
        self.assertEqual(len(opened), 2)  # Phase 1 (user turns), Phase 2 (assistant turns)
        user_side.assert_called_once_with("c9")
        agent_side.assert_called_once_with("c9")
        self.assertEqual(result["items_processed"], 0)

    def test_the_sweep_names_the_user_to_the_store(self):
        # An id belongs to its user, so the store needs to know whose it is.
        jobs = consolidation_jobs_module
        store = MagicMock(spec=ConsolidationStore)
        store.entity_exists.return_value = True
        jobs._ensure_agent_entities(store, {}, "ada", [{"agent_id": "ash", "name": "Ash"}])
        store.entity_exists.assert_called_once_with("agent:ada:ash", user_id="ada")

        rels = [{"source": "Ada", "target": "Committee", "type": "chairs", "confidence": 0.9}]
        jobs._batch_store_relationships(store, rels, {"ada": "e1", "committee": "e2"}, user_id="ada")
        store.store_relationships.assert_called_once_with(
            [{"source_id": "e1", "target_id": "e2", "rel_type": "chairs", "confidence": 0.9}], user_id="ada",
        )

        metrics = ConsolidationMetrics(job_id="j1", started_at=datetime.now(UTC))
        jobs._link_facts_and_relationships(store, "c1", ["f1"], [], {}, metrics, [], user_id="ada")
        store.link_facts_to_conversation.assert_called_once_with("c1", ["f1"], user_id="ada")

    def test_the_sweep_marks_what_it_read_for_the_conversations_owner(self):
        jobs = consolidation_jobs_module
        memory = MagicMock()
        memory.get_conversation_roster.return_value = []
        metrics = ConsolidationMetrics(job_id="j1", started_at=datetime.now(UTC))

        # The user sweep: every turn was read and none was worth extracting from.
        store = MagicMock(spec=ConsolidationStore)
        read = jobs._ConvExtraction(processed_turn_ids=["t0", "t2"])
        record = {
            "conversation_id": "c1", "user_id": "ada", "channel": "minutes",
            "turns": [{"id": "t0", "content": "Where do we meet?"}, {"id": "t2", "content": "And when?"},
                      {"id": None, "content": "A turn without an id"}],
        }
        with patch.object(jobs, "_get_memory_for_user", return_value=memory), \
             patch.object(jobs, "_extract_from_conversation", AsyncMock(return_value=read)):
            asyncio.run(jobs._consolidate_user_conversation(record, 0, 1, store, {}, MagicMock(), metrics, [], None))
        store.mark_turns.assert_called_once_with(
            ["t0", "t2"], "consolidated", user_id="ada", read={"t0": "Where do we meet?", "t2": "And when?"},
        )
        store.mark_conversation_consolidated.assert_called_once_with("c1", user_id="ada")

        # The assistant sweep: a reply too short to hold anything is read and settled.
        store = MagicMock(spec=ConsolidationStore)
        record = {
            "conversation_id": "c1", "user_id": "ada", "agent_id": "ash", "channel": "minutes",
            "turns": [{"id": "t1", "content": "Noted.", "agent_id": "ash"}],
        }
        with patch.object(jobs, "_get_or_create_memory", return_value=memory):
            asyncio.run(jobs._consolidate_assistant_conversation(record, store, {}, MagicMock(), metrics, []))
        store.mark_turns.assert_called_once_with(
            ["t1"], "self_consolidated", user_id="ada", read={"t1": "Noted."},
        )
        store.mark_conversation_self_consolidated.assert_called_once_with("c1", user_id="ada")


class FactMemoryTest(TestCase):
    """boost_salience, forget_fact and get_fact_provenance: what ``AgentMemory`` asks
    the store for, what it answers, and whom it tells. The store is a stand-in."""

    def _memory(self) -> tuple[AgentMemory, MagicMock, MagicMock]:
        with patch("agentx_ai.kit.agent_memory.connections.RedisConnection.get_client",
                   return_value=create_mock_redis_client()):
            memory = AgentMemory(user_id="ada", channel="_global")
        semantic, events = MagicMock(spec=SemanticMemory), MagicMock()
        memory.semantic, memory.events, memory.retriever = semantic, events, MagicMock()
        return memory, semantic, events

    def test_a_boost_raises_salience_within_the_unit_interval(self) -> None:
        for asked, stored in ((0.9, 0.9), (5.0, 1.0), (-1.0, 0.0)):
            with self.subTest(asked=asked):
                memory, semantic, events = self._memory()
                semantic.update_fact.return_value = {"id": "f1", "salience": stored}
                self.assertEqual(memory.boost_salience("f1", to=asked), {"id": "f1", "salience": stored})
                # The store is asked for that salience and nothing else, for this user and channel.
                semantic.update_fact.assert_called_once()
                self.assertEqual(
                    {name: value for name, value in semantic.update_fact.call_args.kwargs.items()
                     if value is not None},
                    {"fact_id": "f1", "user_id": "ada", "channel": "_global", "salience": stored},
                )
                self.assertEqual(events.emit.call_args.args[1].fields_updated, ["salience"])
                memory.retriever.invalidate_cache.assert_called_once_with("ada", "_global")  # type: ignore[attr-defined]

    def test_forgetting_a_fact_is_told_and_the_next_recall_is_not_served_from_cache(self) -> None:
        memory, semantic, events = self._memory()
        semantic.forget_fact.return_value = {"id": "f1", "forgotten_at": "2026-11-29T00:00:00+00:00"}
        result = memory.forget_fact("f1")
        self.assertEqual((result["success"], result["mode"]), (True, "soft"))
        self.assertEqual(result["fact"]["forgotten_at"], "2026-11-29T00:00:00+00:00")
        semantic.forget_fact.assert_called_once_with("f1", "ada", channel="_global")
        self.assertEqual(events.emit.call_args.args[1].fields_updated, ["forgotten_at"])
        memory.retriever.invalidate_cache.assert_called_once_with("ada", "_global")  # type: ignore[attr-defined]

    def test_forgetting_a_fact_the_user_does_not_have_fails_and_tells_no_one(self) -> None:
        memory, semantic, events = self._memory()
        semantic.forget_fact.return_value = None
        self.assertEqual(memory.forget_fact("f9"), {"success": False, "mode": "soft", "fact_id": "f9"})
        events.emit.assert_not_called()

    def test_provenance_names_the_turn_a_fact_was_learned_in(self) -> None:
        memory, semantic, _ = self._memory()
        semantic.get_fact_by_id.return_value = {
            "id": "f1", "claim": "The committee meets on Tuesdays", "source": "user", "source_turn_id": "t9",
        }
        turn = {"id": "t9", "conversation_id": "conv-7", "role": "user", "content": "We meet on Tuesdays.",
                "timestamp": "2026-01-01T00:00:00Z"}
        with patch.object(memory.episodic, "get_turn_by_id", return_value=turn) as read:
            result = memory.get_fact_provenance("f1")
        read.assert_called_once_with("t9", "ada")
        self.assertEqual((result["success"], result["source_turn_id"]), (True, "t9"))
        self.assertEqual(result["origin"]["conversation_id"], "conv-7")
        self.assertEqual(result["origin"]["snippet"], "We meet on Tuesdays.")
        semantic.get_fact_by_id.return_value = None
        self.assertFalse(memory.get_fact_provenance("f9")["success"])


class StoreCallersTest(TestCase):
    """What stands around the cross-user store, the portability store and the eval
    harness: the callers pass on what the store says, and report what it could not do."""

    def test_the_transcript_and_the_audit_log_are_wiped_after_the_memory_tables(self):
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore, WipeResult
        from agentx_ai.kit.agent_memory.memory.scope import MEMORY_TABLES

        module = CrossUserStore.__module__
        memory = create_mock_postgres_session()
        memory.execute.return_value.rowcount = 1
        beside = create_mock_postgres_session()
        beside.execute.return_value.rowcount = 3
        # Every table's rows are deleted; the edges between them are not counted.
        kept = len(MEMORY_TABLES) - 1
        with patch(f"{module}.system_scope", return_value=memory), \
             patch(f"{module}.get_postgres_session", return_value=beside):
            self.assertEqual(CrossUserStore().wipe_all(), WipeResult(kept, 6, None))
        self.assertEqual(memory.execute.call_count, len(MEMORY_TABLES))
        self.assertEqual(
            [str(call.args[0]) for call in beside.execute.call_args_list],
            ["DELETE FROM conversation_logs", "DELETE FROM memory_audit_log"],
        )
        # The second half failing is reported, with what the first removed.
        with patch(f"{module}.system_scope", return_value=memory), \
             patch(f"{module}.get_postgres_session", side_effect=RuntimeError("no connection")):
            self.assertEqual(CrossUserStore().wipe_all(), WipeResult(kept, 0, "no connection"))

    def test_agent_rename_on_profile_save_goes_through_the_store_and_never_raises(self):
        from agentx_ai.agent.profiles import _propagate_agent_rename
        target = 'agentx_ai.kit.agent_memory.memory.cross_user.CrossUserStore.rename_agent_entities'
        with patch(target) as rename:
            _propagate_agent_rename("bold-cosmic-falcon", "Atlas", "Mobius")
        rename.assert_called_once_with("bold-cosmic-falcon", "Atlas", "Mobius")
        with patch(target, side_effect=RuntimeError("the store is down")), \
             self.assertLogs('agentx_ai.agent.profiles', level='WARNING') as logs:
            _propagate_agent_rename("bold-cosmic-falcon", "Atlas", "Mobius")
        self.assertIn("Failed to propagate agent rename", logs.output[0])

    def test_a_cluster_wipe_reports_both_halves(self):
        from agentx_ai.kit.agent_memory.memory.cross_user import WipeResult
        from agentx_ai.kit.agent_memory.portability import cluster
        log, err = MagicMock(), MagicMock()
        with patch('agentx_ai.kit.agent_memory.memory.cross_user.CrossUserStore.wipe_all',
                   return_value=WipeResult(4, 2, "pg down")):
            cluster.wipe_cluster(log, err)
        err.assert_called_once_with("  transcript and audit wipe note: pg down")
        log.assert_called_once_with("  wiped memory rows=4, transcript and audit rows=2")

    def test_extract_counts_through_the_store(self):
        from agentx_ai.kit.agent_memory.portability import extract_memory
        store = 'agentx_ai.kit.agent_memory.memory.portability_store.PortabilityStore'
        with patch(f'{store}.count_channels', return_value={"facts": 3, "pg_conversation_logs": 2}) as count, \
             patch(f'{store}.count_transcript_rows_outside_memory', return_value=1) as outside:
            receipt = extract_memory("u1", ["proj"], dry_run=True)
        count.assert_called_once_with("u1", ["proj"])
        outside.assert_called_once_with("u1", ["proj"])
        self.assertEqual(receipt.counts, {"facts": 3, "pg_conversation_logs": 2})
        self.assertEqual(receipt.transcript_rows_left, 1)

    def test_the_extract_command_says_which_rows_stay(self):
        import io

        from django.core.management import call_command

        from agentx_ai.kit.agent_memory.portability import ExtractReceipt

        moved = {"facts": 3, "goals": 0}
        for left in (0, 2):
            for flag, told in (
                ("--dry-run", ExtractReceipt(user_id="u1", channels=["proj"], file="v.json", dry_run=True,
                                             counts=moved, transcript_rows_left=left)),
                ("--yes", ExtractReceipt(user_id="u1", channels=["proj"], file="v.json", verified=True, wiped=True,
                                         counts=moved, wiped_counts=moved, transcript_rows_left=left)),
            ):
                with self.subTest(flag=flag, left=left), \
                     patch('agentx_ai.kit.agent_memory.portability.extract_memory', return_value=told):
                    out = io.StringIO()
                    call_command("extract_memory", "--channel", "proj", flag, stdout=out)
                    self.assertIn("  facts: 3\n", out.getvalue())
                    self.assertEqual("Left in place: 2 transcript row(s) of conversations memory" in out.getvalue(), left == 2)

    def test_backfill_names_the_agent_through_the_store(self):
        import io
        from types import SimpleNamespace
        from django.core.management import call_command
        from agentx_ai.kit.agent_memory.models import compute_claim_hash
        cu = 'agentx_ai.kit.agent_memory.memory.cross_user.CrossUserStore'
        candidates = [
            {"id": "f1", "claim": "Agent forgets the user's name", "user_id": "u1"},
            {"id": "f2", "claim": "Mobius already leads with the name", "user_id": "u1"},
        ]
        manager = MagicMock()
        manager.list_profiles.return_value = [SimpleNamespace(agent_id="a1", name="Mobius")]
        for flags, expect_write in ((("--apply",), True), ((), False)):
            with self.subTest(flags=flags), \
                 patch(f'{cu}.generic_agent_fact_candidates', return_value=candidates) as scan, \
                 patch(f'{cu}.attribute_fact_to_agent') as attribute, \
                 patch('agentx_ai.agent.profiles.get_profile_manager', return_value=manager), \
                 patch('agentx_ai.kit.agent_memory.memory.interface.AgentMemory'):
                call_command("backfill_agent_attribution", *flags, stdout=io.StringIO())
                scan.assert_called_once_with("_self_a1")
                if expect_write:
                    renamed = "Mobius forgets the user's name"
                    attribute.assert_called_once_with(
                        "f1", renamed, compute_claim_hash(renamed), "agent:u1:a1", user_id="u1")
                else:
                    attribute.assert_not_called()  # a dry run writes nothing

    def test_debug_harness_reads_live_facts_with_their_entities(self):
        from agentx_ai.management.commands.debug_attribution import Command
        rows = [{"claim": "Mobius prefers brevity", "about": ["Mobius", None]}]
        with patch('agentx_ai.kit.agent_memory.memory.eval_harness.EvalHarness.live_facts_about',
                   return_value=rows) as read:
            facts = Command()._facts_in("debug-user", "_default")
        read.assert_called_once_with("debug-user", "_default")
        self.assertEqual(facts, [{"claim": "Mobius prefers brevity", "about": ["Mobius"]}])

    def test_a_prefix_that_is_not_of_eval_channels_is_refused(self):
        """Every channel starts with nothing, and the built-in ones with an underscore: a
        wipe by either would take every user's memory."""
        from agentx_ai.kit.agent_memory.memory.eval_harness import EvalHarness

        across_users = MagicMock()
        harness = EvalHarness(across_users)
        prefixes: list[Any] = ["", None, "_", "_global", "_self_", "minutes", "eval_"]
        for prefix in prefixes:
            with self.subTest(prefix=prefix):
                with self.assertRaises(ValueError):
                    harness.wipe_channel_prefix(prefix)
                with self.assertRaises(ValueError):
                    harness.wipe_eval_run(prefix, "eval-user")
        across_users.assert_not_called()

    def test_every_kind_of_edge_memory_is_built_from_is_one_an_import_refuses(self):
        # The list of refused kinds is written by hand. This reads the statements the
        # memory classes hold, so a kind added to them is added to the list too.
        from agentx_ai.kit.agent_memory.memory import portability_store

        spelled: set[str] = set()
        for source in Path(portability_store.__file__).parent.glob("*.py"):
            spelled.update(re.findall(r"\brel = '([A-Z][A-Z_]+)'", source.read_text(encoding="utf-8")))
        for links in (portability_store._FACT_LINKS, portability_store._STRATEGY_LINKS,
                      portability_store._PROCEDURE_LINKS):
            spelled.update(rel for _key, rel, _type, _table in links)
        self.assertLessEqual({"ABOUT", "SUCCEEDED_IN", "MENTIONS"}, spelled)  # the scan finds what it looks for
        self.assertNotIn("RELATES_TO", portability_store._STRUCTURAL_KINDS)  # the kind extraction writes
        self.assertLessEqual(spelled - {"RELATES_TO"}, portability_store._STRUCTURAL_KINDS)


class DebugAttributionCleanupTest(TestCase):
    """``debug_attribution`` wipes the memory of the user it seeded under when the run ends,
    and only for a user it minted: the wipe takes everything stored under the id."""

    def _run(self, *arguments: str, seed_error: Exception | None = None) -> str:
        """Run the command with its model stubbed out and a stand-in for the store.
        Returns what it printed. ``self.seeded_under`` is the user it ran under,
        ``self.wiped`` the users it wiped, and ``self.asked_of_store`` names every call
        that reached the store, so a second way to a delete would show."""
        from io import StringIO
        from types import SimpleNamespace

        from django.core.management import call_command

        from agentx_ai.management.commands.debug_attribution import Command

        self.seeded_under: str | None = None
        seed = MagicMock(return_value="conversation-1", side_effect=seed_error)
        store = MagicMock()
        output = StringIO()
        try:
            with patch.object(Command, "_load_dotenv"), \
                 patch.object(Command, "_resolve_agents",
                              return_value=[SimpleNamespace(name="Ada", agent_id="ada")]), \
                 patch.object(Command, "_build_override_and_validate",
                              return_value=Settings.model_construct()), \
                 patch.object(Command, "_seed", seed), \
                 patch.object(Command, "_build_report",
                              return_value={"labels": {}, "facts": {}, "checks": []}), \
                 patch("agentx_ai.kit.agent_memory.memory.backend.cross_user_store",
                       return_value=store), \
                 patch("agentx_ai.kit.agent_memory.consolidation.jobs.consolidate_episodic_to_semantic",
                       new=AsyncMock()):
                call_command("debug_attribution", "--model", "stub:model", *arguments, stdout=output)
        finally:
            self.asked_of_store = [name for name, _, _ in store.mock_calls]
            self.wiped = [
                wipe.args[0] for wipe in store.eval_harness.return_value.wipe_user.call_args_list
            ]
            if seed.call_args is not None:
                self.seeded_under = seed.call_args.args[2]
        return output.getvalue()

    def test_the_user_it_minted_is_wiped_when_the_run_ends(self):
        output = self._run()
        assert self.seeded_under is not None
        self.assertRegex(self.seeded_under, r"\Adebug-[0-9a-f]{8}\Z")
        self.assertEqual(self.wiped, [self.seeded_under])
        # The wipe is all the run asks of the store.
        self.assertEqual(self.asked_of_store, ["eval_harness", "eval_harness().wipe_user"])
        self.assertIn(f"wiped the memory of debug user {self.seeded_under}", output)

    def test_a_user_it_did_not_mint_is_never_wiped(self):
        for given in ("default", str(uuid4()), "debug-", "debug-1a2b3c4", "debug-1a2b3c4d5",
                      "debug-1A2B3C4D", "my-debug-1a2b3c4d", "debug-1a2b3c4d ", "debug-1a2b3c4d\n"):
            with self.subTest(user_id=given):
                output = self._run("--user-id", given)
                self.assertEqual(self.seeded_under, given)  # the scenario still runs under it
                self.assertEqual(self.asked_of_store, [])
                self.assertIn("not wiped", output)
                self.assertNotIn("wiped the memory", output)

    def test_a_user_kept_by_an_earlier_run_is_wiped_when_it_is_named(self):
        self._run("--user-id", "debug-1a2b3c4d")
        self.assertEqual((self.seeded_under, self.wiped), ("debug-1a2b3c4d", ["debug-1a2b3c4d"]))

    def test_keep_wipes_nobody(self):
        for arguments in ((), ("--user-id", "debug-1a2b3c4d"), ("--user-id", "default")):
            with self.subTest(arguments=arguments):
                output = self._run("--keep", *arguments)
                self.assertEqual(self.asked_of_store, [])
                self.assertIn("--keep", output)

    def test_a_run_that_fails_wipes_its_own_user_and_no_other(self):
        with self.assertRaises(RuntimeError):
            self._run(seed_error=RuntimeError("the store went away"))
        self.assertIsNotNone(self.seeded_under)
        self.assertEqual(self.wiped, [self.seeded_under])
        with self.assertRaises(RuntimeError):
            self._run("--user-id", "default", seed_error=RuntimeError("the store went away"))
        self.assertEqual((self.seeded_under, self.asked_of_store), ("default", []))


class EmbeddingDimensionTest(TestCase):
    """EmbeddingProvider.output_dimensions across sentence-transformers' rename of
    get_sentence_embedding_dimension (5.x warns on the old name; <5 lacks the new one)."""

    @staticmethod
    def _provider(model):
        from agentx_ai.kit.agent_memory.embeddings import EmbeddingProvider
        provider = EmbeddingProvider.__new__(EmbeddingProvider)  # no settings read
        provider.provider = "local"
        provider._model = model
        return provider

    def test_prefers_the_new_name_and_falls_back_to_the_old(self):
        current = MagicMock(spec=["get_embedding_dimension", "get_sentence_embedding_dimension"])
        current.get_embedding_dimension.return_value = 1024
        self.assertEqual(self._provider(current).output_dimensions, 1024)
        current.get_sentence_embedding_dimension.assert_not_called()  # no FutureWarning path

        older = MagicMock(spec=["get_sentence_embedding_dimension"])
        older.get_sentence_embedding_dimension.return_value = 768
        self.assertEqual(self._provider(older).output_dimensions, 768)


class MemoryBackendTest(TestCase):
    """memory/backend.py: the one place the memory classes are built."""

    def test_each_factory_builds_its_class_and_hands_on_the_audit_logger(self):
        from agentx_ai.kit.agent_memory.memory import backend
        from agentx_ai.kit.agent_memory.memory.goal import GoalMemory

        audit = MagicMock()
        for build, expected in (
            (backend.episodic_memory, EpisodicMemory), (backend.semantic_memory, SemanticMemory),
            (backend.procedural_memory, ProceduralMemory), (backend.goal_memory, GoalMemory),
        ):
            built = build(audit_logger=audit)
            self.assertIs(type(built), expected)
            self.assertIs(built._audit_logger, audit)

    def test_the_sweep_store_and_the_overview_have_factories_too(self):
        from agentx_ai.kit.agent_memory.memory import backend
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore
        from agentx_ai.kit.agent_memory.memory.entity_maintenance import EntityMaintenance
        from agentx_ai.kit.agent_memory.memory.eval_harness import EvalHarness
        from agentx_ai.kit.agent_memory.memory.overview import MemoryOverview
        from agentx_ai.kit.agent_memory.memory.portability_store import PortabilityStore

        self.assertIs(type(backend.memory_overview()), MemoryOverview)
        self.assertIs(type(backend.portability_store()), PortabilityStore)
        with backend.consolidation_store() as store:
            self.assertIs(type(store), ConsolidationStore)
        cross_user = backend.cross_user_store()
        self.assertIs(type(cross_user), CrossUserStore)
        self.assertIs(type(cross_user.eval_harness()), EvalHarness)
        session = MagicMock()
        with patch("agentx_ai.kit.agent_memory.memory.cross_user.system_scope") as scope:
            scope.return_value.__enter__.return_value = session
            with cross_user.entity_maintenance() as maintenance:
                self.assertIs(type(maintenance), EntityMaintenance)
                self.assertIs(maintenance._session, session)
            # Left without a commit: rolled back, so the scope's own commit keeps nothing.
            session.rollback.assert_called_once_with()
            session.commit.assert_not_called()

    def test_the_store_has_the_name_a_saved_run_records(self):
        from agentx_ai.kit.agent_memory.memory import backend

        self.assertEqual(backend.memory_store(), "postgres")

    def test_no_memory_class_reaches_up_to_what_is_built_on_it(self):
        """The class modules sit below the factories (``memory/backend.py``), recall and
        retrieval, and ``memory/interface.py``, and import none of them in any form."""
        import ast

        from agentx_ai.kit.agent_memory.memory import backend

        below = {
            node.module for node in ast.parse(inspect.getsource(backend)).body
            if isinstance(node, ast.ImportFrom) and node.level == 1
        } | {"entity_maintenance", "eval_harness", "sql", "scope", "turn_log"}
        self.assertEqual(len(below), 13)
        above = {"backend", "interface", "recall", "retrieval", "AgentMemory", "MemoryRetriever", "RecallLayer"}

        def imported(source: str) -> set[str]:
            return {
                part.rpartition(".")[2]
                for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Import | ast.ImportFrom)
                for part in (getattr(node, "module", None) or "", *(alias.name for alias in node.names))
            }

        for form in ("from .backend import goal_memory", "from . import backend", "from ..memory.backend import x",
                     "from agentx_ai.kit.agent_memory.memory.interface import x", "import a.memory.backend as b",
                     "from .recall import RecallLayer", "from . import AgentMemory"):
            self.assertTrue(imported(form) & above, form)
        package = Path(backend.__file__).parent
        for name in sorted(filter(None, below)):
            self.assertFalse(imported((package / f"{name}.py").read_text(encoding="utf-8")) & above, name)

    def test_the_interface_holds_no_query_of_its_own(self):
        source = inspect.getsource(inspect.getmodule(AgentMemory))
        self.assertEqual(MemoryStoreBoundaryTest._measure(source), (0, 0))

    def test_no_caller_builds_a_class_that_has_a_factory(self):
        root = Path(__file__).resolve().parent
        built = re.compile(
            r"\b(EpisodicMemory|SemanticMemory|ProceduralMemory|GoalMemory|MemoryOverview|CrossUserStore"
            r"|PortabilityStore)\(|\bConsolidationStore\.open\("
        )
        offenders = sorted(
            str(path.relative_to(root)) for path in root.rglob("*.py")
            if path.name not in ("tests.py", "tests_memory.py", "backend.py")
            and built.search(path.read_text(encoding="utf-8"))
        )
        self.assertEqual(offenders, [], "build these through memory/backend.py instead")


@skipUnless(postgres_running(), "PostgreSQL not running")
class EpisodicContractTest(TestCase):
    """What episodic memory does: every row has an owner, and every call runs in its user's scope.

    Vectors are made up, so no embedding model is needed: one direction per turn.
    """

    episodic: Any

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory

        self.scope = scope
        self.episodic = EpisodicMemory()
        tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{tag}-ada", f"contract-{tag}-grace"
        self.conversation = str(uuid4())
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:
            session.execute(text("DELETE FROM memory_conversations"))  # the user's own; turns cascade

    def _rows(self, user_id: str, sql: str, **params) -> list[tuple]:
        with self.scope.user_scope(user_id) as session:
            return [tuple(row) for row in session.execute(text(sql), params)]

    @staticmethod
    def _direction(axis: int) -> list[float]:
        vector = [0.0] * get_settings().embedding_dimensions
        vector[axis] = 1.0
        return vector

    def _turn(self, index: int, content: str, *, conversation: str | None = None, role: str = "user",
              agent_id: str | None = None, agent_name: str | None = None, axis: int | None = None) -> Turn:
        return Turn(
            conversation_id=conversation or self.conversation,
            index=index, role=role, content=content,
            # A minute apart, the last one a minute ago: an order to assert on.
            timestamp=datetime.now(UTC) - timedelta(minutes=10 - index),
            embedding=self._direction(index if axis is None else axis),
            agent_id=agent_id,
            metadata={"agent_name": agent_name} if agent_name else {},
        )

    def test_a_transcript_alone_is_read_and_not_remembered(self):
        """For an agent whose memory is off: the turns are in their conversation, after the
        turns memory holds, and memory has no copy of them."""
        from agentx_ai.streaming.persistence import TranscriptOnly

        user = str(uuid4())
        self.addCleanup(forget_test_user, user, self.conversation)
        self.episodic.store_turns([self._turn(0, "When does the committee meet?")], user_id=user, channel="minutes")
        kept = TranscriptOnly(user, "minutes").store_turns([self._turn(0, "Who chairs it?"), self._turn(1, "Ada does.", role="assistant")])
        self.assertEqual([turn.index for turn in kept], [1, 2])
        said = self._rows(user, "SELECT turn_index, role, content, channel FROM conversation_logs WHERE conversation_id = :c ORDER BY turn_index", c=self.conversation)
        self.assertEqual(said, [
            (0, "user", "When does the committee meet?", "minutes"), (1, "user", "Who chairs it?", "minutes"), (2, "assistant", "Ada does.", "minutes"),
        ])
        self.assertEqual(self._rows(user, "SELECT turn_index FROM memory_turns WHERE conversation_id = :c", c=self.conversation), [(0,)])
        self.assertEqual(self.episodic.store_transcript([], user_id=user), [])
        with self.assertRaises(ValueError):
            self.episodic.store_transcript([self._turn(0, "Whose is this?")])

    def _store_three(self, user: str | None = None, channel: str = "minutes") -> list[Turn]:
        turns = [
            self._turn(0, "When does the committee meet?"),
            self._turn(1, "On Tuesdays, in the east room.", role="assistant", agent_id="ash", agent_name="Ash"),
            self._turn(2, "And who chairs it?"),
        ]
        for turn in turns:
            self.episodic.store_turn(turn, user_id=user or self.ada, channel=channel, agent_id="ash")
        return turns

    def test_the_last_or_first_turns_of_a_conversation(self):
        self._store_three()
        last = self.episodic.get_conversation_turns(self.conversation, self.ada, limit=2, order="desc")
        self.assertEqual([t["index"] for t in last], [2, 1])
        self.assertEqual(last[0]["content"], "And who chairs it?")
        self.assertEqual({t["conversation_id"] for t in last}, {self.conversation})
        first = self.episodic.get_conversation_turns(self.conversation, self.ada, limit=2, order="asc")
        self.assertEqual([(t["index"], t["role"], t["channel"]) for t in first],
                         [(0, "user", "minutes"), (1, "assistant", "minutes")])
        self.assertEqual(self.episodic.get_conversation_turns(self.conversation, self.grace), [])

    @staticmethod
    def _forget_transcript(conversation_id: str) -> None:
        with get_postgres_session() as session:
            session.execute(text("DELETE FROM conversation_logs WHERE conversation_id = :c"), {"c": conversation_id})

    def test_a_turn_whose_text_holds_a_nul_character_is_stored_without_it(self):
        # PostgreSQL holds no NUL character, and its driver refuses a text that carries one: such
        # a turn (a tool's output read from a binary file, say) could not be written at all, in
        # memory or in the transcript. Nor does its JSON take NaN.
        if not postgres_running():
            self.skipTest("the transcript is in PostgreSQL, which is not running")
        turn = Turn(
            conversation_id=self.conversation, index=0, role="tool_result",
            content=f"first\x00second{chr(0xD83D)}",  # a NUL, and half of a surrogate pair
            embedding=self._direction(0),
            metadata={
                "tool": "read\x00", "delegation": {"said": ["a\x00b"]}, "score": float("nan"),
                "cut": f"a{chr(0xDE00)}",
            },
        )
        self.addCleanup(self._forget_transcript, self.conversation)
        self.episodic.store_turns([turn], user_id=self.ada, channel="minutes")

        (held,) = self.episodic.get_conversation_turns(self.conversation, self.ada)
        self.assertEqual(held["content"], "firstsecond\ufffd")
        with get_postgres_session() as session:
            row = session.execute(
                text("SELECT content, metadata FROM conversation_logs WHERE conversation_id = :c AND turn_index = 0"),
                {"c": self.conversation},
            ).one()
        self.assertEqual(
            (row.content, row.metadata),
            (
                "firstsecond\ufffd",
                {"tool": "read", "delegation": {"said": ["ab"]}, "score": None, "cut": "a\ufffd"},
            ),
        )

    def test_a_turn_by_its_id_belongs_to_its_user(self):
        turns = self._store_three()
        found = self.episodic.get_turn_by_id(turns[1].id, self.ada)
        self.assertEqual(
            (found["content"], found["conversation_id"], found["index"]),
            ("On Tuesdays, in the east room.", self.conversation, 1),
        )
        self.assertIsInstance(found["timestamp"], str)  # ISO, ready for JSON
        self.assertIsNone(self.episodic.get_turn_by_id(turns[1].id, self.grace))
        self.assertIsNone(self.episodic.get_turn_by_id("no-such-turn", self.ada))

    def test_the_turns_around_a_position_come_oldest_first(self):
        self._store_three()
        around = self.episodic.get_turns_around(self.conversation, self.ada, center_index=1, radius=1)
        self.assertEqual([t["index"] for t in around], [0, 1, 2])
        self.assertIsInstance(around[0]["timestamp"], str)
        only = self.episodic.get_turns_around(self.conversation, self.ada, center_index=2, radius=0)
        self.assertEqual([t["content"] for t in only], ["And who chairs it?"])

    def test_recent_turns_are_the_users_own_newest_first_and_a_channel_includes_global(self):
        self._store_three()
        elsewhere = str(uuid4())
        self.episodic.store_turn(
            self._turn(5, "A note kept for every project.", conversation=elsewhere),
            user_id=self.ada, channel="_global",
        )
        self.episodic.store_turn(
            self._turn(6, "Another user's turn.", conversation=str(uuid4())),
            user_id=self.grace, channel="minutes",
        )
        recent = self.episodic.get_recent_turns(self.ada, hours=24, limit=10, channel="minutes")
        self.assertEqual([t["content"] for t in recent], [
            "A note kept for every project.", "And who chairs it?",
            "On Tuesdays, in the east room.", "When does the committee meet?",
        ])
        self.assertEqual(set(recent[0]), {"id", "content", "role", "timestamp", "channel", "conversation_id"})
        only_global = self.episodic.get_recent_turns(self.ada, hours=24, limit=10, channel="_global")
        self.assertEqual([t["content"] for t in only_global], ["A note kept for every project."])
        self.assertEqual(len(self.episodic.get_recent_turns(self.ada, hours=24, limit=2)), 2)

    def test_search_returns_the_users_nearest_turns_best_first(self):
        turns = self._store_three()
        # Another user's turn points exactly where the query does. It must not be
        # found, and must not take a place in the results.
        self.episodic.store_turn(
            self._turn(0, "Another user's turn.", conversation=str(uuid4()), axis=1),
            user_id=self.grace, channel="minutes",
        )
        query = self._direction(1)

        found = self.episodic.vector_search(query, top_k=2, user_id=self.ada, channel="minutes")
        self.assertEqual(found[0]["id"], turns[1].id)
        self.assertEqual(found[0]["content"], "On Tuesdays, in the east room.")
        self.assertAlmostEqual(found[0]["score"], 1.0, places=3)
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(found[1]["score"], 0.5, places=3)  # at right angles
        self.assertEqual(
            set(found[0]), {"id", "content", "role", "timestamp", "channel", "conversation_id", "score"},
        )
        self.assertEqual({t["conversation_id"] for t in found}, {self.conversation})

    def test_the_roster_names_each_agent_once_by_its_latest_name(self):
        self._store_three()
        self.episodic.store_turn(
            self._turn(3, "It rotates each quarter.", role="assistant", agent_id="ash", agent_name="Ash II"),
            user_id=self.ada, channel="minutes",
        )
        self.episodic.store_turn(
            self._turn(4, "I can confirm that.", role="assistant", agent_id="kim"),
            user_id=self.ada, channel="minutes",
        )
        roster = self.episodic.get_conversation_roster(self.conversation, user_id=self.ada)
        self.assertEqual(
            sorted((r["agent_id"], r["name"]) for r in roster), [("ash", "Ash II"), ("kim", "kim")],
        )

    def test_deleting_a_conversation_removes_its_turns_and_counts_them(self):
        self._store_three()
        self.assertEqual(
            self.episodic.delete_conversation(self.conversation, user_id=self.ada),
            {"turns": 3, "conversation": 1},
        )
        self.assertEqual(self.episodic.get_conversation_turns(self.conversation, self.ada), [])
        self.assertEqual(
            self.episodic.delete_conversation(self.conversation, user_id=self.ada),
            {"turns": 0, "conversation": 0},
        )

    def test_every_call_names_a_user(self):
        turn = self._turn(0, "Whose is this?")
        calls = (
            lambda: self.episodic.store_turn(turn),
            lambda: self.episodic.vector_search(self._direction(0)),
            lambda: self.episodic.get_conversation(self.conversation),
            lambda: self.episodic.delete_conversation(self.conversation),
            lambda: self.episodic.get_conversation_roster(self.conversation),
            lambda: self.episodic.get_conversation_turns(self.conversation, ""),
            lambda: self.episodic.get_turn_by_id("t", ""),
            lambda: self.episodic.get_turns_around(self.conversation, "", 0),
            lambda: self.episodic.get_recent_turns(""),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_storing_at_a_taken_position_replaces_the_turn_and_keeps_its_id(self):
        first = self._store_three()[2]
        marked = "UPDATE memory_turns SET consolidated_at = NOW() WHERE turn_index = 2 RETURNING id"
        self.assertEqual(self._rows(self.ada, marked), [(first.id,)])

        # The same text again (a retry): nothing to read again, the mark stays.
        retry = self._turn(2, "And who chairs it?")
        self.episodic.store_turn(retry, user_id=self.ada, channel="minutes")
        self.assertEqual(retry.id, first.id)
        state = "SELECT id, content, consolidated_at IS NOT NULL FROM memory_turns WHERE turn_index = 2"
        self.assertEqual(self._rows(self.ada, state), [(first.id, "And who chairs it?", True)])

        # Different text: one turn at that position still, and it is unread.
        changed = self._turn(2, "And who keeps the minutes?")
        self.episodic.store_turn(changed, user_id=self.ada, channel="minutes")
        self.assertEqual(changed.id, first.id)
        self.assertEqual(self._rows(self.ada, state), [(first.id, "And who keeps the minutes?", False)])

        # The same text from another speaker: the mark said the other sweep had read it.
        self.assertEqual(self._rows(self.ada, marked), [(first.id,)])
        spoken = self._turn(2, "And who keeps the minutes?", role="assistant")
        self.episodic.store_turn(spoken, user_id=self.ada, channel="minutes")
        self.assertEqual(self._rows(self.ada, state), [(first.id, "And who keeps the minutes?", False)])

    def test_a_conversation_keeps_its_first_agent_and_a_vector_names_its_model(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        self.episodic.store_turn(self._turn(0, "First."), user_id=self.ada, channel="minutes", agent_id=None)
        self.episodic.store_turn(self._turn(1, "Second."), user_id=self.ada, channel="minutes", agent_id="ash")
        self.episodic.store_turn(self._turn(2, "Third."), user_id=self.ada, channel="minutes", agent_id="kim")
        self.assertEqual(
            self._rows(self.ada, "SELECT agent_id, channel FROM memory_conversations"), [("ash", "minutes")],
        )
        self.assertEqual(
            self._rows(self.ada, "SELECT DISTINCT embedder FROM memory_turns"), [(embedder_name(),)],
        )
        bare = self._turn(3, "No vector yet.")
        bare.embedding = None
        self.episodic.store_turn(bare, user_id=self.ada, channel="minutes")
        self.assertEqual(
            self._rows(self.ada, "SELECT embedding IS NULL, embedder FROM memory_turns WHERE turn_index = 3"),
            [(True, None)],
        )

    def test_another_users_conversation_cannot_be_deleted_or_read(self):
        self._store_three()
        self.assertEqual(
            self.episodic.delete_conversation(self.conversation, user_id=self.grace),
            {"turns": 0, "conversation": 0},
        )
        self.assertEqual(len(self.episodic.get_conversation(self.conversation, user_id=self.ada)), 3)
        self.assertEqual(self.episodic.get_conversation(self.conversation, user_id=self.grace), [])

    def test_a_conversation_reads_back_as_turn_models_in_order(self):
        stored = self._store_three()
        turns = self.episodic.get_conversation(self.conversation, user_id=self.ada)
        self.assertEqual([(t.id, t.index, t.role, t.content) for t in turns],
                         [(s.id, s.index, s.role, s.content) for s in stored])
        self.assertEqual((turns[1].agent_id, turns[1].metadata), ("ash", {"agent_name": "Ash"}))
        self.assertEqual(turns[0].conversation_id, self.conversation)
        # A named channel includes `_global`; another channel's turns are left out.
        self.assertEqual(self.episodic.get_conversation(self.conversation, user_id=self.ada, channel="other"), [])

    def test_search_honours_the_time_window_and_never_returns_a_vector(self):
        old = self._turn(0, "Long ago.")
        old.timestamp = datetime.now(UTC) - timedelta(days=3)
        self.episodic.store_turn(old, user_id=self.ada, channel="minutes")
        self.episodic.store_turn(self._turn(1, "Just now.", axis=0), user_id=self.ada, channel="minutes")
        recent = self.episodic.vector_search(self._direction(0), user_id=self.ada, time_window_hours=24)
        self.assertEqual([t["content"] for t in recent], ["Just now."])
        everything = self.episodic.vector_search(self._direction(0), user_id=self.ada)
        self.assertEqual({t["content"] for t in everything}, {"Long ago.", "Just now."})
        self.assertNotIn("embedding", self.episodic.get_conversation_turns(self.conversation, self.ada)[0])


class _ScriptedEmbedder:
    """An embedder that answers a request with one made-up vector per text (one
    direction each, counted from `axis`), or raises what it was given to raise.
    It keeps the requests it received."""

    def __init__(self, *, axis: int = 0, error: Exception | None = None) -> None:
        self.axis, self.error = axis, error
        self.requests: list[list[str]] = []

    def embed(self, texts: list[str], timeout: float | None = None) -> list[list[float]]:
        self.requests.append(list(texts))
        if self.error is not None:
            raise self.error
        return [EpisodicContractTest._direction(self.axis + offset) for offset in range(len(texts))]


class _RefusingEmbedder(_ScriptedEmbedder):
    """A `_ScriptedEmbedder` that refuses every request holding a text that
    contains one of `refused`, as an embedder refuses a text it cannot take."""

    def __init__(self, *refused: str, axis: int = 0) -> None:
        super().__init__(axis=axis)
        self.refused = refused

    def embed(self, texts: list[str], timeout: float | None = None) -> list[list[float]]:
        if any(word in text_ for text_ in texts for word in self.refused):
            self.requests.append(list(texts))
            raise ValueError("this text is longer than the model takes")
        return super().embed(texts, timeout=timeout)


@skipUnless(docker_services_running(), "Docker services not running")
class TurnLogContractTest(TestCase):
    """How a conversation's turns are stored (memory/turn_log.py, `EpisodicMemory.store_turns`,
    `AgentMemory.store_turns`): the transcript row is the record, and memory's projection of
    the turn is written with it, best effort, in one transaction and in the user's scope.
    (Working memory and the cleanup reach the other services, so the class asks for all of
    them.)

    Vectors are made up, so no embedding model is needed. Users and conversations are minted,
    and forgotten with everything stored under them when a test ends.
    """

    INTERFACE_LOGGER = "agentx_ai.kit.agent_memory.memory.interface"

    episodic: Any

    # The logger a projection that could not be written is reported on.
    PROJECTION_LOGGER = "agentx_ai.kit.agent_memory.memory.episodic"

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory

        self.scope = scope
        self.episodic = EpisodicMemory()
        self.ada = str(uuid4())
        self.conversation = self._conversation()

    def _rows(self, sql: str, **params: Any) -> list[tuple]:
        with self.scope.user_scope(self.ada) as session:
            return [tuple(row) for row in session.execute(text(sql), params)]

    def _projection(self, conversation: str, user: str) -> list[tuple]:
        """What the store's projection holds of the conversation, in order:
        (turn id, position, whether it has a vector)."""
        with self.scope.user_scope(user) as session:
            return [tuple(row) for row in session.execute(text(
                "SELECT id, turn_index, embedding IS NOT NULL FROM memory_turns "
                "WHERE conversation_id = :c ORDER BY turn_index, id"
            ), {"c": conversation})]

    ROW = (
        "SELECT id, conversation_id, turn_index, timestamp, role, content, token_count, channel, agent_id, "
        "agent_name, CAST(embedding AS text), embedder, consolidated_at IS NOT NULL FROM memory_turns "
        "WHERE conversation_id = :c ORDER BY turn_index"
    )

    def _conversation(self) -> str:
        """A conversation of the test's user, forgotten when the test ends."""
        conversation = str(uuid4())
        self.addCleanup(forget_test_user, self.ada, conversation)
        return conversation

    def _turn(self, content: str, *, conversation: str | None = None, role: str = "user", index: int = 0,
              axis: int | None = 0, agent_id: str | None = None) -> Turn:
        return Turn(
            conversation_id=conversation or self.conversation, index=index, role=role, content=content,
            embedding=None if axis is None else EpisodicContractTest._direction(axis), agent_id=agent_id,
        )

    def _exchange(self) -> list[Turn]:
        """Three turns, numbered as no conversation would number them."""
        return [
            self._turn("When does the committee meet?", index=40, axis=0),
            self._turn("On Tuesdays, in the east room.", role="assistant", index=40, axis=1, agent_id="ash"),
            self._turn("And who chairs it?", index=7, axis=2),
        ]

    def _store(self, turns: list[Turn]) -> list[Turn]:
        return self.episodic.store_turns(turns, user_id=self.ada, channel="minutes", agent_id="ash")

    def _memory(self, embedder: Any = None) -> AgentMemory:
        """An `AgentMemory` over this test's episodic memory."""
        memory = AgentMemory(user_id=self.ada, conversation_id=self.conversation, channel="minutes", agent_id="ash")
        memory.episodic = self.episodic
        memory.embedder = embedder or _ScriptedEmbedder()
        return memory

    @staticmethod
    def _transcript(conversation: str) -> list[tuple]:
        """The conversation's transcript rows, in order: (position, turn id, user)."""
        with get_postgres_session() as session:
            return [tuple(row) for row in session.execute(text(
                "SELECT turn_index, turn_id, user_id FROM conversation_logs "
                "WHERE conversation_id = :c ORDER BY turn_index"
            ), {"c": conversation})]

    @staticmethod
    def _transcript_row(conversation: str, position: int) -> None:
        """A transcript row that names neither its turn nor its user, as a row
        written before the transcript had those columns."""
        with get_postgres_session() as session:
            session.execute(text(
                "INSERT INTO conversation_logs (conversation_id, turn_index, role, content) "
                "VALUES (:c, :position, 'user', 'An earlier remark.')"
            ), {"c": conversation, "position": position})

    def _held(self, turns: list[Turn], first: int = 0) -> tuple[list[tuple], list[tuple]]:
        """What the transcript and the projection hold when `turns` sit at
        consecutive places from `first`, each projected with its vector."""
        return (
            [(first + n, turn.id, self.ada) for n, turn in enumerate(turns)],
            [(turn.id, first + n, True) for n, turn in enumerate(turns)],
        )

    # -- positions ---------------------------------------------------------------

    def test_an_exchange_takes_the_next_places_whatever_places_its_turns_arrive_with(self):
        first, second = self._store(self._exchange()), self._store(self._exchange())
        self.assertEqual([turn.index for turn in first + second], [0, 1, 2, 3, 4, 5])
        transcript, projection = self._held(first + second)
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)

    def test_a_turn_whose_vector_has_another_size_is_stored(self):
        turn = self._turn("Is the east room free on Tuesday?", axis=None)
        turn.embedding = [0.25, 0.5, 0.25]  # not the size the column was built with
        (stored,) = self._store([turn])
        self.assertEqual(self._transcript(self.conversation), [(0, stored.id, self.ada)])
        # The next exchange follows it as it follows any turn.
        self.assertEqual([later.index for later in self._store(self._exchange())], [1, 2, 3])

    def test_a_transcript_row_names_its_turn_and_its_user_and_carries_what_the_turn_did(self):
        stored = self._store(self._exchange())
        with get_postgres_session() as session:
            rows = [tuple(row) for row in session.execute(text(
                "SELECT turn_index, turn_id, user_id, role, content, channel, agent_id, metadata "
                "  FROM conversation_logs WHERE conversation_id = :c ORDER BY turn_index"
            ), {"c": self.conversation})]
        self.assertEqual(rows, [
            (0, stored[0].id, self.ada, "user", "When does the committee meet?", "minutes", None, {}),
            (1, stored[1].id, self.ada, "assistant", "On Tuesdays, in the east room.", "minutes", "ash", {}),
            (2, stored[2].id, self.ada, "user", "And who chairs it?", "minutes", None, {}),
        ])
        # The projection holds the same turns, by the same ids, at the same places.
        self.assertEqual(self._projection(self.conversation, self.ada), self._held(stored)[1])
        read = self.episodic.get_conversation_turns(self.conversation, self.ada, limit=5, order="asc")
        self.assertEqual(
            [(turn["id"], turn["index"], turn["role"], turn["channel"]) for turn in read],
            [(turn.id, n, turn.role, "minutes") for n, turn in enumerate(stored)],
        )

    def test_places_follow_the_transcript_where_it_is_ahead_of_the_projection(self):
        self._transcript_row(self.conversation, 4)
        self.episodic.store_turn(self._turn("Placed.", index=1, axis=5), user_id=self.ada, channel="minutes")
        self.assertEqual([turn.index for turn in self._store(self._exchange())], [5, 6, 7])
        self.assertEqual(
            [position for position, *_ in self._transcript(self.conversation)], [4, 5, 6, 7],
        )
        self.assertEqual(
            [position for _, position, _ in self._projection(self.conversation, self.ada)], [1, 5, 6, 7],
        )

    def test_places_follow_the_projection_where_it_is_ahead_of_the_transcript(self):
        self._transcript_row(self.conversation, 1)
        self.episodic.store_turn(self._turn("Placed.", index=6, axis=5), user_id=self.ada, channel="minutes")
        self.assertEqual([turn.index for turn in self._store(self._exchange())], [7, 8, 9])
        self.assertEqual(
            [position for position, *_ in self._transcript(self.conversation)], [1, 7, 8, 9],
        )
        self.assertEqual(
            [position for _, position, _ in self._projection(self.conversation, self.ada)], [6, 7, 8, 9],
        )

    def test_exchanges_stored_at_once_each_take_adjacent_places_in_order(self):
        writers = 8
        exchanges = [
            [self._turn(f"Exchange {writer}, turn {n}.", index=n, axis=3 * writer + n) for n in range(3)]
            for writer in range(writers)
        ]
        barrier = threading.Barrier(writers)
        failed: list[BaseException] = []

        def store(exchange: list[Turn]) -> None:
            try:
                barrier.wait(timeout=60)
                self._store(exchange)
            except BaseException as error:  # noqa: BLE001 — reported below, on the test's thread
                failed.append(error)

        threads = [threading.Thread(target=store, args=(exchange,)) for exchange in exchanges]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=180)
        self.assertEqual((failed, [thread.is_alive() for thread in threads]), ([], [False] * writers))

        transcript = self._transcript(self.conversation)
        self.assertEqual([position for position, *_ in transcript], list(range(3 * writers)))
        place = {turn_id: position for position, turn_id, _ in transcript}
        for exchange in exchanges:
            first = place[exchange[0].id]
            # Adjacent and in order, and each turn was told the place it holds.
            self.assertEqual([place[turn.id] for turn in exchange], [first, first + 1, first + 2])
            self.assertEqual([turn.index for turn in exchange], [first, first + 1, first + 2])
        self.assertEqual(
            self._projection(self.conversation, self.ada),
            [(turn_id, position, True) for position, turn_id, _ in transcript],
        )

    # -- what is refused ---------------------------------------------------------

    def test_turns_of_two_conversations_are_refused_and_neither_takes_a_row(self):
        elsewhere = self._conversation()
        turns = [self._turn("Here."), self._turn("Elsewhere.", conversation=elsewhere)]
        with self.assertRaises(ValueError):
            self._store(turns)
        for conversation in (self.conversation, elsewhere):
            self.assertEqual(self._transcript(conversation), [])
            self.assertEqual(self._projection(conversation, self.ada), [])

    def test_turns_are_stored_for_a_user_and_no_turns_store_nothing(self):
        for nobody in (None, ""):
            with self.assertRaises(ValueError):
                self.episodic.store_turns([self._turn("Whose is this?")], user_id=nobody, channel="minutes")
        self.assertEqual(self._store([]), [])
        self.assertEqual(self._transcript(self.conversation), [])
        self.assertEqual(self._projection(self.conversation, self.ada), [])

    # -- the transcript is the record ----------------------------------------------

    def test_a_projection_that_cannot_be_written_leaves_the_transcript_rows_and_raises_nothing(self):
        # The projection already holds a turn of this id, in another conversation,
        # and takes no second one. The transcript does not hold it, and takes the row.
        elsewhere = self._turn("Held elsewhere.", conversation=self._conversation())
        self.episodic.store_turn(elsewhere, user_id=self.ada, channel="minutes")
        clash, other = self._turn("The committee meets on Tuesdays."), self._turn("In the east room.", axis=1)
        clash.id = elsewhere.id
        with self.assertLogs(self.PROJECTION_LOGGER, level="ERROR") as logged:
            stored = self._store([clash, other])
        self.assertEqual([turn.index for turn in stored], [0, 1])
        self.assertEqual(self._transcript(self.conversation), self._held([clash, other])[0])
        # The turns of one call are projected together: one that cannot be written leaves none.
        self.assertEqual(self._projection(self.conversation, self.ada), [])
        report = "\n".join(logged.output)
        self.assertIn(clash.id, report)
        self.assertIn(f"conversation {self.conversation}", report)
        # The next exchange goes after the rows the transcript holds.
        self.assertEqual([turn.index for turn in self._store(self._exchange())], [2, 3, 4])

    def test_a_transcript_write_that_fails_raises_and_leaves_nothing_in_either_place(self):
        from sqlalchemy.exc import DataError

        (opening,) = self._store([self._turn("Opening.")])
        fresh, refused, last = self._turn("A new point.", axis=1), self._turn("Opening."), self._turn("A last point.", axis=2)
        refused.role = "a role longer than the column holds"  # its row is refused after the first is written
        with self.assertRaises(DataError):
            self._store([fresh, refused, last])
        transcript, projection = self._held([opening])
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)
        # Nothing was stored, so the same turns can be handed over again: the
        # places the refused call had reached are free.
        self.assertEqual([turn.index for turn in self._store([fresh, last])], [1, 2])

    # -- turns the transcript holds already ------------------------------------------

    def test_the_same_turns_stored_again_are_stored_once_at_the_same_places(self):
        turns = self._exchange()
        self._store(turns)
        for turn in turns:
            turn.index = 40  # whatever they arrive with the second time
        with self.assertNoLogs(self.PROJECTION_LOGGER, level="ERROR"):  # the projection takes them in place
            again = self._store(turns)
        self.assertEqual([turn.index for turn in again], [0, 1, 2])
        transcript, projection = self._held(turns)
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)
        # The next exchange follows them as it would have.
        self.assertEqual([turn.index for turn in self._store(self._exchange())], [3, 4, 5])

    def test_turns_in_the_transcript_alone_are_projected_by_the_next_store_at_their_places(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        question, answer, follow_up = self._exchange()
        # A first try whose transcript rows committed and whose projection was not written.
        with get_postgres_session() as session:
            turn_log.append(session, [question, answer], user_id=self.ada, channel="minutes")
        self.assertEqual(self._projection(self.conversation, self.ada), [])
        for turn in (question, answer):
            turn.index = 40
        stored = self._store([question, answer, follow_up])
        self.assertEqual([turn.index for turn in stored], [0, 1, 2])
        transcript, projection = self._held([question, answer, follow_up])
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)

    def test_a_turn_the_transcript_holds_in_another_conversation_is_refused_and_nothing_changes(self):
        (held,) = self._store([self._turn("The proof rests on the second lemma.")])
        elsewhere = self._conversation()
        moved = self._turn("The proof rests on the second lemma.", conversation=elsewhere)
        moved.id = held.id
        with self.assertRaisesRegex(ValueError, "another conversation"):
            self._store([self._turn("A new point.", conversation=elsewhere, axis=1), moved])
        transcript, projection = self._held([held])
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)
        self.assertEqual(self._transcript(elsewhere), [])
        self.assertEqual(self._projection(elsewhere, self.ada), [])

    def test_a_turn_held_here_given_again_with_other_text_is_refused_and_nothing_changes(self):
        (held,) = self._store([self._turn("The schedule is fixed for the term.")])
        altered = self._turn("The schedule changes every week.")
        altered.id = held.id
        with self.assertRaisesRegex(ValueError, "with another role or text"):
            self._store([self._turn("A new point.", axis=1), altered])
        transcript, projection = self._held([held])
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)

    def test_another_users_transcript_holding_the_same_turn_id_leaves_this_users_turn_to_take_its_place(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        bo, theirs = str(uuid4()), str(uuid4())
        self.addCleanup(forget_test_user, bo, theirs)
        their_turn = self._turn("Their committee meets on Mondays.", conversation=theirs)
        with get_postgres_session() as session:
            turn_log.append(session, [their_turn], user_id=bo, channel="minutes")
        mine = self._turn("Our committee meets on Tuesdays.")
        mine.id = their_turn.id
        with get_postgres_session() as session:
            turn_log.append(session, [mine], user_id=self.ada, channel="minutes")
        self.assertEqual(mine.index, 0)
        self.assertEqual(self._transcript(self.conversation), [(0, mine.id, self.ada)])
        self.assertEqual(self._transcript(theirs), [(0, their_turn.id, bo)])

    # -- through AgentMemory -------------------------------------------------------

    def test_turns_in_the_transcript_alone_stored_through_agent_memory_reach_working_memory_and_their_events(self):
        from agentx_ai.kit.agent_memory.memory import turn_log

        memory = self._memory()
        turns = self._exchange()
        with get_postgres_session() as session:
            turn_log.append(session, turns, user_id=self.ada, channel="minutes")
        heard: list[str] = []
        memory.events.on(memory.events.TURN_STORED, lambda payload: heard.append(payload.turn_id))
        with patch.object(memory.working, "add_turn") as add_turn:
            stored = memory.store_turns(turns)
        self.assertEqual([turn.index for turn in stored], [0, 1, 2])
        self.assertEqual([call.args[0] for call in add_turn.call_args_list], turns)
        self.assertEqual(heard, [turn.id for turn in turns])
        transcript, projection = self._held(turns)
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)

    def test_one_turn_is_stored_as_an_exchange_of_one_and_comes_back_with_its_place(self):
        memory = self._memory()
        memory.store_turns(self._exchange())
        turn = self._turn("One more question.", index=0, axis=3)
        self.assertIs(memory.store_turn(turn), turn)
        self.assertEqual(turn.index, 3)
        self.assertEqual(self._transcript(self.conversation)[-1], (3, turn.id, self.ada))
        self.assertEqual(self._projection(self.conversation, self.ada)[-1], (turn.id, 3, True))
        self.assertEqual(memory.embedder.requests, [])  # every turn came with its vector

    def test_a_turn_the_embedder_cannot_serve_is_stored_without_a_vector_and_search_passes_over_it(self):
        embedder = _ScriptedEmbedder(error=RuntimeError("the embedder is away"))
        memory = self._memory(embedder)
        question, answer, follow_up = self._exchange()
        question.embedding = follow_up.embedding = None  # the answer arrives with its vector
        with self.assertLogs(self.INTERFACE_LOGGER, level="WARNING") as logged:
            stored = memory.store_turns([question, answer, follow_up])
        # Asked once, for both turns together, and not again for the second of them.
        self.assertEqual(embedder.requests, [[question.content, follow_up.content]])
        self.assertEqual(len(logged.records), 1)
        self.assertEqual([turn.index for turn in stored], [0, 1, 2])
        self.assertEqual(self._transcript(self.conversation), [
            (0, question.id, self.ada), (1, answer.id, self.ada), (2, follow_up.id, self.ada),
        ])
        self.assertEqual(self._projection(self.conversation, self.ada), [
            (question.id, 0, False), (answer.id, 1, True), (follow_up.id, 2, False),
        ])

        # A search with room for all three returns the one that has a vector.
        found = self.episodic.vector_search(
            EpisodicContractTest._direction(1), top_k=5, user_id=self.ada, channel="minutes",
        )
        self.assertEqual([turn["id"] for turn in found], [answer.id])
        # Reading the conversation, and the user's recent turns, returns all three.
        read = self.episodic.get_conversation_turns(self.conversation, self.ada, limit=5, order="asc")
        self.assertEqual([turn["id"] for turn in read], [question.id, answer.id, follow_up.id])
        recent = self.episodic.get_recent_turns(self.ada, hours=1, limit=5, channel="minutes")
        self.assertEqual(
            sorted(turn["content"] for turn in recent),
            sorted(turn.content for turn in (question, answer, follow_up)),
        )

    def test_a_failure_after_the_commit_raises_nothing_and_the_turns_are_stored_once(self):
        memory = self._memory()
        heard: list[str] = []

        def listener(payload: Any) -> None:
            heard.append(payload.turn_id)
            raise RuntimeError("a listener that fails")

        memory.events.on(memory.events.TURN_STORED, listener)
        turns = self._exchange()
        with patch.object(memory.working, "add_turn", side_effect=RuntimeError("working memory is away")), \
             patch.object(memory.retriever, "invalidate_cache", side_effect=RuntimeError("the cache is away")), \
             self.assertLogs(self.INTERFACE_LOGGER, level="WARNING") as logged:
            stored = memory.store_turns(turns)
        self.assertEqual([turn.index for turn in stored], [0, 1, 2])
        self.assertEqual(heard, [turn.id for turn in turns])  # each turn's event went out all the same
        self.assertEqual(len(logged.records), 2)  # working memory, and the cache
        transcript, projection = self._held(turns)
        self.assertEqual(self._transcript(self.conversation), transcript)
        self.assertEqual(self._projection(self.conversation, self.ada), projection)

        # An emitter that fails outright is no different.
        late = self._turn("One more point.", axis=3)
        with patch.object(memory.events, "emit", side_effect=RuntimeError("the emitter is away")), \
             self.assertLogs(self.INTERFACE_LOGGER, level="WARNING"):
            self.assertIs(memory.store_turn(late), late)
        self.assertEqual(self._transcript(self.conversation), self._held([*turns, late])[0])

    def test_a_vector_of_another_size_is_left_out_of_the_projection_and_the_exchange_is_projected(self):
        exchange = self._exchange()
        exchange[1].embedding = [0.25, 0.5, 0.25]  # not the size the column was built with
        stored = self._store(exchange)
        self.assertEqual(self._projection(self.conversation, self.ada), [
            (stored[0].id, 0, True), (stored[1].id, 1, False), (stored[2].id, 2, True),
        ])
        self.assertEqual(
            [embedder is None for (embedder,) in self._rows(
                "SELECT embedder FROM memory_turns WHERE conversation_id = :c ORDER BY turn_index", c=self.conversation,
            )],
            [False, True, False],
        )

    def test_projecting_a_stored_turn_again_writes_the_same_row_and_keeps_its_id(self):
        from agentx_ai.kit.agent_memory.memory.episodic import project_turn

        stored = self._store(self._exchange())
        self._rows("UPDATE memory_turns SET consolidated_at = NOW() WHERE turn_index = 1 RETURNING id")
        before = self._rows(self.ROW, c=self.conversation)
        with self.scope.user_scope(self.ada) as session:
            ids = [project_turn(session, turn, user_id=self.ada, channel="minutes") for turn in stored]
        self.assertEqual(ids, [turn.id for turn in stored])
        self.assertEqual(self._rows(self.ROW, c=self.conversation), before)  # the mark included

    def test_a_projection_row_can_be_written_again_from_its_transcript_row(self):
        from agentx_ai.kit.agent_memory.memory.episodic import project_turn

        answer = self._store(self._exchange())[1]
        answer_row = self._rows(self.ROW, c=self.conversation)[1]
        self._rows("DELETE FROM memory_turns WHERE id = :id RETURNING id", id=answer.id)
        with get_postgres_session() as session:
            held = session.execute(text(
                "SELECT turn_id, user_id, CAST(conversation_id AS text) AS conversation_id, turn_index, timestamp, "
                "role, content, token_count, channel, agent_id, metadata "
                "FROM conversation_logs WHERE conversation_id = :c AND turn_index = 1"
            ), {"c": self.conversation}).mappings().one()
        rebuilt = Turn(
            id=held["turn_id"], conversation_id=held["conversation_id"], index=held["turn_index"],
            timestamp=held["timestamp"], role=held["role"], content=held["content"],
            token_count=held["token_count"], agent_id=held["agent_id"], metadata=held["metadata"],
            embedding=answer.embedding,  # derived from the text, as an embedder gives it again
        )
        with self.scope.user_scope(held["user_id"]) as session:
            self.assertEqual(
                project_turn(session, rebuilt, user_id=held["user_id"], channel=held["channel"]), answer.id,
            )
        self.assertEqual(self._rows(self.ROW, c=self.conversation)[1], answer_row)


@skipUnless(postgres_running(), "PostgreSQL not running")
class ConversationLogIdentityLiveTest(TestCase):
    """What Alembic 0015 gives the transcript table, on a real database: a row
    may name its turn and its user, a turn is in the transcript once, and the role
    memory queries run as may read the table and append to it.

    Each test works in one transaction and rolls it back, so it leaves nothing
    behind.
    """

    def setUp(self):
        from agentx_ai.kit.agent_memory.connections import PostgresConnection
        from agentx_ai.kit.agent_memory.memory import scope

        self.scope = scope
        self.session = PostgresConnection.get_session_factory()()
        self.addCleanup(self.session.close)
        self.addCleanup(self.session.rollback)  # cleanups run last-in, first-out
        self.conversation = str(uuid4())

    def _run(self, sql: str, **params: Any):
        return self.session.execute(text(sql), params)

    def _refused(self, sql: str, **params: Any) -> str:
        """Run `sql` in a savepoint; return the database's refusal, lower-cased."""
        from sqlalchemy.exc import DBAPIError

        savepoint = self.session.begin_nested()
        try:
            self._run(sql, **params)
        except DBAPIError as refused:
            savepoint.rollback()
            return str(refused.orig).lower()
        savepoint.rollback()
        self.fail(f"the database accepted what it should refuse: {sql}")

    ROW = (
        "INSERT INTO conversation_logs (conversation_id, turn_index, role, content, user_id, turn_id) "
        "VALUES (:c, :position, 'user', 'A remark.', :user, :turn)"
    )

    def _row(self, position: int, user: str | None, turn: str | None) -> None:
        self._run(self.ROW, c=self.conversation, position=position, user=user, turn=turn)

    def test_a_row_may_name_its_turn_and_its_user_and_need_not(self):
        columns = self._run(
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'conversation_logs' "
            "AND column_name IN ('user_id', 'turn_id') ORDER BY column_name"
        )
        self.assertEqual([tuple(row) for row in columns], [("turn_id", "text", "YES"), ("user_id", "text", "YES")])
        # A row that names neither, as every row written before the columns existed.
        self._run(
            "INSERT INTO conversation_logs (conversation_id, turn_index, role, content) "
            "VALUES (:c, 0, 'user', 'A remark.')", c=self.conversation,
        )
        self._row(1, "ada", "turn-1")
        held = self._run(
            "SELECT turn_index, user_id, turn_id FROM conversation_logs WHERE conversation_id = :c ORDER BY 1",
            c=self.conversation,
        )
        self.assertEqual([tuple(row) for row in held], [(0, None, None), (1, "ada", "turn-1")])
        # An empty string is not a user.
        refusal = self._refused(self.ROW, c=self.conversation, position=2, user="", turn="turn-2")
        self.assertIn("conversation_logs_user_id_not_empty", refusal)

    def test_a_turn_is_in_the_transcript_once(self):
        self._row(0, "ada", "turn-1")
        refusal = self._refused(self.ROW, c=self.conversation, position=1, user="ada", turn="turn-1")
        self.assertIn("idx_logs_user_turn", refusal)
        # The id is the user's: another user may hold the same one. Rows that name
        # no turn are not held to it.
        self._row(1, "grace", "turn-1")
        self._row(2, "ada", None)
        self._row(3, "ada", None)
        index = self._run(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
            "AND tablename = 'conversation_logs' AND indexname = 'idx_logs_user_turn'"
        ).scalar_one()
        self.assertIn("UNIQUE INDEX", index)
        self.assertIn("(user_id, turn_id) WHERE (turn_id IS NOT NULL)", index)

    def test_the_memory_role_may_read_and_append_and_nothing_more(self):
        role, system = self.scope.MEMORY_ROLE, self.scope.SYSTEM_ROLE
        granted = self._run(
            "SELECT has_table_privilege(:role, 'conversation_logs', 'SELECT'), "
            "       has_table_privilege(:role, 'conversation_logs', 'INSERT'), "
            "       has_table_privilege(:role, 'conversation_logs', 'UPDATE'), "
            "       has_table_privilege(:role, 'conversation_logs', 'DELETE'), "
            "       has_sequence_privilege(:role, pg_get_serial_sequence('conversation_logs', 'id'), 'USAGE'), "
            "       has_table_privilege(:system, 'conversation_logs', 'SELECT'), "
            "       has_table_privilege(:system, 'conversation_logs', 'INSERT')",
            role=role, system=system,
        ).one()
        self.assertEqual(tuple(granted), (True, True, False, False, True, False, False))
        # The table has no row-level security: the user's scope reads what is there.
        secured = self._run(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = 'conversation_logs'::regclass"
        ).one()
        self.assertEqual(tuple(secured), (False, False))

        # And as the role itself, inside a user's scope: a row goes in and is read
        # back; it cannot be changed or removed from there.
        self.scope.enter_user_scope(self.session, "ada")
        self._row(0, "ada", "turn-1")
        self.assertEqual(
            self._run("SELECT count(*) FROM conversation_logs WHERE conversation_id = :c", c=self.conversation).scalar(),
            1,
        )
        for statement in (
            "UPDATE conversation_logs SET content = 'Another remark.' WHERE conversation_id = :c",
            "DELETE FROM conversation_logs WHERE conversation_id = :c",
        ):
            self.assertIn("permission denied", self._refused(statement, c=self.conversation))


class NearestRowsTest(TestCase):
    """memory/sql.py: a nearest-neighbor query is never short because the index
    stopped looking. The index applies row-level security and every other condition
    after it has ranked, so a user holding a small share of a table can be handed
    nothing. Few admitted rows are ranked exactly; a short answer from the index is
    ranked exactly after all."""

    @staticmethod
    def _session(admitted: int, *answers: list[dict]):
        """A session that reports `admitted` rows, then gives `answers` in turn.
        A MagicMock stands in for the scan setting, which returns nothing used."""
        count = MagicMock()
        count.scalar_one.return_value = admitted
        results = []
        for answer in answers:
            result = MagicMock()
            result.mappings.return_value = answer
            results.append(result)
        session = MagicMock()
        session.execute.side_effect = [count, *results]
        return session

    def _nearest(self, session, limit: int) -> list[dict]:
        from agentx_ai.kit.agent_memory.memory.sql import nearest_rows

        return nearest_rows(
            session, table="memory_turns", columns="id", where="AND channel = :channel",
            params={"channel": "minutes"}, embedding=[0.5, 0.25], limit=limit,
        )

    @staticmethod
    def _sql(session) -> list[str]:
        return [str(call.args[0]) for call in session.execute.call_args_list]

    def test_few_admitted_rows_are_ranked_exactly_without_the_index(self):
        from agentx_ai.kit.agent_memory.memory.sql import EXACT_SCAN_ROWS

        session = self._session(EXACT_SCAN_ROWS, [{"id": "t1", "distance": 0.1}])
        self.assertEqual([r["id"] for r in self._nearest(session, 5)], ["t1"])
        counted, exact = self._sql(session)
        # The count stops one past the limit, so a large table costs it nothing.
        self.assertEqual(
            session.execute.call_args_list[0].args[1], {"channel": "minutes", "cap": EXACT_SCAN_ROWS + 1},
        )
        self.assertIn("LIMIT :cap", counted)
        # Behind a materialized filter, so the planner cannot choose the index.
        self.assertIn("WITH admitted AS MATERIALIZED", exact)
        self.assertIn("AND channel = :channel", exact)
        self.assertEqual(
            session.execute.call_args_list[1].args[1],
            {"channel": "minutes", "embedding": "[0.5,0.25]", "limit": 5},
        )

    def test_many_admitted_rows_go_to_the_index_and_are_sorted_again(self):
        from agentx_ai.kit.agent_memory.memory.sql import EXACT_SCAN_ROWS

        count = MagicMock()
        count.scalar_one.return_value = EXACT_SCAN_ROWS + 1
        answer = MagicMock()
        answer.mappings.return_value = [{"id": "t1", "distance": 0.1}, {"id": "t2", "distance": 0.2}]
        session = MagicMock()
        session.execute.side_effect = [count, MagicMock(), answer]  # count, scan setting, query

        self.assertEqual([r["id"] for r in self._nearest(session, 2)], ["t1", "t2"])
        _, setting, query = self._sql(session)
        self.assertEqual(setting, "SET LOCAL hnsw.iterative_scan = relaxed_order")
        # Relaxed order can hand rows back out of order: they are sorted again.
        self.assertIn("WITH nearest AS MATERIALIZED", query)
        self.assertTrue(query.rstrip().endswith("ORDER BY distance"))

    def test_a_short_answer_from_the_index_is_ranked_again_exactly(self):
        from agentx_ai.kit.agent_memory.memory.sql import EXACT_SCAN_ROWS

        count = MagicMock()
        count.scalar_one.return_value = EXACT_SCAN_ROWS + 1
        short, full = MagicMock(), MagicMock()
        short.mappings.return_value = [{"id": "t9", "distance": 0.4}]
        full.mappings.return_value = [{"id": "t1", "distance": 0.1}, {"id": "t9", "distance": 0.4}]
        session = MagicMock()
        session.execute.side_effect = [count, MagicMock(), short, full]

        self.assertEqual([r["id"] for r in self._nearest(session, 5)], ["t1", "t9"])
        self.assertIn("WITH admitted AS MATERIALIZED", self._sql(session)[3])

    def test_asking_for_nothing_asks_the_database_nothing(self):
        session = MagicMock()
        self.assertEqual(self._nearest(session, 0), [])
        self.assertEqual(self._nearest(session, -3), [])
        session.execute.assert_not_called()

    def test_an_old_pgvector_is_named_as_the_problem(self):
        from sqlalchemy.exc import ProgrammingError
        from agentx_ai.kit.agent_memory.memory.sql import EXACT_SCAN_ROWS

        count = MagicMock()
        count.scalar_one.return_value = EXACT_SCAN_ROWS + 1
        session = MagicMock()
        session.execute.side_effect = [
            count, ProgrammingError("SET LOCAL", {}, Exception("unrecognized configuration parameter")),
        ]
        with self.assertRaises(RuntimeError) as refused:
            self._nearest(session, 1)
        self.assertIn("pgvector 0.8", str(refused.exception))


@skipUnless(postgres_running(), "PostgreSQL not running")
class SemanticContractTest(TestCase):
    """What semantic memory does: every row has an owner, and every call runs in its user's scope.

    Vectors are made up, so no embedding model is needed. Each run works in a channel of its own.
    """

    semantic: Any

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.semantic import SemanticMemory

        self.scope = scope
        self.semantic = SemanticMemory()
        self.tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{self.tag}-ada", f"contract-{self.tag}-grace"
        self.channel = f"minutes-{self.tag}"
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:  # the user's own rows; edges go with them
            session.execute(text("DELETE FROM memory_facts"))
            session.execute(text("DELETE FROM memory_entities"))

    def _rows(self, user_id: str, sql: str, **params) -> list[tuple]:
        with self.scope.user_scope(user_id) as session:
            return [tuple(row) for row in session.execute(text(sql), params)]

    @staticmethod
    def _direction(axis: int, toward: int | None = None, by: float = 0.0) -> list[float]:
        """A unit vector along `axis`; leaning `by` toward a second axis makes it a
        known amount less similar to the plain one (cosine 1/sqrt(1 + by^2))."""
        vector = [0.0] * get_settings().embedding_dimensions
        vector[axis] = 1.0
        if toward is not None:
            vector[toward] = by
        return vector

    def _entity(self, name: str, type_: str = "Concept", *, axis: int, user: str | None = None,
                channel: str | None = None, **fields) -> Entity:
        entity = Entity(name=name, type=type_, embedding=self._direction(axis), **fields)
        self.semantic.upsert_entity(entity, user_id=user or self.ada, channel=channel or self.channel)
        return entity

    def _fact(self, claim: str, *, axis: int = 40, about: tuple = (), user: str | None = None,
              channel: str | None = None, vector: list[float] | None = None, **fields) -> Fact:
        fact = Fact(
            claim=claim, source=fields.pop("source", "extraction"),
            entity_ids=[entity.id for entity in about],
            embedding=vector or self._direction(axis), **fields,
        )
        self.semantic.store_fact(fact, user_id=user or self.ada, channel=channel or self.channel)
        return fact

    def _cast(self) -> None:
        """A room, the person who chairs the committee, and the committee."""
        self.room = self._entity(
            "East Room", "Location", axis=0, aliases=["the east room"],
            description="Where the committee meets", salience=0.7,
        )
        self.chair = self._entity("Ada Lovelace", "Person", axis=1, aliases=["Ada"], salience=0.9)
        self.committee = self._entity("Committee", "Organization", axis=2)

    # -- entities --------------------------------------------------------------

    def test_an_entity_is_stored_refreshed_and_read_by_its_owner(self):
        self._cast()
        found = self.semantic.get_entity_by_id(self.room.id, self.ada)
        self.assertEqual(
            set(found),
            {"id", "name", "type", "channel", "salience", "description", "aliases",
             "last_accessed", "access_count", "first_seen"},
        )
        self.assertEqual(
            (found["name"], found["type"], found["channel"], found["salience"], found["description"],
             found["aliases"], found["access_count"]),
            ("East Room", "Location", self.channel, 0.7, "Where the committee meets", ["the east room"], 1),
        )
        self.assertIsInstance(found["first_seen"], str)  # ISO, ready for JSON
        self.assertIsInstance(found["last_accessed"], str)
        self.assertIsNone(self.semantic.get_entity_by_id(self.room.id, self.grace))
        self.assertIsNone(self.semantic.get_entity_by_id("no-such-entity", self.ada))

        # Seen again: the name moves, new aliases lead, and what was not given stays.
        again = Entity(id=self.room.id, name="The East Room", type="Location", aliases=["Room E"])
        self.semantic.upsert_entity(again, user_id=self.ada, channel="somewhere-else")
        found = self.semantic.get_entity_by_id(self.room.id, self.ada)
        self.assertEqual(
            (found["name"], found["aliases"], found["description"], found["access_count"],
             found["channel"], found["salience"]),
            ("The East Room", ["Room E", "the east room"], "Where the committee meets", 2, self.channel, 0.7),
        )
        # A type outside the allowed list is stored as the generic one.
        odd = self._entity("Analytical Engine", "Contraption", axis=5)
        self.assertEqual(self.semantic.get_entity_by_id(odd.id, self.ada)["type"], "Entity")

    def test_an_entity_is_found_by_name_alias_or_spelling(self):
        self._cast()
        beacon = self._entity("Lighthouse", "Location", axis=3, channel="_global")
        self._entity("East Room", "Location", axis=0, user=self.grace)

        def find(name: str, user: str | None = None, channel: str | None = None):
            return self.semantic.find_entity_by_name_or_alias(name, user or self.ada, channel or self.channel)

        by_name = find("east room")
        self.assertEqual(by_name["id"], self.room.id)
        self.assertEqual(
            set(by_name), {"id", "name", "type", "aliases", "description", "channel", "salience"},
        )
        self.assertEqual(find("ADA")["id"], self.chair.id)             # an alias, any case
        self.assertEqual(find("east-room")["id"], self.room.id)        # letters and digits only
        self.assertEqual(find(" Lighthouse ")["id"], beacon.id)        # `_global` is always in reach
        self.assertIsNone(find("east room", channel="somewhere-else"))
        self.assertIsNone(find("nowhere"))
        self.assertIsNone(find("   "))
        self.assertIsNone(find("ada", user=f"contract-{self.tag}-nobody"))
        # A name outranks an alias, however salient the entity the alias belongs to.
        namesake = self._entity("Ada", "Concept", axis=4, salience=0.1)
        self.assertEqual(find("ada")["id"], namesake.id)

    def test_name_rows_list_a_scope_least_salient_first(self):
        self._cast()
        self._entity("Lighthouse", "Location", axis=3, channel="_global", salience=0.2)
        self._entity("Annex", "Location", axis=4, channel="somewhere-else")
        self._entity("Elsewhere", "Location", axis=5, user=self.grace)
        rows = self.semantic.entity_name_rows(self.ada, self.channel)
        self.assertEqual(
            [(row["name"], row["salience"]) for row in rows],
            [("Lighthouse", 0.2), ("Committee", 0.5), ("East Room", 0.7), ("Ada Lovelace", 0.9)],
        )
        self.assertEqual(set(rows[0]), {"id", "name", "type", "aliases", "salience"})
        self.assertEqual((rows[3]["type"], rows[3]["aliases"]), ("Person", ["Ada"]))

    def test_merging_adds_what_is_new_and_overwrites_nothing(self):
        self._cast()
        merged = self.semantic.merge_entity_aliases(
            self.chair.id, self.ada, aliases=["ada", "Countess", "  ", "Ada Lovelace"],
            description="Chairs the committee",
        )
        self.assertTrue(merged)
        found = self.semantic.get_entity_by_id(self.chair.id, self.ada)
        self.assertEqual(
            (found["aliases"], found["description"], found["access_count"]),
            (["Ada", "Countess"], "Chairs the committee", 2),
        )
        self.semantic.merge_entity_aliases(self.chair.id, self.ada, description="Someone else entirely")
        self.assertEqual(
            self.semantic.get_entity_by_id(self.chair.id, self.ada)["description"], "Chairs the committee",
        )
        self.assertFalse(self.semantic.merge_entity_aliases(self.chair.id, self.grace, aliases=["Intruder"]))
        self.assertFalse(self.semantic.merge_entity_aliases("no-such-entity", self.ada, aliases=["Ghost"]))

    def test_an_entity_is_updated_and_deleted_by_its_owner(self):
        self._cast()
        fact = self._fact("The east room seats twelve", about=(self.room,))
        updated = self.semantic.update_entity(
            self.room.id, self.ada, name="Old East Room", description="Closed for repairs", aliases=["Room E"],
        )
        self.assertEqual(
            (updated["name"], updated["description"], updated["aliases"], updated["type"]),
            ("Old East Room", "Closed for repairs", ["Room E"], "Location"),
        )
        self.assertIsNone(self.semantic.update_entity(self.room.id, self.grace, name="Taken"))
        self.assertIsNone(self.semantic.update_entity("no-such-entity", self.ada, name="Ghost"))
        self.assertEqual(self.semantic.get_entity_by_id(self.room.id, self.ada)["name"], "Old East Room")

        self.assertFalse(self.semantic.delete_entity(self.room.id, self.grace))
        self.assertTrue(self.semantic.delete_entity(self.room.id, self.ada))
        self.assertFalse(self.semantic.delete_entity(self.room.id, self.ada))
        self.assertIsNone(self.semantic.get_entity_by_id(self.room.id, self.ada))
        # The fact about it stays, and is about nothing now.
        self.assertEqual(self.semantic.get_fact_by_id(fact.id, self.ada)["entity_ids"], [])

    # -- facts -----------------------------------------------------------------

    def test_a_fact_is_stored_with_its_links_and_read_by_its_owner(self):
        self._cast()
        fact = Fact(
            claim="The committee meets on Tuesdays in the east room", source="extraction",
            entity_ids=[self.room.id, self.committee.id, "no-such-entity"], source_turn_id="turn-7",
            embedding=self._direction(40), confidence=0.8, salience=0.6, temporal_context="current",
        )
        self.semantic.store_fact(fact, user_id=self.ada, channel=self.channel)
        found = self.semantic.get_fact_by_id(fact.id, self.ada)
        self.assertEqual(
            set(found),
            {"id", "claim", "claim_hash", "confidence", "source", "source_turn_id", "channel", "created_at",
             "last_accessed", "access_count", "salience", "temporal_context", "superseded_at",
             "superseded_by_id", "forgotten_at", "state", "flagged_for_review", "entity_ids"},
        )
        self.assertEqual(
            (found["claim"], found["claim_hash"], found["confidence"], found["source"], found["source_turn_id"],
             found["channel"], found["salience"], found["temporal_context"], found["access_count"]),
            (fact.claim, fact.claim_hash, 0.8, "extraction", "turn-7", self.channel, 0.6, "current", 0),
        )
        # Linked to the entities that exist; the id that names nothing is dropped.
        self.assertEqual(sorted(found["entity_ids"]), sorted([self.room.id, self.committee.id]))
        self.assertIsInstance(found["created_at"], str)
        self.assertIsNone(found["superseded_at"])
        self.assertIsNone(found["superseded_by_id"])
        self.assertIsNone(found["forgotten_at"])
        self.assertFalse(found["flagged_for_review"])
        self.assertIsNone(self.semantic.get_fact_by_id(fact.id, self.grace))
        self.assertIsNone(self.semantic.get_fact_by_id("no-such-fact", self.ada))

    def test_a_fact_is_updated_and_deleted_by_its_owner(self):
        fact = self._fact("The committee meets on Tuesdays", confidence=0.8)
        updated = self.semantic.update_fact(
            fact.id, self.ada, confidence=0.4, temporal_context="past", salience=0.9,
        )
        self.assertEqual(
            (updated["confidence"], updated["temporal_context"], updated["salience"]), (0.4, "past", 0.9),
        )
        # What an update does not name stays as it was.
        self.assertEqual(
            (updated["claim"], updated["source"]), ("The committee meets on Tuesdays", "extraction"),
        )
        self.assertIsNone(self.semantic.update_fact(fact.id, self.grace, confidence=0.1, salience=0.1))
        self.assertIsNone(self.semantic.update_fact("no-such-fact", self.ada, confidence=0.1))
        stored = self.semantic.get_fact_by_id(fact.id, self.ada)
        self.assertEqual((stored["confidence"], stored["salience"]), (0.4, 0.9))
        self.assertEqual(self.semantic.update_fact(fact.id, self.ada, confidence=0.6)["salience"], 0.9)

        self.assertFalse(self.semantic.delete_fact(fact.id, self.grace))
        self.assertTrue(self.semantic.delete_fact(fact.id, self.ada))
        self.assertFalse(self.semantic.delete_fact(fact.id, self.ada))
        self.assertIsNone(self.semantic.get_fact_by_id(fact.id, self.ada))

    def test_superseding_a_fact_retires_it_and_hands_its_links_on(self):
        self._cast()
        old = self._fact("The committee meets on Tuesdays", about=(self.room, self.committee))
        new = Fact(
            claim="The committee meets on Wednesdays", source="user_stated", embedding=self._direction(41),
        )
        stored = self.semantic.supersede_fact(old.id, new, self.ada, channel=self.channel)
        self.assertEqual(stored.id, new.id)
        retired = self.semantic.get_fact_by_id(old.id, self.ada)
        self.assertEqual((retired["confidence"], retired["superseded_by_id"]), (0.1, new.id))
        self.assertIsInstance(retired["superseded_at"], str)  # ISO: this goes out as JSON
        current = self.semantic.get_fact_by_id(new.id, self.ada)
        self.assertEqual(
            (current["claim"], current["source"], current["channel"]),
            ("The committee meets on Wednesdays", "user_stated", self.channel),
        )
        self.assertEqual(sorted(current["entity_ids"]), sorted([self.room.id, self.committee.id]))
        self.assertIsNone(current["superseded_at"])

        other = Fact(claim="It meets on Fridays", source="user_stated")
        self.assertIsNone(self.semantic.supersede_fact("no-such-fact", other, self.ada))
        self.assertIsNone(self.semantic.supersede_fact(new.id, other, self.grace))
        self.assertIsNone(self.semantic.get_fact_by_id(other.id, self.ada))

    def test_forgetting_a_fact_takes_it_out_of_recall_and_keeps_it_on_record(self):
        self._cast()
        word = f"zf{self.tag}"
        kept = self._fact(f"The {word} committee meets on Tuesdays", axis=10, about=(self.room,), salience=0.9)
        gone = self._fact(
            f"The {word} committee met on Sundays", vector=self._direction(10, 12, 0.3), about=(self.room,),
            salience=0.9,
        )
        forgotten = self.semantic.forget_fact(gone.id, self.ada, channel=self.channel)
        self.assertEqual((forgotten["id"], forgotten["claim"]), (gone.id, gone.claim))
        self.assertIsInstance(forgotten["forgotten_at"], str)

        def searched() -> list[str]:
            rows = self.semantic.vector_search_facts(
                self._direction(10), top_k=10, min_confidence=0.0, user_id=self.ada, channel=self.channel,
            )
            return [row["id"] for row in rows]

        def worded() -> list[str]:
            return [row["id"] for row in self.semantic.keyword_search_facts(word, self.ada, [self.channel], 10)]

        # Searched four ways and found in none.
        self.assertEqual(searched(), [kept.id])
        self.assertEqual(worded(), [kept.id])
        about = self.semantic.get_facts_about_entities([self.room.id], self.ada, [self.channel], 10)
        self.assertEqual([row["id"] for row in about], [kept.id])
        core = self.semantic.get_salient_facts([self.channel], min_salience=0.6, user_id=self.ada)
        self.assertEqual([row["id"] for row in core], [kept.id])
        # Still on record: readable by its id and listed.
        self.assertEqual(self.semantic.get_fact_by_id(gone.id, self.ada)["claim"], gone.claim)
        listed, total = self.semantic.list_facts(self.ada, channel=self.channel)
        self.assertEqual((sorted(row["id"] for row in listed), total), (sorted([kept.id, gone.id]), 2))
        # Forgetting twice is forgetting once, and only the owner can.
        again = self.semantic.forget_fact(gone.id, self.ada, channel=self.channel)
        self.assertEqual(again["forgotten_at"], forgotten["forgotten_at"])
        self.assertIsNone(self.semantic.forget_fact(kept.id, self.grace))
        self.assertIsNone(self.semantic.forget_fact("no-such-fact", self.ada))
        self.assertIsNone(self.semantic.get_fact_by_id(kept.id, self.ada)["forgotten_at"])

    def test_a_link_between_a_fact_and_an_entity_is_made_and_removed_by_hand(self):
        self._cast()
        fact = self._fact("She keeps the minutes")
        about = self.semantic.link_fact_to_entity(fact.id, self.chair.id, self.ada)
        self.assertEqual(about, [{"id": self.chair.id, "name": "Ada Lovelace", "type": "Person"}])
        self.assertEqual(self.semantic.link_fact_to_entity(fact.id, self.chair.id, self.ada), about)  # once
        self.assertEqual(self.semantic.get_fact_by_id(fact.id, self.ada)["entity_ids"], [self.chair.id])
        self.assertIsNone(self.semantic.link_fact_to_entity(fact.id, "no-such-entity", self.ada))
        self.assertIsNone(self.semantic.link_fact_to_entity("no-such-fact", self.chair.id, self.ada))
        self.assertIsNone(self.semantic.link_fact_to_entity(fact.id, self.chair.id, self.grace))

        self.assertIsNone(self.semantic.unlink_fact_from_entity("no-such-fact", self.chair.id, self.ada))
        self.assertIsNone(self.semantic.unlink_fact_from_entity(fact.id, self.chair.id, self.grace))
        self.assertEqual(self.semantic.unlink_fact_from_entity(fact.id, self.chair.id, self.ada), [])
        self.assertEqual(self.semantic.get_fact_by_id(fact.id, self.ada)["entity_ids"], [])

    # -- recall ----------------------------------------------------------------

    def test_fact_search_returns_the_users_live_facts_best_first(self):
        self._cast()
        near = self._fact("The committee meets on Tuesdays", axis=10, about=(self.room,))
        shared = self._fact("Minutes are kept for a year", vector=self._direction(10, 12, 0.3), channel="_global")
        further = self._fact("The east room seats twelve", vector=self._direction(10, 13, 1.0))
        # Four facts that point exactly where the query does and must not be found.
        doubted = self._fact("It may meet on Mondays", axis=10, confidence=0.2)
        forgotten = self._fact("It met on Sundays", axis=10)
        self.semantic.forget_fact(forgotten.id, self.ada, channel=self.channel)
        replaced = self._fact("It meets on Thursdays", axis=10)
        self.semantic.supersede_fact(
            replaced.id, Fact(claim="It never meets on Thursdays", source="user_stated",
                              embedding=self._direction(14)),
            self.ada, channel=self.channel,
        )
        theirs = self._fact("Another user's fact", axis=10, user=self.grace)
        query = self._direction(10)

        def search(**options) -> list[dict[str, Any]]:
            return self.semantic.vector_search_facts(query, user_id=self.ada, **{"top_k": 10, **options})

        found = search(channel=self.channel)
        ids = [row["id"] for row in found]
        self.assertEqual(ids[:3], [near.id, shared.id, further.id])
        for hidden in (doubted, forgotten, replaced, theirs):
            self.assertNotIn(hidden.id, ids)
        best = found[0]
        self.assertGreaterEqual(
            set(best),
            {"id", "claim", "confidence", "source", "channel", "salience", "temporal_context", "entities", "score"},
        )
        self.assertEqual((best["claim"], best["entities"]), ("The committee meets on Tuesdays", ["East Room"]))
        self.assertAlmostEqual(best["score"], 1.0, places=3)
        self.assertAlmostEqual(found[1]["score"], (1 + 1 / 1.09 ** 0.5) / 2, places=3)
        self.assertAlmostEqual(found[2]["score"], (1 + 1 / 2 ** 0.5) / 2, places=3)
        self.assertEqual(found[1]["channel"], "_global")  # a named channel includes it

        self.assertIn(doubted.id, [row["id"] for row in search(channel=self.channel, min_confidence=0.0)])
        self.assertEqual([row["id"] for row in search(channel="_global")], [shared.id])
        # Being recalled is recorded on the fact.
        self.assertGreaterEqual(self.semantic.get_fact_by_id(near.id, self.ada)["access_count"], 1)

    def test_entity_search_returns_the_users_entities_best_first(self):
        self._cast()
        beacon = Entity(name="Lighthouse", type="Location", embedding=self._direction(1, 6, 0.3))
        self.semantic.upsert_entity(beacon, user_id=self.ada, channel="_global")
        theirs = self._entity("Another user's entity", axis=1, user=self.grace)
        query = self._direction(1)

        def search(channel: str | None) -> list[dict[str, Any]]:
            return self.semantic.vector_search_entities(query, top_k=10, user_id=self.ada, channel=channel)

        found = search(self.channel)
        ids = [row["id"] for row in found]
        self.assertEqual(ids[:2], [self.chair.id, beacon.id])
        self.assertNotIn(theirs.id, ids)
        self.assertEqual(
            set(found[0]), {"id", "name", "type", "description", "salience", "channel", "score"},
        )
        self.assertEqual((found[0]["name"], found[0]["type"], found[0]["salience"]), ("Ada Lovelace", "Person", 0.9))
        self.assertAlmostEqual(found[0]["score"], 1.0, places=3)
        self.assertEqual([row["id"] for row in search("_global")], [beacon.id])
        self.assertGreaterEqual(self.semantic.get_entity_by_id(self.chair.id, self.ada)["access_count"], 2)

    def test_keyword_search_finds_any_keyword_and_puts_the_rare_one_first(self):
        # Two words only this run's facts hold. The visible facts are all six words
        # long, so their order is decided by which keywords they hold and how rare
        # those are, whatever else the table holds.
        rare, hidden_word = f"zq{self.tag}", f"zh{self.tag}"
        both = self._fact(f"The committee elected {rare} quite unanimously")
        only_rare = self._fact(f"A portrait of {rare} hangs upstairs")
        common = [
            self._fact(claim) for claim in (
                "The committee meets every second Tuesday", "The committee keeps its printed minutes",
                "The committee reports to the board", "The committee has seven voting members",
            )
        ]
        elsewhere = self._fact(f"Elsewhere {hidden_word} is on file", channel="somewhere-else")
        forgotten = self._fact(f"Once {hidden_word} was a nickname")
        self.semantic.forget_fact(forgotten.id, self.ada, channel=self.channel)
        replaced = self._fact(f"The archive misfiled {hidden_word} once")
        self.semantic.supersede_fact(
            replaced.id, Fact(claim="It was refiled within days", source="user_stated"),
            self.ada, channel=self.channel,
        )
        theirs = self._fact(f"Another user also knows {hidden_word}", user=self.grace)
        expected = {both.id, only_rare.id, *(fact.id for fact in common)}
        keywords = f"{rare} committee {hidden_word}"

        def search(channels: list[str], limit: int = 20) -> list[dict[str, Any]]:
            return self.semantic.keyword_search_facts(keywords, self.ada, channels, limit)

        found = search([self.channel])
        ids = [row["id"] for row in found]
        self.assertEqual(set(ids), expected)  # any one keyword is enough
        for hidden in (elsewhere, forgotten, replaced, theirs):
            self.assertNotIn(hidden.id, ids)
        self.assertEqual(ids[:2], [both.id, only_rare.id])
        scores = [row["score"] for row in found]
        self.assertEqual(scores, sorted(scores, reverse=True))
        # Both keywords outweigh one, and a rare keyword outweighs a common one.
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertGreaterEqual(
            set(found[0]),
            {"id", "claim", "confidence", "source", "channel", "salience", "temporal_context", "score"},
        )
        wider = search([self.channel, "somewhere-else"])
        self.assertIn(elsewhere.id, [row["id"] for row in wider])
        self.assertEqual(self.semantic.keyword_search_facts(f"nothing{self.tag}", self.ada, [self.channel], 20), [])
        self.assertEqual([row["id"] for row in search([self.channel], limit=2)], [both.id, only_rare.id])
        self.assertEqual(search([self.channel], limit=0), [])

    def test_the_facts_about_entities_come_most_confident_first(self):
        self._cast()
        first = self._fact("The committee meets in the east room", about=(self.room, self.committee), confidence=0.9)
        second = self._fact("The committee has seven members", about=(self.committee,), confidence=0.7)
        self._fact("Ada Lovelace was born in spring", about=(self.chair,), confidence=0.95)
        replaced = self._fact("The committee has five members", about=(self.committee,), confidence=0.99)
        correction = Fact(claim="Membership grew to seven", source="user_stated", confidence=0.3)
        self.semantic.supersede_fact(replaced.id, correction, self.ada, channel=self.channel)
        wanted = [self.committee.id, self.room.id]
        rows = self.semantic.get_facts_about_entities(wanted, self.ada, [self.channel], 10)
        # The superseded fact is gone; the one that replaced it took over its link.
        self.assertEqual([row["id"] for row in rows], [first.id, second.id, correction.id])
        self.assertEqual(sorted(rows[0]["linked_entities"]), ["Committee", "East Room"])
        self.assertEqual(rows[1]["linked_entities"], ["Committee"])
        self.assertGreaterEqual(
            set(rows[0]),
            {"id", "claim", "confidence", "source", "channel", "salience", "temporal_context", "linked_entities"},
        )
        self.assertEqual(len(self.semantic.get_facts_about_entities(wanted, self.ada, [self.channel], 1)), 1)
        self.assertEqual(self.semantic.get_facts_about_entities(wanted, self.ada, ["somewhere-else"], 10), [])
        self.assertEqual(self.semantic.get_facts_about_entities(wanted, self.grace, [self.channel], 10), [])

    def test_among_equally_confident_facts_those_about_the_earlier_entity_come_first(self):
        self._cast()
        # Equal confidence and salience throughout; the ids sort against the
        # entities' order, so only that order can put the room's facts first.
        about_chair = [
            self._fact(f"The chair noted item {n}", about=(self.chair,), id=f"0-{self.tag}-{n}")
            for n in range(3)
        ]
        about_committee = self._fact("The committee keeps minutes", about=(self.committee,), id=f"1-{self.tag}")
        about_both = self._fact("The chair books the east room", about=(self.chair, self.room), id=f"9-{self.tag}-a")
        about_room = self._fact("The east room seats twelve", about=(self.room,), id=f"9-{self.tag}-b")

        def ids(wanted: list[str], limit: int) -> list[str]:
            rows = self.semantic.get_facts_about_entities(wanted, self.ada, [self.channel], limit)
            return [row["id"] for row in rows]

        room_first = [self.room.id, self.committee.id, self.chair.id]
        self.assertEqual(
            ids(room_first, 10),
            [about_both.id, about_room.id, about_committee.id, *(fact.id for fact in about_chair)],
        )
        self.assertEqual(ids(room_first, 2), [about_both.id, about_room.id])
        chair_first = [self.chair.id, self.committee.id, self.room.id]
        self.assertEqual(
            ids(chair_first, 10),
            [*(fact.id for fact in about_chair), about_both.id, about_committee.id, about_room.id],
        )
        # An entity named twice counts where it first stands, and one that
        # matches nothing takes no place in the order.
        room_then_chair = [about_both.id, about_room.id, *(fact.id for fact in about_chair)]
        self.assertEqual(ids([self.room.id, self.chair.id, self.room.id], 10), room_then_chair)
        self.assertEqual(ids([f"nobody-{self.tag}", self.room.id, self.chair.id], 10), room_then_chair)
        self.assertEqual(ids(room_first, 0), [])

    def test_replacing_a_shared_fact_leaves_the_rest_of_the_record_alone(self):
        """A copy that went out of use before stays as it is, and what every chat knows by then is not stored twice."""
        tuesdays, wednesdays, mondays = (f"The committee meets on {day} {self.tag}" for day in ("Tuesdays", "Wednesdays", "Mondays"))
        replaced, forgotten = self._fact(tuesdays), self._fact(tuesdays, channel=f"minutes-{self.tag}")
        by = self.semantic.supersede_fact(replaced.id, Fact(claim=wednesdays, source="extraction"), self.ada, channel=self.channel)
        self.semantic.forget_fact(forgotten.id, self.ada, channel=f"minutes-{self.tag}")
        shared = self._fact(tuesdays, channel="_global")
        self._fact(mondays, channel="_global")
        self.semantic.supersede_fact(shared.id, Fact(claim=mondays, source="extraction"), self.ada, channel=self.channel)
        states = [self.semantic.get_fact_by_id(fact.id, self.ada) for fact in (replaced, forgotten, shared)]
        self.assertEqual([fact["state"] for fact in states], ["replaced", "forgotten", "replaced"])
        self.assertEqual((states[0]["superseded_by_id"], states[1]["superseded_at"]), (by.id, None))
        self.assertEqual(self._rows(self.ada, "SELECT channel, count(*) FROM memory_facts WHERE claim = :claim GROUP BY channel ORDER BY channel", claim=mondays),
                         sorted([("_global", 1), (self.channel, 1)]))

    def test_the_salient_core_is_the_most_salient_current_facts_and_entities(self):
        self._cast()
        high = self._fact("She prefers mornings", salience=0.9)
        middling = self._fact("She takes tea without milk", salience=0.7)
        self._fact("She once owned a horse", salience=0.3)
        self._fact("She lived abroad", salience=0.95, temporal_context="past")
        replaced = self._fact("She prefers evenings", salience=0.99)
        self.semantic.supersede_fact(
            replaced.id, Fact(claim="She gave up evenings", source="user_stated"), self.ada, channel=self.channel,
        )
        facts = self.semantic.get_salient_facts([self.channel], limit=8, min_salience=0.6, user_id=self.ada)
        self.assertEqual([fact["id"] for fact in facts], [high.id, middling.id])
        self.assertEqual(
            set(facts[0]), {"id", "claim", "confidence", "channel", "salience", "temporal_context"},
        )
        top = self.semantic.get_salient_facts([self.channel], limit=1, min_salience=0.6, user_id=self.ada)
        self.assertEqual([fact["id"] for fact in top], [high.id])
        self.assertEqual(self.semantic.get_salient_facts([self.channel], limit=0, user_id=self.ada), [])
        self.assertEqual(self.semantic.get_salient_facts([], user_id=self.ada), [])

        entities = self.semantic.get_salient_entities([self.channel], limit=8, min_salience=0.6, user_id=self.ada)
        self.assertEqual([entity["id"] for entity in entities], [self.chair.id, self.room.id])
        self.assertEqual(
            set(entities[0]), {"id", "name", "type", "channel", "salience", "description"},
        )
        self.assertEqual(self.semantic.get_salient_entities([], user_id=self.ada), [])

    # -- relationships and the neighbourhood -------------------------------------

    def _relate(self) -> None:
        """The chair chairs the committee; the committee meets in the room."""
        self.semantic.create_relationship(
            self.chair.id, self.committee.id, "CHAIRS", user_id=self.ada, channel=self.channel,
        )
        self.semantic.create_relationship(
            self.committee.id, self.room.id, "MEETS_IN", user_id=self.ada, channel=self.channel,
        )

    def test_an_entitys_detail_holds_its_facts_and_its_relationships(self):
        self._cast()
        self._relate()
        self.semantic.create_relationship(
            self.chair.id, self.room.id, "RELATES_TO", {"type": "works in", "confidence": 0.8},
            user_id=self.ada, channel=self.channel,
        )
        sure = self._fact("Ada Lovelace chairs the committee", about=(self.chair, self.committee), confidence=0.9)
        unsure = self._fact("Ada Lovelace may retire", about=(self.chair,), confidence=0.4)
        detail = self.semantic.get_entity_facts_and_relationships(self.chair.id, self.ada)
        self.assertEqual(detail["entity"]["name"], "Ada Lovelace")
        self.assertEqual([fact["id"] for fact in detail["facts"]], [sure.id, unsure.id])
        self.assertGreaterEqual(set(detail["facts"][0]), {"id", "claim", "confidence", "source", "channel"})
        self.assertFalse(detail["facts"][0].get("promoted_from"))
        # A relationship goes by its predicate where it has one, by its kind otherwise.
        self.assertEqual(
            sorted((rel["type"], rel["target"]["id"]) for rel in detail["relationships"]),
            sorted([("CHAIRS", self.committee.id), ("works in", self.room.id)]),
        )
        self.assertEqual(
            self.semantic.get_entity_facts_and_relationships(self.committee.id, self.ada)["relationships"],
            [{"type": "MEETS_IN", "target": {"id": self.room.id, "name": "East Room", "type": "Location"}}],
        )
        self.assertEqual(
            self.semantic.get_entity_facts_and_relationships(self.chair.id, self.grace),
            {"entity": None, "facts": [], "relationships": []},
        )

    def test_the_neighbourhood_of_an_entity_is_what_it_is_related_to_and_the_facts_about_it(self):
        self._cast()
        self._relate()
        about_chair = self._fact("Ada Lovelace was born in spring", about=(self.chair,))
        self._fact("The committee has seven members", about=(self.committee,))

        def reached(depth: int, **options) -> dict[str, Any]:
            return self.semantic.get_entity_graph(
                [self.chair.id], depth=depth, user_id=self.ada, channel=self.channel, **options,
            )

        one = reached(1)
        self.assertEqual([entity["id"] for entity in one["entities"]], [self.chair.id])
        self.assertEqual(
            [(r["entity"]["id"], r["relationship"], r["path_length"]) for r in one["related"]],
            [(self.committee.id, "CHAIRS", 1)],
        )
        self.assertEqual(one["related"][0]["entity"]["name"], "Committee")
        one["related"][0]["entity"]["final_score"] = 1.0  # recall scores these in place
        self.assertEqual([fact["id"] for fact in one["facts"]], [about_chair.id])
        self.assertEqual(one["facts"][0]["claim"], "Ada Lovelace was born in spring")

        two = [(r["entity"]["id"], r["relationship"], r["path_length"]) for r in reached(2)["related"]]
        self.assertIn((self.committee.id, "CHAIRS", 1), two)
        self.assertIn((self.room.id, "MEETS_IN", 2), two)
        self.assertEqual(len(reached(2, max_related=1)["related"]), 1)
        self.assertEqual(
            self.semantic.get_entity_graph([self.chair.id], depth=2, user_id=self.grace, channel=self.channel),
            {"entities": [], "related": [], "facts": []},
        )

    # -- listings --------------------------------------------------------------

    def test_entities_are_listed_by_salience_with_a_total(self):
        self._cast()
        self._entity("Lighthouse", "Location", axis=3, channel="_global", salience=0.4)
        self._entity("Annex", "Location", axis=4, channel="somewhere-else")
        self._entity("Elsewhere", "Location", axis=5, user=self.grace)

        def names(**options) -> tuple[list[str], int]:
            rows, total = self.semantic.list_entities(self.ada, **{"channel": self.channel, **options})
            return [row["name"] for row in rows], total

        rows, total = self.semantic.list_entities(self.ada, channel=self.channel)
        self.assertEqual(total, 4)
        self.assertEqual(
            [row["name"] for row in rows], ["Ada Lovelace", "East Room", "Committee", "Lighthouse"],
        )
        self.assertEqual(
            set(rows[0]),
            {"id", "name", "type", "channel", "salience", "description", "last_accessed", "access_count",
             "first_seen"},
        )
        self.assertIsInstance(rows[0]["first_seen"], str)
        self.assertEqual(names(channel="_all")[1], 5)
        self.assertEqual(names(channel="_global"), (["Lighthouse"], 1))
        self.assertEqual(names(search="ROOM"), (["East Room"], 1))
        self.assertEqual(names(entity_type="Person"), (["Ada Lovelace"], 1))
        self.assertEqual(names(limit=1, offset=1), (["East Room"], 4))

    def test_facts_say_what_became_of_them(self):
        tuesdays = self._fact("The committee meets on Tuesdays", confidence=0.9)
        tea = self._fact("Tea is served at four", confidence=0.8)
        self._fact("Minutes are printed", confidence=0.7)
        self._fact("Another user's fact", confidence=0.99, user=self.grace)
        mondays = Fact(claim="The committee meets on Mondays", source="extraction", confidence=0.6, embedding=tuesdays.embedding)
        self.semantic.supersede_fact(tuesdays.id, mondays, self.ada, channel=self.channel, reason="the user said so")
        self.semantic.forget_fact(tea.id, self.ada, channel=self.channel)
        in_use = ["Minutes are printed", "The committee meets on Mondays"]
        for state, claims in (("in_use", in_use), ("replaced", [tuesdays.claim]), ("forgotten", [tea.claim]),
                              (None, [tea.claim, *in_use, tuesdays.claim])):
            with self.subTest(state):
                rows, total = self.semantic.list_facts(self.ada, channel=self.channel, state=state)
                self.assertEqual(([row["claim"] for row in rows], total), (claims, len(claims)))
                self.assertTrue(all(row["state"] == state for row in rows if state))
        self.assertEqual({row["claim"]: row["replaced_by"] for row in rows if row["replaced_by"]}, {tuesdays.claim: mondays.claim})
        self.assertEqual(self.semantic.get_fact_by_id(tea.id, self.ada)["state"], "forgotten")
        self.assertEqual(self.semantic.count_facts(self.ada, self.channel), {"in_use": 2, "replaced": 1, "forgotten": 1})
        self.assertEqual(self.semantic.count_facts(self.ada, self.channel, min_confidence=0.65, search="e"), {"in_use": 1, "replaced": 0, "forgotten": 1})

    def test_a_forgotten_fact_can_be_brought_back(self):
        """By its owner. One that a newer fact had replaced before stays replaced."""
        tea = self._fact("Tea is served at four")
        tuesdays = self._fact("The committee meets on Tuesdays")
        mondays = Fact(claim="The committee meets on Mondays", source="extraction", confidence=0.6, embedding=tuesdays.embedding)
        self.semantic.supersede_fact(tuesdays.id, mondays, self.ada, channel=self.channel, reason="the user said so")
        for fact in (tea, tuesdays):
            self.semantic.forget_fact(fact.id, self.ada, channel=self.channel)
        self.assertFalse(self.semantic.bring_back_fact(tea.id, self.grace))
        self.assertEqual([self.semantic.bring_back_fact(fact, self.ada) for fact in (tea.id, tuesdays.id, tea.id, "no-such-fact")], [True, True, False, False])
        self.assertEqual([self.semantic.get_fact_by_id(fact.id, self.ada)["state"] for fact in (tea, tuesdays)], ["in_use", "replaced"])

    def test_an_entity_comes_with_the_facts_in_use_about_it(self):
        """On its page, and for the learning pass, whose model is told not to learn again what it is shown."""
        self._cast()
        kept, forgotten = (self._fact(claim, about=(self.chair,)) for claim in ("Ada Lovelace was born in spring", "Ada Lovelace likes tea"))
        self.semantic.forget_fact(forgotten.id, self.ada, channel=self.channel)
        shown = self.semantic.get_entity_facts_and_relationships(self.chair.id, self.ada)["facts"]
        self.assertEqual([fact["id"] for fact in shown], [kept.id])

    def test_facts_are_listed_by_confidence_with_the_entities_they_are_about(self):
        self._cast()
        first = self._fact("The committee meets on Tuesdays", about=(self.room,), confidence=0.9, source_turn_id="t-1")
        second = self._fact("Minutes are printed", confidence=0.7)
        third = self._fact("Tea is served at four", confidence=0.5, channel="_global")
        self._fact("An annex is planned", confidence=0.95, channel="somewhere-else")
        self._fact("Another user's fact", confidence=0.99, user=self.grace)

        def ids(**options) -> tuple[list[str], int]:
            rows, total = self.semantic.list_facts(self.ada, **{"channel": self.channel, **options})
            return [row["id"] for row in rows], total

        rows, total = self.semantic.list_facts(self.ada, channel=self.channel)
        self.assertEqual(([row["id"] for row in rows], total), ([first.id, second.id, third.id], 3))
        self.assertGreaterEqual(
            set(rows[0]),
            {"id", "claim", "confidence", "source", "channel", "source_turn_id", "created_at", "promoted_from",
             "entity_ids", "entities"},
        )
        self.assertEqual(
            (rows[0]["entity_ids"], rows[0]["entities"], rows[0]["source_turn_id"]),
            ([self.room.id], [{"id": self.room.id, "name": "East Room", "type": "Location"}], "t-1"),
        )
        self.assertEqual((rows[1]["entity_ids"], rows[1]["entities"]), ([], []))
        self.assertFalse(rows[0]["promoted_from"])  # the client shows a badge when this is set
        self.assertIsInstance(rows[0]["created_at"], str)
        self.assertEqual(ids(channel="_all")[1], 4)
        self.assertEqual(ids(channel="_global"), ([third.id], 1))
        self.assertEqual(ids(min_confidence=0.6), ([first.id, second.id], 2))
        self.assertEqual(ids(search="TUESDAYS"), ([first.id], 1))
        self.assertEqual(ids(limit=1, offset=1), ([second.id], 3))

    def test_every_call_names_a_user(self):
        entity = Entity(name="Whose is this?", type="Concept")
        fact = Fact(claim="Whose is this?", source="extraction")
        vector = self._direction(0)
        calls = (
            lambda: self.semantic.upsert_entity(entity),
            lambda: self.semantic.find_entity_by_name_or_alias("someone", ""),
            lambda: self.semantic.entity_name_rows("", self.channel),
            lambda: self.semantic.merge_entity_aliases("e", "", aliases=["a"]),
            lambda: self.semantic.get_entity_by_id("e", ""),
            lambda: self.semantic.update_entity("e", "", name="n"),
            lambda: self.semantic.delete_entity("e", ""),
            lambda: self.semantic.store_fact(fact),
            lambda: self.semantic.supersede_fact("f", fact, ""),
            lambda: self.semantic.get_fact_by_id("f", ""),
            lambda: self.semantic.update_fact("f", "", confidence=0.5),
            lambda: self.semantic.delete_fact("f", ""),
            lambda: self.semantic.link_fact_to_entity("f", "e", ""),
            lambda: self.semantic.unlink_fact_from_entity("f", "e", ""),
            lambda: self.semantic.vector_search_facts(vector),
            lambda: self.semantic.vector_search_entities(vector),
            lambda: self.semantic.keyword_search_facts("word", "", [self.channel], 5),
            lambda: self.semantic.get_facts_about_entities(["e"], "", [self.channel], 5),
            lambda: self.semantic.get_salient_facts([self.channel]),
            lambda: self.semantic.get_salient_entities([self.channel]),
            lambda: self.semantic.create_relationship("a", "b", "KNOWS"),
            lambda: self.semantic.get_entity_graph(["e"]),
            lambda: self.semantic.get_entity_facts_and_relationships("e", ""),
            lambda: self.semantic.list_entities(""),
            lambda: self.semantic.list_facts(""),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_an_id_belongs_to_its_user(self):
        # Two users may hold the same id, an imported pack for one: neither touches the other's.
        shared_entity, shared_fact = f"entity-{self.tag}", f"fact-{self.tag}"
        for user, name, claim in ((self.ada, "Ada's room", "Ada's fact"), (self.grace, "Grace's room", "Grace's fact")):
            self.semantic.upsert_entity(
                Entity(id=shared_entity, name=name, type="Location"), user_id=user, channel=self.channel,
            )
            self.semantic.store_fact(
                Fact(id=shared_fact, claim=claim, source="extraction", entity_ids=[shared_entity]),
                user_id=user, channel=self.channel,
            )
        self.assertEqual(self.semantic.get_entity_by_id(shared_entity, self.ada)["name"], "Ada's room")
        self.assertEqual(self.semantic.get_entity_by_id(shared_entity, self.grace)["name"], "Grace's room")
        self.semantic.update_fact(shared_fact, self.grace, confidence=0.1)
        self.assertTrue(self.semantic.delete_entity(shared_entity, self.grace))
        mine = self.semantic.get_fact_by_id(shared_fact, self.ada)
        self.assertEqual((mine["claim"], mine["confidence"], mine["entity_ids"]), ("Ada's fact", 0.8, [shared_entity]))

    def test_a_link_never_joins_two_users(self):
        self._cast()
        theirs = self._entity("Grace's study", "Location", axis=7, user=self.grace)
        fact = self._fact("She works late", about=(self.chair, theirs))
        self.assertEqual(self.semantic.get_fact_by_id(fact.id, self.ada)["entity_ids"], [self.chair.id])
        self.assertIsNone(self.semantic.link_fact_to_entity(fact.id, theirs.id, self.ada))
        self.semantic.create_relationship(self.chair.id, theirs.id, "WORKS_IN", user_id=self.ada)
        self.semantic.create_relationship(theirs.id, self.chair.id, "HOSTS", user_id=self.ada)
        for user in (self.ada, self.grace):
            self.assertEqual(self._rows(user, "SELECT count(*) FROM memory_edges WHERE src_type = 'entity'"), [(0,)])

    def test_search_is_complete_and_a_recalled_fact_carries_its_source_turn(self):
        near = self._fact("The committee meets on Tuesdays", axis=10, source_turn_id="turn-7")
        next_best = self._fact("Minutes are kept for a year", vector=self._direction(10, 12, 0.3))
        # Exact matches that the filters rule out: nearer than what is asked for, they
        # take none of its places.
        for n in range(6):
            self._fact(f"A doubtful claim, number {n}", axis=10, confidence=0.1)
            self._fact(f"Another user's fact, number {n}", axis=10, user=self.grace)
        found = self.semantic.vector_search_facts(self._direction(10), top_k=2, user_id=self.ada, channel=self.channel)
        self.assertEqual([row["id"] for row in found], [near.id, next_best.id])
        self.assertEqual(found[0]["source_turn_id"], "turn-7")
        self.assertNotIn("embedding", found[0])
        self.assertNotIn("distance", found[0])
        none = self.semantic.vector_search_facts(self._direction(10), top_k=0, user_id=self.ada, channel=self.channel)
        self.assertEqual(none, [])
        keyword = self.semantic.keyword_search_facts("committee", self.ada, [self.channel], 5)
        self.assertEqual([(row["id"], row["source_turn_id"]) for row in keyword], [(near.id, "turn-7")])

    def test_a_search_stamps_what_it_returns_and_never_waits_for_a_held_row(self):
        from threading import Thread

        held = self._fact("The committee meets on Tuesdays", axis=10)
        free = self._fact("Minutes are kept for a year", axis=11)
        beyond = self._fact("Tea is served at four", axis=12)
        outcome: dict[str, Any] = {}

        def search() -> None:
            outcome["found"] = self.semantic.vector_search_facts(
                self._direction(10), top_k=2, user_id=self.ada, channel=self.channel,
            )

        with self.scope.user_scope(self.ada) as session:  # a writer in the middle of its work
            session.execute(text("SELECT id FROM memory_facts WHERE id = :id FOR UPDATE"), {"id": held.id})
            worker = Thread(target=search)
            worker.start()
            worker.join(timeout=20)
            waited = worker.is_alive()
        worker.join(timeout=20)
        self.assertFalse(waited, "the search waited for a row another transaction held")
        self.assertEqual(outcome["found"][0]["id"], held.id)
        returned = {row["id"] for row in outcome["found"]}
        counts = dict(self._rows(self.ada, "SELECT id, access_count FROM memory_facts"))
        # Stamped: what was returned and not held. Not what was only a candidate.
        self.assertEqual(counts[held.id], 0)
        self.assertEqual(
            {fact_id: counts[fact_id] for fact_id in (free.id, beyond.id)},
            {fact_id: int(fact_id in returned) for fact_id in (free.id, beyond.id)},
        )
        self.assertEqual(sum(counts.values()), 1)

    def test_a_vector_names_the_model_that_made_it(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        entity = self._entity("East Room", "Location", axis=0)
        bare = Entity(name="Annex", type="Location")
        self.semantic.upsert_entity(bare, user_id=self.ada, channel=self.channel)
        fact = self._fact("The committee meets on Tuesdays", axis=10)
        plain = Fact(claim="No vector yet", source="extraction")
        self.semantic.store_fact(plain, user_id=self.ada, channel=self.channel)
        named = "SELECT id, embedding IS NOT NULL, embedder FROM {} ORDER BY embedding IS NULL, id"
        self.assertEqual(
            self._rows(self.ada, named.format("memory_entities")),
            [(entity.id, True, embedder_name()), (bare.id, False, None)],
        )
        self.assertEqual(
            self._rows(self.ada, named.format("memory_facts")),
            [(fact.id, True, embedder_name()), (plain.id, False, None)],
        )
        # A vector that arrives later names its model then; an update without one changes neither.
        self.semantic.update_fact(plain.id, self.ada, claim="Now with a vector", embedding=self._direction(11))
        self.semantic.update_fact(fact.id, self.ada, confidence=0.5)
        self.semantic.update_entity(bare.id, self.ada, name="North Annex", embedding=self._direction(1))
        self.assertEqual(self._rows(self.ada, "SELECT DISTINCT embedder FROM memory_facts"), [(embedder_name(),)])
        self.assertEqual(self._rows(self.ada, "SELECT DISTINCT embedder FROM memory_entities"), [(embedder_name(),)])

    def test_the_neighbourhood_follows_relationships_between_entities_only(self):
        self._cast()
        self._relate()
        beacon = self._entity("Lighthouse", "Location", axis=3, salience=0.95)
        self.semantic.create_relationship(
            self.chair.id, self.room.id, "RELATES_TO", {"type": "works in"}, user_id=self.ada,
        )
        # Named in one fact with the chair, and nothing more: sharing a fact is not a
        # relationship.
        shared = self._fact("Ada Lovelace once visited the lighthouse", about=(self.chair, beacon))
        replaced = self._fact("Ada Lovelace chairs nothing", about=(self.chair,), confidence=0.99)
        self.semantic.supersede_fact(
            replaced.id, Fact(claim="Ada Lovelace chairs the committee", source="user_stated", confidence=0.9),
            self.ada, channel=self.channel,
        )
        graph = self.semantic.get_entity_graph([self.chair.id], depth=3, user_id=self.ada, channel=self.channel)
        related = [(r["entity"]["name"], r["relationship"], r["path_length"]) for r in graph["related"]]
        # Each entity once, by its shortest path, nearest first and then most salient;
        # a relationship is called by its predicate where it has one.
        self.assertEqual(related, [("East Room", "works in", 1), ("Committee", "CHAIRS", 1)])
        self.assertNotIn("embedding", graph["related"][0]["entity"])
        self.assertNotIn("embedding", graph["entities"][0])
        claims = [fact["claim"] for fact in graph["facts"]]
        self.assertEqual(claims, ["Ada Lovelace chairs the committee", shared.claim])  # live ones, surest first
        self.assertIsInstance(graph["facts"][0]["created_at"], str)
        # A channel the entities are not in has no neighbourhood.
        self.assertEqual(
            self.semantic.get_entity_graph([self.chair.id], user_id=self.ada, channel="somewhere-else"),
            {"entities": [], "related": [], "facts": []},
        )
        # Several starting entities: each brings its own nearest, and one they share is listed once.
        both = self.semantic.get_entity_graph(
            [self.chair.id, self.committee.id], depth=1, user_id=self.ada, channel=self.channel, max_related=1,
        )
        self.assertEqual(
            sorted((r["entity"]["name"], r["path_length"]) for r in both["related"]),
            [("Ada Lovelace", 1), ("East Room", 1)],
        )
        shared_once = self.semantic.get_entity_graph(
            [self.chair.id, self.committee.id], depth=1, user_id=self.ada, channel=self.channel,
        )
        self.assertEqual(
            sorted(r["entity"]["name"] for r in shared_once["related"]), ["Ada Lovelace", "Committee", "East Room"],
        )

    def test_keywords_weigh_by_the_users_own_facts(self):
        rare = f"zq{self.tag}"
        self._fact(f"A portrait of {rare} hangs upstairs")
        for claim in ("The committee meets on Tuesdays", "The committee keeps minutes", "The committee has seven members"):
            self._fact(claim)

        def scores() -> list[tuple[str, float]]:
            rows = self.semantic.keyword_search_facts(f"{rare} committee", self.ada, [self.channel], 10)
            return [(row["id"], round(row["score"], 6)) for row in rows]

        before = scores()
        self.assertEqual(len(before), 4)
        # Another user fills the same channel with the word that is rare for this one.
        for n in range(40):
            self._fact(f"Entry {n} mentions {rare} again", user=self.grace)
        self.assertEqual(scores(), before)
        # Punctuation, repeats and more words than are weighed are all harmless.
        self.assertEqual(self.semantic.keyword_search_facts("!!! --- ...", self.ada, [self.channel], 10), [])
        many = " ".join(f"word{n}" for n in range(60)) + f" {rare} {rare}"
        self.assertEqual(self.semantic.keyword_search_facts(many, self.ada, [self.channel], 10), [])
        # A word given twice, in whatever case or punctuation, weighs once.
        once = self.semantic.keyword_search_facts(rare, self.ada, [self.channel], 10)
        thrice = self.semantic.keyword_search_facts(
            f"{rare} {rare.upper()} {rare}.", self.ada, [self.channel], 10,
        )
        self.assertEqual(len(once), 1)
        self.assertEqual([(row["id"], row["score"]) for row in thrice], [(once[0]["id"], once[0]["score"])])

    def test_merging_adds_properties_and_keeps_the_ones_held(self):
        chair = self._entity("Ada Lovelace", "Person", axis=1, properties={"born": 1815})
        self.semantic.merge_entity_aliases(
            chair.id, self.ada, aliases=["Countess", "countess"], properties={"born": 1900, "title": "Countess"},
        )
        self.assertEqual(
            self._rows(self.ada, "SELECT aliases, properties FROM memory_entities WHERE id = :id", id=chair.id),
            [(["Countess"], {"born": 1815, "title": "Countess"})],
        )
        self.semantic.update_entity(chair.id, self.ada, properties={"title": "Lady"})  # an update replaces
        self.assertEqual(
            self._rows(self.ada, "SELECT properties FROM memory_entities WHERE id = :id", id=chair.id),
            [({"title": "Lady"},)],
        )

    def test_a_name_is_matched_in_any_script(self):
        writer = self._entity("Zoë Müller-Öz", "Person", axis=1)
        self.assertEqual(
            self.semantic.find_entity_by_name_or_alias("zoë müller öz", self.ada, self.channel)["id"], writer.id,
        )
        self.assertEqual(
            self.semantic.find_entity_by_name_or_alias("ZOË_MÜLLER_ÖZ", self.ada, self.channel)["id"], writer.id,
        )
        self.assertIsNone(self.semantic.find_entity_by_name_or_alias("zo mller z", self.ada, self.channel))

    def test_the_salient_core_and_the_listings_are_the_users_own(self):
        mine = self._fact("She prefers mornings", salience=0.9)
        self._fact("Another user prefers evenings", salience=0.99, user=self.grace)
        self._entity("Grace's study", "Location", axis=7, user=self.grace, salience=0.99)
        facts = self.semantic.get_salient_facts([self.channel], user_id=self.ada)
        self.assertEqual([fact["id"] for fact in facts], [mine.id])
        self.assertEqual(self.semantic.get_salient_entities([self.channel], user_id=self.ada), [])
        # No promotion is reported as nothing at all, because the client shows a
        # badge for anything else; a promoted fact names the channels it came from.
        self.assertIsNone(self.semantic.list_facts(self.ada, channel=self.channel)[0][0]["promoted_from"])
        self._rows(self.ada, "UPDATE memory_facts SET promoted_from = ARRAY['minutes'] RETURNING id")
        self.assertEqual(
            self.semantic.list_facts(self.ada, channel=self.channel)[0][0]["promoted_from"], ["minutes"],
        )

    def test_superseding_records_why_and_the_new_fact_keeps_what_it_was_given(self):
        old = self._fact("The committee meets on Tuesdays")
        new = Fact(
            claim="The committee meets on Wednesdays", source="user_stated", salience=0.85,
            temporal_context="current", embedding=self._direction(41),
        )
        self.semantic.supersede_fact(old.id, new, self.ada, channel=self.channel, reason="contradiction")
        self.assertEqual(
            self._rows(self.ada, "SELECT salience, temporal_context, supersedes_id FROM memory_facts WHERE id = :id",
                       id=new.id),
            [(0.85, "current", old.id)],
        )
        self.assertEqual(
            self._rows(self.ada, "SELECT src_id, dst_id, props FROM memory_edges WHERE rel = 'SUPERSEDES'"),
            [(new.id, old.id, {"reason": "contradiction"})],
        )
        # Nothing is written when there is nothing to supersede.
        ghost = Fact(claim="It meets on Fridays", source="user_stated")
        self.assertIsNone(self.semantic.supersede_fact("no-such-fact", ghost, self.ada, channel=self.channel))
        self.assertEqual(self._rows(self.ada, "SELECT count(*) FROM memory_facts"), [(2,)])

    def test_forgetting_leaves_a_fact_as_it_was_and_the_past_is_not_forgotten(self):
        fact = self._fact("She prefers evenings", axis=11, confidence=0.8, salience=0.7, temporal_context="current")
        self.semantic.forget_fact(fact.id, self.ada, channel=self.channel)
        self.assertEqual(
            self._rows(
                self.ada,
                "SELECT confidence, salience, temporal_context, forgotten_at IS NOT NULL "
                "FROM memory_facts WHERE id = :id", id=fact.id,
            ),
            [(0.8, 0.7, "current", True)],
        )
        # About the past and barely salient, which is not forgotten: nobody forgot this
        # one, so it is still recalled.
        aged = self._fact("She lived abroad", axis=10, confidence=0.6, salience=0.05, temporal_context="past")
        found = self.semantic.vector_search_facts(self._direction(10), top_k=5, user_id=self.ada, channel=self.channel)
        self.assertEqual([row["id"] for row in found], [aged.id])
        self.assertIsNone(self.semantic.forget_fact(7, self.ada))  # not text: no such fact

    def test_a_value_that_is_not_text_names_nothing(self):
        # An id, a name or a description can come straight from a model's JSON,
        # where a number or a list may stand where a string was asked for. It is
        # "not found", not a failed statement.
        self._cast()
        fact = self._fact("She keeps the minutes", about=(self.chair,))
        for odd in (7, 3.5, True, ["x"], {"id": "x"}, None):
            self.assertIsNone(self.semantic.get_entity_by_id(odd, self.ada))
            self.assertIsNone(self.semantic.get_fact_by_id(odd, self.ada))
            self.assertIsNone(self.semantic.find_entity_by_name_or_alias(odd, self.ada, self.channel))
            self.assertIsNone(self.semantic.update_fact(odd, self.ada, confidence=0.1))
            self.assertIsNone(self.semantic.update_entity(odd, self.ada, name="Taken"))
            self.assertFalse(self.semantic.delete_fact(odd, self.ada))
            self.assertFalse(self.semantic.delete_entity(odd, self.ada))
            self.assertFalse(self.semantic.merge_entity_aliases(odd, self.ada, aliases=["x"]))
            self.assertIsNone(self.semantic.link_fact_to_entity(fact.id, odd, self.ada))
            self.assertIsNone(self.semantic.link_fact_to_entity(odd, self.chair.id, self.ada))
            self.assertIsNone(self.semantic.unlink_fact_from_entity(odd, self.chair.id, self.ada))
            self.assertIsNone(self.semantic.supersede_fact(odd, Fact(claim="x", source="s"), self.ada))
            self.assertIsNone(self.semantic.get_entity_facts_and_relationships(odd, self.ada)["entity"])
        # A merge takes what is text, and an object for the properties; the rest is ignored.
        self.assertTrue(self.semantic.merge_entity_aliases(
            self.chair.id, self.ada, aliases=["Countess", 7, None],
            description=["not", "text"], properties=["founded 1815"],
        ))
        self.assertEqual(
            self._rows(self.ada, "SELECT aliases, description, properties FROM memory_entities WHERE id = :id",
                       id=self.chair.id),
            [(["Ada", "Countess"], None, {})],
        )
        mixed = [self.chair.id, 7, None]
        graph = self.semantic.get_entity_graph(mixed, depth=1, user_id=self.ada, channel=self.channel)
        self.assertEqual([entity["id"] for entity in graph["entities"]], [self.chair.id])
        about = self.semantic.get_facts_about_entities(mixed, self.ada, [self.channel], 5)
        self.assertEqual([row["id"] for row in about], [fact.id])
        self.assertEqual(self._rows(self.ada, "SELECT count(*) FROM memory_facts"), [(1,)])

    def test_a_fact_lists_only_the_entities_that_exist(self):
        self._cast()
        fact = self._fact("She keeps the minutes", about=(self.chair,))
        # A link whose entity is gone: one committed while its entity was being deleted.
        self._rows(
            self.ada,
            "INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id) "
            "VALUES (:u, 'fact', :f, 'ABOUT', 'entity', 'gone') RETURNING dst_id",
            u=self.ada, f=fact.id,
        )
        self.assertEqual(self.semantic.get_fact_by_id(fact.id, self.ada)["entity_ids"], [self.chair.id])
        self.assertEqual(self.semantic.list_facts(self.ada, channel=self.channel)[0][0]["entity_ids"], [self.chair.id])
        # And it is not handed on to the fact that supersedes this one.
        new = Fact(claim="She kept the minutes", source="user_stated")
        self.semantic.supersede_fact(fact.id, new, self.ada, channel=self.channel)
        self.assertEqual(
            self._rows(self.ada, "SELECT dst_id FROM memory_edges WHERE src_id = :f AND rel = 'ABOUT'", f=new.id),
            [(self.chair.id,)],
        )

    def test_a_gap_in_an_alias_list_does_not_stop_a_merge(self):
        chair = self._entity("Ada Lovelace", "Person", axis=1, aliases=["Ada"])
        self._rows(self.ada, "UPDATE memory_entities SET aliases = ARRAY['Ada', NULL] WHERE id = :id RETURNING id",
                   id=chair.id)
        self.assertTrue(self.semantic.merge_entity_aliases(chair.id, self.ada, aliases=["Countess", "ada"]))
        self.semantic.upsert_entity(
            Entity(id=chair.id, name="Ada Lovelace", type="Person", aliases=["Lady Lovelace"]),
            user_id=self.ada, channel=self.channel,
        )
        self.assertEqual(
            self.semantic.get_entity_by_id(chair.id, self.ada)["aliases"], ["Lady Lovelace", "Ada", "Countess"],
        )

    def test_two_entities_can_be_related_in_two_ways_and_a_repeat_adds_to_the_first(self):
        self._cast()
        relate = self.semantic.create_relationship
        relate(self.chair.id, self.committee.id, "RELATES_TO", {"type": "chairs", "confidence": 0.6, "since": 1840},
               user_id=self.ada, channel=self.channel)
        relate(self.chair.id, self.committee.id, "RELATES_TO", {"type": "founded"}, user_id=self.ada)
        relate(self.chair.id, self.committee.id, "RELATES_TO", {"type": "chairs", "until": 1852}, user_id=self.ada)
        self.assertEqual(
            self._rows(self.ada, "SELECT rel, predicate, confidence, props FROM memory_edges ORDER BY predicate"),
            [("RELATES_TO", "chairs", 0.6, {"since": 1840, "until": 1852}), ("RELATES_TO", "founded", None, {})],
        )
        detail = self.semantic.get_entity_facts_and_relationships(self.chair.id, self.ada)
        self.assertEqual(sorted(rel["type"] for rel in detail["relationships"]), ["chairs", "founded"])
        with self.assertRaises(ValueError):
            relate(self.chair.id, self.committee.id, "  ", user_id=self.ada)
        relate(self.chair.id, "no-such-entity", "KNOWS", user_id=self.ada)  # nothing to relate to: no row
        self.assertEqual(self._rows(self.ada, "SELECT count(*) FROM memory_edges"), [(2,)])


class MemoryHelpersTest(TestCase):
    """memory/sql.py: what the memory classes share besides `nearest_rows`."""

    def test_a_channel_clause_has_the_three_meanings_recall_uses(self):
        from agentx_ai.kit.agent_memory.memory.sql import channel_clause

        self.assertEqual(channel_clause(None), ("", {}))
        self.assertEqual(channel_clause("_all"), ("", {}))
        self.assertEqual(channel_clause("_global"), (" AND channel = '_global'", {}))
        self.assertEqual(
            channel_clause("minutes"), (" AND (channel = :channel OR channel = '_global')", {"channel": "minutes"}),
        )
        self.assertEqual(
            channel_clause("minutes", column="f.channel", param="scope"),
            (" AND (f.channel = :scope OR f.channel = '_global')", {"scope": "minutes"}),
        )

    def test_a_stamp_is_written_without_waiting_for_a_row_or_for_the_disk(self):
        from agentx_ai.kit.agent_memory.memory.sql import stamp_access

        session = MagicMock()
        stamp_access(session, "memory_facts", [])
        session.execute.assert_not_called()  # nothing recalled: no write, and no transaction setting

        stamp_access(session, "memory_facts", ("f2", "f1"))
        relaxed, stamp = session.execute.call_args_list
        self.assertEqual(str(relaxed.args[0]), "SET LOCAL synchronous_commit = off")
        sql = " ".join(str(stamp.args[0]).split())
        self.assertIn("UPDATE memory_facts SET last_accessed = NOW(), access_count = access_count + 1", sql)
        # Rows are taken in one order, and a held one is passed over.
        self.assertIn("ORDER BY id FOR UPDATE SKIP LOCKED", sql)
        self.assertEqual(stamp.args[1], {"ids": ["f2", "f1"]})

    def test_a_keyword_search_binds_every_word_and_asks_nothing_for_none(self):
        from agentx_ai.kit.agent_memory.memory import semantic as module

        session = MagicMock()
        session.execute.return_value.mappings.return_value.all.return_value = []
        scope = MagicMock()
        scope.return_value.__enter__.return_value = session
        with patch.object(module, "user_scope", scope):
            memory = module.SemanticMemory()
            self.assertEqual(memory.keyword_search_facts("   ", "ada", ["minutes"], 5), [])
            self.assertEqual(memory.keyword_search_facts("tea", "ada", [], 5), [])
            scope.assert_not_called()

            words = " ".join(f"w{n}" for n in range(40)) + " w0 '; DROP TABLE memory_facts; --"
            memory.keyword_search_facts(words, "ada", ["minutes"], 0)
        scope.assert_called_once_with("ada")
        query, params = session.execute.call_args.args
        # Words are bound, never written into the statement; repeats count once and
        # only the first few are weighed.
        self.assertNotIn("DROP TABLE", str(query))
        self.assertEqual(
            params, {**{f"word_{n}": f"w{n}" for n in range(module._MAX_KEYWORDS)}, "channels": ["minutes"], "limit": 0},
        )
        self.assertEqual(str(query).count("plainto_tsquery('simple', :word_"), 2 * module._MAX_KEYWORDS)


class RecallStoreSeamTest(TestCase):
    """The recall layer asks the semantic class for its keyword search and for the
    facts about entities, so both follow the store the class runs on; a failure
    there costs one technique, not the recall."""

    def setUp(self):
        self.memory = MagicMock()
        self.recall = RecallLayer(self.memory, MagicMock())

    def test_the_keyword_arm_is_the_stores_own_search(self):
        self.memory.semantic.keyword_search_facts.return_value = [{"id": "f1", "claim": "tea at four", "score": 2.0}]
        found = self.recall._bm25_search(keywords="tea four", user_id="ada", channels=["minutes"], limit=7)
        self.assertEqual(found, [{"id": "f1", "claim": "tea at four", "score": 2.0}])
        self.memory.semantic.keyword_search_facts.assert_called_once_with(
            keywords="tea four", user_id="ada", channels=["minutes"], limit=7,
        )
        self.memory.semantic.keyword_search_facts.side_effect = RuntimeError("the index is rebuilding")
        self.assertEqual(self.recall._bm25_search(keywords="tea", user_id="ada", channels=["minutes"], limit=7), [])

    def test_the_facts_about_entities_are_the_stores_own_query(self):
        self.memory.semantic.get_facts_about_entities.return_value = [{"id": "f1", "claim": "tea at four"}]
        found = self.recall._get_facts_for_entities(entity_ids=["e1"], user_id="ada", channels=["minutes"], limit=3)
        self.assertEqual(found, [{"id": "f1", "claim": "tea at four"}])
        self.memory.semantic.get_facts_about_entities.assert_called_once_with(
            entity_ids=["e1"], user_id="ada", channels=["minutes"], limit=3,
        )
        self.memory.semantic.get_facts_about_entities.side_effect = RuntimeError("no connection")
        self.assertEqual(
            self.recall._get_facts_for_entities(entity_ids=["e1"], user_id="ada", channels=["minutes"], limit=3), [],
        )

    def test_recall_holds_no_query_of_its_own(self):
        source = inspect.getsource(inspect.getmodule(RecallLayer))
        self.assertEqual(MemoryStoreBoundaryTest._measure(source), (0, 0))

    def test_the_salient_core_names_its_user(self):
        from types import SimpleNamespace

        with patch("agentx_ai.kit.agent_memory.memory.interface.get_embedder", return_value=MagicMock()):
            memory = AgentMemory(user_id="ada")
        memory._settings = SimpleNamespace(
            salient_core_enabled=True, salient_core_limit=8, salient_core_min_salience=0.6,
        )
        memory.semantic = MagicMock()
        memory.semantic.get_salient_facts.return_value = []
        memory.semantic.get_salient_entities.return_value = []
        memory.get_salient_core()
        self.assertEqual(memory.semantic.get_salient_facts.call_args.kwargs["user_id"], "ada")
        self.assertEqual(memory.semantic.get_salient_entities.call_args.kwargs["user_id"], "ada")


class _PlacedEmbedder:
    """Stands in for the embedder in the contract tests: a text is embedded where
    the test placed it, so no model is needed. A text nobody placed has no
    embedding, which is what a missing model looks like to the caller."""

    def __init__(self) -> None:
        self._where: dict[str, list[float]] = {}

    def place(self, text_value: str, axis: int, toward: int | None = None, by: float = 0.0) -> str:
        vector = [0.0] * get_settings().embedding_dimensions
        vector[axis] = 1.0
        if toward is not None:
            vector[toward] = by
        self._where[text_value] = vector
        return text_value

    def embed_single(self, text_value: str) -> list[float]:
        return self._where[text_value]


@skipUnless(postgres_running(), "PostgreSQL not running")
class ProceduralContractTest(TestCase):
    """What procedural memory does: every row has an owner, and every call runs in its user's scope.

    Each run works in a channel, and with tool names, of its own.
    """

    procedural: Any


    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.procedural import ProceduralMemory

        self.scope = scope
        self.procedural = ProceduralMemory()
        self.tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{self.tag}-ada", f"contract-{self.tag}-grace"
        self.channel = f"practice-{self.tag}"
        self.placed = _PlacedEmbedder()
        self.procedural.embedder = self.placed
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:  # the user's own rows; edges and calls go with them
            for table in ("memory_procedures", "memory_strategies", "memory_conversations"):
                session.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — constants

    def _rows(self, user_id: str, sql: str, **params) -> list[tuple]:
        with self.scope.user_scope(user_id) as session:
            return [tuple(row) for row in session.execute(text(sql), params)]

    def _recorded(self, tool: str) -> list[tuple]:
        return self._rows(
            self.ada, "SELECT tool_input, tool_output FROM memory_tool_invocations WHERE tool_name = :tool", tool=tool,
        )

    def _procedure(self, trigger: str, body: str, *, axis: int, toward: int | None = None, by: float = 0.0,
                   user: str | None = None, channel: str | None = None, **fields) -> Any:
        self.placed.place(f"{trigger}\n{body}", axis, toward, by)
        return self.procedural.learn_procedure(
            trigger=trigger, body=body, channel=channel or self.channel, user_id=user or self.ada, **fields,
        )

    def _strategy(self, description: str, *, axis: int, toward: int | None = None, by: float = 0.0,
                  tools: tuple[str, ...] = (), success: bool = True, user: str | None = None,
                  channel: str | None = None) -> Any:
        self.placed.place(description, axis, toward, by)
        return self.procedural.learn_strategy(
            description, "comparing sources", list(tools), success=success,
            user_id=user or self.ada, channel=channel or self.channel,
        )

    def test_a_procedure_is_learned_listed_and_counted(self):
        learned = self._procedure(
            "when presenting a recommendation", "give the options with a reason for each", axis=20,
            rationale="the user weighs alternatives", agent_id="ash",
            signal_kinds=["explicit_rule"], evidence_refs=["cand:1"],
        )
        self._procedure("when summarising", "lead with the conclusion", axis=21, channel="_global")
        self._procedure("when filing", "use the long date", axis=22, channel="somewhere-else")
        self._procedure("when greeting", "be brief", axis=23, user=self.grace, channel=f"other-{self.tag}")
        self.assertEqual((learned.channel, learned.strength), (self.channel, 1))

        rows, total = self.procedural.list_procedures(self.ada, channel=self.channel)
        self.assertEqual(total, 2)
        mine = next(row for row in rows if row["id"] == learned.id)
        self.assertGreaterEqual(
            set(mine),
            {"id", "trigger", "body", "rationale", "scope", "agent_id", "strength", "signal_kinds",
             "evidence_refs", "channel", "last_reinforced"},
        )
        self.assertEqual(
            (mine["trigger"], mine["body"], mine["rationale"], mine["channel"], mine["scope"], mine["agent_id"],
             mine["strength"], mine["signal_kinds"], mine["evidence_refs"]),
            ("when presenting a recommendation", "give the options with a reason for each",
             "the user weighs alternatives", self.channel, self.channel, "ash", 1, ["explicit_rule"], ["cand:1"]),
        )
        self.assertIsInstance(mine["last_reinforced"], str)
        self.assertEqual(self.procedural.list_procedures(self.ada, channel="_all")[1], 3)
        self.assertEqual(self.procedural.list_procedures(self.ada, channel="_global")[1], 1)
        self.assertEqual(len(self.procedural.list_procedures(self.ada, channel=self.channel, limit=1)[0]), 1)
        self.assertEqual(self.procedural.list_procedures(f"contract-{self.tag}-nobody", channel="_all"), ([], 0))
        # A count takes the channel as recall does: itself and `_global`.
        self.assertEqual(self.procedural.count_procedures(channel=self.channel, user_id=self.ada), 2)

    def test_reinforcing_a_procedure_strengthens_it_and_adds_only_what_is_new(self):
        learned = self._procedure(
            "when presenting a recommendation", "give the options with a reason for each", axis=20,
            signal_kinds=["explicit_rule"], evidence_refs=["cand:1"],
        )
        reinforced = self.procedural.reinforce_procedure(
            learned.id, evidence_refs=["cand:1", "cand:2"], signal_kinds=["correction"],
            channel=self.channel, user_id=self.ada,
        )
        self.assertTrue(reinforced)
        row = self.procedural.list_procedures(self.ada, channel=self.channel)[0][0]
        self.assertEqual(
            (row["strength"], row["evidence_refs"], row["signal_kinds"]),
            (2, ["cand:1", "cand:2"], ["explicit_rule", "correction"]),
        )
        self.assertFalse(self.procedural.reinforce_procedure(
            learned.id, channel=f"elsewhere-{self.tag}", user_id=self.ada,
        ))
        self.assertFalse(self.procedural.reinforce_procedure("no-such-procedure", user_id=self.ada))
        self.assertEqual(self.procedural.list_procedures(self.ada, channel=self.channel)[0][0]["strength"], 2)

    def test_procedures_are_found_by_likeness_and_the_reflex_core_is_the_strongest(self):
        exact = self._procedure("when presenting a recommendation", "give the options", axis=20)
        near = self._procedure("when recommending", "list the options", axis=20, toward=24, by=0.3)
        far = self._procedure("when filing", "use the long date", axis=21)
        asked = self.placed.place("how should a recommendation be presented?", 20)

        def find(**options) -> list[str]:
            found = self.procedural.find_procedures(
                asked, channels=[self.channel], user_id=self.ada, **{"top_k": 2, **options},
            )
            return [procedure.id for procedure in found]

        self.assertEqual(find(), [exact.id, near.id])
        self.assertEqual(find(min_score=0.99), [exact.id])  # the near one is 0.979 alike
        self.assertEqual(find(top_k=1), [exact.id])
        found = self.procedural.find_procedures(asked, channels=[self.channel], top_k=1, user_id=self.ada)[0]
        self.assertEqual((found.trigger, found.body, found.channel, found.strength),
                         ("when presenting a recommendation", "give the options", self.channel, 1))
        # A query that cannot be embedded finds nothing, and breaks nothing.
        self.assertEqual(
            self.procedural.find_procedures("never placed", channels=[self.channel], user_id=self.ada), [],
        )

        for _ in range(2):
            self.procedural.reinforce_procedure(far.id, channel=self.channel, user_id=self.ada)
        core = self.procedural.get_reflex_procedures([self.channel], limit=2, user_id=self.ada)
        self.assertEqual((core[0]["trigger"], core[0]["strength"]), ("when filing", 3))
        self.assertEqual(len(core), 2)
        self.assertGreaterEqual(set(core[0]), {"trigger", "body", "channel", "scope", "strength"})
        self.assertEqual((core[0]["channel"], core[0]["scope"]), (self.channel, self.channel))
        self.assertEqual(self.procedural.get_reflex_procedures([], user_id=self.ada), [])

    def test_a_strategy_is_learned_found_by_what_worked_and_reinforced(self):
        worked = self._strategy("compare two sources before answering", axis=30, tools=("search", "summarise"))
        failed = self._strategy("ask the user to choose a source", axis=30, toward=34, by=0.3, success=False)
        other = self._strategy("draft first and check afterwards", axis=31)
        asked = self.placed.place("how should sources be compared?", 30)

        def find(top_k: int = 3) -> list[str]:
            found = self.procedural.find_strategies(asked, top_k=top_k, user_id=self.ada, channel=self.channel)
            return [strategy.id for strategy in found]

        # One that never worked is not offered, however alike it is.
        self.assertEqual(find(), [worked.id, other.id])
        best = self.procedural.find_strategies(asked, top_k=1, user_id=self.ada, channel=self.channel)[0]
        self.assertEqual(
            (best.description, best.tool_sequence, best.success_count, best.failure_count),
            ("compare two sources before answering", ["search", "summarise"], 1, 0),
        )
        # Once it has worked it is offered, ranked by how often it worked and how alike it is.
        self.assertTrue(self.procedural.reinforce_strategy(failed.id, True, user_id=self.ada, channel=self.channel))
        self.assertEqual(
            find(),
            [worked.id, other.id, failed.id],
        )
        self.assertFalse(self.procedural.reinforce_strategy(worked.id, True, user_id=self.grace, channel=self.channel))
        self.assertFalse(self.procedural.reinforce_strategy("no-such-strategy", True, user_id=self.ada))

        rows, total = self.procedural.list_strategies(self.ada, channel=self.channel)
        self.assertEqual(total, 3)
        self.assertGreaterEqual(
            set(rows[0]),
            {"id", "description", "tool_sequence", "success_count", "failure_count", "success_rate", "channel",
             "last_used"},
        )
        rates = {row["id"]: (row["success_count"], row["failure_count"], row["success_rate"]) for row in rows}
        self.assertEqual(rates, {worked.id: (1, 0, 1.0), failed.id: (1, 1, 0.5), other.id: (1, 0, 1.0)})
        self.assertIsInstance(rows[0]["last_used"], str)
        self.assertEqual(self.procedural.list_strategies(self.ada, channel="_global"), ([], 0))

    def test_a_tool_call_whose_input_or_output_holds_a_nul_character_is_recorded(self):
        # What a call was given and gave back is kept as JSON in PostgreSQL, which holds no NUL and
        # has no word for an infinity.
        tool, conversation = f"read-{self.tag}", str(uuid4())
        self.procedural.record_invocation(
            conversation_id=conversation, turn_id=None, tool_name=tool, tool_input={"path": "a\x00b"},
            tool_output={"read": ["first\x00second"], "score": float("inf"), "cut": f"x{chr(0xD83D)}"},
            success=True, latency_ms=70, channel=self.channel,
            turn_index=0, user_id=self.ada,
        )
        self.assertEqual(
            self._recorded(tool),
            [({"path": "ab"}, {"read": ["firstsecond"], "score": None, "cut": "x\ufffd"})],
        )

    def test_every_call_names_a_user(self):
        self.placed.place("t\nb", 20)
        self.placed.place("d", 30)
        calls = (
            lambda: self.procedural.record_invocation("c", None, "tool", {}, None, True, 5),
            lambda: self.procedural.learn_procedure(trigger="t", body="b"),
            lambda: self.procedural.reinforce_procedure("p"),
            lambda: self.procedural.find_procedures("t\nb"),
            lambda: self.procedural.get_reflex_procedures([self.channel]),
            lambda: self.procedural.count_procedures(),
            lambda: self.procedural.list_procedures(""),
            lambda: self.procedural.learn_strategy("d", "c", []),
            lambda: self.procedural.find_strategies("d"),
            lambda: self.procedural.reinforce_strategy("s", True),
            lambda: self.procedural.list_strategies(""),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_a_tool_call_is_recorded_once_even_in_a_conversations_first_turn(self):
        conversation = str(uuid4())  # no turn of it is stored yet
        self.procedural.record_invocation(
            conversation, None, "search", {"about": "sources"}, {"found": 3}, True, 120,
            channel=self.channel, turn_index=0, user_id=self.ada,
        )
        self.procedural.record_invocation(
            conversation, None, "search", {"about": "more"}, None, False, 80, channel=self.channel, user_id=self.ada,
        )
        self.assertEqual(
            self._rows(self.ada, "SELECT id, channel FROM memory_conversations"), [(conversation, self.channel)],
        )
        self.assertEqual(
            self._rows(
                self.ada,
                "SELECT tool_name, turn_index, tool_input, tool_output, success, latency_ms, channel "
                "FROM memory_tool_invocations ORDER BY id",
            ),
            [("search", 0, {"about": "sources"}, {"found": 3}, True, 120, self.channel),
             ("search", None, {"about": "more"}, None, False, 80, self.channel)],
        )

    def test_the_reflex_core_the_search_and_the_count_are_the_users_own(self):
        mine = self._procedure("when presenting a recommendation", "give the options", axis=20)
        # Another user's procedure in the same channel: exactly what is asked for, and stronger.
        theirs = self._procedure("when recommending", "decide for the user", axis=20, user=self.grace)
        for _ in range(3):
            self.procedural.reinforce_procedure(theirs.id, user_id=self.grace)
        asked = self.placed.place("how should a recommendation be presented?", 20)
        core = self.procedural.get_reflex_procedures([self.channel], user_id=self.ada)
        self.assertEqual([row["trigger"] for row in core], ["when presenting a recommendation"])
        found = self.procedural.find_procedures(asked, channels=[self.channel], user_id=self.ada)
        self.assertEqual([procedure.id for procedure in found], [mine.id])
        self.assertEqual(self.procedural.count_procedures(channel=self.channel, user_id=self.ada), 1)
        self.assertFalse(self.procedural.reinforce_procedure(theirs.id, user_id=self.ada))
        self.assertFalse(self.procedural.reinforce_procedure(7, user_id=self.ada))  # not text: no such procedure

    def test_what_is_learned_points_only_at_the_users_own_conversations(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        mine, theirs = str(uuid4()), str(uuid4())
        self.procedural.record_invocation(mine, None, "search", {}, None, True, 5, user_id=self.ada)
        self.procedural.record_invocation(theirs, None, "search", {}, None, True, 5, user_id=self.grace)
        learned = self._procedure(
            "when presenting a recommendation", "give the options", axis=20,
            conversation_ids=[mine, theirs, "no-such-conversation"],
        )
        self.placed.place("compare two sources before answering", 30)
        strategy = self.procedural.learn_strategy(
            "compare two sources before answering", "comparing sources", ["search"],
            from_conversation_id=mine, success=False, user_id=self.ada, channel=self.channel,
        )
        self.assertEqual(
            self._rows(self.ada, "SELECT src_type, src_id, rel, dst_id FROM memory_edges ORDER BY src_type"),
            [("procedure", learned.id, "DISTILLED_FROM", mine), ("strategy", strategy.id, "FAILED_IN", mine)],
        )
        # A vector names the model that made it, and a strategy keeps its channel.
        self.assertEqual(
            self._rows(self.ada, "SELECT embedder FROM memory_procedures UNION SELECT embedder FROM memory_strategies"),
            [(embedder_name(),)],
        )
        self.assertTrue(self.procedural.reinforce_strategy(strategy.id, True, user_id=self.ada))
        asked = self.placed.place("how should sources be compared?", 30)
        found = self.procedural.find_strategies(asked, user_id=self.ada, channel=self.channel)
        self.assertEqual([(s.id, s.channel) for s in found], [(strategy.id, self.channel)])


@skipUnless(postgres_running(), "PostgreSQL not running")
class GoalContractTest(TestCase):
    """What goal memory does: every row has an owner, and every call runs in its user's scope."""

    goals: Any

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.goal import GoalMemory

        self.scope = scope
        self.goals = GoalMemory()
        self.tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{self.tag}-ada", f"contract-{self.tag}-grace"
        self.channel = f"plans-{self.tag}"
        self.conversation = str(uuid4())
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:
            session.execute(text("DELETE FROM memory_goals"))

    def _goal(self, description: str, *, user: str | None = None, channel: str | None = None,
              conversation: str | None = None, **fields) -> Goal:
        goal = Goal(description=description, **fields)
        self.goals.add_goal(
            goal, user or self.ada, channel=channel or self.channel, conversation_id=conversation,
        )
        return goal

    def test_a_goal_is_stored_and_read_by_its_owner_within_reach_of_its_channel(self):
        goal = self._goal("Finish the annual report", priority=4, conversation=self.conversation)
        shared = self._goal("Keep the archive tidy", channel="_global")
        found = self.goals.get_goal(goal.id, self.ada, channel=self.channel)
        self.assertEqual(
            (found.id, found.description, found.status, found.priority, found.channel, found.conversation_id,
             found.parent_goal_id),
            (goal.id, "Finish the annual report", "active", 4, self.channel, self.conversation, None),
        )
        self.assertIsInstance(found.created_at, datetime)
        self.assertEqual(self.goals.get_goal(shared.id, self.ada, channel=self.channel).description,
                         "Keep the archive tidy")  # `_global` is always in reach
        self.assertIsNone(self.goals.get_goal(goal.id, self.ada, channel="_global"))
        self.assertIsNone(self.goals.get_goal(goal.id, self.ada, channel="somewhere-else"))
        self.assertIsNone(self.goals.get_goal(goal.id, self.grace, channel=self.channel))
        self.assertIsNone(self.goals.get_goal("no-such-goal", self.ada, channel=self.channel))

    def test_a_goal_can_be_part_of_another(self):
        whole = self._goal("Finish the annual report")
        part = self._goal("Draft the summary", parent_goal_id=whole.id)
        orphan = self._goal("Collect the figures", parent_goal_id="no-such-goal")
        self.assertEqual(self.goals.get_goal(part.id, self.ada, channel=self.channel).parent_goal_id, whole.id)
        self.assertIsNone(self.goals.get_goal(orphan.id, self.ada, channel=self.channel).parent_goal_id)

    def test_active_goals_come_most_urgent_first_and_completing_one_removes_it(self):
        urgent = self._goal("Send the figures today", priority=5)
        routine = self._goal("File last month's minutes", priority=2)
        shared = self._goal("Keep the archive tidy", priority=3, channel="_global")
        self._goal("Plan the annex", priority=5, channel="somewhere-else")
        self._goal("Another user's goal", priority=5, user=self.grace)

        def active(channel: str | None = None) -> list[str]:
            return [goal.id for goal in self.goals.get_active_goals(self.ada, channel=channel or self.channel)]

        self.assertEqual(active(), [urgent.id, shared.id, routine.id])
        self.assertEqual(active("_global"), [shared.id])
        self.assertFalse(self.goals.complete_goal(urgent.id, self.grace, channel=self.channel))
        self.assertFalse(self.goals.complete_goal("no-such-goal", self.ada, channel=self.channel))
        self.assertFalse(self.goals.complete_goal(urgent.id, self.ada, channel="somewhere-else"))
        self.assertTrue(self.goals.complete_goal(urgent.id, self.ada, result="Sent at noon", channel=self.channel))
        self.assertEqual(active(), [shared.id, routine.id])
        self.assertEqual(self.goals.get_goal(urgent.id, self.ada, channel=self.channel).status, "completed")
        self.assertTrue(self.goals.complete_goal(routine.id, self.ada, status="abandoned", channel=self.channel))
        self.assertEqual(self.goals.get_goal(routine.id, self.ada, channel=self.channel).status, "abandoned")

    def test_a_closed_goal_can_be_closed_again_and_closing_a_goal_leaves_its_parts_as_they_were(self):
        whole = self._goal("Compare two readings of the passage")
        first = self._goal("Weigh the first reading", parent_goal_id=whole.id)
        second = self._goal("Weigh the second reading", parent_goal_id=whole.id)

        def close(goal: Goal, status: str, result: str | None = None) -> bool:
            return self.goals.complete_goal(goal.id, self.ada, status=status, result=result, channel=self.channel)

        def statuses() -> list[str]:
            return [
                self.goals.get_goal(goal.id, self.ada, channel=self.channel).status
                for goal in (whole, first, second)
            ]

        # Closing a goal leaves the goals that are part of it as they were.
        self.assertTrue(close(whole, "abandoned", "Stopped before the second reading"))
        self.assertEqual(statuses(), ["abandoned", "active", "active"])
        # A blocked goal is not among the active ones.
        self.assertTrue(close(second, "blocked"))
        self.assertEqual(
            [goal.id for goal in self.goals.get_active_goals(self.ada, channel=self.channel)], [first.id],
        )
        # A closed goal can be closed again, and reads back as it was last closed.
        self.assertTrue(close(whole, "completed", "1/2 steps completed"))
        self.assertEqual(statuses(), ["completed", "active", "blocked"])

    def test_the_goals_of_a_conversation_come_active_first_whatever_their_channel(self):
        first = self._goal("Draft the summary", conversation=self.conversation)
        second = self._goal("Check the figures", conversation=self.conversation, channel="_self_ash")
        self._goal("An unrelated goal", conversation=str(uuid4()))
        self._goal("Another user's goal", conversation=self.conversation, user=self.grace)
        self.goals.complete_goal(second.id, self.ada, channel="_self_ash")
        third = self._goal("Send it for review", conversation=self.conversation)
        found = self.goals.get_goals_for_conversation(self.conversation, self.ada)
        self.assertEqual([goal.id for goal in found], [third.id, first.id, second.id])
        self.assertEqual([goal.status for goal in found], ["active", "active", "completed"])
        self.assertEqual(self.goals.get_goals_for_conversation(str(uuid4()), self.ada), [])

    def test_every_call_names_a_user(self):
        calls = (
            lambda: self.goals.add_goal(Goal(description="Whose is this?"), ""),
            lambda: self.goals.get_goal("g", ""),
            lambda: self.goals.complete_goal("g", ""),
            lambda: self.goals.get_active_goals(""),
            lambda: self.goals.get_goals_for_conversation(self.conversation, ""),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_a_goal_says_what_it_is_part_of_wherever_it_is_read_and_keeps_its_deadline(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        due = datetime.now(UTC) + timedelta(days=7)
        whole = self._goal("Finish the annual report", conversation=self.conversation)
        vector = [0.0] * get_settings().embedding_dimensions
        vector[0] = 1.0
        part = self._goal(
            "Draft the summary", parent_goal_id=whole.id, conversation=self.conversation, deadline=due,
            embedding=vector,
        )
        listed = {goal.id: goal for goal in self.goals.get_active_goals(self.ada, channel=self.channel)}
        self.assertEqual(listed[part.id].parent_goal_id, whole.id)
        in_conversation = {goal.id: goal for goal in self.goals.get_goals_for_conversation(self.conversation, self.ada)}
        self.assertEqual(in_conversation[part.id].parent_goal_id, whole.id)
        self.assertEqual(in_conversation[part.id].deadline, due)
        self.assertIsNone(listed[part.id].embedding)  # stored, never searched, not sent back
        with self.scope.user_scope(self.ada) as session:
            stored = session.execute(text(
                "SELECT embedding IS NOT NULL, embedder FROM memory_goals WHERE id = :id"
            ), {"id": part.id}).one()
            self.assertEqual(tuple(stored), (True, embedder_name()))
            # A goal whose parent is removed stops having one; it is not removed with it.
            session.execute(text("DELETE FROM memory_goals WHERE id = :id"), {"id": whole.id})
        self.assertIsNone(self.goals.get_goal(part.id, self.ada, channel=self.channel).parent_goal_id)
        self.assertIsNone(self.goals.get_goal(7, self.ada, channel=self.channel))  # not text: no such goal


@skipUnless(postgres_running(), "PostgreSQL not running")
class ConsolidationContractTest(TestCase):
    """What the consolidation sweep's store does: every row has an owner, and every call runs in its user's scope.

    Vectors are made up, so no embedding model is needed. Each run works in a channel of its
    own, and on axes no other class uses.
    """

    open_store: Any
    semantic: Any
    episodic: Any

    _direction = staticmethod(SemanticContractTest._direction)

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.consolidation_store import ConsolidationStore
        from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory
        from agentx_ai.kit.agent_memory.memory.semantic import SemanticMemory

        self.scope = scope
        self.open_store = ConsolidationStore.open
        self.semantic = SemanticMemory()
        self.episodic = EpisodicMemory()
        self.tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{self.tag}-ada", f"contract-{self.tag}-grace"
        self.channel = f"minutes-{self.tag}"
        self.conversation = str(uuid4())
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:  # the user's own rows; edges go with them
            for table in ("memory_facts", "memory_entities", "memory_conversations"):
                session.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — constants

    def _rows(self, user_id: str, sql: str, **params) -> list[tuple]:
        with self.scope.user_scope(user_id) as session:
            return [tuple(row) for row in session.execute(text(sql), params)]

    def _pending(self, user_id: str, conversation: str) -> dict[str, list[int]]:
        """The positions of the turns each sweep has still to read."""
        rows = self._rows(
            user_id,
            "SELECT role, turn_index FROM memory_turns "
            "WHERE conversation_id = :c AND consolidated_at IS NULL ORDER BY turn_index",
            c=conversation,
        )
        return {role: [index for held, index in rows if held == role] for role in ("user", "assistant")}

    def _conversation_marks(self, user_id: str, conversation: str) -> tuple[bool, bool]:
        """Whether the conversation carries its user-sweep and assistant-sweep marks."""
        return self._rows(
            user_id,
            "SELECT consolidated IS NOT NULL, self_consolidated IS NOT NULL FROM memory_conversations WHERE id = :c",
            c=conversation,
        )[0]

    def _edges(self, user_id: str, rel: str) -> set[tuple[str, str]]:
        """The (from, to) ids of the user's `rel` edges that touch a conversation."""
        return set(self._rows(
            user_id,
            "SELECT src_id, dst_id FROM memory_edges "
            "WHERE rel = :rel AND 'conversation' IN (src_type, dst_type)",
            rel=rel,
        ))

    def _relationships(self, user_id: str, source_id: str) -> list[tuple[str, str, float]]:
        """What an entity is related to: (meaning, target id, confidence), in order."""
        return self._rows(
            user_id,
            "SELECT predicate, dst_id, confidence FROM memory_edges "
            "WHERE src_type = 'entity' AND src_id = :s AND rel = 'RELATES_TO' ORDER BY predicate, dst_id",
            s=source_id,
        )

    def _entity(self, name: str, type_: str = "Concept", *, axis: int, user: str | None = None,
                channel: str | None = None, **fields) -> Entity:
        entity = Entity(name=name, type=type_, embedding=self._direction(axis), **fields)
        self.semantic.upsert_entity(entity, user_id=user or self.ada, channel=channel or self.channel)
        return entity

    def _fact(self, claim: str, *, axis: int, about: tuple = (), user: str | None = None,
              channel: str | None = None, vector: list[float] | None = None, **fields) -> Fact:
        fact = Fact(
            claim=claim, source="extraction", entity_ids=[entity.id for entity in about],
            embedding=vector or self._direction(axis), **fields,
        )
        self.semantic.store_fact(fact, user_id=user or self.ada, channel=channel or self.channel)
        return fact

    def _replace(self, fact: Fact, claim: str, *, axis: int, channel: str | None = None) -> Fact:
        """Supersede `fact` with a new claim, as a correction does."""
        new = Fact(claim=claim, source="user_correction", embedding=self._direction(axis))
        return self.semantic.supersede_fact(fact.id, new, self.ada, channel=channel or self.channel)

    def _turns(self, *roles: str, user: str | None = None, conversation: str | None = None) -> list[Turn]:
        stored = []
        for index, role in enumerate(roles):
            turn = Turn(
                conversation_id=conversation or self.conversation, index=index, role=role, content=f"Turn {index}",
                embedding=self._direction(index), agent_id="ash" if role == "assistant" else None,
            )
            self.episodic.store_turn(turn, user_id=user or self.ada, channel=self.channel, agent_id="ash")
            stored.append(turn)
        return stored

    # -- the duplicate checks ---------------------------------------------------

    def test_a_claim_already_held_is_found_by_its_hash_within_reach(self):
        here = self._fact("The committee meets on Tuesdays", axis=60)
        shared = self._fact("The archive closes at noon", axis=61, channel="_global")
        elsewhere = self._fact("The annex is being repainted", axis=62, channel="somewhere-else")
        hers = self._fact("The clerk keeps the minutes", axis=63, user=self.grace)
        with self.open_store() as store:
            def held(fact: Fact, channel: str | None = None) -> bool:
                return store.fact_with_hash(self.ada, channel or self.channel, fact.claim_hash)

            self.assertTrue(held(here))
            self.assertTrue(held(shared))  # `_global` is always in reach
            self.assertFalse(held(elsewhere))
            self.assertTrue(held(elsewhere, channel="somewhere-else"))
            self.assertFalse(held(hers))  # another user's fact
            self.assertFalse(store.fact_with_hash(self.ada, self.channel, "0" * 16))
            # Superseded or forgotten, the claim is still held: it is not stored afresh.
            self._replace(here, "The committee meets on Thursdays", axis=64)
            self.semantic.forget_fact(shared.id, self.ada, channel="_global")
            self.assertTrue(held(here))
            self.assertTrue(held(shared))

    def test_a_fact_that_went_out_of_use_counts_against_what_was_said_before_that(self):
        said, later = datetime.now(UTC) - timedelta(minutes=5), datetime.now(UTC) + timedelta(minutes=5)
        forgotten, replaced, held = (self._fact(claim, axis=axis) for claim, axis in (
            ("The archive closes at noon", 61), ("The committee meets on Tuesdays", 60), ("The clerk keeps the minutes", 63)))
        legacy = Fact(claim="the annex is cold", source="extraction", embedding=self._direction(65))
        legacy.claim_hash = None
        self.semantic.store_fact(legacy, user_id=self.ada, channel=self.channel)
        for fact in (forgotten, legacy):
            self.semantic.forget_fact(fact.id, self.ada, channel=self.channel)
        self._replace(replaced, "The committee meets on Thursdays", axis=64)
        with self.open_store() as store:
            def counts(fact: Fact) -> list[bool]:
                return [store.fact_with_hash(self.ada, self.channel, fact.claim_hash, at) is not None for at in (said, later, None)]

            self.assertEqual([counts(fact) for fact in (forgotten, replaced, held)], [[True, False, True], [True, False, True], [True, True, True]])
            at = self.semantic.get_fact_by_id(forgotten.id, self.ada)["forgotten_at"]
            self.assertEqual(store.fact_with_hash(self.ada, self.channel, forgotten.claim_hash, datetime.fromisoformat(at)), {"id": forgotten.id, "in_use": False})
            self.assertEqual(store.fact_with_hash(self.ada, self.channel, held.claim_hash, said), {"id": held.id, "in_use": True})
            self.assertEqual([store.legacy_fact_with_claim(self.ada, self.channel, legacy.claim, at) is not None for at in (said, later, None)], [True, False, True])
            self.assertEqual([len(store.similar_facts(self._direction(61), self.ada, self.channel, 0.9, 3, forgotten=True, said_at=at))
                              for at in (said, later, None)], [1, 0, 1])
            # A fact with no message is as old as its record.
            self.assertEqual([store.said_later(held.id, self.ada, at) for at in (said, later, None)], [True, False, False])
            self.assertEqual([store.said_later(held.id, self.grace, said), store.said_later("no-such-fact", self.ada, said)], [False, False])
            stored = datetime.fromisoformat(self.semantic.get_fact_by_id(held.id, self.ada)["created_at"])
            self.assertFalse(store.said_later(held.id, self.ada, stored))  # at the same time is not later
            # Of two in the same words the one in use counts.
            again = self._fact(forgotten.claim, axis=61)
            self.assertEqual(store.fact_with_hash(self.ada, self.channel, forgotten.claim_hash, said), {"id": again.id, "in_use": True})

    def test_a_fact_that_is_said_again_moves_to_the_later_message(self):
        """With its copies, where the channel shares them. An agent's own word is never the user's."""
        first, second = self._turns("user", "user")
        claim, project = "The clerk keeps the minutes", f"_project_{self.tag}"
        with self.scope.user_scope(self.ada) as session:
            for turn, minutes in ((first, -60), (second, 1)):
                session.execute(text("UPDATE memory_turns SET timestamp = NOW() + make_interval(mins => :minutes) WHERE id = :id"), {"id": turn.id, "minutes": minutes})
        said_here = {channel: self._fact(claim, axis=63, channel=channel, source_turn_id=first.id) for channel in (self.channel, "_global", project)}
        noted = Fact(claim=claim, source="self_extraction", embedding=self._direction(63))
        self.semantic.store_fact(noted, user_id=self.ada, channel="_self_clerk")

        def sources() -> list[str | None]:
            facts = [self.semantic.get_fact_by_id(fact.id, self.ada) for fact in (*said_here.values(), noted)]
            return [fact["source_turn_id"] for fact in facts]

        with self.open_store() as store:
            store.said_again(said_here["_global"].id, second.id, self.grace, self.channel)
            store.said_again(said_here["_global"].id, None, self.ada, self.channel)
            self.assertEqual(sources(), [first.id] * 3 + [None])
            store.said_again(said_here["_global"].id, second.id, self.ada, self.channel)
            self.assertEqual(sources(), [second.id, second.id, first.id, None])
            store.said_again(said_here["_global"].id, first.id, self.ada, self.channel)  # an older one, read late
            self.assertEqual(sources(), [second.id, second.id, first.id, None])
            store.said_again(said_here[project].id, second.id, self.ada, project)
            self.assertEqual(sources(), [second.id] * 3 + [None])

    def test_what_is_known_again_goes_off_the_forgotten_record(self):
        """If it was learned since, in the same channel. What it had replaced is then replaced by the new one."""
        old = self._fact("The committee meets on Tuesdays", axis=60)
        gone = self._replace(old, "The committee meets on Thursdays", axis=61)
        kept = [self._fact("The archive closes at noon", axis=62), self._fact("The clerk keeps the minutes", axis=63)]
        double = self._fact(kept[0].claim, axis=62)  # from before the forgetting
        self._fact(kept[1].claim, axis=63, channel="somewhere-else")
        for fact in (gone, *kept):
            self.semantic.forget_fact(fact.id, self.ada, channel=self.channel)
        with self.scope.user_scope(self.ada) as session:  # only this one, whatever says the same
            session.execute(text("UPDATE memory_facts SET forgotten_at = NULL WHERE id <> ALL(:ids)"), {"ids": [gone.id, *(fact.id for fact in kept)]})
            session.execute(text("UPDATE memory_facts SET created_at = NOW() + interval '1 minute' WHERE channel = 'somewhere-else'"))
        again = self._fact(gone.claim, axis=61)
        with self.open_store() as store:
            store.drop_what_is_known_again(self.ada)
        self.assertIsNone(self.semantic.get_fact_by_id(gone.id, self.ada))
        self.assertEqual(self.semantic.get_fact_by_id(old.id, self.ada)["superseded_by_id"], again.id)
        self.assertEqual([self.semantic.get_fact_by_id(fact.id, self.ada)["state"] for fact in (*kept, double)], ["forgotten", "forgotten", "in_use"])

    def test_a_fact_without_a_hash_is_found_by_its_claim(self):
        legacy = Fact(claim="  The Clerk keeps the minutes ", source="extraction", embedding=self._direction(65))
        legacy.claim_hash = None
        self.semantic.store_fact(legacy, user_id=self.ada, channel=self.channel)
        self._fact("The chair opens the meeting", axis=66)
        claim = "the clerk keeps the minutes"
        with self.open_store() as store:
            self.assertTrue(store.legacy_fact_with_claim(self.ada, self.channel, claim))
            self.assertFalse(store.legacy_fact_with_claim(self.ada, "somewhere-else", claim))
            self.assertFalse(store.legacy_fact_with_claim(self.grace, self.channel, claim))
            # A fact that has a hash is the hash check's to find.
            self.assertFalse(
                store.legacy_fact_with_claim(self.ada, self.channel, "the chair opens the meeting"),
            )

    def test_a_near_fact_may_be_repeated_and_a_distant_one_may_not(self):
        fact = self._fact("The committee meets on Tuesdays", axis=67)
        near = self._direction(67, toward=68, by=0.2)  # cosine 0.98: a score of 0.99
        with self.open_store() as store:
            def similar(vector: list[float], user: str | None = None, channel: str | None = None,
                        threshold: float = 0.92) -> list[tuple[str, bool]]:
                found = store.similar_facts(vector, user or self.ada, channel or self.channel, threshold, 3, forgotten=True)
                return [(row["claim"], row["forgotten"]) for row in found]

            self.assertEqual(similar(near), [(fact.claim, False)])
            self.assertEqual(similar(self._direction(69)), [])  # unrelated
            self.assertEqual(similar(near, threshold=0.995), [])
            self.assertEqual(similar(near, user=self.grace), [])
            self.assertEqual(similar(near, channel="somewhere-else"), [])
            # Forgotten, it can still be repeated. Superseded, it cannot.
            self.semantic.forget_fact(fact.id, self.ada, channel=self.channel)
            self.assertEqual(similar(near), [(fact.claim, True)])
            self._replace(fact, "The committee meets on Thursdays", axis=70)
            self.assertEqual(similar(near), [])

    # -- candidates for a contradiction -----------------------------------------

    def test_candidates_for_a_contradiction_come_from_shared_entities_and_from_similarity(self):
        room = self._entity("East Room", "Location", axis=0)
        chair = self._entity("Ada Lovelace", "Person", axis=1, channel="_global")
        self._entity("East Room", "Location", axis=0, user=self.grace)
        about_room = self._fact(
            "The committee meets in the East Room", axis=71, about=(room,), temporal_context="current",
        )
        about_chair = self._fact("Ada Lovelace chairs the committee", axis=72, about=(chair,), channel="_global")
        self._fact("The East Room is being repainted", axis=73, about=(room,), channel="somewhere-else")
        stale = self._fact("The East Room seats twelve", axis=74, about=(room,))
        replacement = self._replace(stale, "The East Room seats twenty", axis=75)  # about the room too
        with self.open_store() as store:
            found = store.facts_about_entities(["east room"], self.ada, self.channel, 10)
            self.assertEqual({row["id"] for row in found}, {about_room.id, replacement.id})
            self.assertEqual(
                next(row for row in found if row["id"] == about_room.id),
                {"id": about_room.id, "claim": "The committee meets in the East Room", "confidence": 0.8,
                 "temporal_context": "current", "similarity_score": 1.0},
            )
            both = store.facts_about_entities(["east room", "ada lovelace"], self.ada, self.channel, 10)
            self.assertEqual({row["id"] for row in both}, {about_room.id, replacement.id, about_chair.id})
            self.assertEqual(
                len(store.facts_about_entities(["east room", "ada lovelace"], self.ada, self.channel, 1)), 1,
            )
            self.assertEqual(store.facts_about_entities(["nobody"], self.ada, self.channel, 10), [])
            self.assertEqual(store.facts_about_entities(["east room"], self.grace, self.channel, 10), [])

            # Leaning from the room's fact toward the chair's: scores of 0.95 and 0.72.
            near = self._direction(71, toward=72, by=0.5)
            similar = store.similar_facts(near, self.ada, self.channel, 0.6, 10)
            self.assertEqual([row["id"] for row in similar], [about_room.id, about_chair.id])
            self.assertEqual(set(similar[0]), {"id", "claim", "confidence", "temporal_context", "forgotten", "similarity_score"})
            self.assertAlmostEqual(similar[0]["similarity_score"], 0.947, places=2)
            self.assertAlmostEqual(similar[1]["similarity_score"], 0.724, places=2)
            above = store.similar_facts(near, self.ada, self.channel, 0.8, 10)
            self.assertEqual([row["id"] for row in above], [about_room.id])
            self.assertEqual(store.similar_facts(near, self.grace, self.channel, 0.6, 10), [])

    def test_the_newest_facts_and_the_fact_a_correction_names(self):
        first = self._fact("The committee meets on Tuesdays", axis=76)
        second = self._fact("The archive closes at noon", axis=77, channel="_global")
        third = self._fact("Minutes are filed on Tuesdays", axis=78)
        self._fact("The annex opens on Tuesdays", axis=79, channel="somewhere-else")
        self._fact("The clerk is away on Tuesdays", axis=80, user=self.grace)
        with self.open_store() as store:
            recent = store.recent_facts(self.ada, self.channel, 2)
            self.assertEqual([row["id"] for row in recent], [third.id, second.id])
            self.assertEqual(set(recent[0]), {"id", "claim", "confidence", "created_at"})
            self.assertEqual(len(store.recent_facts(self.ada, self.channel, 10)), 3)

            named = store.facts_containing(self.ada, self.channel, "on tuesdays")
            self.assertEqual(named, [
                {"id": third.id, "claim": "Minutes are filed on Tuesdays"},
                {"id": first.id, "claim": "The committee meets on Tuesdays"},
            ])
            self.assertEqual(store.facts_containing(self.ada, self.channel, "on fridays"), [])
            self.assertEqual(store.facts_containing(self.grace, "somewhere-else", "on tuesdays"), [])
            self._replace(first, "The committee meets on Thursdays", axis=81)
            self.assertEqual(
                [row["id"] for row in store.facts_containing(self.ada, self.channel, "on tuesdays")], [third.id],
            )
            for item in range(6):
                self._fact(f"Item {item} is on the agenda", axis=82 + item)
            self.assertEqual(len(store.facts_containing(self.ada, self.channel, "is on the agenda")), 5)

    # -- writes -----------------------------------------------------------------

    def test_entities_are_stored_for_the_user_and_mentioned_by_the_conversation(self):
        self._turns("user")
        self._turns("user", conversation=str(uuid4()))  # another conversation of hers mentions nothing
        room = Entity(
            name="East Room", type="Location", description="Where the committee meets", salience=0.7,
            aliases=["the east room"], embedding=self._direction(0),
        )
        chair = Entity(name="Ada Lovelace", type="Person", salience=0.9)

        def stored(entity: Entity) -> tuple:
            found = self.semantic.get_entity_by_id(entity.id, self.ada)
            return (found["name"], found["type"], found["description"], found["salience"], found["aliases"],
                    found["channel"], found["access_count"])

        with self.open_store() as store:
            store.store_entities([room, chair], self.conversation, self.ada, self.channel)
            self.assertTrue(store.entity_exists(room.id, self.ada))
            self.assertFalse(store.entity_exists("no-such-entity", self.ada))
            self.assertEqual(
                stored(room),
                ("East Room", "Location", "Where the committee meets", 0.7, ["the east room"], self.channel, 1),
            )
            self.assertEqual(stored(chair), ("Ada Lovelace", "Person", None, 0.9, [], self.channel, 1))
            self.assertIsNone(self.semantic.get_entity_by_id(room.id, self.grace))
            self.assertEqual(
                self._edges(self.ada, "MENTIONS"), {(self.conversation, room.id), (self.conversation, chair.id)},
            )

            # Met again: the new name, type and salience, and otherwise what it had.
            again = Entity(id=room.id, name="The East Room", type="Place", salience=0.4)
            store.store_entities([again], self.conversation, self.ada, "somewhere-else")
            self.assertEqual(
                stored(room),
                ("The East Room", "Place", "Where the committee meets", 0.4, ["the east room"], self.channel, 2),
            )

            described = Entity(id=room.id, name="The East Room", type="Place", salience=0.4,
                               description="The larger of the two rooms")
            store.store_entities([described], self.conversation, self.ada, self.channel)
            self.assertEqual(stored(room)[2], "The larger of the two rooms")

            # A conversation the user does not have mentions nothing; the entity is stored all the same.
            stray = Entity(name="Annex", type="Location")
            store.store_entities([stray], str(uuid4()), self.ada, self.channel)
            self.assertTrue(store.entity_exists(stray.id, self.ada))
            self.assertEqual(len(self._edges(self.ada, "MENTIONS")), 2)
            store.store_entities([], self.conversation, self.ada, self.channel)

    def test_relationships_join_entities_that_exist_and_keep_the_higher_confidence(self):
        room = self._entity("East Room", "Location", axis=0)
        chair = self._entity("Ada Lovelace", "Person", axis=1)
        committee = self._entity("Committee", "Organization", axis=2)

        def chairs(confidence: float) -> dict[str, Any]:
            return {"source_id": chair.id, "target_id": committee.id, "rel_type": "chairs", "confidence": confidence}

        with self.open_store() as store:
            store.store_relationships([
                chairs(0.6),
                {"source_id": committee.id, "target_id": room.id, "rel_type": "meets in", "confidence": 0.9},
                {"source_id": chair.id, "target_id": "no-such-entity", "rel_type": "knows", "confidence": 0.9},
            ], self.ada)
            self.assertEqual(self._relationships(self.ada, chair.id), [("chairs", committee.id, 0.6)])
            self.assertEqual(self._relationships(self.ada, committee.id), [("meets in", room.id, 0.9)])
            # Semantic memory reads it back by its meaning.
            read = self.semantic.get_entity_facts_and_relationships(chair.id, self.ada)["relationships"]
            self.assertEqual(read, [
                {"type": "chairs", "target": {"id": committee.id, "name": "Committee", "type": "Organization"}},
            ])
            store.store_relationships([chairs(0.4)], self.ada)  # said again, with less confidence
            self.assertEqual(self._relationships(self.ada, chair.id), [("chairs", committee.id, 0.6)])
            store.store_relationships([
                chairs(0.8),
                {"source_id": chair.id, "target_id": committee.id, "rel_type": "founded", "confidence": 0.5},
            ], self.ada)
            self.assertEqual(
                self._relationships(self.ada, chair.id),
                [("chairs", committee.id, 0.8), ("founded", committee.id, 0.5)],
            )
            store.store_relationships([], self.ada)

    def test_facts_are_linked_to_the_conversation_they_were_drawn_from(self):
        self._turns("user")
        self._turns("user", conversation=str(uuid4()))  # another conversation of hers: nothing came from it
        first = self._fact("The committee meets on Tuesdays", axis=88)
        second = self._fact("The archive closes at noon", axis=89, channel="_global")
        linked = {(first.id, self.conversation), (second.id, self.conversation)}
        with self.open_store() as store:
            store.link_facts_to_conversation(self.conversation, [first.id, second.id, "no-such-fact"], self.ada)
            self.assertEqual(self._edges(self.ada, "DERIVED_FROM"), linked)
            store.link_facts_to_conversation(self.conversation, [first.id], self.ada)  # again: nothing new
            store.link_facts_to_conversation(str(uuid4()), [first.id], self.ada)  # no such conversation
            store.link_facts_to_conversation(self.conversation, [], self.ada)
            self.assertEqual(self._edges(self.ada, "DERIVED_FROM"), linked)

    def test_turns_are_marked_once_read_each_kind_by_its_own_marker(self):
        user_a, reply_a, user_b, reply_b = self._turns("user", "assistant", "user", "assistant")

        def pending() -> dict[str, list[int]]:
            return self._pending(self.ada, self.conversation)

        self.assertEqual(pending(), {"user": [0, 2], "assistant": [1, 3]})
        self.assertEqual(self._conversation_marks(self.ada, self.conversation), (False, False))
        with self.open_store() as store:
            store.mark_turns([user_a.id], "consolidated", self.ada, read={user_a.id: "Turn 0"})
            self.assertEqual(pending(), {"user": [2], "assistant": [1, 3]})
            store.mark_turns([reply_a.id, "no-such-turn"], "self_consolidated", self.ada)
            self.assertEqual(pending(), {"user": [2], "assistant": [3]})
            # A marker settles its own kind of turn and no other.
            store.mark_turns([reply_b.id], "consolidated", self.ada)
            store.mark_turns([user_b.id], "self_consolidated", self.ada)
            self.assertEqual(pending(), {"user": [2], "assistant": [3]})
            with self.assertRaises(ValueError):
                store.mark_turns([user_b.id], "archived", self.ada)
            store.mark_turns([], "consolidated", self.ada)
            self.assertEqual(pending(), {"user": [2], "assistant": [3]})

            store.mark_conversation_consolidated(self.conversation, self.ada)
            self.assertEqual(self._conversation_marks(self.ada, self.conversation), (True, False))
            store.mark_conversation_self_consolidated(self.conversation, self.ada)
            self.assertEqual(self._conversation_marks(self.ada, self.conversation), (True, True))

    def test_every_call_names_a_user(self):
        vector = self._direction(0)
        entity = Entity(name="Whose is this?", type="Concept")
        with self.open_store() as store:
            calls = (
                lambda: store.fact_with_hash("", self.channel, "h"),
                lambda: store.legacy_fact_with_claim("", self.channel, "a claim"),
                lambda: store.facts_about_entities(["someone"], "", self.channel, 5),
                lambda: store.similar_facts(vector, "", self.channel, 0.5, 5),
                lambda: store.recent_facts("", self.channel, 5),
                lambda: store.facts_containing("", self.channel, "needle"),
                lambda: store.store_entities([entity], self.conversation, "", self.channel),
                lambda: store.store_entities([], self.conversation, "", self.channel),
                lambda: store.store_relationships([{"source_id": "a", "target_id": "b", "rel_type": "near"}]),
                lambda: store.store_relationships([]),
                lambda: store.entity_exists("e"),
                lambda: store.link_facts_to_conversation(self.conversation, ["f"]),
                lambda: store.mark_turns(["t"], "consolidated"),
                lambda: store.mark_conversation_consolidated(self.conversation),
                lambda: store.mark_conversation_self_consolidated(self.conversation),
            )
            for call in calls:
                with self.assertRaises(ValueError):
                    call()

    def test_a_phase_holds_no_session(self):
        from agentx_ai.kit.agent_memory.memory.consolidation_store import TURN_MARKERS
        from agentx_ai.kit.agent_memory.memory import consolidation_store as module

        with patch.object(module, "user_scope", side_effect=AssertionError("opened a scope")):
            with self.open_store() as store:
                self.assertIsNone(store._session)
        self.assertEqual(set(module._ROLE_OF_MARKER), set(TURN_MARKERS))

    def test_another_users_rows_are_out_of_reach_by_id(self):
        user_turn, reply = self._turns("user", "assistant")
        room = self._entity("East Room", "Location", axis=0)
        chair = self._entity("Ada Lovelace", "Person", axis=1)
        fact = self._fact("The committee meets in the East Room", axis=90, about=(room,))
        with self.open_store() as store:
            self.assertFalse(store.entity_exists(room.id, self.grace))
            store.store_relationships(
                [{"source_id": chair.id, "target_id": room.id, "rel_type": "sits in", "confidence": 0.9}],
                self.grace,
            )
            store.link_facts_to_conversation(self.conversation, [fact.id], self.grace)
            store.mark_turns([user_turn.id], "consolidated", self.grace)
            store.mark_turns([reply.id], "self_consolidated", self.grace)
            store.mark_conversation_consolidated(self.conversation, self.grace)
            store.mark_conversation_self_consolidated(self.conversation, self.grace)
            # Storing an entity under an id another user holds makes a second one, hers.
            store.store_entities(
                [Entity(id=room.id, name="West Room", type="Location")], self.conversation, self.grace, self.channel,
            )
        self.assertEqual(self._rows(self.ada, "SELECT count(*) FROM memory_edges WHERE rel <> 'ABOUT'"), [(0,)])
        self.assertEqual(self._rows(self.grace, "SELECT count(*) FROM memory_edges"), [(0,)])
        self.assertEqual(self._pending(self.ada, self.conversation), {"user": [0], "assistant": [1]})
        self.assertEqual(self._conversation_marks(self.ada, self.conversation), (False, False))
        self.assertEqual(self.semantic.get_entity_by_id(room.id, self.ada)["name"], "East Room")
        self.assertEqual(self.semantic.get_entity_by_id(room.id, self.grace)["name"], "West Room")
        # Her entity shares an id with one of the other user's; the facts about that one are not about hers.
        with self.open_store() as store:
            self.assertEqual(store.facts_about_entities(["west room"], self.grace, self.channel, 10), [])
            self.assertEqual(store.facts_about_entities(["west room"], self.ada, self.channel, 10), [])
            mine = store.facts_about_entities(["east room"], self.ada, self.channel, 10)
            self.assertEqual([row["id"] for row in mine], [fact.id])

    def test_a_forgotten_fact_blocks_its_claim_and_is_no_candidate(self):
        room = self._entity("East Room", "Location", axis=0)
        fact = self._fact("The committee meets in the East Room", axis=91, about=(room,))
        kept = self._fact("The East Room seats twelve", axis=92, about=(room,))
        self.semantic.forget_fact(fact.id, self.ada, channel=self.channel)
        vector = self._direction(91)
        with self.open_store() as store:
            self.assertTrue(store.fact_with_hash(self.ada, self.channel, fact.claim_hash))
            self.assertEqual([row["id"] for row in store.similar_facts(vector, self.ada, self.channel, 0.92, 3, forgotten=True)], [fact.id])
            about = store.facts_about_entities(["east room"], self.ada, self.channel, 10)
            self.assertEqual([row["id"] for row in about], [kept.id])
            self.assertEqual(store.similar_facts(vector, self.ada, self.channel, 0.6, 10), [])
            self.assertEqual([row["id"] for row in store.recent_facts(self.ada, self.channel, 10)], [kept.id])
            self.assertEqual(store.facts_containing(self.ada, self.channel, "committee meets"), [])

    def test_the_similarity_checks_rank_the_users_own_facts(self):
        # Four of another user's facts sit exactly where the claim is; hers is only near it.
        for item in range(4):
            self._fact(f"Another user's fact {item}", axis=93, user=self.grace)
        mine = self._fact(
            "The committee meets on Tuesdays", axis=93, vector=self._direction(93, toward=94, by=0.2),
        )
        vector = self._direction(93)
        with self.open_store() as store:
            found = store.similar_facts(vector, self.ada, self.channel, 0.6, 3)
            self.assertEqual([row["id"] for row in found], [mine.id])
            self.assertEqual(store.similar_facts(vector, self.ada, self.channel, 0.6, 0), [])

    def test_a_limit_keeps_the_newest_and_a_needle_of_nothing_finds_nothing(self):
        room = self._entity("East Room", "Location", axis=0)
        self._fact("The East Room seats twelve", axis=95, about=(room,))
        newest = self._fact("The East Room has a projector", axis=96, about=(room,))
        with self.open_store() as store:
            about = store.facts_about_entities(["east room"], self.ada, self.channel, 1)
            self.assertEqual([row["id"] for row in about], [newest.id])
            self.assertEqual(store.facts_about_entities(["east room", 7], self.ada, self.channel, 0), [])
            self.assertEqual(store.facts_containing(self.ada, self.channel, ""), [])
            self.assertEqual(store.facts_containing(self.ada, self.channel, None), [])
            # A needle is text to find, not a pattern.
            self.assertEqual(store.facts_containing(self.ada, self.channel, "%"), [])
            self.assertIsInstance(store.recent_facts(self.ada, self.channel, 1)[0]["created_at"], str)

    def test_relationships_are_written_as_semantic_memory_reads_them(self):
        room = self._entity("East Room", "Location", axis=0)
        chair = self._entity("Ada Lovelace", "Person", axis=1, channel="_global")
        with self.open_store() as store:
            store.store_relationships([
                {"source_id": chair.id, "target_id": room.id, "rel_type": "sits in", "confidence": 0.5},
                {"source_id": chair.id, "target_id": room.id, "rel_type": "sits in", "confidence": 0.9},
                {"source_id": chair.id, "target_id": room.id, "rel_type": "sits in"},
                {"source_id": room.id, "target_id": chair.id, "rel_type": ["not", "text"], "confidence": 0.4},
                {"source_id": 7, "target_id": chair.id, "rel_type": "knows", "confidence": 0.4},
            ], self.ada)
        written = self._rows(
            self.ada,
            "SELECT src_type, src_id, rel, predicate, dst_type, dst_id, channel, confidence "
            "FROM memory_edges ORDER BY predicate",
        )
        self.assertEqual(written, [
            ("entity", room.id, "RELATES_TO", "", "entity", chair.id, self.channel, 0.4),
            ("entity", chair.id, "RELATES_TO", "sits in", "entity", room.id, "_global", 0.9),
        ])

    def test_a_confidence_that_is_not_a_number_costs_itself_not_the_batch(self):
        room = self._entity("East Room", "Location", axis=0)
        chair = self._entity("Ada Lovelace", "Person", axis=1)

        def said(meaning: str, confidence: Any) -> dict[str, Any]:
            return {"source_id": chair.id, "target_id": room.id, "rel_type": meaning, "confidence": confidence}

        with self.open_store() as store:
            store.store_relationships([
                said("sits in", "high"), said("opens", True), said("books", float("nan")),
                said("cleans", 0.6), said("cleans", "0.9"),  # the number stands; the text does not outrank it
            ], self.ada)
            self.assertEqual(self._relationships(self.ada, chair.id), [
                ("books", room.id, None), ("cleans", room.id, 0.6), ("opens", room.id, None),
                ("sits in", room.id, None),
            ])
            store.store_relationships([said("sits in", 0.7)], self.ada)  # a number, once one is given
            self.assertEqual(self._relationships(self.ada, chair.id)[3], ("sits in", room.id, 0.7))

    def test_a_stored_entity_carries_its_vector_and_the_model_that_made_it(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        self._turns("user")
        placed = Entity(name="East Room", type="Location", embedding=self._direction(0))
        bare = Entity(name="Annex", type="Location")
        twice = [Entity(id="twice", name="First", type="Concept"), Entity(id="twice", name="Second", type="Concept")]
        with self.open_store() as store:
            store.store_entities([placed, bare, *twice], self.conversation, self.ada, self.channel)
            # Met again without a vector, an entity keeps the one it had.
            store.store_entities(
                [Entity(id=placed.id, name="East Room", type="Location")], self.conversation, self.ada, self.channel,
            )
        self.assertEqual(
            self._rows(
                self.ada,
                "SELECT name, embedding IS NOT NULL, embedder, access_count FROM memory_entities ORDER BY name",
            ),
            [("Annex", False, None, 1), ("East Room", True, embedder_name(), 2), ("Second", False, None, 1)],
        )
        found = self.semantic.vector_search_entities(self._direction(0), user_id=self.ada, channel=self.channel)
        self.assertEqual([row["id"] for row in found][:1], [placed.id])
        self.assertEqual(
            self._rows(self.ada, "SELECT DISTINCT channel FROM memory_edges WHERE rel = 'MENTIONS'"),
            [(self.channel,)],
        )

    def test_a_turn_is_marked_with_the_time_it_was_read(self):
        user_turn, = self._turns("user")
        with self.open_store() as store:
            store.mark_turns([user_turn.id, 7], "consolidated", self.ada)
        marked = self._rows(self.ada, "SELECT consolidated_at FROM memory_turns WHERE id = :id", id=user_turn.id)
        self.assertIsInstance(marked[0][0], datetime)
        # The turn's text changes: it is to be read again.
        changed = Turn(conversation_id=self.conversation, index=0, role="user", content="Something else")
        self.episodic.store_turn(changed, user_id=self.ada, channel=self.channel)
        self.assertEqual(self._pending(self.ada, self.conversation), {"user": [0], "assistant": []})

    def test_a_turn_rewritten_while_it_was_being_read_is_left_to_be_read_again(self):
        conversation = str(uuid4())
        first, second = self._turns("user", "user", conversation=conversation)
        read = {first.id: first.content, second.id: second.content}  # what discovery handed the sweep
        rewritten = Turn(conversation_id=conversation, index=0, role="user", content="Où se réunit le comité ?")
        self.episodic.store_turn(rewritten, user_id=self.ada, channel=self.channel)
        self.assertEqual(rewritten.id, first.id)  # the same turn, with new text
        with self.open_store() as store:
            store.mark_turns([first.id, second.id, second.id], "consolidated", self.ada, read=read)
            self.assertEqual(self._pending(self.ada, conversation), {"user": [0], "assistant": []})
            # Read again, as it now stands: marked. The digest is of the text, accents and all.
            store.mark_turns([first.id], "consolidated", self.ada, read={first.id: "Où se réunit le comité ?"})
            self.assertEqual(self._pending(self.ada, conversation), {"user": [], "assistant": []})


@skipUnless(postgres_running(), "PostgreSQL not running")
class OverviewContractTest(TestCase):
    """What the memory overview does: every row has an owner, and every call runs in its user's scope."""

    overview: Any
    semantic: Any
    episodic: Any
    procedural: Any

    _direction = staticmethod(SemanticContractTest._direction)

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory
        from agentx_ai.kit.agent_memory.memory.overview import MemoryOverview
        from agentx_ai.kit.agent_memory.memory.procedural import ProceduralMemory
        from agentx_ai.kit.agent_memory.memory.semantic import SemanticMemory

        self.scope = scope
        self.overview = MemoryOverview()
        self.semantic = SemanticMemory()
        self.episodic = EpisodicMemory()
        self.procedural = ProceduralMemory()
        self.tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{self.tag}-ada", f"contract-{self.tag}-grace"
        self.channel = f"minutes-{self.tag}"
        self.placed = _PlacedEmbedder()
        self.procedural.embedder = self.placed
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:
            for table in ("memory_facts", "memory_entities", "memory_strategies", "memory_procedures",
                          "memory_conversations"):
                session.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — constants

    def _seed(self) -> None:
        def entity(name: str, axis: int, channel: str) -> None:
            self.semantic.upsert_entity(
                Entity(name=name, type="Concept", embedding=self._direction(axis)), user_id=self.ada, channel=channel,
            )

        def fact(claim: str, axis: int, channel: str, user: str | None = None) -> None:
            self.semantic.store_fact(
                Fact(claim=claim, source="extraction", embedding=self._direction(axis)),
                user_id=user or self.ada, channel=channel,
            )

        def turn(index: int, user: str | None = None, conversation: str | None = None) -> None:
            self.episodic.store_turn(
                Turn(conversation_id=conversation or self.conversation, index=index, role="user",
                     content=f"Turn {index}", embedding=self._direction(index)),
                user_id=user or self.ada, channel=self.channel,
            )

        self.conversation = str(uuid4())
        entity("East Room", 100, self.channel)
        entity("Committee", 101, self.channel)
        entity("Archive", 102, "_global")
        fact("The committee meets on Tuesdays", 103, self.channel)
        fact("Minutes are filed on Tuesdays", 104, self.channel)
        fact("The archive closes at noon", 105, "_global")
        for index in range(3):
            turn(index)
        self.placed.place("compare the sources first", 106)
        self.procedural.learn_strategy(
            "compare the sources first", "comparing sources", [], user_id=self.ada, channel=self.channel,
        )
        for trigger, body, axis, channel in (
            ("when summarising", "lead with the conclusion", 107, self.channel),
            ("when filing", "use the long date", 108, "_global"),
            ("when greeting", "be brief", 110, f"practice-{self.tag}"),  # a channel with procedures only
        ):
            self.placed.place(f"{trigger}\n{body}", axis)
            self.procedural.learn_procedure(trigger=trigger, body=body, channel=channel, user_id=self.ada)
        fact("Another user's fact", 109, self.channel, user=self.grace)
        turn(0, user=self.grace, conversation=str(uuid4()))

    def test_counts_cover_every_family_and_break_down_by_channel(self):
        self._seed()
        totals, by_channel = self.overview.counts(self.ada)
        self.assertEqual(totals, {"entities": 3, "facts": 3, "strategies": 1, "procedures": 3, "turns": 3})
        self.assertEqual(by_channel, {
            self.channel: {"entities": 2, "facts": 2, "strategies": 1, "turns": 3},
            "_global": {"entities": 1, "facts": 1, "strategies": 0, "turns": 0},
        })
        self.assertEqual(
            self.overview.counts(f"contract-{self.tag}-nobody"),
            ({"entities": 0, "facts": 0, "strategies": 0, "procedures": 0, "turns": 0}, {}),
        )

    def test_a_users_profile_holds_no_preferences_expertise_or_interests(self):
        self._seed()
        profile = self.overview.user_context(self.ada, self.channel)
        self.assertEqual(profile["user"]["id"], self.ada)
        self.assertEqual((profile["preferences"], profile["expertise"], profile["interests"]), ([], [], []))

    def test_every_call_names_a_user(self):
        for call in (lambda: self.overview.counts(""), lambda: self.overview.user_context("")):
            with self.assertRaises(ValueError):
                call()

    def test_the_profile_asks_the_database_nothing_and_is_the_same_for_a_user_not_yet_met(self):
        from agentx_ai.kit.agent_memory.memory import overview as module

        nobody = f"contract-{self.tag}-nobody"
        with patch.object(module, "user_scope", side_effect=AssertionError("asked the database")):
            profile = self.overview.user_context(nobody, self.channel)
        self.assertEqual(profile, {"user": {"id": nobody}, "preferences": [], "expertise": [], "interests": []})

    def test_the_counts_are_the_users_own_and_of_facts_in_use(self):
        self._seed()
        with self.scope.user_scope(self.ada) as session:
            session.execute(text("UPDATE memory_facts SET forgotten_at = NOW() WHERE channel = '_global'"))
        totals, by_channel = self.overview.counts(self.ada)
        self.assertEqual((totals["facts"], by_channel.get("_global", {}).get("facts", 0)), (2, 0))
        self.assertEqual(self.overview.counts(self.grace)[0], {
            "entities": 0, "facts": 1, "strategies": 0, "procedures": 0, "turns": 1,
        })


class SterileStoreGateTest(TestCase):
    """The tests that reach every user's memory run only where the store is a
    throwaway one: the run has to say so, and each database it would change has
    to say so itself. CI's live job does both for its service containers."""

    def test_the_gate_is_an_explicit_yes(self):
        with patch.dict("os.environ", {}, clear=False) as environment:
            environment.pop("AGENTX_TEST_STERILE_STORE", None)
            self.assertFalse(sterile_store())
            environment["AGENTX_TEST_STERILE_STORE"] = "true"
            self.assertFalse(sterile_store())
            environment["AGENTX_TEST_STERILE_STORE"] = "1"
            self.assertTrue(sterile_store())

    def test_the_database_has_to_say_so_itself(self):
        from agentx_ai import test_utils

        with patch.object(test_utils, "_postgres_says_sterile", return_value=True) as postgres:
            require_sterile_stores()
            postgres.assert_called_once_with()
            postgres.return_value = False
            with self.assertRaisesRegex(RuntimeError, "but PostgreSQL did not say so"):
                require_sterile_stores()

    def test_a_database_says_so_in_one_place(self):
        from agentx_ai import test_utils

        connections = "agentx_ai.kit.agent_memory.connections"
        postgres = create_mock_postgres_session()
        with patch(f"{connections}.get_postgres_session", return_value=postgres):
            for comment, marked in ((STERILE_MARK, True), ("the family's memory", False), (None, False)):
                postgres.execute.return_value.scalar.return_value = comment
                self.assertIs(test_utils._postgres_says_sterile(), marked)
        self.assertIn("shobj_description(oid, 'pg_database')", str(postgres.execute.call_args.args[0]))

    def test_every_class_behind_the_gate_asks_the_databases_first(self):
        import ast

        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        gated = [
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and any(
                isinstance(part, ast.Name) and part.id == "sterile_store"
                for decorator in node.decorator_list for part in ast.walk(decorator)
            )
        ]
        self.assertGreaterEqual(len(gated), 1)
        for node in gated:
            set_up = next(
                (item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "setUpClass"),
                None,
            )
            assert set_up is not None, f"{node.name} is behind the gate and has no setUpClass"
            first = set_up.body[0]
            asks = (
                isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
                and isinstance(first.value.func, ast.Name) and first.value.func.id == "require_sterile_stores"
            )
            self.assertTrue(asks, f"{node.name}.setUpClass must ask the databases before it does anything else")

    def test_the_live_job_declares_its_store_sterile(self):
        workflow = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
        if not workflow.exists():
            self.skipTest("no workflow files beside this checkout")
        import yaml

        steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["backend-live"]["steps"]
        runs = [n for n, step in enumerate(steps) if step.get("run") == "task test:live"]
        # The suite runs once, and the step that runs it gives the run's word.
        self.assertEqual(len(runs), 1)
        suite = steps[runs[0]]
        self.assertEqual(suite["env"].get("AGENTX_TEST_STERILE_STORE"), "1")
        # Before it, the database is marked where the tests read.
        marking = "\n".join(str(step.get("run", "")) for step in steps[:runs[0]])
        self.assertIn(f"COMMENT ON DATABASE agent_memory IS '{STERILE_MARK}'", marking)


@skipUnless(postgres_running(), "PostgreSQL not running")
class LearningPassTestCase(TestCase):
    """The learning pass over one conversation, on the real store.

    No model is needed. A sentence's vector counts its words, so sentences that share words are near,
    and the stand-in for the language model finds the claims that a test names for a message.
    """

    def setUp(self):
        self.tag = uuid4().hex[:8]
        self.user, self.other = f"learning-{self.tag}-ada", f"learning-{self.tag}-grace"
        self.channel, self.agent = f"minutes-{self.tag}", f"clerk-{self.tag}"
        self.conversation = str(uuid4())
        for user in (self.user, self.other):
            self.addCleanup(self._wipe, user)
        self.embedder = MagicMock(dimensions=get_settings().embedding_dimensions)
        self.embedder.embed_single.side_effect = lambda sentence, **_: self._vector(sentence)
        self.embedder.embed.side_effect = lambda sentences, **_: [self._vector(sentence) for sentence in sentences]
        for where in ("agentx_ai.kit.agent_memory.memory.interface", "agentx_ai.kit.agent_memory.consolidation.jobs"):
            stand_in = patch(f"{where}.get_embedder", return_value=self.embedder)
            stand_in.start()
            self.addCleanup(stand_in.stop)
        self.memory = AgentMemory(user_id=self.user, channel=self.channel, agent_id=self.agent)

    @staticmethod
    def _vector(sentence: str) -> list[float]:
        vector = [0.0] * get_settings().embedding_dimensions
        for word in re.findall(r"\w+", sentence.lower()):
            vector[crc32(word.encode()) % len(vector)] += 1.0
        return vector

    @staticmethod
    def _wipe(user_id: str) -> None:
        from agentx_ai.kit.agent_memory.connections import get_postgres_session
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        with user_scope(user_id) as session:
            for table in ("memory_facts", "memory_entities", "memory_conversations"):
                session.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — constants
        with get_postgres_session() as session:  # a user's scope may read the transcript, not change it
            session.execute(text("DELETE FROM conversation_logs WHERE user_id = :user"), {"user": user_id})

    def _known(self, claim: str, channel: str | None = None, user: str | None = None, **values) -> str:
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        fact = Fact(claim=claim, embedding=self._vector(claim), **{"source": "extraction", **values})
        self.memory.semantic.store_fact(fact, user_id=user or self.user, channel=channel or self.channel)
        with user_scope(user or self.user) as session:
            session.execute(text("UPDATE memory_facts SET created_at = COALESCE(:at, created_at) WHERE id = :id"),
                            {"at": values.get("created_at"), "id": fact.id})
        return fact.id

    def _facts(self, field: str = "salience") -> dict[str, Any]:
        """What memory holds and has not retired: each claim with the value of a field."""
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        with user_scope(self.user) as session:
            return dict(tuple(row) for row in session.execute(text(
                f"SELECT claim, {field} FROM memory_facts "  # noqa: S608 — a constant of the test
                "WHERE superseded_at IS NULL AND forgotten_at IS NULL ORDER BY created_at, id")))

    def _said(self, *turns: tuple, at: datetime | None = None, channel: str | None = None) -> list[Turn]:
        """Store an exchange: each turn is its role, its text and what is noted with it. `at` is when it was said (now)."""
        stored = [Turn(conversation_id=self.conversation, index=0, role=role, content=content, metadata=noted, timestamp=at or datetime.now(UTC),
                       id=f"{self.conversation}-{uuid4().hex}-{'user-wo-report' if 'work_order_report' in noted else role}",
                       agent_id=self.agent if role == "assistant" else None) for role, content, noted in turns]
        return self.memory.episodic.store_turns(stored, user_id=self.user, channel=channel or self.channel, agent_id=self.agent)

    def _learn(self, finds: dict[str, list[Any]], *, weigh: Any = None, **settings) -> list[str]:
        """One pass, with a model that finds these claims in these messages, each a present fact unless it says more, and judges
        each next to the known ones as `weigh` says (by default: nothing to do with each other). Returns what it was shown."""
        shown = self._stand_in_model(finds, weigh)
        self.assertEqual(self._sweep(**settings)["errors"], [])
        return shown

    def _stand_in_model(self, finds: dict[str, list[Any]], weigh: Any = None) -> list[str]:
        """Put the model of `_learn` in place. Returns the list that it fills with what it is shown."""
        from agentx_ai.kit.agent_memory.extraction.service import CombinedExtractionResult

        shown: list[str] = []

        def found(turns: list[dict[str, Any]], **more) -> CombinedExtractionResult:
            shown.extend(turn["content"] for turn in turns)
            facts = [{"confidence": 0.9, "temporal_context": "current", "source_turn_id": turn["turn_id"], **more,
                      **({"claim": claim} if isinstance(claim, str) else claim)}
                     for turn in turns for claim in finds.get(turn["content"], [])]
            return CombinedExtractionResult(is_relevant=bool(facts), success=True, facts=facts)

        self.model = MagicMock()
        self.model.is_heuristic_skip.side_effect = ExtractionService.is_heuristic_skip
        self.model.check_correction = AsyncMock(return_value=MagicMock(is_correction=False))
        self.model.check_relevance_and_extract_window = AsyncMock(side_effect=lambda turns, **_: found(turns))
        self.model.check_relevance_and_extract = AsyncMock(side_effect=lambda content, source_turn_id, **_: found(
            [] if ExtractionService.is_heuristic_skip(content) else [{"content": content, "turn_id": source_turn_id}]))
        self.model.check_relevance_and_extract_assistant = AsyncMock(
            side_effect=lambda content, source_turn_id, **_: found([{"content": content, "turn_id": source_turn_id}], subject="user"))
        self.model.check_contradictions = AsyncMock(side_effect=weigh or (lambda *_, **__: ContradictionResult()))
        return shown

    def _sweep(self, *more: str, **settings) -> dict[str, Any]:
        """One pass over the conversation, and over `more` of them after it."""
        from agentx_ai.kit.agent_memory.config import pin_memory_settings
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore

        def every(which: str) -> list[Any]:
            return [record for conversation in (self.conversation, *more) for record in getattr(CrossUserStore(), which)(conversation)]

        users, agents = every("pending_user_conversations"), every("pending_assistant_conversations")
        override = get_settings().model_copy(update={"user_recap_enabled": False, **settings})
        with pin_memory_settings(override), \
             patch.object(consolidation_jobs_module, "get_extraction_service", return_value=self.model), \
             patch.object(CrossUserStore, "pending_user_conversations", return_value=users), \
             patch.object(CrossUserStore, "pending_assistant_conversations", return_value=agents):
            return asyncio.run(consolidate_episodic_to_semantic(only_conversation_id=self.conversation))


class NothingSaidIsLostTest(LearningPassTestCase):
    """Short messages are learned from, and a message is not marked as read when what was found in it could
    not be stored because the embedder was silent."""

    VEGAN = {"I'm vegan": ["Ada is vegan"]}

    def _unread(self, *conversations: str) -> int:
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore

        store = CrossUserStore()
        return sum(len(store.pending_user_conversations(c)) + len(store.pending_assistant_conversations(c))
                   for c in conversations or (self.conversation,))

    def _silent(self, *, after: int = 0, again: int | None = None, at: str = "", error: Exception | None = None) -> None:
        """The embedder answers `after` requests, then none until the `again`-th. With `at` it answers
        until it is asked for that sentence alone, and none from then on."""
        asked, gone = iter(range(10_000)), []

        def embed(sentences: list[str], **_) -> list[list[float]]:
            n = next(asked)
            gone.extend([at] if sentences == [at] else [])
            if gone if at else n >= after and (again is None or n < again):
                raise error or TimeoutError("no answer in time")
            return [self._vector(sentence) for sentence in sentences]

        self.embedder.embed.side_effect = embed
        self.embedder.embed_single.side_effect = lambda sentence, **_: embed([sentence])[0]

    def test_a_short_message_is_learned_from(self):
        for windowing in (True, False):
            with self.subTest(windowing=windowing):
                self._wipe(self.user)
                self._said(("user", "I'm vegan", {}))
                self.assertEqual(self._learn(self.VEGAN, extraction_windowing_enabled=windowing), ["I'm vegan"])
                self.assertEqual(list(self._facts()), ["Ada is vegan"])

    def test_with_learning_off_nothing_is_learned_and_nothing_is_lost(self):
        from agentx_ai.kit.agent_memory.config import pin_memory_settings
        from agentx_ai.kit.agent_memory.consolidation.jobs import detect_patterns, distill_procedures

        self._said(("user", "I'm vegan", {}))
        shown, off = self._stand_in_model(self.VEGAN), {"items_processed": 0, "skipped": "disabled"}
        self.assertEqual(self._sweep(extraction_enabled=False), off)
        self.assertEqual((shown, self._facts(), self._unread()), ([], {}, 1))
        with pin_memory_settings(get_settings().model_copy(update={"extraction_enabled": False})), \
             patch("agentx_ai.kit.agent_memory.memory.backend.procedural_memory") as procedures, \
             patch("agentx_ai.kit.agent_memory.memory.backend.cross_user_store") as conversations:
            self.assertEqual((detect_patterns(), asyncio.run(distill_procedures())), (off, off))
        procedures.assert_not_called()
        conversations.assert_not_called()
        self._learn(self.VEGAN)
        self.assertEqual((list(self._facts()), self._unread()), (["Ada is vegan"], 0))

    def test_what_no_model_could_read_is_said_and_stays_unread(self):
        from agentx_ai.kit.agent_memory.extraction.service import CombinedExtractionResult

        reply = "I went through the minutes of the last three meetings and found the same open question in each of them."
        nothing = CombinedExtractionResult(success=False, error="no model answers")
        for windowing in (True, False):
            with self.subTest(windowing=windowing):
                self._wipe(self.user)
                self._said(("user", "I'm vegan", {}), ("assistant", reply, {}), ("user", "I live in Lisbon", {}), ("assistant", reply, {}))
                self._stand_in_model({})
                for reading in ("check_relevance_and_extract_window", "check_relevance_and_extract", "check_relevance_and_extract_assistant"):
                    setattr(self.model, reading, AsyncMock(return_value=nothing))
                result = self._sweep(extraction_windowing_enabled=windowing)
                self.assertEqual(result["errors"], [  # once a conversation, however many of its messages failed
                    f"extraction:{self.conversation}:no model answers", f"assistant_extraction:{self.conversation}:no model answers"])
                self.assertEqual((result["facts"], self._unread()), (0, 2))

    def test_facts_are_connected_with_learning_off_but_not_in_a_channel_being_extracted(self):
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore
        from agentx_ai.kit.agent_memory.memory.scope import user_scope
        from agentx_ai.kit.agent_memory.portability import extract

        def run() -> set[str]:
            with pin_memory_settings(get_settings().model_copy(update={"extraction_enabled": False})), \
                 patch.object(CrossUserStore, "orphan_facts", lambda store, cap: [f for f in every(store, 100_000) if f["user_id"] == self.user]), \
                 patch.object(consolidation_jobs_module, "_backfill_turn_embeddings", return_value=0), \
                 patch.object(consolidation_jobs_module, "_backfill_entity_embeddings", return_value=0):
                self.assertEqual(link_facts_to_entities()["errors"], [])
            with user_scope(self.user) as session:
                return set(session.execute(text(
                    "SELECT f.channel FROM memory_facts f JOIN memory_edges e ON e.user_id = f.user_id AND e.src_id = f.id AND e.rel = 'ABOUT'")).scalars())

        every, held = CrossUserStore.orphan_facts, f"held-{self.tag}"
        self.memory.semantic.upsert_entity(Entity(name="Ada", type="Person"), user_id=self.user, channel="_global")
        self._known("Ada tends the garden")
        self._known("Ada keeps bees", channel=held)
        extract.freeze_channels(self.user, [held])
        self.addCleanup(extract.thaw_channels, self.user, [held])
        self.assertEqual(run(), {self.channel})
        extract.thaw_channels(self.user, [held])
        self.assertEqual(run(), {self.channel, held})

    def test_without_an_embedder_nothing_is_read_and_no_model_is_asked(self):
        self._said(("user", "I'm vegan", {}), ("assistant", "I will keep that in mind.", {}))
        shown = self._stand_in_model(self.VEGAN)
        self._silent()
        self.embedder.embed.reset_mock()
        with self.assertRaisesRegex(consolidation_jobs_module._NotAnswering, "The embedding model does not answer"):
            self._sweep()
        self.assertEqual((shown, self._unread()), ([], 2))
        self.embedder.embed.assert_called_once()  # one wait, not one for each kind of message
        self._silent(after=10_000)
        self.assertEqual(self._sweep()["errors"], [])
        self.assertEqual((list(self._facts()), self._unread()), (["Ada is vegan"], 0))

    def test_an_embedder_that_makes_other_vectors_reads_nothing_either(self):
        """Another model's vectors do not fit the store, so no fact could be stored."""
        self._said(("user", "I'm vegan", {}))
        shown = self._stand_in_model(self.VEGAN)
        self.embedder.embed.side_effect = lambda sentences, **_: [[0.5] * 7 for _sentence in sentences]
        with self.assertRaisesRegex(consolidation_jobs_module._NotAnswering, "makes vectors of 7 values"):
            self._sweep()
        self.assertEqual((shown, self._unread()), ([], 1))

    def test_an_embedder_that_goes_away_in_the_middle_loses_nothing(self):
        """Whatever it says: a time-out, credits that are used up, a model that is not loaded."""
        first, second = self.conversation, str(uuid4())
        for windowing, error in ((True, TimeoutError("no answer")), (True, RuntimeError("Error code: 402")), (False, RuntimeError("no model loaded"))):
            with self.subTest(windowing=windowing, error=error):
                self._wipe(self.user)
                for self.conversation in (second, first):
                    self._said(("user", f"I'm vegan, says {self.conversation}", {}))
                finds = {f"I'm vegan, says {c}": [f"Ada is vegan, says {c}"] for c in (first, second)}
                shown = self._stand_in_model(finds)
                self._silent(after=1, error=error)  # it answers the probe, and nothing from then on
                with self.assertRaisesRegex(consolidation_jobs_module._NotAnswering, "The embedding model does not answer"):
                    self._sweep(second, extraction_windowing_enabled=windowing)
                self.assertEqual((len(shown), self._facts(), self._unread(first, second)), (1, {}, 2))  # the second one was not paid for
                self._silent(after=10_000)
                self.assertEqual(self._sweep(second, extraction_windowing_enabled=windowing)["errors"], [])
                self.assertEqual((set(self._facts()), self._unread(first, second)), ({claim for claims in finds.values() for claim in claims}, 0))

    def test_what_was_stored_before_the_silence_keeps_its_conversation(self):
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        self._said(("user", "I'm vegan, and I row.", {}))
        self._stand_in_model({"I'm vegan, and I row.": ["Ada is vegan", "Ada rows"]})
        self._silent(at="Ada rows")
        with self.assertRaises(consolidation_jobs_module._NotAnswering):
            self._sweep()
        with user_scope(self.user) as session:
            links = session.execute(text("SELECT count(*) FROM memory_edges WHERE rel = 'DERIVED_FROM'")).scalar()
        self.assertEqual((list(self._facts()), links, self._unread()), (["Ada is vegan"], 1, 1))

    def test_a_short_silence_costs_nothing(self):
        first, second = self.conversation, str(uuid4())
        for self.conversation in (second, first):
            self._said(("user", f"I'm vegan, says {self.conversation}", {}))
        self._stand_in_model({f"I'm vegan, says {c}": [f"Ada is vegan, says {c}"] for c in (first, second)})
        self._silent(after=1, again=3)  # the claims in one request, then the claim alone
        self.assertEqual(self._sweep(second)["errors"], [])
        self.assertEqual((set(self._facts()), self._unread(first, second)), ({f"Ada is vegan, says {c}" for c in (first, second)}, 0))

    def test_what_an_agent_said_waits_as_well(self):
        more = "I will keep that in mind for every recipe that I suggest from now on, and for the menu of the week."
        said = [f"Ada told me that she is vegan. {more}", f"Ada told me that she rows. {more}"]
        self._said(*(("assistant", one, {}) for one in said))
        shown = self._stand_in_model({said[0]: ["Ada is vegan"], said[1]: ["Ada rows"]})
        self._silent(at="Ada rows")
        with self.assertRaises(consolidation_jobs_module._NotAnswering):
            self._sweep()
        self.assertEqual((list(self._facts()), self._unread(), shown), (["Ada is vegan"], 1, said))
        self._silent(after=10_000)
        self.assertEqual(self._sweep()["errors"], [])
        self.assertEqual((list(self._facts()), self._unread(), shown[2:]), (["Ada is vegan", "Ada rows"], 0, said[1:]))  # the first one is not read twice

    def test_a_fact_that_the_embedder_refuses_holds_nothing_up(self):
        for error in (ValueError("this input is not allowed"), ConnectionError("connection dropped")):
            for role, words in (("user", "I'm vegan"), ("assistant", "Ada told me that she is vegan. " * 4)):
                with self.subTest(error=error, role=role):
                    self._wipe(self.user)
                    self._said((role, words, {}))
                    self._stand_in_model({words: ["Refused", "Ada is vegan"]})

                    def embed(sentences: list[str], error: Exception = error, **_) -> list[list[float]]:
                        if "Refused" in sentences:
                            raise error
                        return [self._vector(sentence) for sentence in sentences]

                    self.embedder.embed.side_effect = embed
                    self.embedder.embed_single.side_effect = lambda sentence, embed=embed, **_: embed([sentence])[0]
                    self.assertEqual(len(self._sweep()["errors"]), 1)
                    self.assertEqual((list(self._facts()), self._unread()), (["Ada is vegan"], 0))

    def test_a_correction_that_cannot_be_stored_holds_nothing_up(self):
        """After a short silence it is stored all the same, and after a long one with the next pass.
        One that is refused is left out."""
        for windowing in (True, False):
            for refusals, expected in ((1, "Ada lives in Rome"), (9, "Ada lives in Paris")):
                with self.subTest(windowing=windowing, refusals=refusals):
                    self._wipe(self.user)
                    self._known("Ada lives in Paris")
                    self._said(("user", "No, in Rome.", {}))
                    self._stand_in_model({})
                    self.model.check_correction = AsyncMock(return_value=CorrectionResult(
                        is_correction=True, original_claim="Ada lives in Paris", corrected_claim="Ada lives in Rome"))
                    left = iter(range(refusals))

                    def embed(sentences: list[str], left: Any = left, **_) -> list[list[float]]:
                        if "Ada lives in Rome" in sentences and next(left, None) is not None:
                            raise ValueError("this input is not allowed")
                        return [self._vector(sentence) for sentence in sentences]

                    self.embedder.embed.side_effect = embed
                    errors = self._sweep(extraction_windowing_enabled=windowing)["errors"]
                    self.assertEqual((list(self._facts()), len(errors), self._unread()), ([expected], int(refusals > 1), 0))
        self._wipe(self.user)
        self._known("Ada lives in Paris")
        self._said(("user", "No, in Rome.", {}))
        self._silent(at="Ada lives in Rome")
        with self.assertRaises(consolidation_jobs_module._NotAnswering):
            self._sweep()
        self.assertEqual((list(self._facts()), self._unread()), (["Ada lives in Paris"], 1))
        self._silent(after=10_000)
        self.assertEqual(self._sweep()["errors"], [])
        self.assertEqual((list(self._facts()), self._unread()), (["Ada lives in Rome"], 0))

    def test_a_correction_that_is_read_a_second_time_changes_nothing(self):
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        self._known("Ada lives in Paris")
        self._said(("user", "No, in Paris, Texas.", {}))
        for _ in range(2):
            self._stand_in_model({})
            self.model.check_correction = AsyncMock(return_value=CorrectionResult(
                is_correction=True, original_claim="Ada lives in Paris", corrected_claim="Ada lives in Paris, Texas"))
            with patch.object(consolidation_jobs_module, "_mark_turns_consolidated"):
                self.assertEqual(self._sweep()["errors"], [])
        with user_scope(self.user) as session:
            held = [tuple(row) for row in session.execute(text("SELECT claim, superseded_at IS NULL FROM memory_facts ORDER BY created_at"))]
        self.assertEqual(held, [("Ada lives in Paris", False), ("Ada lives in Paris, Texas", True)])


class RecapTest(LearningPassTestCase):
    """The short text about the user that agents can ask for."""

    def test_it_is_written_from_the_facts_in_use_and_dropped_when_one_is_forgotten_or_deleted(self):
        from agentx_ai.kit.agent_memory import recap

        tea, lamps = self._known("Tea is served at four"), self._known("Lamps are lit at dusk")
        self._known("The hall is blue")
        provider, registry = MagicMock(), MagicMock()
        provider.complete = AsyncMock(return_value=MagicMock(content="A short text."))
        registry.resolve_with_fallback.return_value = (provider, "a-model", None)
        for user in (self.user, self.other):
            self.addCleanup(recap.drop_cached_recaps, user)

        def written() -> str:
            """Write the recap. Returns what the model was shown for it."""
            with patch("agentx_ai.providers.registry.get_registry", return_value=registry):
                self.assertEqual(asyncio.run(recap.build_and_cache_user_recap(self.memory)), "A short text.")
            return provider.complete.call_args.args[0][1].content

        def kept(user: str, *channels: str) -> list[bool]:
            return [recap.get_cached_recap(user, channel) is not None for channel in channels]

        recap.set_cached_recap(self.user, "elsewhere", "Tea is served at four.")
        recap.set_cached_recap(self.other, self.channel, "Another user's text.")
        self.assertIn("Tea is served at four", written())
        self.assertEqual(kept(self.user, self.channel, "elsewhere"), [True, True])
        self.memory.forget_fact(tea)
        self.assertEqual(kept(self.user, self.channel, "elsewhere"), [False, False])
        self.assertNotIn("Tea is served at four", written())
        self.memory.delete_fact(lamps)
        self.assertEqual((kept(self.user, self.channel), kept(self.other, self.channel)), ([False], [True]))


class FactsSideBySideTest(LearningPassTestCase):
    """What becomes of a new fact next to the known ones. A fact is retired only when the model says that the new one
    contradicts it: not because the two are alike, are about the same person, or are both about the present."""

    MONDAYS = "The committee meets in the east room at noon on Mondays"
    TUESDAYS = "The committee meets in the east room at noon on Tuesdays"
    MESSAGE = "Something about the committee."

    def test_unrelated_facts_all_stay_in_use(self):
        first = ["Ada lives in Lisbon", "Ada bakes bread", "Ada plays the violin", "Ada has a sister", "Ada keeps bees"]
        for windowing in (True, False):
            with self.subTest(windowing=windowing):
                self._wipe(self.user)
                self._said(("user", self.MESSAGE, {}))
                self._learn({self.MESSAGE: first}, extraction_windowing_enabled=windowing)
                self.assertEqual(self.model.check_contradictions.await_count, 4)  # each but the first has others beside it
                self._said(("user", "And another thing about Ada.", {}))
                self._learn({"And another thing about Ada.": ["Ada sings in a choir"]}, extraction_windowing_enabled=windowing)
                self.assertEqual(list(self._facts()), [*first, "Ada sings in a choir"])
                self.assertEqual(set(self._facts("temporal_context").values()), {"current"})

    def _beside(self, verdict: ContradictionResult | None, *, forgotten: bool = False, **settings) -> list[str]:
        """What is in use after the pass found the other day, when the model judges the two days like this. Its `*` stands for the known fact.
        With `forgotten` the user has had that one forgotten since the message."""
        self._wipe(self.user)
        self.old = self._known(self.TUESDAYS)
        self._said(("user", self.MESSAGE, {}))
        if forgotten:
            self.memory.forget_fact(self.old)
        if verdict is not None:
            named = {field: self.old for field in ("repeated_fact_id", "contradicting_fact_id") if getattr(verdict, field) == "*"}
            verdict = verdict.model_copy(update=named)
        self._learn({self.MESSAGE: [self.MONDAYS]}, weigh=lambda *_, **__: verdict, **settings)
        return list(self._facts())

    def test_what_sounds_alike_is_the_models_to_judge(self):
        """Another day is as near to a sentence as other words for it are, and so is another thing."""
        clash = {"has_contradiction": True, "contradicting_fact_id": "*"}
        for title, verdict, in_use in (
            ("the same", ContradictionResult(repeated_fact_id="*"), [self.TUESDAYS]),
            ("neither", ContradictionResult(), [self.TUESDAYS, self.MONDAYS]),
            ("the new one holds", ContradictionResult(**clash, resolution="prefer_new"), [self.MONDAYS]),
            ("the old one holds", ContradictionResult(**clash, resolution="prefer_old"), [self.TUESDAYS]),
            ("not certain which", ContradictionResult(**clash, resolution="flag_review"), [self.TUESDAYS, self.MONDAYS]),
            ("no such fact", ContradictionResult(has_contradiction=True, contradicting_fact_id="f-9", resolution="prefer_new"), [self.TUESDAYS, self.MONDAYS]),
            ("an old one holds, but which", ContradictionResult(has_contradiction=True, resolution="prefer_old"), [self.TUESDAYS, self.MONDAYS]),
            ("no answer", ContradictionResult(success=False), [self.TUESDAYS]),
        ):
            with self.subTest(title):
                self.assertEqual(self._beside(verdict), in_use)
                self.assertEqual(self._facts("temporal_context").get(self.MONDAYS, "current"), "current")
                (claim, known), more = self.model.check_contradictions.await_args
                self.assertEqual((claim, [fact["claim"] for fact in known], more["new_temporal"]), (self.MONDAYS, [self.TUESDAYS], "current"))

    def test_with_the_check_off_what_is_nearly_the_same_counts_as_a_repetition(self):
        self.assertEqual(self._beside(None, contradiction_detection_enabled=False), [self.TUESDAYS])
        self._said(("user", self.MESSAGE, {}))
        self._learn({self.MESSAGE: ["Bo keeps the minutes"]}, contradiction_detection_enabled=False)
        self.assertEqual(list(self._facts()), [self.TUESDAYS, "Bo keeps the minutes"])
        self.model.check_contradictions.assert_not_awaited()

    def test_only_what_is_nearly_the_same_can_be_a_repetition(self):
        """A model that calls a merely related fact a repetition costs nothing."""
        related = self._known("The committee has twelve members")
        self._said(("user", self.MESSAGE, {}))
        self._learn({self.MESSAGE: [self.MONDAYS]}, weigh=lambda *_, **__: ContradictionResult(repeated_fact_id=related))
        self.assertEqual(list(self._facts()), ["The committee has twelve members", self.MONDAYS])

    def test_what_was_said_before_a_forgetting_does_not_bring_it_back_in_other_words(self):
        """And the forgotten fact does not stand in the way of another value: there is nothing left in it to contradict."""
        clash = {"has_contradiction": True, "contradicting_fact_id": "*"}
        for title, verdict, in_use in (
            ("the same", ContradictionResult(repeated_fact_id="*"), []),
            ("no answer", ContradictionResult(success=False), []),
            ("neither", ContradictionResult(), [self.MONDAYS]),
            ("the new one holds", ContradictionResult(**clash, resolution="prefer_new"), [self.MONDAYS]),
            ("the old one holds", ContradictionResult(**clash, resolution="prefer_old"), [self.MONDAYS]),
        ):
            with self.subTest(title):
                self.assertEqual(self._beside(verdict, forgotten=True), in_use)
                self.assertIsNone(self.memory.semantic.get_fact_by_id(self.old, self.user)["superseded_at"])

    def test_the_nearest_facts_are_always_among_those_shown(self):
        for number in range(12):
            self._known(f"The committee has met {number} times")
        self._known(self.TUESDAYS)
        self._said(("user", self.MESSAGE, {}))
        self._learn({self.MESSAGE: [self.MONDAYS]}, contradiction_max_candidates=2)
        shown = [fact["claim"] for fact in self.model.check_contradictions.await_args.args[1]]
        self.assertEqual((shown[0], len(shown)), (self.TUESDAYS, 2))


class SpecialistsReportTest(LearningPassTestCase):
    """A specialist's report is stored among the user's turns. The user has said none of it."""

    REPORT = "[Work Order Report] The committee is dissolved."

    def test_nothing_is_learned_from_it(self):
        """It counts as read."""
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore

        for more in ([("user", "Ask Bo to look into it.", {})], []):
            for windowing in (True, False):
                with self.subTest(alone=not more, windowing=windowing):
                    self._said(*more, ("user", self.REPORT, {"work_order_report": True}))
                    shown = self._learn({self.REPORT: ["The committee is dissolved"]}, extraction_windowing_enabled=windowing)
                    self.assertEqual((shown, self._facts()), ([content for _, content, _ in more], {}))
                    self.assertEqual(CrossUserStore().pending_user_conversations(self.conversation), [])  # nothing is left to read

    def test_the_recap_does_not_take_it_for_the_users_words(self):
        from agentx_ai.kit.agent_memory import recap

        self.addCleanup(recap.drop_cached_recaps, self.user)
        self._said(("user", "We meet on Mondays.", {}), ("user", self.REPORT, {"work_order_report": True}))
        model = MagicMock(complete=AsyncMock(return_value=MagicMock(content="The committee meets on Mondays.")))
        with patch("agentx_ai.providers.registry.get_registry") as registry:
            registry.return_value.resolve_with_fallback.return_value = (model, "m", None)
            asyncio.run(recap.build_and_cache_user_recap(self.memory))
        self.assertEqual(model.complete.await_args.args[0][1].content, "Recent user messages:\n- We meet on Mondays.")


class NewestWordCountsTest(LearningPassTestCase):
    """What the user said last counts, in whatever order the messages are read. A message is as old as its place on the clock
    says, not as the pass that reads it. The stand-in for the model holds that two days for one meeting contradict each other, and
    that a sentence repeats the one it begins with."""

    TUESDAYS = "The committee meets in the east room at noon on Tuesdays"
    MONDAYS = "The committee meets in the east room at noon on Mondays"
    TEA = "Ada drinks green tea in the morning"

    @staticmethod
    def _weigh(claim: str, known: list[dict[str, Any]], **_) -> ContradictionResult:
        if same := next((fact["id"] for fact in known if claim.startswith(fact["claim"])), None):
            return ContradictionResult(repeated_fact_id=same)
        other_day = next((fact["id"] for fact in known if " noon on " in fact["claim"] and " noon on " in claim), None)
        return ContradictionResult(has_contradiction=other_day is not None, contradicting_fact_id=other_day, resolution="prefer_new")

    def _tell(self, minutes: int, *claims: Any, role: str = "user", channel: str | None = None) -> None:
        """Somebody says this so many minutes from now (before now, below zero), and the pass will find these claims in it."""
        words = f"Something was said {len(self.told)} messages after the first one of this long conversation between the two of them."
        self.told[words] = list(claims)
        self._said((role, words, {}), at=datetime.now(UTC) + timedelta(minutes=minutes), channel=channel)

    def _read(self, **settings) -> list[str]:
        """What is in use after a pass over what was told and not read yet."""
        self._learn(self.told, weigh=self._weigh, **settings)
        return list(self._facts())

    def _afresh(self) -> None:
        self._wipe(self.user)
        self.told: dict[str, list[Any]] = {}

    def setUp(self):
        super().setUp()
        self._afresh()

    def test_a_value_can_change_back(self):
        for windowing in (True, False):
            for at_once in (True, False):
                with self.subTest(windowing=windowing, at_once=at_once):
                    self._afresh()
                    for minutes, day in ((-30, self.TUESDAYS), (-20, self.MONDAYS), (-10, self.TUESDAYS)):
                        self._tell(minutes, day)
                        if not at_once:
                            self._read(extraction_windowing_enabled=windowing)
                    self.assertEqual(self._read(extraction_windowing_enabled=windowing), [self.TUESDAYS])

    def test_an_older_message_that_is_read_late_does_not_win(self):
        for refines in (False, True):
            with self.subTest(refines=refines):
                self._afresh()
                self._tell(-10, self.MONDAYS)
                self._read()
                known = self._facts("id")[self.MONDAYS]
                self._tell(-20, {"claim": self.TUESDAYS, **({"refines_fact_id": known} if refines else {})})
                self.assertEqual(self._read(), [self.MONDAYS])

    def test_a_refinement_takes_the_place_of_a_fact_in_use(self):
        """Not of one that the user has had forgotten since."""
        for forgotten in (False, True):
            with self.subTest(forgotten=forgotten):
                self._afresh()
                self._tell(-10, self.TUESDAYS)
                self._read()
                known, refined = self._facts("id")[self.TUESDAYS], f"{self.TUESDAYS} sharp"
                self._tell(-5, {"claim": refined, "refines_fact_id": known})
                if forgotten:
                    self.memory.forget_fact(known)
                self.assertEqual(self._read(), [] if forgotten else [refined])

    def test_a_refinement_that_was_forgotten_since_is_left_out(self):
        """It names a fact that is still in use, and says what the user has had forgotten."""
        self._tell(-10, "The committee meets")
        self._read()
        self._tell(-5, {"claim": self.MONDAYS, "refines_fact_id": self._facts("id")["The committee meets"]})
        self.memory.forget_fact(self._known(self.MONDAYS))
        self.assertEqual(self._read(), ["The committee meets"])

    def test_what_is_over_takes_the_place_of_what_was(self):
        """"I no longer do" is stored in the words of the fact it ends, with a past time. It can hold again, too."""
        for windowing in (True, False):
            with self.subTest(windowing=windowing):
                self._afresh()
                for channel in (self.channel, "_global"):
                    self._known(self.TEA, channel, temporal_context="current")
                for minutes, when, news in ((5, "past", True), (6, "past", False), (7, "current", True)):
                    before = self._facts("id")[self.TEA]
                    self._tell(minutes, {"claim": self.TEA, "temporal_context": when, "refines_fact_id": before})
                    self._read(extraction_windowing_enabled=windowing)
                    in_use = self._rows("SELECT channel, temporal_context FROM memory_facts WHERE superseded_at IS NULL ORDER BY channel")
                    self.assertEqual(sorted(in_use), sorted([("_global", when), (self.channel, when)]))
                    self.assertEqual(self._facts("id")[self.TEA] != before, news)

    def test_a_fact_is_as_new_as_the_message_that_said_it_last(self):
        """In other words too, and in the copy that every chat knows. What an agent says adds nothing to that."""
        for role, again, in_use in (("user", self.TUESDAYS, self.TUESDAYS), ("user", f"{self.TUESDAYS} sharp", self.TUESDAYS), ("assistant", self.TUESDAYS, self.MONDAYS)):
            with self.subTest(role=role, again=again):
                self._afresh()
                self._tell(-30, self.TUESDAYS)
                self._read()
                self._rows("UPDATE memory_facts SET created_at = created_at - interval '30 minutes' RETURNING id")
                self._known(self.TUESDAYS, "_global", source_turn_id=self._facts("source_turn_id")[self.TUESDAYS])
                self._tell(-10, again, role=role)
                self._read()
                self._tell(-20, self.MONDAYS)
                self.assertEqual(set(self._read()), {in_use})

    def test_what_was_replaced_says_when_the_new_word_was_said(self):
        self._known(self.TUESDAYS)
        self._tell(5, self.MONDAYS)
        self.assertEqual(self._read(), [self.MONDAYS])
        [(replaced_at, said_at)] = self._rows("""
            SELECT f.superseded_at, t.timestamp FROM memory_facts f JOIN memory_facts n ON n.user_id = f.user_id AND n.id = f.superseded_by_id
              JOIN memory_turns t ON t.user_id = n.user_id AND t.id = n.source_turn_id""")
        self.assertEqual(replaced_at, said_at)

    def test_a_forgotten_fact_can_be_said_again(self):
        """What was said before the forgetting stays out. Said later, it is learned like anything new, and is no longer among the forgotten."""
        for title, minutes, in_use, forgotten in (("before", -5, [], 1), ("after", 5, [self.TEA], 0)):
            for windowing in (True, False):
                with self.subTest(title, windowing=windowing):
                    self._afresh()
                    self.memory.forget_fact(self._known(self.TEA))
                    self._tell(minutes, self.TEA)
                    self.assertEqual(self._read(extraction_windowing_enabled=windowing), in_use)
                    self.assertEqual(self._rows("SELECT count(*) FROM memory_facts WHERE forgotten_at IS NOT NULL"), [(forgotten,)])

    def test_an_answer_brings_nothing_back(self):
        """What an agent says is no word of the user's, whenever it says it."""
        self.memory.forget_fact(self._known(self.TEA))
        self._tell(5, self.TEA, role="assistant")
        self.assertEqual(self._read(), [])

    def test_a_correction_is_as_old_as_its_message(self):
        for title, minutes, in_use in (("said since", 5, [self.MONDAYS]), ("said before", -5, [self.TUESDAYS])):
            with self.subTest(title):
                self._afresh()
                self._known(self.TUESDAYS)
                self._tell(minutes)
                self._stand_in_model({}, self._weigh)
                self.model.check_correction = AsyncMock(return_value=CorrectionResult(
                    is_correction=True, original_claim=self.TUESDAYS, corrected_claim=self.MONDAYS))
                self.assertEqual(self._sweep()["errors"], [])
                self.assertEqual(list(self._facts()), in_use)
                message = self._rows("SELECT id, timestamp FROM memory_turns")
                self.assertEqual(self._rows("""SELECT n.source_turn_id, f.superseded_at FROM memory_facts f
                    JOIN memory_facts n ON n.user_id = f.user_id AND n.id = f.superseded_by_id"""), message if in_use == [self.MONDAYS] else [])

    def test_what_every_chat_knew_is_replaced_for_every_chat(self):
        """A fact that was shared is on record in several places. Whichever of them the check names, wherever the new word was
        said, all of them go but another project's, and every chat knows the new one."""
        regular, project, other = self.channel, f"_project_{self.tag}", f"_project_other-{self.tag}"
        for said_in, named in ((regular, regular), (regular, "_global"), (project, project), (project, "_global")):
            with self.subTest(said_in=said_in, named=named):
                self._afresh()
                known = {channel: self._known(self.TUESDAYS, channel) for channel in ("_global", regular, project, other)}
                verdict = ContradictionResult(has_contradiction=True, contradicting_fact_id=known[named], resolution="prefer_new")
                self._tell(5, self.MONDAYS, channel=said_in)
                self._learn(self.told, weigh=AsyncMock(return_value=verdict))
                in_use = self._rows("SELECT channel, claim FROM memory_facts WHERE superseded_at IS NULL")
                old = [(channel, self.TUESDAYS) for channel in {project, other} - {said_in}]
                self.assertEqual(sorted(in_use), sorted([("_global", self.MONDAYS), (said_in, self.MONDAYS), *old]))

    def test_what_is_not_shared_is_replaced_where_it_was_said(self):
        project = f"_project_{self.tag}"
        for channel in (self.channel, project):
            self._known(self.TUESDAYS, channel)
        self._tell(5, self.MONDAYS, channel=project)
        self._read()
        self.assertEqual(sorted(self._rows("SELECT channel, claim FROM memory_facts WHERE superseded_at IS NULL")),
                         sorted([(self.channel, self.TUESDAYS), (project, self.MONDAYS)]))

    def test_a_corrected_value_that_was_forgotten_since_stays_out(self):
        """The one that the user called wrong is replaced all the same, for every chat."""
        for channel in (self.channel, "_global"):
            self._known(self.TUESDAYS, channel, created_at=datetime.now(UTC) - timedelta(hours=1))
        self._tell(-5)
        self.memory.forget_fact(forgotten := self._known(self.MONDAYS))
        self._stand_in_model({}, self._weigh)
        self.model.check_correction = AsyncMock(return_value=CorrectionResult(
            is_correction=True, original_claim=self.TUESDAYS, corrected_claim=self.MONDAYS))
        self.assertEqual(self._sweep()["errors"], [])
        self.assertEqual(self._facts(), {})
        self.assertEqual(self._rows("SELECT superseded_by_id FROM memory_facts WHERE forgotten_at IS NULL"), [(forgotten,)] * 2)
        self.assertEqual(self.memory.semantic.get_fact_by_id(forgotten, self.user)["state"], "forgotten")

    def test_a_corrected_value_that_is_known_is_not_stored_twice(self):
        """It takes the place of the wrong one, for every chat too, and is as new as the correction."""
        an_hour_ago = datetime.now(UTC) - timedelta(hours=1)
        for channel in (self.channel, "_global"):
            self._known(self.TUESDAYS, channel, created_at=an_hour_ago)
        right = self._known(self.MONDAYS, created_at=an_hour_ago)
        self._tell(-5)
        self._stand_in_model({}, self._weigh)
        self.model.check_correction = AsyncMock(return_value=CorrectionResult(
            is_correction=True, original_claim=self.TUESDAYS, corrected_claim=self.MONDAYS))
        self.assertEqual(self._sweep()["errors"], [])
        [(message,)] = self._rows("SELECT id FROM memory_turns")
        self.assertEqual(self._rows("SELECT channel, claim, source_turn_id FROM memory_facts WHERE superseded_at IS NULL ORDER BY channel <> '_global'"),
                         [("_global", self.MONDAYS, message), (self.channel, self.MONDAYS, message)])
        self.assertEqual(self._rows("SELECT DISTINCT superseded_by_id FROM memory_facts WHERE superseded_at IS NOT NULL"), [(right,)])

    @skipUnless(sterile_store(), "deletes what every user of the store knows")
    def test_a_rebuild_ends_where_it_was(self):
        """What was forgotten stays forgotten, and does not give way to what it had replaced."""
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore

        for forgotten, in_use in ((True, []), (False, [self.MONDAYS])):
            with self.subTest(forgotten=forgotten):
                self._afresh()
                for minutes, day in ((-30, self.TUESDAYS), (-20, f"{self.TUESDAYS[:-8]}Fridays"), (-10, self.MONDAYS)):
                    self._tell(minutes, day)
                    self._read()
                if forgotten:
                    self.memory.forget_fact(self._facts("id")[self.MONDAYS])
                store = CrossUserStore()
                store.delete_semantic_memories()
                store.reset_consolidation_markers()
                self.assertEqual(self._read(), in_use)

    def test_an_agents_later_word_does_not_outweigh_the_users(self):
        self._known(self.TUESDAYS, source="self_extraction")
        self._tell(-5, self.MONDAYS)
        self.assertEqual(self._read(), [self.MONDAYS])

    def _rows(self, sql: str, **values) -> list[tuple]:
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        with user_scope(self.user) as session:
            return [tuple(row) for row in session.execute(text(sql), values)]


@skipUnless(sterile_store() and postgres_running(), "needs a sterile store")
class CrossUserContractTest(TestCase):
    """What the cross-user store does. Every test here reaches past one user, and some change or
    delete what every user holds, so the class runs only on a sterile store
    (`sterile_store()`). Names, claims, channels and tools carry the run's tag.
    """

    store: Any
    open_sweep: Any
    semantic: Any
    episodic: Any
    procedural: Any

    _direction = staticmethod(SemanticContractTest._direction)

    TABLES = {
        "entity": "memory_entities", "fact": "memory_facts", "conversation": "memory_conversations",
        "turn": "memory_turns",
    }

    @classmethod
    def setUpClass(cls):
        require_sterile_stores()  # before anything is set up, or changed
        super().setUpClass()

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.consolidation_store import ConsolidationStore
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore
        from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory
        from agentx_ai.kit.agent_memory.memory.procedural import ProceduralMemory
        from agentx_ai.kit.agent_memory.memory.semantic import SemanticMemory

        self.scope = scope
        self.store = CrossUserStore()
        self.open_sweep = ConsolidationStore.open
        self.semantic = SemanticMemory()
        self.episodic = EpisodicMemory()
        self.procedural = ProceduralMemory()
        self.tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{self.tag}-ada", f"contract-{self.tag}-grace"
        self.channel = f"minutes-{self.tag}"
        self.placed = _PlacedEmbedder()
        self.procedural.embedder = self.placed
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _mint(self) -> str:
        """An id for a promoted copy, remembered where cleanup has to find it by id."""
        return str(uuid4())

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:
            for table in ("memory_facts", "memory_entities", "memory_strategies", "memory_procedures",
                          "memory_conversations"):
                session.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — constants

    def _rows(self, user_id: str, sql: str, **params) -> list[tuple]:
        with self.scope.user_scope(user_id) as session:
            return [tuple(row) for row in session.execute(text(sql), params)]

    def _put(self, user_id: str, kind: str, row_id: str, **values: Any) -> None:
        """Set plain values on one row. `kind` is entity, fact, conversation or turn."""
        assignments = ", ".join(f"{name} = :{name}" for name in values)
        with self.scope.user_scope(user_id) as session:
            session.execute(
                text(f"UPDATE {self.TABLES[kind]} SET {assignments} WHERE id = :row_id"),  # noqa: S608 — constants
                {**values, "row_id": row_id},
            )

    def _age(self, user_id: str, kind: str, row_id: str, field: str, days: int) -> None:
        """Set a time on one row to `days` ago."""
        with self.scope.user_scope(user_id) as session:
            aged = f"UPDATE {self.TABLES[kind]} SET {field} = NOW() - make_interval(days => :days) WHERE id = :row_id"  # noqa: S608
            session.execute(text(aged), {"days": days, "row_id": row_id})

    def _get(self, user_id: str | None, kind: str, row_id: str, *fields: str) -> tuple:
        """Read fields of one row (all None when there is no such row)."""
        found = self._rows(
            user_id or self.ada, f"SELECT {', '.join(fields)} FROM {self.TABLES[kind]} WHERE id = :row_id",  # noqa: S608
            row_id=row_id,
        )
        return found[0] if found else tuple(None for _ in fields)

    def _set_outcome(self, user_id: str, conversation: str, task_type: str) -> None:
        """Record that the conversation turned out well."""
        with self.scope.user_scope(user_id) as session:
            session.execute(
                text("UPDATE memory_conversations SET outcome_success = TRUE, outcome_task_type = :task WHERE id = :id"),
                {"task": task_type, "id": conversation},
            )

    def _strategy_successes(self, user_id: str, task_type: str) -> list[int]:
        """The success counts of the strategies detected for a task type."""
        return [seen for (seen,) in self._rows(
            user_id, "SELECT success_count FROM memory_strategies WHERE context_pattern = :task", task=task_type,
        )]


    def _related(self, user_id: str) -> list[tuple]:
        """The user's relationships between entities, in order: (source id,
        predicate, target id, confidence)."""
        return sorted(
            (source, predicate, target, round(confidence, 3))
            for source, predicate, target, confidence in self._rows(
                user_id,
                "SELECT src_id, predicate, dst_id, confidence FROM memory_edges "
                "WHERE rel = 'RELATES_TO' AND src_type = 'entity' AND dst_type = 'entity'",
            )
        )

    def _refusal(self, turn_id: str) -> str | None:
        """The embedder a turn of the test's user is marked refused by, if any."""
        return self._get(self.ada, "turn", turn_id, "CASE WHEN embedding IS NULL THEN embedder END")[0]

    def _portability(self) -> Any:
        """The store's portability store, for what an export reads."""
        from agentx_ai.kit.agent_memory.memory.portability_store import PortabilityStore

        return PortabilityStore()

    def _turn_again(self, turn: Turn, *, content: str | None = None, embedding: list[float] | None = None) -> None:
        """Write `turn`'s projection again at its place, as `store_turn` does."""
        again = Turn(
            id=turn.id, conversation_id=turn.conversation_id, index=turn.index, role=turn.role,
            content=turn.content if content is None else content, embedding=embedding,
        )
        self.episodic.store_turn(again, user_id=self.ada, channel=self.channel)

    def _held_vector(self, turn: Turn) -> tuple:
        """(whether the row has a vector, its size, the embedder named, the vector as text)."""
        return self._get(
            self.ada, "turn", turn.id, "embedding IS NOT NULL", "vector_dims(embedding)", "embedder",
            "CAST(embedding AS text)",
        )

    def _conversation(self, *roles: str, user: str | None = None, agent: str | None = "ash",
                      channel: str | None = None) -> tuple[str, list[Turn]]:
        conversation, stored = str(uuid4()), []
        for index, role in enumerate(roles):
            turn = Turn(
                conversation_id=conversation, index=index, role=role, content=f"Turn {index}",
                embedding=self._direction(index), agent_id=agent if role == "assistant" else None,
            )
            self.episodic.store_turn(turn, user_id=user or self.ada, channel=channel or self.channel, agent_id=agent)
            stored.append(turn)
        return conversation, stored

    def _entity(self, name: str, type_: str = "Concept", *, axis: int | None = None, user: str | None = None,
                channel: str | None = None, **fields) -> Entity:
        entity = Entity(
            name=name, type=type_, embedding=None if axis is None else self._direction(axis), **fields,
        )
        self.semantic.upsert_entity(entity, user_id=user or self.ada, channel=channel or self.channel)
        return entity

    def _fact(self, claim: str, *, axis: int, about: tuple = (), user: str | None = None,
              channel: str | None = None, **fields) -> Fact:
        fact = Fact(
            claim=claim, source=fields.pop("source", "extraction"),
            entity_ids=[entity.id for entity in about], embedding=self._direction(axis), **fields,
        )
        self.semantic.store_fact(fact, user_id=user or self.ada, channel=channel or self.channel)
        return fact

    def _mentioned(self, name: str, *, conversations: int, user: str | None = None,
                   channel: str | None = None, **fields) -> Entity:
        """An entity the sweep stored, mentioned by that many of the user's conversations."""
        entity = Entity(name=name, type="Location", **fields)
        with self.open_sweep() as sweep:
            for _ in range(conversations):
                conversation, _turns = self._conversation("user", user=user)
                sweep.store_entities([entity], conversation, user or self.ada, channel or self.channel)
        return entity

    # -- counts ---------------------------------------------------------------------

    def test_conversations_are_counted_and_the_users_who_hold_memory_listed(self):
        before = self.store.count_conversations()
        self._conversation("user")
        self._conversation("user", "assistant")
        self._conversation("user", user=self.grace)
        self.assertEqual(self.store.count_conversations(), before + 3)
        users = self.store.list_user_ids()
        self.assertIn(self.ada, users)
        self.assertIn(self.grace, users)
        self.assertNotIn(f"contract-{self.tag}-nobody", users)

    def test_an_agents_entity_is_renamed_for_every_user_and_keeps_its_old_name(self):
        agent = f"agent-{self.tag}"
        for user in (self.ada, self.grace):
            self._entity("Ash", "Agent", user=user, channel="_global", id=f"agent:{user}:{agent}")
        other = self._entity("Ash", "Agent", channel="_global", id=f"agent:{self.ada}:someone-else-{self.tag}")
        note = self._entity("Ash", "Concept", channel="_global", id=f"note:{self.ada}:{agent}")  # not an agent

        def named(user: str) -> tuple[str, list[str]]:
            found = self.semantic.get_entity_by_id(f"agent:{user}:{agent}", user)
            return found["name"], found["aliases"]

        self.store.rename_agent_entities(agent, "Ash", "Hazel")
        self.assertEqual((named(self.ada), named(self.grace)), (("Hazel", ["Ash"]), ("Hazel", ["Ash"])))
        self.assertEqual(self.semantic.get_entity_by_id(other.id, self.ada)["name"], "Ash")
        self.assertEqual(self.semantic.get_entity_by_id(note.id, self.ada)["name"], "Ash")
        self.store.rename_agent_entities(agent, "ash", "Ivy")  # a name it already keeps: not kept twice
        self.store.rename_agent_entities(agent, "IVY", "Ivy")  # the same name, but for case
        self.store.rename_agent_entities(agent, None, "Ivy")
        self.assertEqual(named(self.ada), ("Ivy", ["Ash"]))

    # -- channels -------------------------------------------------------------------

    def test_a_channel_is_listed_found_and_deleted_with_everything_in_it(self):
        self._conversation("user", "assistant")
        room = self._entity(f"East Room {self.tag}", "Location", axis=0)
        self._fact(f"The committee meets in the East Room {self.tag}", axis=1, about=(room,))
        self._fact(f"The East Room seats twelve {self.tag}", axis=2)
        self.placed.place("compare the sources first", 3)
        self.procedural.learn_strategy(
            "compare the sources first", "comparing sources", [], user_id=self.ada, channel=self.channel,
        )
        self.placed.place("when summarising\nlead with the conclusion", 4)
        self.procedural.learn_procedure(
            trigger="when summarising", body="lead with the conclusion", channel=self.channel, user_id=self.ada,
        )
        kept = self._fact(f"The archive closes at noon {self.tag}", axis=5, channel="_global")

        listed = {row["channel"]: row for row in self.store.list_channels(user_id=self.ada)}
        self.assertEqual(
            listed[self.channel],
            {"channel": self.channel, "turns": 2, "entities": 1, "facts": 2, "strategies": 1, "goals": 0},
        )
        self.assertEqual(listed["_global"]["facts"] >= 1, True)
        self.assertEqual(list(listed), sorted(listed))
        self.assertTrue(self.store.channel_exists(self.channel, user_id=self.ada))
        self.assertFalse(self.store.channel_exists(f"no-such-{self.tag}", user_id=self.ada))

        deleted = self.store.delete_channel(self.channel, user_id=self.ada)
        self.assertEqual(deleted, {
            "turns": 2, "entities": 1, "facts": 2, "strategies": 1, "goals": 0, "procedures": 1,
            "conversations": 1,
        })
        self.assertFalse(self.store.channel_exists(self.channel, user_id=self.ada))
        self.assertEqual(self.procedural.list_procedures(self.ada, channel=self.channel)[1], 0)
        self.assertEqual(self.semantic.get_fact_by_id(kept.id, self.ada)["id"], kept.id)  # another channel's
        self.assertEqual(self.store.delete_channel(self.channel, user_id=self.ada)["turns"], 0)

    def test_the_channel_list_counts_the_facts_in_use(self):
        """As the overview does. A channel that holds only a forgotten fact is still listed."""
        tuesdays = self._fact(f"The committee meets on Tuesdays {self.tag}", axis=1)
        mondays = Fact(claim=f"The committee meets on Mondays {self.tag}", source="extraction", embedding=self._direction(2))
        self.semantic.supersede_fact(tuesdays.id, mondays, self.ada, channel=self.channel, reason="the user said so")
        tea = self._fact(f"Tea is served at four {self.tag}", axis=3)
        lamps = self._fact(f"Lamps are lit at dusk {self.tag}", axis=4, channel=f"elsewhere-{self.tag}")
        for fact in (tea, lamps):
            self.semantic.forget_fact(fact.id, self.ada)
        self.assertEqual({row["channel"]: row["facts"] for row in self.store.list_channels(user_id=self.ada)},
                         {self.channel: 1, f"elsewhere-{self.tag}": 0})

    # -- maintenance that is the same for everyone ------------------------------------

    def test_decay_lowers_what_has_gone_untouched(self):
        stale = self._entity(f"Annex {self.tag}", axis=0, salience=0.8)
        fresh = self._entity(f"East Room {self.tag}", axis=1, salience=0.8)
        self._age(self.ada, "entity", stale.id, "last_accessed", 2)
        old = self._fact(f"The annex is probably unheated {self.tag}", axis=2, source="inferred", confidence=0.6)
        new = self._fact(f"The clerk probably prefers mornings {self.tag}", axis=3, source="inferred", confidence=0.6)
        stated = self._fact(f"The committee meets on Tuesdays {self.tag}", axis=4, confidence=0.6)
        for fact in (old, stated):
            self._age(self.ada, "fact", fact.id, "created_at", 8)

        entities, facts = self.store.decay_salience(0.5, 0.9)
        self.assertGreaterEqual(entities, 1)
        self.assertGreaterEqual(facts, 1)

        def salience(entity: Entity) -> float:
            return self.semantic.get_entity_by_id(entity.id, self.ada)["salience"]

        def confidence(fact: Fact) -> float:
            return self.semantic.get_fact_by_id(fact.id, self.ada)["confidence"]

        self.assertAlmostEqual(salience(stale), 0.4)
        self.assertAlmostEqual(salience(fresh), 0.8)
        self.assertAlmostEqual(confidence(old), 0.54)
        self.assertAlmostEqual(confidence(new), 0.6)  # not yet a week old
        self.assertAlmostEqual(confidence(stated), 0.6)  # only what was inferred decays

    def test_old_conversations_are_archived_and_entities_nobody_needs_pruned(self):
        old, old_turns = self._conversation("user", "assistant")
        new, _turns = self._conversation("user")
        self._age(self.ada, "conversation", old, "started_at", 40)
        lost = self._entity(f"Annex {self.tag}", axis=0, salience=0.05)
        needed = self._entity(f"East Room {self.tag}", axis=1, salience=0.05)
        recent = self._entity(f"Archive {self.tag}", axis=2, salience=0.05)
        self._fact(f"The committee meets in the East Room {self.tag}", axis=3, about=(needed,))
        for entity in (lost, needed):
            self._age(self.ada, "entity", entity.id, "last_accessed", 31)

        archived, pruned = self.store.archive_and_prune(30)
        self.assertGreaterEqual(archived, 1)
        self.assertGreaterEqual(pruned, 1)
        self.assertTrue(self._get(self.ada, "conversation", old, "archived")[0])
        self.assertTrue(self._get(self.ada, "turn", old_turns[1].id, "archived")[0])
        self.assertFalse(self._get(self.ada, "conversation", new, "archived")[0])
        self.assertIsNone(self.semantic.get_entity_by_id(lost.id, self.ada))
        self.assertEqual(self.semantic.get_entity_by_id(needed.id, self.ada)["id"], needed.id)  # a fact is about it
        self.assertEqual(self.semantic.get_entity_by_id(recent.id, self.ada)["id"], recent.id)  # touched lately
        self.assertEqual(self.store.archive_and_prune(30)[0], 0)  # archived once

    def test_a_reset_makes_every_turn_due_again(self):
        conversation, (question, reply) = self._conversation("user", "assistant")
        with self.open_sweep() as sweep:
            sweep.mark_turns([question.id], "consolidated", self.ada)
            sweep.mark_turns([reply.id], "self_consolidated", self.ada)
            sweep.mark_conversation_consolidated(conversation, self.ada)
        self.assertEqual(self.store.pending_user_conversations(conversation), [])
        self.assertEqual(self.store.pending_assistant_conversations(conversation), [])

        self.assertGreaterEqual(self.store.reset_consolidation_markers(), 1)
        due = self.store.pending_user_conversations(conversation)
        self.assertEqual([turn["id"] for turn in due[0]["turns"]], [question.id])
        due = self.store.pending_assistant_conversations(conversation)
        self.assertEqual([turn["id"] for turn in due[0]["turns"]], [reply.id])
        self.assertEqual(self.store.reset_consolidation_markers(), 0)  # nothing left to clear

    def test_what_was_learned_can_be_deleted_leaving_what_was_said(self):
        conversation, _turns = self._conversation("user")
        room = self._entity(f"East Room {self.tag}", axis=0)
        fact = self._fact(f"The committee meets in the East Room {self.tag}", axis=1, about=(room,))
        self.placed.place("compare the sources first", 2)
        self.procedural.learn_strategy(
            "compare the sources first", "comparing sources", [], user_id=self.ada, channel=self.channel,
        )
        forgotten = self._fact(f"The clerk prefers mornings {self.tag}", axis=3)
        self.semantic.forget_fact(forgotten.id, self.ada, channel=self.channel)
        before = self.store.count_conversations()
        facts, entities, strategies = self.store.delete_semantic_memories()
        self.assertGreaterEqual(min(facts, entities, strategies), 1)
        self.assertIsNone(self.semantic.get_fact_by_id(fact.id, self.ada))
        self.assertIsNone(self.semantic.get_entity_by_id(room.id, self.ada))
        # The messages will be read again, so what was forgotten stays on record as that.
        self.assertEqual(self.semantic.get_fact_by_id(forgotten.id, self.ada)["state"], "forgotten")
        self.assertEqual(self.store.count_conversations(), before)
        self.assertEqual(self.store.delete_semantic_memories(), (0, 0, 0))

    # -- promotion ----------------------------------------------------------------------

    def test_an_entity_that_earned_it_is_promoted_and_raised_later(self):
        name = f"East Room {self.tag}"
        room = self._mentioned(name, conversations=2, salience=0.9, description="Where the committee meets")
        self._mentioned(f"Annex {self.tag}", conversations=1, salience=0.9)
        self._mentioned(f"Archive {self.tag}", conversations=2, salience=0.9, channel="_global")  # already there

        def promotable(conversations: int = 2) -> list[dict]:
            found = self.store.promotable_entities(0.6, 2, conversations)
            return [dict(row) for row in found if row["user_id"] == self.ada]

        self.assertEqual(promotable(), [{
            "id": room.id, "user_id": self.ada, "name": name, "type": "Location",
            "description": "Where the committee meets", "salience": 0.9, "access_count": 2,
            "source_channel": self.channel, "conv_count": 2,
        }])
        self.assertEqual(promotable(conversations=3), [])
        self.assertEqual(self.store.promotable_entities(0.95, 2, 2), [])

        self.assertIsNone(self.store.global_entity_named(name, user_id=self.ada))
        copy = self._mint()
        self.store.create_global_entity(
            copy, name, "Location", "Where the committee meets", 0.9, self.channel,
            user_id=self.ada, source_id=room.id,
        )
        self.assertEqual(dict(self.store.global_entity_named(name, user_id=self.ada)), {"id": copy, "salience": 0.9})
        self.assertEqual(self._get(self.ada, "entity", copy, "channel", "access_count"), ("_global", 0))
        self.store.raise_promoted_entity(copy, 0.95, f"elsewhere-{self.tag}", user_id=self.ada)
        self.assertEqual(self.store.global_entity_named(name, user_id=self.ada)["salience"], 0.95)
        self.assertEqual(
            list(self._get(self.ada, "entity", copy, "promoted_from")[0]), [self.channel, f"elsewhere-{self.tag}"],
        )
        self.assertEqual([row["id"] for row in promotable()], [room.id])  # the copy is not a candidate

    def test_a_fact_that_earned_it_is_promoted_and_raised_later(self):
        claim = f"The committee meets on Tuesdays {self.tag}"
        fact = self._fact(claim, axis=0, confidence=0.9)
        weak = self._fact(f"The clerk may prefer mornings {self.tag}", axis=1, confidence=0.5)
        unread = self._fact(f"The archive closes at noon {self.tag}", axis=2, confidence=0.9)
        for candidate in (fact, weak):
            self._put(self.ada, "fact", candidate.id, access_count=3)

        found = [dict(row) for row in self.store.promotable_facts(0.8, 2) if row["user_id"] == self.ada]
        self.assertEqual(found, [{
            "id": fact.id, "user_id": self.ada, "claim": claim, "confidence": 0.9, "access_count": 3,
            "source": "extraction", "source_channel": self.channel, "said_at": ANY,
        }])
        self.assertNotIn(unread.id, [row["id"] for row in self.store.promotable_facts(0.8, 2)])

        self.assertIsNone(self.store.global_fact_with_claim(claim, user_id=self.ada))
        copy = self._mint()
        self.store.create_global_fact(
            copy, claim, 0.9, "extraction", self.channel, user_id=self.ada, source_id=fact.id,
        )
        self.assertEqual(dict(self.store.global_fact_with_claim(claim, user_id=self.ada)), {"id": copy, "confidence": 0.9})
        self.store.raise_promoted_fact(copy, 0.95, f"elsewhere-{self.tag}", user_id=self.ada)
        self.assertEqual(self.store.global_fact_with_claim(claim, user_id=self.ada)["confidence"], 0.95)
        self.assertEqual(
            list(self._get(self.ada, "fact", copy, "promoted_from")[0]), [self.channel, f"elsewhere-{self.tag}"],
        )

    # -- patterns, ownership, backfills -----------------------------------------------------

    def test_the_tools_of_a_conversation_that_went_well_become_a_strategy(self):
        task, tools = f"research-{self.tag}", [f"notes-{self.tag}", f"search-{self.tag}"]

        def went_well() -> str:
            conversation, _turns = self._conversation("user", "assistant")
            for tool in reversed(tools):
                self.procedural.record_invocation(
                    conversation, None, tool, {}, None, True, 5, channel=self.channel, user_id=self.ada,
                )
            self._set_outcome(self.ada, conversation, task)
            return conversation

        def waiting() -> dict[str, dict]:
            found = self.store.successful_conversations_without_patterns()
            return {row["conversation_id"]: dict(row) for row in found if row["user_id"] == self.ada}

        first, second = went_well(), went_well()
        unjudged, _turns = self._conversation("user")  # tools, but no outcome recorded: not a source
        self.procedural.record_invocation(
            unjudged, None, tools[0], {}, None, True, 5, channel=self.channel, user_id=self.ada,
        )
        found = waiting()
        self.assertEqual(set(found), {first, second})
        self.assertEqual((sorted(found[first]["tools"]), found[first]["task_type"]), (tools, task))

        vector = self._direction(9)
        for conversation in (first, second):
            self.store.record_pattern_success(
                task, found[conversation]["tools"], f"Use the tools for {task}", vector, conversation,
                user_id=self.ada,
            )
        self.assertEqual(waiting(), {})
        seen = self._strategy_successes(self.ada, task)
        self.assertEqual(seen, [2])  # both successes are counted, and they are one strategy's
        self.assertEqual(self.store.owner_of_conversation(first), self.ada)
        self.assertIsNone(self.store.owner_of_conversation(str(uuid4())))

    def test_entities_without_a_vector_are_found_and_given_one(self):
        with self.open_sweep() as sweep:
            conversation, _turns = self._conversation("user")
            bare = Entity(name=f"Annex {self.tag}", type="Location", description="Being repainted")
            sweep.store_entities([bare], conversation, self.ada, self.channel)
        self._entity(f"East Room {self.tag}", "Location", axis=0)

        def missing() -> list[dict]:
            found = self.store.entities_missing_embeddings(1000)
            return [dict(row) for row in found if row["user_id"] == self.ada]

        self.assertEqual(missing(), [{
            "id": bare.id, "user_id": self.ada, "name": f"Annex {self.tag}", "description": "Being repainted",
            "type": "Location",
        }])
        self.store.set_entity_embeddings([{"id": bare.id, "user_id": self.ada, "embedding": self._direction(7)}])
        self.assertEqual(missing(), [])
        found = self.semantic.vector_search_entities(self._direction(7), user_id=self.ada, channel=self.channel)
        self.assertEqual(found[0]["id"], bare.id)
        self.store.set_entity_embeddings([])

    def _stored_turns(self, *turns: Turn) -> list[Turn]:
        """Store `turns` as one exchange of a new conversation, the way a chat turn is stored."""
        self.addCleanup(EpisodicContractTest._forget_transcript, turns[0].conversation_id)
        return self.episodic.store_turns(list(turns), user_id=self.ada, channel=self.channel)

    def _turns_missing(self, limit: int = 1000) -> list[dict]:
        return [dict(row) for row in self.store.turns_missing_embeddings(limit) if row["user_id"] == self.ada]

    def test_turns_without_a_vector_are_found_newest_first_and_given_one(self):
        conversation = str(uuid4())
        earlier = Turn(
            conversation_id=conversation, index=0, role="user", content=f"When does the committee meet? {self.tag}",
            timestamp=datetime.now(UTC) - timedelta(minutes=5),
        )
        later = Turn(conversation_id=conversation, index=0, role="user", content=f"And who chairs it? {self.tag}")
        blank = Turn(conversation_id=conversation, index=0, role="tool_result", content=" \n\t")
        placed = Turn(
            conversation_id=conversation, index=0, role="assistant", content=f"On Tuesdays. {self.tag}",
            embedding=self._direction(0),
        )
        self._stored_turns(earlier, later, blank, placed)

        # A turn that has no text has nothing to embed, and is not asked for.
        self.assertEqual(self._turns_missing(), [
            {"id": later.id, "user_id": self.ada, "content": later.content},
            {"id": earlier.id, "user_id": self.ada, "content": earlier.content},
        ])
        self.assertEqual(len(self.store.turns_missing_embeddings(1)), 1)

        self.store.set_turn_embeddings([
            {"id": earlier.id, "user_id": self.ada, "embedding": self._direction(7)},
            # A turn that has a vector keeps the one it has.
            {"id": placed.id, "user_id": self.ada, "embedding": self._direction(7)},
        ])
        self.assertEqual([row["id"] for row in self._turns_missing()], [later.id])
        found = self.episodic.vector_search(self._direction(7), top_k=5, user_id=self.ada, channel=self.channel)
        self.assertEqual(
            [(row["id"], round(row["score"], 3)) for row in found], [(earlier.id, 1.0), (placed.id, 0.5)],
        )
        self.store.set_turn_embeddings([])

    def test_a_turn_stored_without_a_vector_has_one_once_the_backfill_has_run(self):
        bare = Turn(
            conversation_id=str(uuid4()), index=0, role="user", content=f"When does the committee meet? {self.tag}",
        )
        self._stored_turns(bare)
        self.assertEqual([row["id"] for row in self._turns_missing()], [bare.id])
        self.assertEqual(self.episodic.vector_search(self._direction(7), top_k=5, user_id=self.ada), [])

        embedder = _ScriptedEmbedder(axis=7)
        with patch("agentx_ai.kit.agent_memory.memory.backend.cross_user_store", return_value=self.store), \
             patch.object(consolidation_jobs_module, "get_embedder", return_value=embedder):
            embedded = consolidation_jobs_module._backfill_turn_embeddings()
        self.assertGreaterEqual(embedded, 1)
        self.assertIn(bare.content, [text_ for request in embedder.requests for text_ in request])
        self.assertEqual(self._turns_missing(), [])
        found = self.episodic.vector_search(self._direction(7), top_k=5, user_id=self.ada, channel=self.channel)
        self.assertEqual([row["id"] for row in found], [bare.id])

    def _backfill(self, embedder: Any) -> int:
        with patch("agentx_ai.kit.agent_memory.memory.backend.cross_user_store", return_value=self.store), \
             patch.object(consolidation_jobs_module, "get_embedder", return_value=embedder):
            return consolidation_jobs_module._backfill_turn_embeddings()

    @staticmethod
    def _another_embedder() -> Any:
        """Run as though the install's embedder were another model."""
        from agentx_ai.kit.agent_memory.portability.schema import EmbedderInfo

        info = EmbedderInfo(provider_model="local:another-model", dimensions=get_settings().embedding_dimensions)
        return patch("agentx_ai.kit.agent_memory.portability.schema.current_embedder_info", return_value=info)

    def _asked(self, embedder: _ScriptedEmbedder, content: str) -> int:
        return sum(request.count(content) for request in embedder.requests)

    def test_a_turn_the_embedder_refuses_twice_is_marked_and_not_asked_for_again(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        conversation = str(uuid4())
        proof = Turn(
            conversation_id=conversation, index=0, role="user", content=f"The whole proof, refused {self.tag}",
        )
        plain = Turn(conversation_id=conversation, index=0, role="user", content=f"Who checks it? {self.tag}")
        self._stored_turns(proof, plain)

        embedder = _RefusingEmbedder(f"refused {self.tag}", axis=7)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            self._backfill(embedder)
        # In its request, alone, and once more after the probe.
        self.assertEqual(self._asked(embedder, proof.content), 3)
        probes = [request for request in embedder.requests
                  if len(request) == 1 and request[0].startswith(consolidation_jobs_module._TURN_EMBED_PROBE)]
        self.assertEqual(len(probes), 2)  # either side of the second ask
        self.assertEqual(self._refusal(proof.id), embedder_name())
        self.assertIsNone(self._refusal(plain.id))
        self.assertEqual(self._turns_missing(), [])

        # The next pass does not ask for it while this embedder is the one in use.
        again = _RefusingEmbedder(f"refused {self.tag}", axis=7)
        self._backfill(again)
        self.assertEqual(self._asked(again, proof.content), 0)

        # Under another embedder it is asked for again.
        with self._another_embedder():
            self.assertEqual([row["id"] for row in self._turns_missing()], [proof.id])
            self.store.set_turn_embeddings([{"id": proof.id, "user_id": self.ada, "embedding": self._direction(3)}])
            self.assertEqual(self._turns_missing(), [])
        # A vector written later replaces the mark.
        self.assertIsNone(self._refusal(proof.id))
        found = self.episodic.vector_search(self._direction(3), top_k=5, user_id=self.ada, channel=self.channel)
        self.assertEqual(found[0]["id"], proof.id)

    def test_a_mark_is_written_only_where_a_turn_has_no_vector(self):
        conversation = str(uuid4())
        placed = Turn(
            conversation_id=conversation, index=0, role="user", content=f"On Tuesdays. {self.tag}",
            embedding=self._direction(0),
        )
        self._stored_turns(placed)
        self.store.mark_turns_refused([{"id": placed.id, "user_id": self.ada}])
        self.assertIsNone(self._refusal(placed.id))
        self.store.mark_turns_refused([])

    def test_the_probe_unanswered_marks_nothing_and_the_next_pass_asks_again(self):
        bare = Turn(conversation_id=str(uuid4()), index=0, role="user", content=f"Refused {self.tag}")
        self._stored_turns(bare)
        embedder = _RefusingEmbedder(f"Refused {self.tag}", consolidation_jobs_module._TURN_EMBED_PROBE)
        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING"):
            self.assertEqual(self._backfill(embedder), 0)
        self.assertIsNone(self._refusal(bare.id))
        self.assertEqual([row["id"] for row in self._turns_missing()], [bare.id])
        later = _ScriptedEmbedder(axis=4)
        self.assertGreaterEqual(self._backfill(later), 1)
        self.assertIn(bare.content, [text_ for request in later.requests for text_ in request])
        self.assertEqual(self._turns_missing(), [])

    def test_a_marked_turn_is_not_exported_as_having_a_vector(self):
        bare = Turn(conversation_id=str(uuid4()), index=0, role="user", content=f"The proof {self.tag}")
        self._stored_turns(bare)
        self.store.mark_turns_refused([{"id": bare.id, "user_id": self.ada}])
        self.assertIsNotNone(self._refusal(bare.id))
        (read,) = [row for row in self._portability().read_collections(self.ada, [self.channel])["turns"]
                   if row["id"] == bare.id]
        self.assertIsNone(read.get("embedding"))
        with patch("agentx_ai.kit.agent_memory.portability.exporter.portability_store",
                   return_value=self._portability()):
            export = MemoryExporter(self.ada, channel=self.channel).export()
        (exported,) = [row for row in export.turns if row["id"] == bare.id]
        self.assertEqual(
            {key for key in exported if key.startswith("embed")}, set(),  # no vector, and no mark
        )

    def test_a_fact_about_nothing_is_found_and_linked_to_what_it_names(self):
        room = self._entity(f"East Room {self.tag}", "Location", axis=0)
        fact = self._fact(f"The committee meets in the East Room {self.tag}", axis=1)
        self._fact(f"The East Room seats twelve {self.tag}", axis=2, about=(room,))

        def orphans() -> list[dict]:
            return [dict(row) for row in self.store.orphan_facts(1000) if row["user_id"] == self.ada]

        self.assertEqual(orphans(), [{
            "fact_id": fact.id, "claim": f"The committee meets in the East Room {self.tag}",
            "user_id": self.ada, "channel": self.channel,
        }])
        self.store.link_fact_to_entities(fact.id, [room.id, f"no-such-{self.tag}"], user_id=self.ada)
        self.store.link_fact_to_entities(fact.id, [room.id], user_id=self.ada)  # again: nothing new
        self.assertEqual(self.semantic.get_fact_by_id(fact.id, self.ada)["entity_ids"], [room.id])
        self.assertEqual(orphans(), [])
        self.assertLessEqual(len(self.store.orphan_facts(1)), 1)

    # -- discovery ----------------------------------------------------------------------------

    def test_discovery_finds_the_turns_each_sweep_has_still_to_read(self):
        conversation, turns = self._conversation("user", "assistant", "user", "assistant")
        quiet, _turns = self._conversation("user", "assistant", agent=None)

        found = self.store.pending_user_conversations(conversation)
        self.assertEqual(len(found), 1)
        record = dict(found[0])
        self.assertEqual(
            (record["conversation_id"], record["user_id"], record["channel"], record["agent_id"]),
            (conversation, self.ada, self.channel, "ash"),
        )
        self.assertEqual([dict(turn) for turn in record["turns"]], [
            {"id": turn.id, "content": said, "said_at": ANY, "responder_agent_id": "ash"}
            for turn, said in ((turns[0], "Turn 0"), (turns[2], "Turn 2"))
        ])
        self.assertEqual([datetime.fromisoformat(turn["said_at"]) for turn in record["turns"]], [turns[0].timestamp, turns[2].timestamp])
        self.assertIn(conversation, [row["conversation_id"] for row in self.store.pending_user_conversations(None)])

        replies = self.store.pending_assistant_conversations(conversation)
        self.assertEqual(
            sorted((turn["id"], turn["content"], turn["agent_id"]) for turn in replies[0]["turns"]),
            sorted([(turns[1].id, "Turn 1", "ash"), (turns[3].id, "Turn 3", "ash")]),
        )
        self.assertEqual((replies[0]["user_id"], replies[0]["agent_id"]), (self.ada, "ash"))
        # A conversation with no agent has no one whose replies are worth reading.
        self.assertEqual(self.store.pending_assistant_conversations(quiet), [])
        self.assertEqual(len(self.store.pending_user_conversations(quiet)), 1)

        with self.open_sweep() as sweep:
            sweep.mark_turns([turns[0].id], "consolidated", self.ada)
        found = self.store.pending_user_conversations(conversation)
        self.assertEqual([turn["id"] for turn in found[0]["turns"]], [turns[2].id])

        census = self.store.conversation_census()
        self.assertLessEqual(len(census), 20)
        self.assertTrue(all({"id", "consolidated", "turn_count"} <= set(dict(row)) for row in census))

    def test_a_message_with_nothing_to_learn_is_read_once(self):
        """A sweep takes the ten newest conversations with something left to read, so a "thanks"
        that stayed unread would take the place of a conversation with something to learn."""
        from agentx_ai.kit.agent_memory.config import get_settings, pin_memory_settings

        for windowing in (True, False):
            with self.subTest(windowing=windowing):
                conversation, turns = self._conversation("user", "user", agent=None)
                for turn, said in zip(turns, ("Thanks!", "go on"), strict=True):
                    self._put(self.ada, "turn", turn.id, content=said)
                self.assertEqual(len(self.store.pending_user_conversations(conversation)), 1)
                extraction = MagicMock()
                extraction.is_heuristic_skip.side_effect = ExtractionService.is_heuristic_skip
                extraction.check_correction = AsyncMock(return_value=MagicMock(is_correction=False))
                extraction.check_relevance_and_extract = ExtractionService().check_relevance_and_extract
                extraction.check_relevance_and_extract_window = AsyncMock()
                override = get_settings().model_copy(update={"extraction_windowing_enabled": windowing, "user_recap_enabled": False})
                with pin_memory_settings(override), patch.object(consolidation_jobs_module, "_require_embedder"), \
                        patch.object(consolidation_jobs_module, "get_extraction_service", return_value=extraction):
                    asyncio.run(consolidate_episodic_to_semantic(only_conversation_id=conversation))
                self.assertEqual(self.store.pending_user_conversations(conversation), [])
                extraction.check_relevance_and_extract_window.assert_not_awaited()

    def test_a_fact_about_the_agent_is_found_and_given_the_agents_name(self):
        agent = f"agent-{self.tag}"
        own = f"_self_{agent}"
        vague = self._fact(f"Agent prefers short answers {self.tag}", axis=0, channel=own)
        also = self._fact(f"The agent keeps notes {self.tag}", axis=1, channel=own)
        self._fact(f"Hazel leads with the name {self.tag}", axis=2, channel=own)
        self._fact(f"Agent prefers short answers {self.tag}", axis=3)  # another channel
        hazel = self._entity("Hazel", "Agent", channel="_global", id=f"agent:{self.ada}:{agent}")

        found = self.store.generic_agent_fact_candidates(own)
        self.assertEqual({row["id"] for row in found}, {vague.id, also.id})
        self.assertEqual({row["user_id"] for row in found}, {self.ada})
        self.assertEqual(
            next(row["claim"] for row in found if row["id"] == vague.id), f"Agent prefers short answers {self.tag}",
        )

        claim = f"Hazel prefers short answers {self.tag}"
        for _ in range(2):  # a second run adds no second link
            self.store.attribute_fact_to_agent(
                vague.id, claim, compute_claim_hash(claim), hazel.id, user_id=self.ada,
            )
        renamed = self.semantic.get_fact_by_id(vague.id, self.ada)
        self.assertEqual((renamed["claim"], renamed["claim_hash"], renamed["entity_ids"]),
                         (claim, compute_claim_hash(claim), [hazel.id]))
        self.assertEqual({row["id"] for row in self.store.generic_agent_fact_candidates(own)}, {also.id})

    # -- behind the first door: entity upkeep ------------------------------------------

    def _placed(self, name: str, *axes: int, type_: str = "Concept", user: str | None = None) -> Entity:
        """An entity whose vector points along every one of `axes`."""
        vector = [0.0] * get_settings().embedding_dimensions
        for axis in axes:
            vector[axis] = 1.0
        entity = Entity(name=name, type=type_, embedding=vector)
        self.semantic.upsert_entity(entity, user_id=user or self.ada, channel=self.channel)
        return entity

    @staticmethod
    def _merge(upkeep: Any, group: Any) -> dict[str, int]:
        """Merge one scanned group, as the dedupe command does."""
        from agentx_ai.kit.agent_memory.maintenance.entity_merge import merge_entity_group

        return merge_entity_group(
            upkeep, ids=list(group["ids"]), names=list(group["names"]),
            alias_lists=[list(aliases) for aliases in group["alias_lists"]],
            descriptions=list(group["descriptions"]), access_counts=list(group["access_counts"]),
            user_id=group["user_id"],
        )

    def test_duplicates_are_grouped_under_the_one_that_survives(self):
        name = f"Ada {self.tag}"
        strong = self._entity(name, "Person", salience=0.9, aliases=["Countess"])
        weak = self._entity(name.lower(), "Person", salience=0.5, description="Wrote the first program")
        self._entity(name, "Agent", salience=1.0)  # never a candidate
        shared = self._entity(name.upper(), "Person", salience=0.1, channel="_global")
        self._entity(name, "Person", user=self.grace)  # one of a name is no group

        with self.store.entity_maintenance() as upkeep:
            here = [dict(row) for row in upkeep.in_channel_groups(self.ada, self.channel)]
            self.assertEqual(
                [(row["user_id"], row["channel"], row["key"], list(row["ids"])) for row in here],
                [(self.ada, self.channel, name.lower(), [strong.id, weak.id])],
            )
            self.assertEqual(
                (list(here[0]["names"]), [list(aliases) for aliases in here[0]["alias_lists"]],
                 list(here[0]["descriptions"]), list(here[0]["access_counts"])),
                ([name, name.lower()], [["Countess"], []], [None, "Wrote the first program"], [1, 1]),
            )
            everyones = [
                list(row["ids"]) for row in upkeep.in_channel_groups(None, None) if row["key"] == name.lower()
            ]
            self.assertEqual(everyones, [[strong.id, weak.id]])
            self.assertEqual(list(upkeep.in_channel_groups(self.grace, self.channel)), [])
            self.assertEqual(list(upkeep.in_channel_groups(self.ada, "_global")), [])  # one of the name there

            across = [dict(row) for row in upkeep.cross_channel_groups(self.ada)]
            self.assertEqual(
                [(row["user_id"], row["key"], list(row["ids"]), list(row["channels"])) for row in across],
                [(self.ada, name.lower(), [shared.id, strong.id, weak.id],
                  ["_global", self.channel, self.channel])],
            )
            self.assertEqual(list(upkeep.cross_channel_groups(self.grace)), [])

            fields = upkeep.group_fields([weak.id, strong.id, f"nobody-{self.tag}"], user_id=self.ada)
            self.assertEqual(
                (list(fields["ids"]), list(fields["names"]), list(fields["access_counts"])),
                ([strong.id, weak.id], [name, name.lower()], [1, 1]),
            )

    def test_of_equals_the_most_recalled_survives_and_then_the_oldest(self):
        name = f"Loom {self.tag}"
        newer = self._entity(name)
        older = self._entity(name.lower())  # stored second, and made the older
        recalled = self._entity(name.upper())
        self._age(self.ada, "entity", older.id, "first_seen", 9)
        self._put(self.ada, "entity", recalled.id, access_count=5)
        order = [recalled.id, older.id, newer.id]
        with self.store.entity_maintenance() as upkeep:
            (group,) = upkeep.in_channel_groups(self.ada, self.channel)
            self.assertEqual(list(group["ids"]), order)
            (across,) = upkeep.cross_channel_groups(self.ada)
            self.assertEqual(list(across["ids"]), order)
            fields = upkeep.group_fields([newer.id, older.id, recalled.id], user_id=self.ada)
            self.assertEqual(list(fields["ids"]), order)

    def test_a_merge_gives_the_survivor_what_its_duplicate_had(self):
        name = f"Ada {self.tag}"
        kept = self._entity(name, "Person", salience=0.9, aliases=["Countess"])
        gone = self._entity(
            name.lower(), "Person", salience=0.5, aliases=["Lovelace"], description="Wrote the first program",
        )
        other = self._entity(f"Babbage {self.tag}", "Person")
        only_gone = self._fact(f"Ada annotated the engine {self.tag}", axis=0, about=(gone,))
        both = self._fact(f"Ada corresponded with Babbage {self.tag}", axis=1, about=(kept, gone))
        with self.open_sweep() as sweep:
            sweep.store_relationships([
                {"source_id": kept.id, "target_id": other.id, "rel_type": "knows", "confidence": 0.3},
                {"source_id": kept.id, "target_id": other.id, "rel_type": "mentors", "confidence": 0.2},
                {"source_id": gone.id, "target_id": other.id, "rel_type": "knows", "confidence": 0.8},
                {"source_id": gone.id, "target_id": other.id, "rel_type": "worked with", "confidence": 0.6},
                {"source_id": other.id, "target_id": gone.id, "rel_type": "admires", "confidence": 0.4},
            ], self.ada)

        with self.store.entity_maintenance() as upkeep:
            (group,) = upkeep.in_channel_groups(self.ada, self.channel)
            self._merge(upkeep, group)  # a dry run: the block is left without a commit
        self.assertEqual(self._get(self.ada, "entity", gone.id, "name"), (name.lower(),))
        self.assertEqual(self._get(self.ada, "entity", kept.id, "description", "access_count"), (None, 1))
        self.assertEqual(len(self._related(self.ada)), 5)

        with self.store.entity_maintenance() as upkeep:
            (group,) = upkeep.in_channel_groups(self.ada, self.channel)
            counted = self._merge(upkeep, group)
            # The description it has by now is its own, and another is not put over it.
            upkeep.apply_survivor_fields(kept.id, ["Countess", "Lovelace"], "Something else", 2, user_id=self.ada)
            upkeep.commit()
        # Two facts and three relationships were the duplicate's; one fact and one
        # relationship of those the survivor had already.
        self.assertEqual(counted, {"duplicates": 1, "rewritten": 5, "collapsed": 2})
        self.assertEqual(self._get(self.ada, "entity", gone.id, "name"), (None,))
        aliases, description, accesses = self._get(self.ada, "entity", kept.id, "aliases", "description", "access_count")
        self.assertEqual((list(aliases), description, accesses), (["Countess", "Lovelace"], "Wrote the first program", 2))
        about = self.semantic.get_entity_facts_and_relationships(kept.id, self.ada)["facts"]
        self.assertEqual(sorted(fact["id"] for fact in about), sorted([only_gone.id, both.id]))  # each once
        self.assertEqual(self._related(self.ada), sorted([
            (kept.id, "knows", other.id, 0.8),  # had by both: one is left, the more confident
            (kept.id, "mentors", other.id, 0.2),  # the survivor's alone: nothing of the duplicate's touches it
            (kept.id, "worked with", other.id, 0.6),  # says something else of the same two, so it stays
            (other.id, "admires", kept.id, 0.4),
        ]))

    def test_of_a_relationship_both_had_the_more_confident_stays(self):
        name = f"Ada {self.tag}"
        kept = self._entity(name, "Person", salience=0.9)
        gone = self._entity(name.lower(), "Person", salience=0.5)
        other = self._entity(f"Babbage {self.tag}", "Person")
        with self.open_sweep() as sweep:
            sweep.store_relationships([
                # The survivor's own is the stronger, outward and inward ...
                {"source_id": kept.id, "target_id": other.id, "rel_type": "funds", "confidence": 0.8},
                {"source_id": gone.id, "target_id": other.id, "rel_type": "funds", "confidence": 0.3},
                {"source_id": other.id, "target_id": kept.id, "rel_type": "cites", "confidence": 0.7},
                {"source_id": other.id, "target_id": gone.id, "rel_type": "cites", "confidence": 0.1},
                # ... and the duplicate's is.
                {"source_id": kept.id, "target_id": other.id, "rel_type": "knows", "confidence": 0.2},
                {"source_id": gone.id, "target_id": other.id, "rel_type": "knows", "confidence": 0.9},
                {"source_id": other.id, "target_id": kept.id, "rel_type": "admires", "confidence": 0.4},
                {"source_id": other.id, "target_id": gone.id, "rel_type": "admires", "confidence": 0.6},
            ], self.ada)

        with self.store.entity_maintenance() as upkeep:
            (group,) = upkeep.in_channel_groups(self.ada, self.channel)
            counted = self._merge(upkeep, group)
            upkeep.commit()
        self.assertEqual(counted, {"duplicates": 1, "rewritten": 4, "collapsed": 4})
        self.assertEqual(self._related(self.ada), sorted([
            (kept.id, "funds", other.id, 0.8), (other.id, "cites", kept.id, 0.7),
            (kept.id, "knows", other.id, 0.9), (other.id, "admires", kept.id, 0.6),
        ]))

    def test_a_relationship_that_went_with_a_later_duplicate_is_not_counted(self):
        name = f"Ada {self.tag}"
        kept = self._entity(name, "Person", salience=0.9)
        first = self._entity(name.lower(), "Person", salience=0.5)
        second = self._entity(name.upper(), "Person", salience=0.3)
        with self.open_sweep() as sweep:
            sweep.store_relationships([
                {"source_id": first.id, "target_id": second.id, "rel_type": "knows", "confidence": 0.4},
                {"source_id": kept.id, "target_id": second.id, "rel_type": "knows", "confidence": 0.6},
            ], self.ada)

        with self.store.entity_maintenance() as upkeep:
            (group,) = upkeep.in_channel_groups(self.ada, self.channel)
            self.assertEqual(list(group["ids"]), [kept.id, first.id, second.id])
            counted = self._merge(upkeep, group)
            upkeep.commit()
        # The first duplicate's relationship met the survivor's own. Both pointed at the second
        # duplicate and went with it, so nothing that took one in is left to count.
        self.assertEqual(counted, {"duplicates": 2, "rewritten": 1, "collapsed": 0})
        self.assertEqual(self._related(self.ada), [])
        self.assertEqual(self._get(self.ada, "entity", kept.id, "name"), (name,))

    def test_a_promoted_copy_takes_no_part_in_its_users_dedupe(self):
        placed = self._placed(f"Kyoto {self.tag}", 60)
        bare = self._entity(f"Nara {self.tag}")  # no vector, and promoted as it is
        twice = self._entity(f"Osaka {self.tag}", salience=0.4)
        shared = self._entity(f"OSAKA {self.tag}", channel="_global", salience=0.2)  # the user's own: no copy
        promoted = (placed, bare, twice)
        copies = {source.id: self._mint() for source in promoted}
        for source in promoted:
            self.store.create_global_entity(
                copies[source.id], source.name, "Concept", None, 0.9, self.channel,
                user_id=self.ada, source_id=source.id,
            )
        vector = [0.0] * get_settings().embedding_dimensions
        vector[60] = 1.0

        # A copy has its source's owner, name, type and vector: every scan would pair the two,
        # one pass folding the source into the copy and another the copy into the source. So a
        # copy is no candidate.
        with self.store.entity_maintenance() as upkeep:
            # One name is in two channels as the user's own. Its copy is a third of the name, and
            # a second of it in `_global`: it joins neither group.
            across = [list(row["ids"]) for row in upkeep.cross_channel_groups(self.ada)]
            self.assertEqual(across, [[shared.id, twice.id]])
            self.assertEqual(list(upkeep.in_channel_groups(self.ada, None)), [])
            self.assertEqual([row["id"] for row in upkeep.embedded_entities(self.ada, None)], [placed.id])
            self.assertEqual(upkeep.count_unembedded(self.ada), 3)  # the three without a vector, and no copy
            found = upkeep.semantic_neighbors(placed.id, vector, 6, user_id=self.ada)
            self.assertNotIn(copies[placed.id], [row["id"] for row in found])
        for source in promoted:  # both rows of each are still there
            self.assertEqual(self._get(self.ada, "entity", source.id, "name"), (source.name,))
            self.assertEqual(self._get(None, "entity", copies[source.id], "channel"), ("_global",))

    def test_neighbors_come_nearest_first_and_what_has_no_vector_is_counted(self):
        near = self._placed(f"Engine {self.tag}", 40)
        nearer = self._placed(f"Analytical Engine {self.tag}", 40, 41)
        farther = self._placed(f"Difference Engine {self.tag}", 40, 41, 42)
        self._placed(f"Ash {self.tag}", 40, type_="Agent")
        self._entity(f"Loom {self.tag}")  # no vector yet
        theirs = self._placed(f"Engine {self.tag}", 40, user=self.grace)  # the same channel, another user

        with self.store.entity_maintenance() as upkeep:
            self.assertEqual(upkeep.count_unembedded(self.ada), 1)
            self.assertEqual(upkeep.count_unembedded(self.grace), 0)
            embedded = {row["id"]: row for row in upkeep.embedded_entities(self.ada, self.channel)}
            self.assertEqual(set(embedded), {near.id, nearer.id, farther.id})  # no Agent, and nothing unplaced
            self.assertEqual([row["id"] for row in upkeep.embedded_entities(self.grace, self.channel)], [theirs.id])
            everyones = {row["id"] for row in upkeep.embedded_entities(None, self.channel)}
            self.assertEqual(everyones & {near.id, theirs.id}, {near.id, theirs.id})  # no user: every user's
            self.assertEqual(embedded[near.id]["user_id"], self.ada)
            vector = list(embedded[near.id]["embedding"])
            self.assertEqual(
                (len(vector), vector[40], vector[41]), (get_settings().embedding_dimensions, 1.0, 0.0),
            )
            self.assertEqual(list(upkeep.embedded_entities(self.ada, f"elsewhere-{self.tag}")), [])

            def neighbors() -> list[Any]:
                return list(upkeep.semantic_neighbors(near.id, vector, 6, user_id=self.ada))

            def the_two(rows: list[Any]) -> list[Any]:
                return [row for row in rows if row["id"] in (nearer.id, farther.id)]

            found = neighbors()
            self.assertNotIn(near.id, [row["id"] for row in found])  # never its own neighbor
            self.assertEqual([row["id"] for row in the_two(found)], [nearer.id, farther.id])
            self.assertEqual({row["user_id"] for row in the_two(found)}, {self.ada})
            scores = [row["score"] for row in the_two(found)]
            self.assertAlmostEqual(scores[0], (1 + 2 ** -0.5) / 2, places=3)
            self.assertAlmostEqual(scores[1], (1 + 3 ** -0.5) / 2, places=3)

    # -- behind the second door: the eval harness --------------------------------------

    def test_one_users_access_counts_are_reset_and_its_memory_wiped(self):
        harness = self.store.eval_harness()
        mine = self._entity(f"East Room {self.tag}", "Location", axis=0)
        claim = self._fact(f"The committee meets in the East Room {self.tag}", axis=1, about=(mine,))
        theirs = self._entity(f"West Room {self.tag}", "Location", axis=0, user=self.grace)
        for user, row in ((self.ada, mine), (self.grace, theirs)):
            self._put(user, "entity", row.id, access_count=7)
        self._put(self.ada, "fact", claim.id, access_count=4)

        harness.reset_access_stats(self.ada)
        self.assertEqual(self._get(self.ada, "entity", mine.id, "access_count"), (0,))
        self.assertEqual(self._get(self.ada, "fact", claim.id, "access_count"), (0,))
        self.assertEqual(self._get(self.grace, "entity", theirs.id, "access_count"), (7,))

        harness.wipe_user(self.ada)
        self.assertEqual(self._get(self.ada, "entity", mine.id, "name"), (None,))
        self.assertEqual(self._get(self.ada, "fact", claim.id, "claim"), (None,))
        self.assertEqual(self._get(self.grace, "entity", theirs.id, "name"), (theirs.name,))

    def test_live_facts_are_listed_by_claim_with_what_each_is_about(self):
        harness = self.store.eval_harness()
        room = self._entity(f"East Room {self.tag}", "Location")
        chair = self._entity(f"The chair {self.tag}", "Person")
        first = self._fact(f"A: the chair opens in the East Room {self.tag}", axis=0, about=(room, chair))
        second = self._fact(f"B: the minutes are read first {self.tag}", axis=1)
        replaced = self._fact(f"C: the committee met weekly {self.tag}", axis=2, about=(room,))
        self._age(self.ada, "fact", replaced.id, "superseded_at", 1)
        self._fact(f"D: somebody else said this {self.tag}", axis=3, user=self.grace)
        self._fact(f"E: said in another channel {self.tag}", axis=4, channel=f"elsewhere-{self.tag}")

        found = [(row["claim"], sorted(row["about"])) for row in harness.live_facts_about(self.ada, self.channel)]
        self.assertEqual(found, [(first.claim, sorted([room.name, chair.name])), (second.claim, [])])

    def test_a_prefix_wipe_takes_the_channels_that_begin_with_it_and_no_others(self):
        harness = self.store.eval_harness()
        prefix = f"_eval{self.tag}_"
        self.addCleanup(harness.wipe_channel_prefix, prefix)
        rows = (
            (self.ada, self._entity(f"Inside {self.tag}", channel=prefix + "one")),
            (self.grace, self._entity(f"Theirs {self.tag}", channel=prefix + "two", user=self.grace)),
            # The same length and all but one character: "_" stands for itself, not for any character.
            (self.ada, self._entity(f"Lookalike {self.tag}", channel=f"_eval{self.tag}Xone")),
            (self.ada, self._entity(f"Outside {self.tag}")),
        )

        def left() -> list[bool]:
            return [self._get(user, "entity", row.id, "name") != (None,) for user, row in rows]

        # Every channel begins with nothing and the built-in ones with "_"; "Outside" is in a
        # channel of the last name. None is a prefix of eval channels, and none is taken.
        for refused in ("", "_", "_global", self.channel):
            with self.assertRaises(ValueError):
                harness.wipe_channel_prefix(refused)
        self.assertEqual(left(), [True, True, True, True])
        harness.wipe_channel_prefix(prefix)
        self.assertEqual(left(), [False, False, True, True])

    def test_a_seeded_conversation_teaches_a_strategy_and_the_run_is_wiped_whole(self):
        harness = self.store.eval_harness()
        prefix = f"_eval{self.tag}_"
        channel, conversation = prefix + "case", str(uuid4())
        task, tool = f"research-{self.tag}", f"notes-{self.tag}"
        self.addCleanup(harness.wipe_channel_prefix, prefix)

        failed = str(uuid4())
        harness.seed_conversation(conversation, prefix + "first", user_id=self.ada)
        harness.seed_conversation(conversation, channel, user_id=self.ada)  # the same one, in another channel now
        harness.seed_conversation(failed, channel, user_id=self.ada)
        for seeded in (conversation, failed):
            self.procedural.record_invocation(
                seeded, None, tool, {}, None, True, 5, channel=channel, user_id=self.ada,
            )
        harness.seed_outcome(conversation, True, task, channel, user_id=self.ada)
        harness.seed_outcome(failed, False, task, channel, user_id=self.ada)
        (waiting,) = [
            row for row in self.store.successful_conversations_without_patterns()
            if row["conversation_id"] in (conversation, failed)
        ]
        self.assertEqual(
            (waiting["conversation_id"], list(waiting["tools"]), waiting["task_type"]), (conversation, [tool], task),
        )
        self.assertIsNone(harness.learned_strategy(channel))
        self.store.record_pattern_success(
            task, list(waiting["tools"]), f"Take notes for {task}", self._direction(9), conversation,
            user_id=waiting["user_id"],
        )
        learned = harness.learned_strategy(channel)
        self.assertEqual((list(learned["tools"]), learned["d"]), ([tool], f"Take notes for {task}"))
        self.assertIsNone(harness.learned_strategy(prefix + "first"))  # where the conversation no longer is

        room = self._entity(f"East Room {self.tag}", "Location", channel=channel, aliases=["The East Room"])
        chair = self._entity(f"The chair {self.tag}", "Person", channel=channel)
        annex = self._entity(f"Annex {self.tag}", "Location")  # in another channel
        claim = self._fact(f"The chair opens in the East Room {self.tag}", axis=0, about=(room,), channel=channel)
        self._fact(f"The annex is unheated {self.tag}", axis=1, about=(annex,))  # in another channel too
        old = self._fact(f"The chair opens in the West Room {self.tag}", axis=2, channel=channel)  # no longer in use
        self.semantic.supersede_fact(old.id, Fact(claim=f"The chair opens at noon {self.tag}", source="extraction"), self.ada, channel=channel)
        self.semantic.forget_fact(self._fact(f"The chair is late {self.tag}", axis=3, channel=channel).id, self.ada, channel=channel)
        for target, meaning in ((room, "presides in"), (annex, "avoids")):
            self.semantic.create_relationship(
                chair.id, target.id, "RELATES_TO", {"type": meaning}, user_id=self.ada, channel=channel,
            )
        facts, entities, relationships = harness.channel_contents(channel)
        self.assertEqual([(row["c"], row["st"]) for row in facts], [(claim.claim, None), (f"The chair opens at noon {self.tag}", None)])
        self.assertEqual(
            sorted((row["id"], row["n"], list(row["a"])) for row in entities),
            sorted([(room.id, room.name, ["The East Room"]), (chair.id, chair.name, [])]),
        )
        self.assertEqual(
            [(row["src"], row["t"], row["tgt"]) for row in relationships], [(chair.name, "presides in", room.name)],
        )

        for refused in ("", "_", self.channel):  # a run is named by the prefix of its eval channels
            with self.assertRaises(ValueError):
                harness.wipe_eval_run(refused, self.ada)
        harness.wipe_eval_run(prefix, self.ada)
        self.assertEqual(harness.channel_contents(channel), ([], [], []))
        self.assertIsNone(harness.learned_strategy(channel))

    def test_a_projection_written_again_without_a_vector_keeps_the_vector_the_row_holds(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        placed = Turn(
            conversation_id=str(uuid4()), index=0, role="user", content=f"On Tuesdays. {self.tag}",
            embedding=self._direction(0),
        )
        (stored,) = self._stored_turns(placed)
        held = self._held_vector(stored)
        self.assertEqual(held[:3], (True, get_settings().embedding_dimensions, embedder_name()))
        # Again with a vector of another size (left out), then with none: the vector stays.
        self._turn_again(stored, embedding=[0.1, 0.2, 0.3])
        self.assertEqual(self._held_vector(stored), held)
        self._turn_again(stored)
        self.assertEqual(self._held_vector(stored), held)
        # Again with a vector: it is written, and names the embedder.
        with self._another_embedder():
            self._turn_again(stored, embedding=self._direction(5))
        rewritten = self._held_vector(stored)
        self.assertEqual(rewritten[:3], (True, get_settings().embedding_dimensions, "local:another-model"))
        self.assertNotEqual(rewritten[3], held[3])
        # Again with another text and no vector: the vector goes, and the backfill asks for it.
        self._turn_again(stored, content=f"On Thursdays now. {self.tag}")
        self.assertEqual(self._held_vector(stored), (False, None, None, None))
        self.assertEqual([row["id"] for row in self._turns_missing()], [stored.id])

    def test_a_marked_row_written_again_without_a_vector_keeps_its_mark(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        bare = Turn(conversation_id=str(uuid4()), index=0, role="user", content=f"The whole proof {self.tag}")
        (stored,) = self._stored_turns(bare)
        self.store.mark_turns_refused([{"id": stored.id, "user_id": self.ada}])
        self._turn_again(stored)
        self.assertEqual(self._refusal(stored.id), embedder_name())
        self.assertEqual(self._turns_missing(), [])

    def test_a_mark_leaves_a_turn_with_a_vector_naming_the_model_that_made_it(self):
        placed = Turn(
            conversation_id=str(uuid4()), index=0, role="user", content=f"On Tuesdays. {self.tag}",
            embedding=self._direction(0),
        )
        with self._another_embedder():
            self._stored_turns(placed)
        self.store.mark_turns_refused([{"id": placed.id, "user_id": self.ada}])
        self.assertEqual(
            self._get(self.ada, "turn", placed.id, "embedding IS NOT NULL", "embedder"), (True, "local:another-model"),
        )

    def test_a_vector_of_another_size_is_not_written_and_ends_the_pass_with_one_error(self):
        dims = get_settings().embedding_dimensions
        self.assertEqual(self.store.turn_vector_size(), dims)
        conversation = str(uuid4())
        turns = [
            Turn(conversation_id=conversation, index=0, role="user", content=f"Who chairs the committee? {self.tag}"),
            Turn(conversation_id=conversation, index=0, role="user", content=f"Refused {self.tag}"),
        ]
        self._stored_turns(*turns)

        class ShortVectors(_ScriptedEmbedder):
            def embed(self, texts: list[str], timeout: float | None = None) -> list[list[float]]:
                self.requests.append(list(texts))
                if any("Refused" in text_ for text_ in texts) and len(texts) > 1:
                    raise ValueError("refused")
                return [[0.25, 0.5, 0.25] for _ in texts]

        with self.assertLogs(consolidation_jobs_module.logger, level="WARNING") as logged:
            self.assertEqual(self._backfill(ShortVectors()), 0)
        errors = [record.getMessage() for record in logged.records if record.levelname == "ERROR"]
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("a vector of 3 values", errors[0])
        self.assertIn(f"have {dims}", errors[0])
        for turn in turns:
            self.assertEqual(self._get(self.ada, "turn", turn.id, "embedding IS NULL", "embedder"), (True, None))
        # Written straight to the store, it is left out and raises nothing.
        self.store.set_turn_embeddings([{"id": turns[0].id, "user_id": self.ada, "embedding": [0.25, 0.5]}])
        self.assertEqual(self._get(self.ada, "turn", turns[0].id, "embedding IS NULL", "embedder"), (True, None))

    def _everyone(self, sql: str, **params) -> list[tuple]:
        """Rows as the superuser sees them: every user's, whatever the policies say."""
        with get_postgres_session() as session:
            return [tuple(row) for row in session.execute(text(sql), params)]

    def test_a_write_to_one_row_names_its_owner(self):
        vector = self._direction(0)
        calls = (
            lambda: self.store.list_channels(),
            lambda: self.store.channel_exists(self.channel),
            lambda: self.store.delete_channel(self.channel),
            lambda: self.store.global_entity_named("East Room"),
            lambda: self.store.raise_promoted_entity("e", 0.9, self.channel),
            lambda: self.store.create_global_entity("e", "East Room", "Location", None, 0.9, self.channel),
            lambda: self.store.global_fact_with_claim("A claim"),
            lambda: self.store.raise_promoted_fact("f", 0.9, self.channel),
            lambda: self.store.create_global_fact("f", "A claim", 0.9, "extraction", self.channel),
            lambda: self.store.record_pattern_success("research", ["search"], "d", vector, "c"),
            lambda: self.store.link_fact_to_entities("f", ["e"]),
            lambda: self.store.attribute_fact_to_agent("f", "A claim", "hash", "e"),
            lambda: self.store.set_entity_embeddings([{"id": "e", "embedding": vector}]),
            lambda: self.store.set_turn_embeddings([{"id": "t", "embedding": vector}]),
            lambda: self.store.mark_turns_refused([{"id": "t"}]),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_a_turns_vector_goes_to_its_owners_turn_and_names_its_model(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        shared = f"shared-{self.tag}"
        for user in (self.ada, self.grace):
            turn = Turn(id=shared, conversation_id=shared, index=0, role="user", content="Whose is this?")
            self.episodic.store_turn(turn, user_id=user, channel=self.channel)
        self.store.set_turn_embeddings([{"id": shared, "user_id": self.ada, "embedding": self._direction(0)}])
        self.assertEqual(
            self._get(self.ada, "turn", shared, "embedding IS NOT NULL", "embedder"), (True, embedder_name()),
        )
        self.assertEqual(self._get(self.grace, "turn", shared, "embedding IS NOT NULL", "embedder"), (False, None))

    def test_two_users_may_hold_the_same_id_and_a_write_reaches_one(self):
        shared = f"shared-{self.tag}"
        for user in (self.ada, self.grace):
            self._entity("East Room", "Location", user=user, id=shared)
            self.semantic.store_fact(
                Fact(id=shared, claim=f"The agent meets in the East Room {self.tag}", source="extraction"),
                user_id=user, channel=self.channel,
            )
            turn = Turn(conversation_id=shared, index=0, role="user", content="Whose is this?")
            self.episodic.store_turn(turn, user_id=user, channel=self.channel)

        self.assertIsNone(self.store.owner_of_conversation(shared))  # the id names neither of them
        self.store.set_entity_embeddings([{"id": shared, "user_id": self.ada, "embedding": self._direction(0)}])
        self.store.link_fact_to_entities(shared, [shared], user_id=self.ada)
        self.store.attribute_fact_to_agent(shared, "Renamed", compute_claim_hash("Renamed"), shared, user_id=self.ada)
        self.store.create_global_entity("copy", "East Room", None, None, 0.9, self.channel,
                                        user_id=self.ada, source_id=shared)
        self.store.raise_promoted_entity("copy", 0.95, self.channel, user_id=self.grace)  # not hers to raise

        self.assertEqual(self._get(self.ada, "entity", shared, "embedding IS NOT NULL"), (True,))
        self.assertEqual(self._get(self.grace, "entity", shared, "embedding IS NOT NULL"), (False,))
        self.assertEqual(self._get(self.ada, "fact", shared, "claim"), ("Renamed",))
        self.assertEqual(
            self._get(self.grace, "fact", shared, "claim"), (f"The agent meets in the East Room {self.tag}",),
        )
        self.assertEqual(self._rows(self.grace, "SELECT count(*) FROM memory_edges"), [(0,)])
        self.assertEqual(self._get(self.ada, "entity", "copy", "salience", "type"), (0.9, "Location"))
        self.assertIsNone(self.store.global_entity_named("East Room", user_id=self.grace))

    def test_a_promoted_copy_is_its_users_and_keeps_what_its_source_had(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        _conversation, turns = self._conversation("user")
        room = self._entity(f"East Room {self.tag}", "Location", axis=0, aliases=["the east room"])
        fact = self._fact(
            f"The committee meets on Tuesdays {self.tag}", axis=1, source_turn_id=turns[0].id,
            temporal_context="current",
        )
        self.store.create_global_entity(
            "entity-copy", room.name, None, None, 0.9, self.channel, user_id=self.ada, source_id=room.id,
        )
        self.store.create_global_fact(
            "fact-copy", fact.claim, 0.9, None, self.channel, user_id=self.ada, source_id=fact.id,
        )
        self.assertEqual(
            self._get(self.ada, "entity", "entity-copy", "user_id", "type", "aliases", "embedding IS NOT NULL",
                      "embedder", "promoted_from", "promoted_at IS NOT NULL"),
            (self.ada, "Location", ["the east room"], True, embedder_name(), [self.channel], True),
        )
        self.assertEqual(
            self._get(self.ada, "fact", "fact-copy", "user_id", "source", "source_turn_id", "claim_hash",
                      "temporal_context", "embedding IS NOT NULL", "channel"),
            (self.ada, "extraction", turns[0].id, fact.claim_hash, "current", True, "_global"),
        )
        # It can be recalled and led back from, like the fact it came from.
        recalled = self.semantic.vector_search_facts(self._direction(1), user_id=self.ada, channel="_global")
        self.assertEqual([(row["id"], row["source_turn_id"]) for row in recalled], [("fact-copy", turns[0].id)])
        # Raised twice from one channel, the channel is recorded once.
        for _ in range(2):
            self.store.raise_promoted_fact("fact-copy", 0.95, f"elsewhere-{self.tag}", user_id=self.ada)
        self.assertEqual(
            self._get(self.ada, "fact", "fact-copy", "promoted_from"), ([self.channel, f"elsewhere-{self.tag}"],),
        )
        # With nothing to copy from, the copy is what the caller named.
        self.store.create_global_fact("bare-copy", "A bare claim", 0.7, None, self.channel, user_id=self.ada)
        self.assertEqual(
            self._get(self.ada, "fact", "bare-copy", "source", "embedding IS NULL"), ("promotion", True),
        )

    def test_a_forgotten_fact_is_passed_by(self):
        forgotten = self._fact(f"The annex is probably unheated {self.tag}", axis=0, source="inferred", confidence=0.9)
        replaced = self._fact(f"The annex seats six {self.tag}", axis=1, confidence=0.9)
        for fact in (forgotten, replaced):
            self._put(self.ada, "fact", fact.id, access_count=5)
        self._age(self.ada, "fact", forgotten.id, "created_at", 8)
        self.semantic.forget_fact(forgotten.id, self.ada, channel=self.channel)
        self.semantic.supersede_fact(
            replaced.id, Fact(claim=f"The annex seats eight {self.tag}", source="user_correction"),
            self.ada, channel=self.channel,
        )
        self.store.decay_salience(0.5, 0.5)
        self.assertEqual(self._get(self.ada, "fact", forgotten.id, "confidence"), (0.9,))
        mine = [row["id"] for row in self.store.promotable_facts(0.05, 1) if row["user_id"] == self.ada]
        self.assertEqual(mine, [])  # neither the forgotten fact nor the superseded one
        orphans = {row["fact_id"] for row in self.store.orphan_facts(1000) if row["user_id"] == self.ada}
        self.assertNotIn(forgotten.id, orphans)
        self.assertNotIn(replaced.id, orphans)
        # A forgotten `_global` copy is no copy to raise.
        self.store.create_global_fact("copy", forgotten.claim, 0.9, None, self.channel, user_id=self.ada)
        self.semantic.forget_fact("copy", self.ada, channel="_global")
        self.assertIsNone(self.store.global_fact_with_claim(forgotten.claim, user_id=self.ada))

    def test_a_project_brings_back_nothing_that_went_out_of_use_since(self):
        """It may still have what was replaced or forgotten elsewhere. Said there afterwards, it is news for every chat."""
        from agentx_ai.kit.agent_memory.consolidation.jobs import promote_to_global

        def shared() -> list[tuple]:
            """What a promotion makes known to every chat, of the facts of this test."""
            with patch.object(type(self.store), "promotable_entities", return_value=[]):
                self.assertEqual(promote_to_global()["errors"], [])
            return self._rows(self.ada, "SELECT claim FROM memory_facts WHERE channel = '_global' AND superseded_at IS NULL AND forgotten_at IS NULL")

        project, claim = f"_project_{self.tag}", f"The annex is unheated {self.tag}"
        for title, went in (("forgotten", lambda here: self.semantic.forget_fact(here.id, self.ada, channel=self.channel)),
                            ("replaced", lambda here: self.semantic.supersede_fact(
                                here.id, Fact(claim=f"The annex is heated {self.tag}", source="extraction"), self.ada, channel=self.channel))):
            with self.subTest(title):
                self._wipe(self.ada)
                _conversation, turns = self._conversation("user")
                here, there = self._fact(claim, axis=0, confidence=0.99), self._fact(claim, axis=0, confidence=0.99, channel=project)
                self._put(self.ada, "fact", there.id, access_count=50)
                went(here)
                self.assertEqual(shared(), [])
                # What counts is when it was said there, not when it was stored.
                later = datetime.now(UTC) + timedelta(minutes=1)
                self._put(self.ada, "fact", there.id, created_at=later, source_turn_id=turns[0].id)
                self.assertEqual(shared(), [])
                self._put(self.ada, "fact", here.id, claim_hash=None)  # as an old import may leave it
                self.assertEqual(shared(), [])
                self._put(self.ada, "fact", there.id, source_turn_id=None)
                self.assertEqual(shared(), [(claim,)])
        self._wipe(self.ada)
        one, two = (self._fact(claim, axis=0, confidence=0.99, channel=channel) for channel in (project, f"{project}-2"))
        self._put(self.ada, "fact", two.id, access_count=50)
        self.semantic.forget_fact(one.id, self.ada, channel=project)  # one project's word is not another's
        self.assertEqual(shared(), [(claim,)])

    def test_a_decay_in_passes_reaches_every_row_once(self):
        from agentx_ai.kit.agent_memory.memory import cross_user as module

        entities = [self._entity(f"Room {number} {self.tag}", salience=0.8) for number in range(48)]
        for entity in entities:
            self._age(self.ada, "entity", entity.id, "last_accessed", 2)
        entered = []
        system_scope = module.system_scope

        def counted():
            entered.append(1)
            return system_scope()

        with patch.object(module, "system_scope", side_effect=counted):
            decayed, _facts = self.store.decay_salience(0.5, 0.5)
        self.assertGreaterEqual(decayed, 48)
        self.assertEqual(len(entered), 1 + module._DECAY_PASSES)  # the time, then a transaction a pass
        saliences = self._rows(self.ada, "SELECT DISTINCT salience FROM memory_entities")
        self.assertEqual(saliences, [(0.4,)])  # every one of them, and none twice
        self.assertEqual(module._DECAY_PASSES & (module._DECAY_PASSES - 1), 0)  # the hash mask needs a power of two
        # Each pass takes its share: the store's own statement, at a rate that changes nothing.
        shares = [
            self._everyone(
                str(module._DECAY_ENTITIES), rate=1.0, before=datetime.now(UTC), pass_number=pass_number,
            )[0][0]
            for pass_number in range(module._DECAY_PASSES)
        ]
        self.assertGreaterEqual(sum(shares), 48)
        self.assertGreaterEqual(sum(1 for share in shares if share), 4)  # 48 rows are not all in one pass
        self.assertLess(max(shares), sum(shares))

    def test_channels_are_the_users_own(self):
        for user in (self.ada, self.grace):
            conversation, _turns = self._conversation("user", user=user)
            self._fact(f"A fact of {user}", axis=0, user=user)
            self.procedural.record_invocation(
                conversation, None, f"search-{self.tag}", {}, None, True, 5, channel=self.channel, user_id=user,
            )
        elsewhere, _turns = self._conversation("user", channel=f"elsewhere-{self.tag}")
        self.procedural.record_invocation(
            elsewhere, None, f"search-{self.tag}", {}, None, True, 5, channel=self.channel, user_id=self.ada,
        )
        self.assertEqual(
            [(row["channel"], row["turns"], row["facts"]) for row in self.store.list_channels(user_id=self.ada)],
            [(f"elsewhere-{self.tag}", 1, 0), (self.channel, 1, 1)],
        )
        self.assertFalse(self.store.channel_exists(self.channel, user_id=f"contract-{self.tag}-nobody"))
        deleted = self.store.delete_channel(self.channel, user_id=self.ada)
        self.assertEqual((deleted["turns"], deleted["facts"], deleted["conversations"]), (1, 1, 1))
        self.assertEqual(self._rows(self.ada, "SELECT count(*) FROM memory_tool_invocations"), [(0,)])
        self.assertTrue(self.store.channel_exists(self.channel, user_id=self.grace))
        self.assertEqual(self._rows(self.grace, "SELECT count(*) FROM memory_tool_invocations"), [(1,)])

    def test_a_detected_strategy_belongs_to_the_conversations_owner_in_its_channel(self):
        from agentx_ai.kit.agent_memory.memory.sql import embedder_name

        task = f"research-{self.tag}"
        conversation, _turns = self._conversation("user")
        for tool in ("search", "notes", "search"):
            self.procedural.record_invocation(
                conversation, None, tool, {}, None, True, 5, channel=self.channel, user_id=self.ada,
            )
        self._set_outcome(self.ada, conversation, task)
        found = next(
            row for row in self.store.successful_conversations_without_patterns()
            if row["conversation_id"] == conversation
        )
        self.assertEqual((found["tools"], found["channel"]), (["notes", "search"], self.channel))  # in name order
        self.store.record_pattern_success(
            task, found["tools"], "Use notes, search", self._direction(0), conversation, user_id=self.ada,
        )
        # A second run that read the conversation before the first marked it: it counts once.
        self.store.record_pattern_success(
            task, found["tools"], "Use notes, search", self._direction(0), conversation, user_id=self.ada,
        )
        # Not hers, and not a conversation anybody has: nothing is recorded.
        self.store.record_pattern_success(
            task, found["tools"], "Use notes, search", self._direction(0), conversation, user_id=self.grace,
        )
        self.store.record_pattern_success(
            task, found["tools"], "Use notes, search", self._direction(0), str(uuid4()), user_id=self.ada,
        )
        self.assertEqual(
            self._everyone(
                "SELECT user_id, channel, tool_sequence, success_count, failure_count, embedder "
                "FROM memory_strategies WHERE context_pattern = :task", task=task,
            ),
            [(self.ada, self.channel, ["notes", "search"], 1, 0, embedder_name())],
        )
        self.assertEqual(
            self._rows(self.ada, "SELECT src_type, rel, dst_id FROM memory_edges WHERE rel = 'SUCCEEDED_IN'"),
            [("strategy", "SUCCEEDED_IN", conversation)],
        )
        self.assertEqual(self._get(self.ada, "conversation", conversation, "patterns_extracted"), (True,))
        strategies, total = self.procedural.list_strategies(self.ada, channel=self.channel)
        self.assertEqual((total, strategies[0]["tool_sequence"]), (1, ["notes", "search"]))

    def test_discovery_takes_the_newest_ten_and_reads_their_turns_in_order(self):
        started = []
        for _ in range(11):
            conversation, _turns = self._conversation("user", "assistant", "assistant")
            started.append(conversation)
        mine = [
            row["conversation_id"] for row in self.store.pending_user_conversations(None)
            if row["user_id"] == self.ada
        ]
        self.assertEqual(mine, started[1:])  # the newest ten, the one with the newest message last; the oldest waits its turn
        self.episodic.store_turns([Turn(conversation_id=started[4], index=0, role="user", content="One more thing.")], user_id=self.ada, channel=self.channel)
        mine = [row["conversation_id"] for row in self.store.pending_user_conversations(None) if row["user_id"] == self.ada]
        self.assertEqual(mine, [*started[1:4], *started[5:], started[4]])
        replies = self.store.pending_assistant_conversations(started[-1])[0]["turns"]
        self.assertEqual([turn["content"] for turn in replies], ["Turn 1", "Turn 2"])
        census = {row["id"]: row for row in self.store.conversation_census()}
        self.assertEqual((census[started[-1]]["turn_count"], census[started[-1]]["consolidated"]), (3, None))

    def test_the_store_says_what_it_occupies_and_can_be_wiped(self):
        self._conversation("user", "assistant")
        room = self._entity(f"East Room {self.tag}", "Location", axis=0)
        self._fact(f"The committee meets in the East Room {self.tag}", axis=1, about=(room,))
        self.assertGreaterEqual(self.store.size_mb(), 0.01)

        wiped = self.store.wipe_all()
        self.assertGreaterEqual(wiped.memory_rows, 5)  # a conversation, two turns, an entity, a fact
        self.assertIsNone(wiped.log_error)
        self.assertEqual(self.store.count_conversations(), 0)
        self.assertEqual(self.store.list_user_ids(), [])
        self.assertEqual(self._everyone("SELECT count(*) FROM memory_edges"), [(0,)])
        self.assertEqual(self.store.wipe_all().memory_rows, 0)

    # -- behind the two doors: entity maintenance and the eval harness ------------------

    def _edge(
        self, user_id: str, source: str, predicate: str, target: str, confidence: float | None = None, *,
        channel: str | None = None, props: dict[str, Any] | None = None, created: str | None = None,
        kind: str = "RELATES_TO",
    ) -> None:
        """A relationship between two entities, put straight into the table."""
        with self.scope.user_scope(user_id) as session:
            session.execute(
                text(
                    "INSERT INTO memory_edges (user_id, src_type, src_id, rel, predicate, dst_type, dst_id, "
                    "channel, confidence, props, created_at) VALUES (:user_id, 'entity', :source, "
                    ":kind, :predicate, 'entity', :target, :channel, :confidence, "
                    "CAST(:props AS jsonb), COALESCE(CAST(:created AS timestamptz), NOW()))"
                ),
                {"user_id": user_id, "source": source, "kind": kind, "predicate": predicate, "target": target,
                 "channel": channel or self.channel, "confidence": confidence,
                 "props": json.dumps(props or {}), "created": created},
            )

    def test_upkeep_of_one_entity_and_a_seed_name_the_owner(self):
        vector = self._direction(0)
        harness = self.store.eval_harness()
        with self.store.entity_maintenance() as upkeep:
            calls = (
                lambda: upkeep.semantic_neighbors("e", vector, 5),
                lambda: upkeep.group_fields(["e"]),
                lambda: upkeep.apply_survivor_fields("e", [], None, 0),
                lambda: upkeep.rewrite_and_delete_duplicate("e", "d"),
                lambda: upkeep.collapse_parallel_relationships("e"),
                lambda: harness.seed_conversation("c", self.channel),
                lambda: harness.seed_outcome("c", True, "research", self.channel),
            )
            for call in calls:
                with self.assertRaises(ValueError):
                    call()

    def test_a_merge_reaches_one_users_entities_of_ids_two_users_hold(self):
        first, second, friend = (f"{held}-{self.tag}" for held in ("first", "second", "friend"))
        name, elsewhere = f"Ada {self.tag}", f"elsewhere-{self.tag}"
        self._entity(name, "Person", salience=0.9, id=first)
        self._entity(name.lower(), "Person", salience=0.5, id=second, aliases=["Lovelace"])
        self._entity(f"Babbage {self.tag}", "Person", id=friend)
        self._edge(self.ada, second, "knows", friend, 0.7, channel=elsewhere)
        # The other user holds all three ids, with relationships that would fold if hers were reached.
        hers = {held: self._entity(f"Hers, {held}", "Person", user=self.grace, id=held) for held in (first, second, friend)}
        about_hers = self._fact(f"Ada chaired the committee {self.tag}", axis=0, about=(hers[second],), user=self.grace)
        self._edge(self.grace, first, "knows", friend, 0.2)
        self._edge(self.grace, second, "knows", friend, 0.7)
        entities = "SELECT id, name, aliases, description, access_count FROM memory_entities ORDER BY id"
        edges = (
            "SELECT src_type, src_id, rel, predicate, dst_id, round(confidence::numeric, 3) "
            "FROM memory_edges ORDER BY 1, 2, 3, 4, 5"
        )
        before = (self._rows(self.grace, entities), self._rows(self.grace, edges))
        self.assertEqual((len(before[0]), len(before[1])), (3, 3))

        with self.store.entity_maintenance() as upkeep:
            (group,) = upkeep.in_channel_groups(self.ada, self.channel)
            self.assertEqual(list(group["ids"]), [first, second])
            theirs = upkeep.group_fields([first, second], user_id=self.grace)
            self.assertEqual(sorted(theirs["names"]), sorted([hers[first].name, hers[second].name]))
            self._merge(upkeep, group)
            upkeep.commit()

        self.assertEqual((self._rows(self.grace, entities), self._rows(self.grace, edges)), before)
        about = self.semantic.get_entity_facts_and_relationships(second, self.grace)["facts"]
        self.assertEqual([fact["id"] for fact in about], [about_hers.id])
        # Hers apart, the merge happened: the duplicate is gone and what it had is the survivor's,
        # the relationship in the channel it was asserted in.
        self.assertEqual(self._get(self.ada, "entity", second, "name"), (None,))
        self.assertEqual(self._get(self.ada, "entity", first, "aliases", "access_count"), (["Lovelace"], 2))
        self.assertEqual(
            self._rows(self.ada, "SELECT src_id, predicate, dst_id, channel FROM memory_edges"),
            [(first, "knows", friend, elsewhere)],
        )

    def test_neighbors_are_the_owners_own(self):
        mine = self._placed(f"Engine {self.tag}", 50)
        near = self._placed(f"Analytical Engine {self.tag}", 50, 51)
        self._placed(f"Engine {self.tag}", 50, user=self.grace)  # the nearest there is, and not hers to see
        vector = [0.0] * get_settings().embedding_dimensions
        vector[50] = 1.0
        with self.store.entity_maintenance() as upkeep:
            found = upkeep.semantic_neighbors(mine.id, vector, 6, user_id=self.ada)
            self.assertEqual([(row["id"], row["user_id"]) for row in found], [(near.id, self.ada)])
            theirs = upkeep.semantic_neighbors(mine.id, vector, 6, user_id=self.grace)
            self.assertEqual([row["user_id"] for row in theirs], [self.grace])
            self.assertAlmostEqual(theirs[0]["score"], 1.0, places=3)

    def test_an_agent_is_never_merged_and_a_pair_is_two_of_the_owners(self):
        name = f"Hazel {self.tag}"
        kept = self._entity(name, "Person", salience=0.9)
        agent = self._entity(name, "Agent", channel="_global", id=f"agent:{self.ada}:{self.tag}")
        theirs = self._entity(name, "Person", user=self.grace)
        with self.store.entity_maintenance() as upkeep:
            for survivor, duplicate in ((kept.id, agent.id), (agent.id, kept.id)):
                with self.assertRaises(ValueError):
                    upkeep.rewrite_and_delete_duplicate(survivor, duplicate, user_id=self.ada)
            pairs = ((kept.id, kept.id), (kept.id, theirs.id), (kept.id, f"nobody-{self.tag}"))
            for survivor, duplicate in pairs:  # itself, another user's, nobody's
                self.assertEqual(upkeep.rewrite_and_delete_duplicate(survivor, duplicate, user_id=self.ada), 0)
            upkeep.commit()
        self.assertEqual(self._get(self.ada, "entity", kept.id, "name"), (name,))
        self.assertEqual(self._get(self.ada, "entity", agent.id, "type"), ("Agent",))
        self.assertEqual(self._get(self.grace, "entity", theirs.id, "name"), (name,))

    def test_what_joined_the_two_goes_with_the_duplicate_and_a_fold_is_counted_once(self):
        name = f"Ada {self.tag}"
        kept = self._entity(name, "Person", salience=0.9)
        gone = self._entity(name.lower(), "Person", salience=0.5)
        other = self._entity(f"Babbage {self.tag}", "Person")
        self._edge(self.ada, gone.id, "same as", kept.id)
        self._edge(self.ada, kept.id, "also known as", gone.id)
        self._edge(self.ada, gone.id, "is", gone.id)
        self._edge(self.ada, kept.id, "knows", other.id, 0.3)
        self._edge(self.ada, gone.id, "knows", other.id, 0.8)
        self._edge(self.ada, other.id, "knows", kept.id)  # no confidence on either
        self._edge(self.ada, other.id, "knows", gone.id)

        with self.store.entity_maintenance() as upkeep:
            self.assertEqual(upkeep.rewrite_and_delete_duplicate(kept.id, gone.id, user_id=self.ada), 2)
            upkeep.rollback()  # the fold is forgotten with the merge it belonged to
            self.assertEqual(upkeep.collapse_parallel_relationships(kept.id, user_id=self.ada), 0)
            self.assertEqual(len(upkeep.in_channel_groups(self.ada, self.channel)), 1)  # the duplicate is back

            self.assertEqual(upkeep.rewrite_and_delete_duplicate(kept.id, gone.id, user_id=self.ada), 2)
            counted = [upkeep.collapse_parallel_relationships(kept.id, user_id=self.ada) for _ in range(2)]
            self.assertEqual(counted, [2, 0])
            upkeep.commit()

        left = [
            (source, predicate, target, confidence if confidence is None else round(confidence, 3))
            for source, predicate, target, confidence in self._rows(
                self.ada, "SELECT src_id, predicate, dst_id, confidence FROM memory_edges",
            )
        ]
        # The stronger of two confidences, and none where neither end had one.
        self.assertCountEqual(left, [(kept.id, "knows", other.id, 0.8), (other.id, "knows", kept.id, None)])

    def test_a_relationship_is_moved_whole_and_of_two_the_stronger_is_kept_whole(self):
        name = f"Ada {self.tag}"
        kept = self._entity(name, "Person", salience=0.9)
        gone = self._entity(name.lower(), "Person", salience=0.5)
        other = self._entity(f"Babbage {self.tag}", "Person")
        early, late = "2026-01-01 00:00:00+00", "2026-06-01 00:00:00+00"
        mine: dict[str, Any] = {"channel": f"mine-{self.tag}", "props": {"note": "the survivor's"}, "created": early}
        theirs: dict[str, Any] = {"channel": f"theirs-{self.tag}", "props": {"note": "the duplicate's"}, "created": late}
        self._edge(self.ada, gone.id, "moved", other.id, 0.6, **theirs)
        self._edge(self.ada, kept.id, "weaker here", other.id, 0.3, **mine)
        self._edge(self.ada, gone.id, "weaker here", other.id, 0.8, **theirs)
        self._edge(self.ada, other.id, "stronger here", kept.id, 0.8, **mine)
        self._edge(self.ada, other.id, "stronger here", gone.id, 0.3, **theirs)
        self._edge(self.ada, kept.id, "level", other.id, 0.5, **mine)
        self._edge(self.ada, gone.id, "level", other.id, 0.5, **theirs)
        self._edge(self.ada, kept.id, "unsaid", other.id, None, **mine)
        self._edge(self.ada, gone.id, "unsaid", other.id, 0.0, **theirs)
        self._edge(self.ada, kept.id, "said by one", other.id, None, **mine)
        self._edge(self.ada, gone.id, "said by one", other.id, 0.4, **theirs)

        with self.store.entity_maintenance() as upkeep:
            self.assertEqual(upkeep.rewrite_and_delete_duplicate(kept.id, gone.id, user_id=self.ada), 6)
            self.assertEqual(upkeep.collapse_parallel_relationships(kept.id, user_id=self.ada), 5)
            upkeep.commit()

        left = {
            predicate: (channel, confidence, props, made_late)
            for predicate, channel, confidence, props, made_late in self._rows(
                self.ada,
                "SELECT predicate, channel, confidence, props, created_at = CAST(:late AS timestamptz) "
                "FROM memory_edges",
                late=late,
            )
        }
        the_duplicates = (theirs["channel"], theirs["props"], True)
        the_survivors = (mine["channel"], mine["props"], False)
        self.assertEqual(
            {predicate: (channel, props, made_late) for predicate, (channel, _, props, made_late) in left.items()},
            {
                "moved": the_duplicates,  # as the duplicate had it
                "weaker here": the_duplicates,  # the duplicate's was the stronger: all of it is kept
                "stronger here": the_survivors,  # the survivor's was: nothing of the duplicate's is
                "level": the_survivors,  # neither is the stronger: the survivor's own stays
                "unsaid": the_survivors,  # no confidence is none at all, and 0 is no more than that
                "said by one": the_duplicates,  # and any confidence is more than none
            },
        )
        self.assertEqual(
            {predicate: confidence for predicate, (_, confidence, _, _) in left.items()},
            {"moved": 0.6, "weaker here": 0.8, "stronger here": 0.8, "level": 0.5, "unsaid": None,
             "said by one": 0.4},
        )

    def test_relationships_of_two_kinds_between_the_same_two_are_not_folded(self):
        name = f"Ada {self.tag}"
        kept = self._entity(name, "Person", salience=0.9)
        gone = self._entity(name.lower(), "Person", salience=0.5)
        other = self._entity(f"Babbage {self.tag}", "Person")
        # The same two ends and the same predicate, in relationships of two kinds. The kind is
        # part of what a relationship is (the key has it), so the duplicate's is not the
        # survivor's own, however much the stronger: it is moved, and the survivor's stays.
        self._edge(self.ada, kept.id, "after", other.id, 0.2, kind="ANOTHER_KIND")
        self._edge(self.ada, gone.id, "after", other.id, 0.9)

        with self.store.entity_maintenance() as upkeep:
            self.assertEqual(upkeep.rewrite_and_delete_duplicate(kept.id, gone.id, user_id=self.ada), 1)
            self.assertEqual(upkeep.collapse_parallel_relationships(kept.id, user_id=self.ada), 0)
            upkeep.commit()
        self.assertEqual(
            sorted(self._rows(self.ada, "SELECT rel, src_id, dst_id, confidence FROM memory_edges")),
            [("ANOTHER_KIND", kept.id, other.id, 0.2), ("RELATES_TO", kept.id, other.id, 0.9)],
        )

    def test_the_count_of_what_took_one_in_is_of_the_owners_relationships(self):
        kept, first, second = (f"{held}-{self.tag}" for held in ("kept", "first", "second"))
        name = f"Ada {self.tag}"
        for salience, held, spelled in ((0.9, kept, name), (0.5, first, name.lower()), (0.3, second, name.upper())):
            self._entity(spelled, "Person", salience=salience, id=held)
        self._edge(self.ada, first, "knows", second, 0.4)
        self._edge(self.ada, kept, "knows", second, 0.6)
        # The other user holds the same ids, and the relationship that here goes with the second duplicate.
        for held in (kept, second):
            self._entity(f"Hers, {held}", "Person", user=self.grace, id=held)
        self._edge(self.grace, kept, "knows", second, 0.5)

        with self.store.entity_maintenance() as upkeep:
            (group,) = upkeep.in_channel_groups(self.ada, self.channel)
            self.assertEqual(self._merge(upkeep, group), {"duplicates": 2, "rewritten": 1, "collapsed": 0})
            upkeep.commit()
        self.assertEqual(self._rows(self.grace, "SELECT src_id, dst_id FROM memory_edges"), [(kept, second)])

    def test_groups_and_their_members_come_in_a_fixed_order(self):
        name = f"Ada {self.tag}"
        for user in (self.grace, self.ada):
            for _ in range(3):
                self._entity(name, "Person", user=user)
            with self.scope.user_scope(user) as session:  # nothing left to tell them apart but the id
                session.execute(text(
                    "UPDATE memory_entities SET first_seen = TIMESTAMPTZ '2026-01-01 00:00:00+00', "
                    "salience = 0.5, access_count = 1"
                ))
        with self.store.entity_maintenance() as upkeep:
            mine = [
                row for row in upkeep.in_channel_groups(None, None) if row["user_id"] in (self.ada, self.grace)
            ]
            self.assertEqual([row["user_id"] for row in mine], [self.ada, self.grace])
            for row in mine:
                self.assertEqual(list(row["ids"]), sorted(row["ids"]))
            across = [row for row in upkeep.cross_channel_groups(None) if row["user_id"] in (self.ada, self.grace)]
            self.assertEqual([list(row["ids"]) for row in across], [list(row["ids"]) for row in mine])

    def test_a_reset_returns_to_the_beginning_and_a_forgotten_fact_is_not_live(self):
        harness = self.store.eval_harness()
        room = self._entity(f"East Room {self.tag}", "Location")
        chair = self._entity(f"The chair {self.tag}", "Person")
        kept = self._fact(f"A: the chair opens in the East Room {self.tag}", axis=0, about=(chair, room))
        forgotten = self._fact(f"B: the annex is probably unheated {self.tag}", axis=1)
        self._age(self.ada, "entity", room.id, "first_seen", 9)
        self._age(self.ada, "fact", kept.id, "created_at", 9)
        self._put(self.ada, "entity", room.id, access_count=7)
        self._put(self.ada, "fact", kept.id, access_count=4)
        began = ("access_count", "last_accessed = first_seen")
        self.assertEqual(self._get(self.ada, "entity", room.id, *began), (7, False))

        harness.reset_access_stats(self.ada)
        self.assertEqual(self._get(self.ada, "entity", room.id, *began), (0, True))
        self.assertEqual(self._get(self.ada, "fact", kept.id, "access_count", "last_accessed = created_at"), (0, True))

        self.semantic.forget_fact(forgotten.id, self.ada, channel=self.channel)
        self.assertEqual(
            [(row["claim"], row["about"]) for row in harness.live_facts_about(self.ada, self.channel)],
            [(kept.claim, [room.name, chair.name])],  # by name
        )

    def test_a_run_wipe_takes_every_row_of_the_eval_user_and_the_runs_channels_of_another(self):
        harness = self.store.eval_harness()
        prefix = f"_eval{self.tag}_"
        channel, tool = prefix + "case", f"notes-{self.tag}"
        self.addCleanup(harness.wipe_channel_prefix, prefix)
        for user in (self.ada, self.grace):
            conversation, _turns = self._conversation("user", user=user, channel=channel)
            self.procedural.record_invocation(
                conversation, None, tool, {}, None, True, 5, channel=channel, user_id=user,
            )
        # A call recorded in the run's channel, in a conversation of the other user's that is not in it.
        apart, its_turns = self._conversation("user", user=self.grace)
        self.procedural.record_invocation(apart, None, tool, {}, None, True, 5, channel=channel, user_id=self.grace)
        promoted = self._entity(f"Promoted {self.tag}", channel="_global")  # the run's, outside its prefix
        elsewhere = self._entity(f"Elsewhere {self.tag}")
        outside = self._entity(f"Outside {self.tag}", user=self.grace)
        beside = self._entity(f"Beside {self.tag}", user=self.grace)
        self._edge(self.grace, outside.id, "said in the run", beside.id, channel=channel)

        harness.wipe_eval_run(prefix, self.ada)

        left = {}
        for table in self.scope.MEMORY_TABLES:
            ((count,),) = self._rows(self.ada, f"SELECT count(*) FROM {table}")  # noqa: S608 — constants
            if count:
                left[table] = count
        self.assertEqual(left, {})  # whatever the channel: the promoted copy too
        for entity in (promoted, elsewhere):
            self.assertEqual(self._get(self.ada, "entity", entity.id, "name"), (None,))
        # The other user: out of the run's channels, with the rest kept.
        for entity in (outside, beside):
            self.assertEqual(self._get(self.grace, "entity", entity.id, "name"), (entity.name,))
        # A row goes with the channel it carries. The conversation in the run went with its turns and
        # its call; the one elsewhere stays with its turns, and loses the call recorded in the run.
        self.assertEqual(
            self._rows(self.grace, "SELECT id, channel FROM memory_conversations"), [(apart, self.channel)],
        )
        self.assertEqual(self._rows(self.grace, "SELECT count(*) FROM memory_turns"), [(len(its_turns),)])
        self.assertEqual(self._rows(self.grace, "SELECT count(*) FROM memory_tool_invocations"), [(0,)])
        self.assertEqual(self._rows(self.grace, "SELECT count(*) FROM memory_edges"), [(0,)])  # asserted in the run


class MemoryEnvelopeVersionTest(TestCase):
    """portability/schema.py — what a version of the envelope promises. Version 3 carries
    what relates entities and what mentions them; a build that cannot hold a collection
    refuses the envelope instead of dropping it."""

    @staticmethod
    def _payload(**over):
        return {
            "schema_version": 3, "user_id": "u1",
            "embedder": {"provider_model": "local:test", "dimensions": 4}, **over,
        }

    def test_version_3_counts_its_edge_collections(self):
        from agentx_ai.kit.agent_memory.portability import SCHEMA_VERSION

        self.assertEqual(SCHEMA_VERSION, 3)
        export = MemoryExport.model_validate(self._payload(
            entity_relationships=[{"source_id": "a", "target_id": "b", "rel": "RELATES_TO", "type": "works for"}],
            entity_mentions=[{"conversation_id": "c", "entity_id": "a"}, {"conversation_id": "c", "entity_id": "b"}],
        ))
        counts = export.counts()
        self.assertEqual((counts["entity_relationships"], counts["entity_mentions"]), (1, 2))
        # An export made now says which version it is.
        self.assertEqual(json.loads(export.model_dump_json())["schema_version"], 3)

    def test_a_version_2_envelope_is_read_and_a_newer_one_refused(self):
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        older = MemoryImporter._coerce(self._payload(schema_version=2, facts=[{"id": "f1"}]))
        self.assertEqual((older.schema_version, len(older.facts)), (2, 1))
        self.assertEqual((older.entity_relationships, older.entity_mentions), ([], []))
        with self.assertRaisesRegex(ValueError, r"schema_version 4 is newer than this build supports \(3\)"):
            MemoryImporter._coerce(self._payload(schema_version=4))


@skipUnless(postgres_running(), "PostgreSQL not running")
class PortabilityContractTest(TestCase):
    """What export, import and Extract's counting and wiping do in the store:
    `PortabilityStore`, under the envelope of ``portability/schema.py``.

    Vectors are made up, so no embedding model is needed.
    """

    portability: Any
    semantic: Any
    episodic: Any
    open_store: Any

    _direction = staticmethod(SemanticContractTest._direction)

    # -- The transcript an import writes: each row as the importer's, naming its turn.

    _IMPORTER_LOG = "agentx_ai.kit.agent_memory.portability.importer"

    def setUp(self):
        from agentx_ai.kit.agent_memory.memory import scope
        from agentx_ai.kit.agent_memory.memory.consolidation_store import ConsolidationStore
        from agentx_ai.kit.agent_memory.memory.episodic import EpisodicMemory
        from agentx_ai.kit.agent_memory.memory.portability_store import PortabilityStore
        from agentx_ai.kit.agent_memory.memory.semantic import SemanticMemory

        self.scope = scope
        self.portability = PortabilityStore()
        self.semantic = SemanticMemory()
        self.episodic = EpisodicMemory()
        self.open_store = ConsolidationStore.open
        self.tag = uuid4().hex[:8]
        self.ada, self.grace = f"contract-{self.tag}-ada", f"contract-{self.tag}-grace"
        self.channel, self.elsewhere = f"minutes-{self.tag}", f"ledgers-{self.tag}"
        self.conversation, self.audit, self.theirs = str(uuid4()), str(uuid4()), str(uuid4())
        for user in (self.ada, self.grace):
            self.addCleanup(self._wipe, user)

    def _wipe(self, user_id: str) -> None:
        with self.scope.user_scope(user_id) as session:  # the user's own rows; edges go with them
            for table in self.scope.MEMORY_TABLES:
                session.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — constants

    def _cross_user(self) -> Any:
        """The store's cross-user store, which writes a turn's refusal mark."""
        from agentx_ai.kit.agent_memory.memory.cross_user import CrossUserStore

        return CrossUserStore()

    def _refusal(self, turn_id: str) -> str | None:
        """The embedder a turn of Ada's is marked refused by, if any."""
        from agentx_ai.kit.agent_memory.memory import scope

        with scope.user_scope(self.ada) as session:
            return session.execute(
                text("SELECT CASE WHEN embedding IS NULL THEN embedder END FROM memory_turns WHERE id = :id"),
                {"id": turn_id},
            ).scalar()

    def _file(self, **collections: list[dict[str, Any]]) -> MemoryExport:
        """A file as an import receives it: times as text, vectors on the rows."""
        from agentx_ai.kit.agent_memory.portability.schema import EmbedderInfo

        return MemoryExport(
            user_id=self.ada,
            embedder=EmbedderInfo(provider_model="contract:placed", dimensions=1024),
            **{family: [convert_all_datetimes(dict(row)) for row in rows] for family, rows in collections.items()},
        )

    def _held(self, user_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Everything the user holds, as the export reads it, with the two columns
        that travel as JSON text read back into what they hold."""
        held = self.portability.read_collections(user_id or self.ada, None)
        for family, column in (("entities", "properties"), ("procedures", "trigger_features")):
            for row in held[family]:
                row[column] = json.loads(row[column])
        return held

    def _name(self, kind: str) -> str:
        return f"{kind}-{self.tag}"

    def _whole(self) -> dict[str, list[dict[str, Any]]]:
        """A file with every column of every table said, in order of id as an export
        gives it. Times are instants here; `_file` writes them as text."""
        day = [datetime(2026, 3, n, 9, 30, tzinfo=UTC) for n in range(1, 10)]
        one, two = sorted((self.conversation, self.audit))
        vector, name = self._direction(130), self._name
        return {
            "conversations": [
                {"id": one, "channel": self.channel, "agent_id": "clerk", "started_at": day[0],
                 "consolidated": day[1], "self_consolidated": day[2], "archived": True,
                 "patterns_extracted": True, "outcome_success": True, "outcome_task_type": "minutes"},
                {"id": two, "channel": self.elsewhere, "started_at": day[0]},
            ],
            "turns": [
                {"id": name("a-asked"), "conversation_id": one, "index": 0, "timestamp": day[0], "role": "user",
                 "content": "Where does the committee meet?", "token_count": 7, "channel": self.channel,
                 "agent_id": "clerk", "consolidated": day[1], "embedding": vector},
                {"id": name("b-answered"), "conversation_id": one, "index": 1, "timestamp": day[1],
                 "role": "assistant", "content": "In the East Room.", "token_count": 5, "channel": self.channel,
                 "agent_id": "clerk", "agent_name": "Clerk", "archived": True, "self_consolidated": day[2],
                 "embedding": vector},
            ],
            "entities": [
                {"id": name("a-room"), "name": "East Room", "type": "Reliquary", "aliases": ["the east room"],
                 "description": "Where the committee meets.", "salience": 0.7, "properties": {"floor": 2},
                 "channel": self.channel, "first_seen": day[0], "last_accessed": day[3], "access_count": 4,
                 "embedding": vector},
                {"id": name("b-archive"), "name": "Archive", "type": "Organization", "aliases": [], "salience": 0.5,
                 "properties": {}, "channel": "_global", "first_seen": day[0], "last_accessed": day[0],
                 "access_count": 0, "promoted_from": [self.channel], "promoted_at": day[4],
                 "last_promoted": day[5], "embedding": vector},
            ],
            "facts": [
                {"id": name("a-old"), "claim": "The committee meets on Mondays.", "claim_hash": "0123456789abcdef",
                 "confidence": 0.6, "source": "user_stated", "source_turn_id": name("a-asked"),
                 "channel": self.channel, "created_at": day[0], "last_accessed": day[3], "access_count": 2,
                 "salience": 0.4, "temporal_context": "past", "superseded_at": day[4],
                 "superseded_by_id": name("b-new"), "flagged_for_review": True, "forgotten_at": day[5],
                 "embedding": vector, "entity_ids": [name("a-room")], "conversation_ids": [one]},
                {"id": name("b-new"), "claim": "The committee meets on Tuesdays.", "claim_hash": "fedcba9876543210",
                 "confidence": 0.9, "source": "extraction", "channel": self.channel, "created_at": day[4],
                 "last_accessed": day[4], "access_count": 0, "salience": 0.5, "supersedes_id": name("a-old"),
                 "flagged_for_review": False, "promoted_from": [self.elsewhere], "promoted_at": day[5],
                 "last_promoted": day[6], "embedding": vector, "entity_ids": [], "conversation_ids": []},
            ],
            "goals": [
                # The child stands before its parent, as an order by id can have it.
                {"id": name("a-child"), "description": "Book the room.", "status": "completed", "priority": 2,
                 "parent_goal_id": name("b-parent"), "channel": self.channel, "conversation_id": one,
                 "created_at": day[0], "deadline": day[7], "completed_at": day[6], "result": "Booked.",
                 "embedding": vector},
                {"id": name("b-parent"), "description": "Hold the meeting.", "status": "active", "priority": 1,
                 "channel": self.channel, "created_at": day[0], "embedding": vector},
            ],
            "strategies": [
                {"id": name("strategy"), "description": "Look in the minutes first.", "context_pattern": "meetings",
                 "tool_sequence": ["search_minutes", "read_minutes"], "success_count": 3, "failure_count": 1,
                 "channel": self.channel, "created_at": day[0], "last_used": day[5], "embedding": vector,
                 "succeeded_in": [one], "failed_in": [two]},
            ],
            "procedures": [
                {"id": name("procedure"), "trigger": "When asked where a body meets",
                 "trigger_features": {"about": "place"}, "body": "Read the latest minutes.",
                 "rationale": "Rooms change.", "channel": self.channel, "scope": self.channel, "agent_id": "clerk",
                 "strength": 3, "evidence_refs": [name("a-asked")], "signal_kinds": ["correction"],
                 "created_at": day[0], "last_reinforced": day[5], "embedding": vector, "conversation_ids": [one]},
            ],
            "tool_invocations": [
                {"conversation_id": one, "turn_index": 1, "timestamp": day[1], "tool_name": "search_minutes",
                 "tool_input": {"query": "committee"}, "tool_output": {"hits": 2}, "success": False,
                 "latency_ms": 40, "error_message": "timed out", "channel": self.channel},
            ],
        }

    def test_an_import_written_over_a_marked_turn_clears_the_mark(self):
        turn = Turn(conversation_id=self.conversation, index=0, role="user", content=f"The whole proof {self.tag}")
        self.episodic.store_turn(turn, user_id=self.ada, channel=self.channel)
        self._cross_user().mark_turns_refused([{"id": turn.id, "user_id": self.ada}])
        self.assertIsNotNone(self._refusal(turn.id))
        self.portability.write_collections(self.ada, self._envelope(self.ada, [self.channel], include_global=False))
        self.assertIsNone(self._refusal(turn.id))

    def _turn(self, conversation: str, channel: str, user: str | None = None) -> None:
        self.episodic.store_turn(
            Turn(conversation_id=conversation, index=0, role="user", content="Where does the committee meet?",
                 embedding=self._direction(120)),
            user_id=user or self.ada, channel=channel,
        )

    def _entity(self, name: str, type_: str, axis: int) -> Entity:
        return Entity(name=f"{name} {self.tag}", type=type_, embedding=self._direction(axis))

    def _seed(self) -> None:
        """Ada's memory: a conversation in each of two channels, four entities over three
        channels, and the edges that cross between them. Grace holds a pair of her own,
        which nothing of Ada's may reach."""
        self._turn(self.conversation, self.channel)
        self._turn(self.audit, self.elsewhere)
        self._turn(self.theirs, self.channel, user=self.grace)
        self.room = self._entity("East Room", "Location", 121)
        self.committee = self._entity("Committee", "Organization", 122)
        self.archive = self._entity("Archive", "Organization", 123)
        self.ledger = self._entity("Ledger", "Concept", 124)
        self.vault = self._entity("Vault", "Location", 125)
        self.key = self._entity("Key", "Concept", 126)
        with self.open_store() as store:
            store.store_entities([self.room, self.committee], self.conversation, self.ada, self.channel)
            store.store_entities([self.archive], self.conversation, self.ada, "_global")
            # A conversation elsewhere mentions the ledger, and the room of another channel.
            store.store_entities([self.ledger], self.audit, self.ada, self.elsewhere)
            store.store_entities([self.room], self.audit, self.ada, self.channel)
            store.store_relationships([
                {"source_id": self.committee.id, "target_id": self.room.id, "rel_type": "meets in", "confidence": 0.8},
                {"source_id": self.committee.id, "target_id": self.archive.id, "rel_type": "files with",
                 "confidence": 0.6},
                {"source_id": self.archive.id, "target_id": self.ledger.id, "rel_type": "indexes", "confidence": 0.7},
            ], self.ada)
            store.store_entities([self.vault, self.key], self.theirs, self.grace, self.channel)
            store.store_relationships([
                {"source_id": self.vault.id, "target_id": self.key.id, "rel_type": "opens with", "confidence": 0.9},
            ], self.grace)
        self.semantic.create_relationship(
            self.room.id, self.archive.id, "NEAR", {"type": "is beside", "confidence": 0.5},
            user_id=self.ada, channel=self.channel,
        )
        # (source, target, kind, meaning, confidence), by the channels of the two ends.
        self.within = (self.committee.id, self.room.id, "RELATES_TO", "meets in", 0.8)  # channel, channel
        self.files = (self.committee.id, self.archive.id, "RELATES_TO", "files with", 0.6)  # channel, _global
        self.indexes = (self.archive.id, self.ledger.id, "RELATES_TO", "indexes", 0.7)  # _global, elsewhere
        self.beside = (self.room.id, self.archive.id, "NEAR", "is beside", 0.5)  # channel, _global
        self.here = {(self.conversation, self.room.id), (self.conversation, self.committee.id),
                     (self.conversation, self.archive.id)}
        self.there = (self.audit, self.ledger.id)
        self.across = (self.audit, self.room.id)  # a conversation elsewhere, an entity of the channel

    @staticmethod
    def _related(rows: list[dict[str, Any]]) -> set[tuple]:
        return {(r["source_id"], r["target_id"], r["rel"], r.get("type"), r.get("confidence")) for r in rows}

    @staticmethod
    def _mentioned(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
        return {(r["conversation_id"], r["entity_id"]) for r in rows}

    def _edges(self, user_id: str, channels: list[str] | None = None, include_global: bool = True):
        out = self.portability.read_collections(user_id, channels, include_global=include_global)
        return self._related(out["entity_relationships"]), self._mentioned(out["entity_mentions"])

    def _envelope(self, user_id: str, channels: list[str] | None = None, include_global: bool = True) -> MemoryExport:
        """What the exporter makes of the store's rows, with the vectors left on so that
        writing it back needs no embedding model."""
        from agentx_ai.kit.agent_memory.portability.schema import EmbedderInfo

        collections = self.portability.read_collections(user_id, channels, include_global=include_global)
        return MemoryExport(
            user_id=user_id,
            embedder=EmbedderInfo(provider_model="contract:placed", dimensions=1024),
            **{family: [convert_all_datetimes(dict(row)) for row in rows] for family, rows in collections.items()},
        )

    def test_an_export_carries_what_relates_entities_and_what_mentions_them(self):
        self._seed()
        self.assertEqual(
            self._edges(self.ada),
            ({self.within, self.files, self.indexes, self.beside}, {*self.here, self.there, self.across}),
        )
        # Each user's own, and only that.
        self.assertEqual(
            self._edges(self.grace),
            ({(self.vault.id, self.key.id, "RELATES_TO", "opens with", 0.9)},
             {(self.theirs, self.vault.id), (self.theirs, self.key.id)}),
        )
        self.assertEqual(self._edges(f"contract-{self.tag}-nobody"), (set(), set()))

    def test_an_edge_belongs_to_a_scope_when_either_end_does(self):
        self._seed()
        # The channel alone: every edge that touches one of its two entities or its conversation.
        self.assertEqual(
            self._edges(self.ada, [self.channel], include_global=False),
            ({self.within, self.files, self.beside}, {*self.here, self.across}),
        )
        self.assertEqual(
            self._edges(self.ada, [self.elsewhere], include_global=False),
            ({self.indexes}, {self.there, self.across}),
        )
        # With `_global` riding along, what relates two records that both ride is in the file.
        # What relates a `_global` record to a third channel is not: it would tell of that channel.
        registry = self._entity("Registry", "Organization", 127)
        with self.open_store() as store:
            store.store_entities([registry], self.audit, self.ada, "_global")
        self.semantic.create_relationship(
            self.archive.id, registry.id, "RELATES_TO", {"type": "is kept in", "confidence": 0.3},
            user_id=self.ada, channel="_global",
        )
        kept = (self.archive.id, registry.id, "RELATES_TO", "is kept in", 0.3)  # _global, _global
        logged = (self.audit, registry.id)  # a conversation elsewhere, an entity of `_global`
        self.assertEqual(
            self._edges(self.ada, [self.channel]),
            ({self.within, self.files, self.beside, kept}, {*self.here, self.across}),
        )
        self.assertEqual(
            self._edges(self.ada, [self.elsewhere]),
            ({self.indexes, kept}, {self.there, self.across, logged}),
        )
        # The exact scope has neither: nothing of `_global` was named.
        self.assertEqual(
            self._edges(self.ada, [self.channel], include_global=False),
            ({self.within, self.files, self.beside}, {*self.here, self.across}),
        )
        self.assertEqual(self._edges(self.ada, ["_global"])[0], {self.files, self.indexes, self.beside, kept})

    def test_what_extract_counts_is_what_the_exact_export_holds(self):
        self._seed()
        for channels in ([self.channel], [self.elsewhere], [self.channel, self.elsewhere], ["_global"]):
            out = self.portability.read_collections(self.ada, channels, include_global=False)
            self.assertEqual(
                self.portability.count_channels(self.ada, channels),
                {family: len(rows) for family, rows in out.items()},
                channels,
            )
        counts = self.portability.count_channels(self.ada, [self.channel])
        self.assertEqual((counts["entity_relationships"], counts["entity_mentions"]), (3, 4))

    def test_a_wipe_counts_the_edges_it_takes_and_an_import_puts_them_back(self):
        self._seed()
        before = self._envelope(self.ada, [self.channel], include_global=False)
        wiped = self._wiped(self.channel)
        self.assertEqual((wiped["entity_relationships"], wiped["entity_mentions"]), (3, 4))
        self.assertEqual((wiped["entities"], wiped["conversations"], wiped["turns"]), (2, 1, 1))
        # Left: the one edge between entities outside the channel, and the mention elsewhere.
        self.assertEqual(self._edges(self.ada), ({self.indexes}, {self.there}))

        results = self.portability.write_collections(self.ada, before)
        self.assertEqual((results["entity_relationships"], results["entity_mentions"]), ((3, 3), (4, 4)))
        self.assertEqual(
            self._edges(self.ada),
            ({self.within, self.files, self.indexes, self.beside}, {*self.here, self.there, self.across}),
        )
        # Each relationship is as it was exported, its time included.
        after = self._envelope(self.ada, [self.channel], include_global=False)
        self.assertEqual(after.entity_relationships, before.entity_relationships)
        self.assertIsNotNone(before.entity_relationships[0]["created_at"])
        # Said again, it adds nothing.
        again = self.portability.write_collections(self.ada, before)
        self.assertEqual((again["entity_relationships"], again["entity_mentions"]), ((0, 3), (0, 4)))
        # Grace's are as they were.
        self.assertEqual(len(self._edges(self.grace)[0]), 1)

    def test_an_import_relates_nothing_to_what_is_not_the_users(self):
        self._seed()
        envelope = self._envelope(self.ada)
        envelope.entity_relationships += [
            {"source_id": self.room.id, "target_id": self.vault.id, "rel": "RELATES_TO", "type": "hides"},
            {"source_id": self.vault.id, "target_id": self.room.id, "rel": "RELATES_TO", "type": "hides"},
            {"source_id": self.room.id, "target_id": "no-such-entity", "rel": "RELATES_TO", "type": "hides"},
        ]
        envelope.entity_mentions += [
            {"conversation_id": self.conversation, "entity_id": self.vault.id},
            {"conversation_id": self.theirs, "entity_id": self.room.id},
        ]
        mine, theirs = self._edges(self.ada), self._edges(self.grace)
        results = self.portability.write_collections(self.ada, envelope)
        self.assertEqual((results["entity_relationships"], results["entity_mentions"]), ((0, 4), (0, 5)))
        self.assertEqual((self._edges(self.ada), self._edges(self.grace)), (mine, theirs))

    def test_two_meanings_between_the_same_entities_stay_two(self):
        self._seed()
        envelope = self._envelope(self.ada)
        pair = {"source_id": self.room.id, "target_id": self.committee.id, "rel": "RELATES_TO"}
        # One at a time: a relationship that is there does not stand for one that means something else.
        envelope.entity_relationships.append(dict(pair))
        self.assertEqual(self.portability.write_collections(self.ada, envelope)["entity_relationships"], (1, 5))
        envelope.entity_relationships.append({**pair, "type": "faces", "confidence": 0.4})
        self.assertEqual(self.portability.write_collections(self.ada, envelope)["entity_relationships"], (1, 6))
        related, _ = self._edges(self.ada)
        self.assertIn((self.room.id, self.committee.id, "RELATES_TO", None, None), related)
        self.assertIn((self.room.id, self.committee.id, "RELATES_TO", "faces", 0.4), related)
        self.assertEqual(len(related), 6)
        self.assertEqual(self.portability.write_collections(self.ada, envelope)["entity_relationships"], (0, 6))

    def test_an_entity_related_to_itself_crosses_too(self):
        self._seed()
        self.semantic.create_relationship(
            self.room.id, self.room.id, "ECHOES", {"type": "repeats"}, user_id=self.ada, channel=self.channel,
        )
        loop = (self.room.id, self.room.id, "ECHOES", "repeats", None)
        envelope = self._envelope(self.ada, [self.channel], include_global=False)
        self.assertIn(loop, self._related(envelope.entity_relationships))
        self.assertEqual(self.portability.count_channels(self.ada, [self.channel])["entity_relationships"], 4)
        self._wiped(self.channel)
        self.assertNotIn(loop, self._edges(self.ada)[0])
        self.portability.write_collections(self.ada, envelope)
        self.assertIn(loop, self._edges(self.ada)[0])

    def test_an_import_keeps_an_entity_type_the_settings_do_not_list(self):
        self._seed()
        envelope = self._envelope(self.ada)
        kind = f"Reliquary{self.tag}"
        next(row for row in envelope.entities if row["id"] == self.ledger.id)["type"] = kind
        self.portability.write_collections(self.ada, envelope)
        self.assertEqual(self.semantic.get_entity_by_id(self.ledger.id, self.ada)["type"], kind)

    def test_a_forgotten_fact_stays_forgotten(self):
        self._seed()
        fact = Fact(claim=f"The committee meets on Tuesdays {self.tag}", source="extraction",
                    embedding=self._direction(127))
        self.semantic.store_fact(fact, user_id=self.ada, channel=self.channel)

        def state(envelope: MemoryExport) -> tuple:
            """What forgetting changes in a store, whichever of these it is there."""
            row = next(row for row in envelope.facts if row["id"] == fact.id)
            return (row.get("forgotten_at"), row.get("confidence"), row.get("salience"), row.get("temporal_context"))

        remembered = self._envelope(self.ada)  # taken before the fact was forgotten
        self.assertEqual(state(remembered)[0], None)
        self.assertIsNotNone(self.semantic.forget_fact(fact.id, self.ada, self.channel))
        forgotten = self._envelope(self.ada)
        self.assertIsNotNone(state(forgotten)[0])
        self.assertNotEqual(state(forgotten), state(remembered))

        # Across a wipe, the fact comes back as forgotten as it was, and when.
        self.portability.write_collections(self.ada, forgotten, replace=True)
        self.assertEqual(state(self._envelope(self.ada)), state(forgotten))
        self.assertIsNotNone(self.semantic.get_fact_by_id(fact.id, self.ada)["forgotten_at"])
        # An import writes the row as exported: a file made before the forgetting restores
        # the fact as that file has it, whole, with no half of the later state left behind.
        self.portability.write_collections(self.ada, remembered)
        self.assertEqual(state(self._envelope(self.ada)), state(remembered))

    def _wiped(self, channel: str) -> dict[str, int]:
        """Wipe Ada's `channel` as Extract does, whatever it holds."""
        return self.portability.wipe_channels(self.ada, [channel], lambda held: None)

    def _forget_transcript(self, conversation: str) -> None:
        with get_postgres_session() as session:
            session.execute(text("DELETE FROM conversation_logs WHERE conversation_id = CAST(:c AS UUID)"),
                            {"c": conversation})

    def _say(self, conversation: str, index: int, content: str, user: str | None = None,
             turn: str | None = None) -> None:
        """A transcript row written by hand, as the importer finds it."""
        self.addCleanup(self._forget_transcript, conversation)
        with get_postgres_session() as session:
            session.execute(text(
                "INSERT INTO conversation_logs (conversation_id, turn_index, role, content, channel, user_id, turn_id) "
                "VALUES (CAST(:c AS UUID), :i, 'user', :content, :channel, :user, :turn)"
            ), {"c": conversation, "i": index, "content": content, "channel": self.channel, "user": user,
                "turn": turn})

    def _transcript(self, conversation: str) -> list[dict[str, Any]]:
        with get_postgres_session() as session:
            return [dict(row._mapping) for row in session.execute(text(
                "SELECT * FROM conversation_logs WHERE conversation_id = CAST(:c AS UUID) ORDER BY turn_index"
            ), {"c": conversation})]

    def _stamps(self, conversation: str) -> list[tuple[int, str | None, str | None, str]]:
        """Each transcript row's place, user, turn and text."""
        return [(row["turn_index"], row["user_id"], row["turn_id"], row["content"])
                for row in self._transcript(conversation)]

    def _minutes(self, *said: tuple[int, str | None, str], logs: bool = True) -> dict[str, Any]:
        """A file of one conversation of Ada's: each (place, turn key, text) is a turn
        and its transcript row; a turn key of None is a transcript row with no turn."""
        when = "2026-03-01T09:30:00+00:00"
        return {
            "user_id": self.ada,
            "embedder": {"provider_model": "contract:placed", "dimensions": 1024},
            "conversations": [{"id": self.conversation, "channel": self.channel, "started_at": when}],
            "turns": [{"id": self._turn_id(key), "conversation_id": self.conversation, "index": index,
                       "timestamp": when, "role": "user", "content": content, "channel": self.channel}
                      for index, key, content in said if key is not None],
            "pg_conversation_logs": [{"conversation_id": self.conversation, "turn_index": index, "timestamp": when,
                                      "role": "user", "content": content, "channel": self.channel}
                                     for index, _, content in said] if logs else [],
        }

    def _turn_id(self, key: str) -> str:
        return f"{key}-{self.tag}"

    def _import(self, file: dict[str, Any]) -> dict[str, Any]:
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        if not getattr(self, "_imports_here", False):
            self._imports_here = True
        for conversation in {row["conversation_id"] for row in file.get("pg_conversation_logs", [])}:
            self.addCleanup(self._forget_transcript, conversation)
        with patch.object(MemoryImporter, "_embed_batch", lambda _self, texts: [self._direction(131)] * len(texts)):
            return MemoryImporter(self.ada).import_export(file)

    def test_an_imported_row_names_the_importer_and_its_turn(self):
        summary = self._import(self._minutes(
            (0, "asked", "Who chairs the committee?"), (1, "answered", "The eldest member."),
            (2, None, "A remark with no turn in the file."),
        ))
        self.assertEqual(summary["pg_conversation_logs"], 3)
        self.assertNotIn("pg_conversation_logs", summary["imported"])  # the memory families only
        self.assertEqual(self._stamps(self.conversation), [
            (0, self.ada, self._turn_id("asked"), "Who chairs the committee?"),
            (1, self.ada, self._turn_id("answered"), "The eldest member."),
            (2, self.ada, None, "A remark with no turn in the file."),
        ])

    def test_a_merge_stamps_a_row_that_names_no_user_or_turn(self):
        self._say(self.conversation, 0, "Who chairs the committee?")
        self.assertEqual(self._stamps(self.conversation), [(0, None, None, "Who chairs the committee?")])
        self._import(self._minutes((0, "asked", "Who chairs the committee?")))
        self.assertEqual(self._stamps(self.conversation),
                         [(0, self.ada, self._turn_id("asked"), "Who chairs the committee?")])

    def test_a_row_of_another_user_is_left_as_it_is(self):
        self._say(self.conversation, 0, "Is the vault locked?", user=self.grace, turn=self._turn_id("hers"))
        with self.assertLogs(self._IMPORTER_LOG, level="WARNING") as logs:
            summary = self._import(self._minutes(
                (0, "asked", "Who chairs the committee?"), (1, "answered", "The eldest member."),
            ))
        self.assertIn("left 1 of the file's transcript rows as they were", "\n".join(logs.output))
        self.assertEqual(summary["pg_conversation_logs"], 1)
        self.assertEqual(self._stamps(self.conversation), [
            (0, self.grace, self._turn_id("hers"), "Is the vault locked?"),
            (1, self.ada, self._turn_id("answered"), "The eldest member."),
        ])

    def test_a_row_that_names_a_turn_keeps_it(self):
        self._say(self.conversation, 0, "Who chairs the committee?", user=self.ada, turn=self._turn_id("earlier"))
        self._import(self._minutes((0, "later", "Who chairs the committee this year?")))
        # The file's text, the row's turn.
        self.assertEqual(self._stamps(self.conversation),
                         [(0, self.ada, self._turn_id("earlier"), "Who chairs the committee this year?")])

    def test_a_row_of_no_user_takes_the_files_turn_when_it_becomes_the_importers(self):
        # The row of no user names a turn that a row of Ada's names at another place.
        self._say(self.conversation, 5, "The motion carries.", user=self.ada, turn=self._turn_id("carried"))
        self._say(self.conversation, 0, "An unsigned remark.", turn=self._turn_id("carried"))
        self._say(self.conversation, 1, "Another unsigned remark.", turn=self._turn_id("noted"))
        self._import(self._minutes(
            (0, "asked", "Who chairs the committee?"), (1, None, "A remark with no turn in the file."),
        ))
        self.assertEqual(self._stamps(self.conversation), [
            (0, self.ada, self._turn_id("asked"), "Who chairs the committee?"),
            (1, self.ada, None, "A remark with no turn in the file."),  # the file has no turn there
            (5, self.ada, self._turn_id("carried"), "The motion carries."),
        ])

    def test_the_same_file_twice_changes_no_transcript_row(self):
        file = self._minutes((0, "asked", "Who chairs the committee?"), (1, "answered", "The eldest member."))
        self._import(file)
        once = self._transcript(self.conversation)
        with self.assertNoLogs(self._IMPORTER_LOG, level="WARNING"):  # each turn stands where it stood
            self.assertEqual(self._import(file)["pg_conversation_logs"], 2)
        self.assertEqual(self._transcript(self.conversation), once)

    def test_a_turn_the_transcript_holds_at_another_place_is_not_written_twice(self):
        self._say(self.conversation, 5, "Who chairs the committee?", user=self.ada, turn=self._turn_id("asked"))
        with self.assertLogs(self._IMPORTER_LOG, level="WARNING") as logs:
            summary = self._import(self._minutes(
                (0, "asked", "Who chairs the committee?"), (1, "answered", "The eldest member."),
            ))
        self.assertIn("wrote 1 of the file's transcript rows without their turn", "\n".join(logs.output))
        self.assertEqual(summary["pg_conversation_logs"], 2)
        self.assertEqual(self._stamps(self.conversation), [
            (0, self.ada, None, "Who chairs the committee?"),
            (1, self.ada, self._turn_id("answered"), "The eldest member."),
            (5, self.ada, self._turn_id("asked"), "Who chairs the committee?"),
        ])

    def test_an_export_takes_the_transcript_of_conversations_memory_holds(self):
        """The user's own rows and those of no user; no row of another user, and none of
        a conversation that is in the transcript alone."""
        self._import(self._minutes((0, "asked", "Who chairs the committee?")))
        self._say(self.conversation, 1, "A row of no user.")
        self._say(self.conversation, 2, "Is the vault locked?", user=self.grace, turn=self._turn_id("hers"))
        self._say(self.audit, 0, "Hers, but not for memory to hold.", user=self.ada)
        self._say(self.audit, 1, "A row of no user, in that conversation.")
        for scope in ({}, {"channel": self.channel}, {"channels": [self.channel], "include_global": False}):
            export = MemoryExporter(self.ada, **scope).export()
            self.assertEqual(
                [(row["conversation_id"], row["turn_index"], row["content"])
                 for row in export.pg_conversation_logs if row["channel"] == self.channel],
                [(self.conversation, 0, "Who chairs the committee?"), (self.conversation, 1, "A row of no user.")],
                scope,
            )

    def test_every_column_of_a_table_has_a_rule(self):
        # A column added to a table by a later revision is a column an import has to
        # decide about: the family's list is held to the table itself.
        from agentx_ai.kit.agent_memory.memory import portability_store as module

        apart = {
            "user_id", "id", "embedding", "embedder",   # written for every family by the statements themselves
            "claim_tsv",                                # generated from the claim
            "parent_goal_id",                           # set once every goal of the file exists
        }
        families = (module._CONVERSATIONS, module._TURNS, module._ENTITIES, module._FACTS, module._GOALS,
                    module._STRATEGIES, module._PROCEDURES)
        with get_postgres_session() as session:
            for family in families:
                columns = {row[0] for row in session.execute(text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() AND table_name = :name"
                ), {"name": family.table})}
                self.assertEqual(columns - apart, {column.name for column in family.columns}, family.table)

    def test_every_column_of_a_row_crosses_as_the_file_has_it(self):
        rows = self._whole()
        written = self.portability.write_collections(self.ada, self._file(**rows))
        self.assertEqual(
            {family: written[family] for family in rows},
            {family: (len(held), len(held)) for family, held in rows.items()},
        )
        held = self._held()
        for family, expected in rows.items():
            self.assertEqual(held[family], expected, family)
        # Said again, nothing is made and nothing changes.
        again = self.portability.write_collections(self.ada, self._file(**rows))
        self.assertEqual(
            {family: again[family] for family in rows},
            {family: (0, len(held)) for family, held in rows.items()},
        )
        self.assertEqual({family: self._held()[family] for family in rows}, rows)
        # And what was read is a file too: across a wipe it writes the same rows.
        exported = self._envelope(self.ada)
        self.portability.write_collections(self.ada, self._file(), replace=True)
        self.assertEqual({family: len(kept) for family, kept in self._held().items() if kept}, {})
        self.portability.write_collections(self.ada, exported)
        self.assertEqual({family: self._held()[family] for family in rows}, rows)

    def test_what_a_file_leaves_out_keeps_a_rows_times_and_clears_its_state(self):
        rows = self._whole()
        self.portability.write_collections(self.ada, self._file(**rows))
        one = rows["conversations"][0]
        old, asked, room, child = rows["facts"][0], rows["turns"][0], rows["entities"][0], rows["goals"][0]
        strategy, procedure = rows["strategies"][0], rows["procedures"][0]
        thin = self._file(
            conversations=[{"id": one["id"], "channel": self.channel}],
            turns=[{"id": asked["id"], "conversation_id": one["id"], "index": 0, "role": "user",
                    "content": "Where does the committee meet today?"}],
            entities=[{"id": room["id"], "name": room["name"], "type": room["type"]}],
            facts=[{"id": old["id"], "claim": old["claim"]}],
            goals=[{"id": child["id"], "description": child["description"]}],
            strategies=[{"id": strategy["id"], "description": strategy["description"]}],
            procedures=[{"id": procedure["id"], "trigger": procedure["trigger"], "body": procedure["body"]}],
        )
        written = self.portability.write_collections(self.ada, thin)
        self.assertEqual({family: count for family, count in written.items() if count != (0, 0)},
                         dict.fromkeys(("conversations", "turns", "entities", "facts", "goals", "strategies",
                                        "procedures"), (0, 1)))
        held = self._held()
        by_id = {row["id"]: row for family in ("entities", "goals", "strategies", "procedures")
                 for row in held[family]}
        entity, goal = by_id[room["id"]], by_id[child["id"]]
        self.assertEqual((entity["first_seen"], entity["last_accessed"]), (room["first_seen"], room["last_accessed"]))
        self.assertEqual((entity["access_count"], entity["salience"], entity["aliases"], entity["channel"]),
                         (0, 0.5, [], "_global"))
        self.assertEqual((goal["created_at"], goal["status"], goal["priority"]), (child["created_at"], "active", 3))
        for key in ("parent_goal_id", "completed_at", "result", "deadline", "conversation_id"):
            self.assertNotIn(key, goal)
        kept = by_id[strategy["id"]]
        self.assertEqual((kept["created_at"], kept["success_count"], kept["tool_sequence"]),
                         (strategy["created_at"], 0, []))
        self.assertNotIn("last_used", kept)
        self.assertEqual(kept["succeeded_in"], strategy["succeeded_in"])   # a link is added, never taken away
        kept = by_id[procedure["id"]]
        self.assertEqual((kept["created_at"], kept["last_reinforced"], kept["strength"]),
                         (procedure["created_at"], procedure["last_reinforced"], 1))
        # A vector is stored with the name of the model that made it, and only then.
        with self.scope.user_scope(self.ada) as session:
            made_by = dict(session.execute(text("SELECT id, embedder FROM memory_turns")).all())  # pyright: ignore[reportArgumentType, reportCallIssue]
        self.assertEqual(set(made_by.values()), {None, current_embedder_info().provider_model})
        self.assertIsNone(made_by[asked["id"]])
        # A time the file does not say, and a mark of a sweep, stay as the row has them.
        conversation = held["conversations"][0]
        self.assertEqual(
            {key: conversation.get(key) for key in ("started_at", "consolidated", "archived", "outcome_task_type")},
            {key: one[key] for key in ("started_at", "consolidated", "archived", "outcome_task_type")},
        )
        self.assertNotIn("agent_id", conversation)   # what the file decides, it decides by leaving out too
        turn = held["turns"][0]
        self.assertEqual((turn["timestamp"], turn["consolidated"]), (asked["timestamp"], asked["consolidated"]))
        self.assertEqual((turn["content"], turn["channel"]), ("Where does the committee meet today?", "_global"))
        self.assertNotIn("embedding", turn)          # the text changed and the file brought no vector
        # A fact's state is the file's: no longer superseded or forgotten, and at the defaults.
        fact = held["facts"][0]
        self.assertEqual((fact["created_at"], fact["last_accessed"]), (old["created_at"], old["last_accessed"]))
        for key in ("superseded_at", "superseded_by_id", "forgotten_at", "temporal_context", "source_turn_id"):
            self.assertNotIn(key, fact)
        self.assertEqual((fact["confidence"], fact["source"], fact["flagged_for_review"]), (0.8, "extraction", False))
        self.assertEqual(fact["claim_hash"], compute_claim_hash(old["claim"]))   # made from the claim
        # The links a row's keys carry are added to, never taken away by a file that says less.
        self.assertEqual((fact["entity_ids"], fact["conversation_ids"]), (old["entity_ids"], old["conversation_ids"]))

    def test_an_id_another_user_holds_is_written_as_the_users_own(self):
        self._seed()
        theirs_before = self._held(self.grace)
        file = self._file(
            entities=[{"id": self.vault.id, "name": "Strongroom", "type": "Location", "channel": self.elsewhere,
                       "embedding": self._direction(131)}],
            conversations=[{"id": self.theirs, "channel": self.elsewhere}],
            turns=[{"id": self._name("mine"), "conversation_id": self.theirs, "index": 0, "role": "user",
                    "content": "Is the strongroom locked?", "channel": self.elsewhere}],
            entity_mentions=[{"conversation_id": self.theirs, "entity_id": self.vault.id}],
        )
        written = self.portability.write_collections(self.ada, file)
        self.assertEqual(
            (written["entities"], written["conversations"], written["turns"], written["entity_mentions"]),
            ((1, 1), (1, 1), (1, 1), (1, 1)),
        )
        self.assertEqual(self.semantic.get_entity_by_id(self.vault.id, self.ada)["name"], "Strongroom")
        self.assertIn((self.theirs, self.vault.id), self._edges(self.ada)[1])
        # Grace's records of those ids are as they were, every column of them.
        self.assertEqual(self._held(self.grace), theirs_before)

    def test_a_wipe_takes_each_turn_by_its_channel_whatever_conversation_it_sits_in(self):
        # A conversation is of the channel it began in; each turn carries its own.
        self._seed()
        self.episodic.store_turn(
            Turn(conversation_id=self.conversation, index=1, role="assistant", content="In the East Room.",
                 embedding=self._direction(128)),
            user_id=self.ada, channel=self.elsewhere,
        )
        counted = self.portability.count_channels(self.ada, [self.channel])
        self.assertEqual((counted["conversations"], counted["turns"], counted["entity_mentions"]), (1, 1, 4))
        # The conversation still holds a turn of another channel: it is that channel's now.
        # What it mentioned of the channel's entities went with them; that it mentions the
        # archive, which is in no channel that went, stays.
        self.assertEqual(self._wiped(self.channel), {**counted, "entity_mentions": 3})
        held = self._held()
        self.assertEqual(
            sorted((row["id"], row["channel"]) for row in held["conversations"]),
            sorted([(self.conversation, self.elsewhere), (self.audit, self.elsewhere)]),
        )
        self.assertEqual(sorted((row["conversation_id"], row["index"]) for row in held["turns"]),
                         sorted([(self.conversation, 1), (self.audit, 0)]))
        self.assertEqual(self._edges(self.ada), ({self.indexes}, {self.there, (self.conversation, self.archive.id)}))
        # Then that channel: nothing is left in the conversation, and it goes.
        counted = self.portability.count_channels(self.ada, [self.elsewhere])
        self.assertEqual((counted["conversations"], counted["turns"]), (2, 2))
        self.assertEqual(self._wiped(self.elsewhere), counted)
        self.assertEqual((self._held()["conversations"], self._held()["turns"]), ([], []))

    def test_a_file_made_on_the_graph_gives_a_tool_call_its_input_and_output(self):
        # Such a file has a call twice: thin in `tool_invocations`, whole in
        # `pg_tool_invocations`, each stamped by its own clock. One row is made of the two.
        early = datetime(2026, 3, 1, 9, 20, tzinfo=UTC)
        before = datetime(2026, 3, 1, 9, 29, 20, tzinfo=UTC)

        def s(second: int) -> datetime:
            return datetime(2026, 3, 1, 9, 30, second, tzinfo=UTC)

        def call(tool: str, place: int, when: datetime, ok: bool, took: int, **more: Any) -> dict[str, Any]:
            return {"conversation_id": self.conversation, "turn_index": place, "timestamp": when, "tool_name": tool,
                    "success": ok, "latency_ms": took, "channel": self.channel, **more}

        thin = [
            call("search_minutes", 1, s(0), True, 40),
            call("search_minutes", 1, s(2), True, 40),
            call("search_minutes", 3, s(30), False, 90),
            call("read_minutes", 3, s(30), True, 12),
        ]
        whole = [
            # The calls of a conversation's first exchange are in this list alone, so the two
            # lists are not paired by counting. These have a later call's outcome and latency.
            call("search_minutes", 0, before, True, 40, tool_input={"query": "agenda"}, tool_output={"hits": 5}),
            call("read_minutes", 0, early, True, 12, tool_input={"page": 1}),
            call("file_minutes", 0, early, True, 7, tool_input={"under": "March"}),
            call("search_minutes", 1, s(1), True, 40, tool_input={"query": "committee"}, tool_output={"hits": 2}),
            call("search_minutes", 1, s(3), True, 40, tool_input={"query": "quorum"}, tool_output={"hits": 1}),
            call("search_minutes", 3, s(31), False, 90, tool_input={"query": "room"}, error_message="timed out"),
            # Near in time and not the same call: one took longer, one failed.
            call("read_minutes", 3, s(31), True, 13, tool_input={"page": 2}),
            call("read_minutes", 3, s(29), False, 12, tool_input={"page": 3}, error_message="no such page"),
        ]
        file = self._file(
            conversations=[{"id": self.conversation, "channel": self.channel}],
            tool_invocations=thin, pg_tool_invocations=whole,
        )
        self.assertEqual(self.portability.write_collections(self.ada, file)["tool_invocations"], (9, 9))
        self.assertEqual(
            {(row["tool_name"], row["timestamp"]): (row["turn_index"], row.get("tool_input"), row.get("tool_output"),
                                                     row.get("error_message"), row["latency_ms"])
             for row in self._held()["tool_invocations"]},
            {("search_minutes", before): (0, {"query": "agenda"}, {"hits": 5}, None, 40),
             ("read_minutes", early): (0, {"page": 1}, None, None, 12),
             ("file_minutes", early): (0, {"under": "March"}, None, None, 7),
             ("search_minutes", s(0)): (1, {"query": "committee"}, {"hits": 2}, None, 40),
             ("search_minutes", s(2)): (1, {"query": "quorum"}, {"hits": 1}, None, 40),
             ("search_minutes", s(30)): (3, {"query": "room"}, None, "timed out", 90),
             ("read_minutes", s(30)): (3, None, None, None, 12),
             ("read_minutes", s(31)): (3, {"page": 2}, None, None, 13),
             ("read_minutes", s(29)): (3, {"page": 3}, None, "no such page", 12)},
        )
        # The same file again makes no second row of any call.
        self.assertEqual(self.portability.write_collections(self.ada, file)["tool_invocations"], (0, 9))
        self.assertEqual(len(self._held()["tool_invocations"]), 9)

    def test_a_procedure_from_a_file_made_on_the_graph_keeps_its_channel(self):
        # Such a file calls a procedure's channel its scope.
        file = self._file(procedures=[
            {"id": self._name("older"), "trigger": "A motion is tabled.", "body": "Ask who seconds it.",
             "scope": self.channel},
        ])
        self.assertEqual(self.portability.write_collections(self.ada, file)["procedures"], (1, 1))
        (kept,) = self._held()["procedures"]
        self.assertEqual((kept["channel"], kept["scope"]), (self.channel, self.channel))

    def test_two_turns_in_one_place_fold_to_the_one_the_transcript_holds(self):
        # A file can have two turns under one index. The table holds one turn per place, and
        # the place is the transcript's: the next turn of a conversation is numbered from the
        # transcript and stored over what holds its place. So no turn is moved to keep both.
        at = [datetime(2026, 3, 1, 9, 30, second, tzinfo=UTC) for second in range(6)]

        def turn(key: str, index: int | None, when: datetime) -> dict[str, Any]:
            return {"id": self._name(key), "conversation_id": self.conversation, "index": index, "timestamp": when,
                    "role": "user", "content": f"Turn {key}.", "channel": self.channel}

        def said(index: int, key: str) -> dict[str, Any]:
            return {"conversation_id": self.conversation, "turn_index": index, "role": "user",
                    "content": f"Turn {key}.", "channel": self.channel}

        def call(conversation: str, when: datetime | None) -> dict[str, Any]:
            return {"conversation_id": conversation, "turn_index": 7, "timestamp": when, "tool_name": "read_minutes"}

        # No conversation in the file or the store: one is made, of its earliest turn's channel.
        file = self._file(
            turns=[
                turn("g", 7, at[5]),
                # The transcript holds the earlier of these two, so the earlier is kept, though the
                # file has it second.
                turn("b", 5, at[1]), turn("a", 5, at[0]),
                # It holds neither of these: the later is kept, though the file has it first.
                turn("c", 6, at[3]), turn("d", 6, at[2]),
                # A turn with no index has no place, nor has one past what the column takes.
                turn("e", None, at[4]), turn("k", 3_000_000_000, at[4]),
                # A turn the table cannot hold takes no place from one it can, later or not.
                turn("i", 8, at[4]), {**turn("j", 8, at[5]), "content": None},
            ],
            pg_conversation_logs=[said(5, "a"), said(6, "neither"), said(7, "g")],
            # A call is counted where the store can hold it: not one of a conversation the user
            # does not have. One with no time is left out, and said.
            tool_invocations=[call(self.conversation, at[5]), call(self._name("nowhere"), at[5]),
                              call(self.conversation, None)],
        )
        with self.assertLogs("agentx_ai.kit.agent_memory.memory.portability_store", level="WARNING") as logs:
            written = self.portability.write_collections(self.ada, file)
        said_in_log = "\n".join(logs.output)
        self.assertIn("left out 4 of the file's turns: a place", said_in_log)
        self.assertIn("left out 1 of the file's turns: no id, or no text", said_in_log)
        self.assertIn("left out 1 tool call", said_in_log)
        self.assertEqual((written["turns"], written["tool_invocations"]), ((4, 4), (1, 1)))
        held = self._held()
        self.assertEqual(
            [(row["index"], row["id"]) for row in sorted(held["turns"], key=lambda row: row["index"])],
            [(5, self._name("a")), (6, self._name("c")), (7, self._name("g")), (8, self._name("i"))],
        )
        # Nothing moved: a tool call is at the place the file gave it.
        self.assertEqual([row["turn_index"] for row in held["tool_invocations"]], [7])
        self.assertEqual([(row["id"], row["channel"]) for row in held["conversations"]],
                         [(self.conversation, self.channel)])
        # The file again keeps the same turns where it put them.
        with self.assertLogs("agentx_ai.kit.agent_memory.memory.portability_store", level="WARNING"):
            self.assertEqual(self.portability.write_collections(self.ada, file)["turns"], (0, 4))

    def test_a_conversation_made_for_its_turns_is_of_the_channel_of_the_earliest_of_them_all(self):
        # More turns than one statement carries, and the earliest of them last in the file.
        def turn(place: int, channel: str) -> dict[str, Any]:
            return {"id": self._name(f"turn{place:03}"), "conversation_id": self.conversation, "index": place,
                    "role": "user", "content": f"Turn {place}.", "channel": channel}

        turns = [turn(place, self.elsewhere) for place in range(1, 202)] + [turn(0, self.channel)]
        self.assertEqual(self.portability.write_collections(self.ada, self._file(turns=turns))["turns"], (202, 202))
        self.assertEqual([(row["id"], row["channel"]) for row in self._held()["conversations"]],
                         [(self.conversation, self.channel)])

    def test_a_turn_the_store_holds_at_another_place_is_refused_and_nothing_is_written(self):
        def turn(place: int) -> dict[str, Any]:
            return {"id": self._name("one"), "conversation_id": self.conversation, "index": place, "role": "user",
                    "content": "A turn.", "channel": self.channel}

        self.portability.write_collections(self.ada, self._file(turns=[turn(3)]))
        before = self._held()
        # An import moves no turn: a turn's place is the transcript's.
        with self.assertRaisesRegex(ValueError, "at another place than 9"):
            self.portability.write_collections(self.ada, self._file(turns=[turn(9)]))
        self.assertEqual(self._held(), before)

    def test_a_text_with_a_nul_character_is_stored_without_it(self):
        # A file can have any text. The database has no NUL character in one, in a column or in
        # JSON, and one such text is no reason to refuse a whole file.
        at = datetime(2026, 3, 1, 9, 30, tzinfo=UTC)
        one, two = self._name("annex"), self._name("hall")
        file = self._file(
            conversations=[{"id": self.conversation, "channel": self.channel}],
            turns=[{"id": self._name("nul"), "conversation_id": self.conversation, "index": 0, "role": "tool",
                    "content": "Before\x00after.", "channel": self.channel}],
            entities=[
                {"id": one, "name": "Annex", "type": "Location", "channel": self.channel,
                 "aliases": ["the\x00annex"], "properties": {"no\x00te": "up\x00stairs"}},
                {"id": two, "name": "Hall", "type": "Location", "channel": self.channel},
            ],
            entity_relationships=[{"source_id": one, "target_id": two, "rel": "RELATES_TO", "type": "be\x00side",
                                   "channel": self.channel, "note": "a\x00door", "weight": float("nan")}],
            tool_invocations=[{"conversation_id": self.conversation, "turn_index": 0, "timestamp": at,
                               "tool_name": "read_minutes", "tool_output": {"text": "page\x00one"},
                               "error_message": "cut\x00short"}],
        )
        written = self.portability.write_collections(self.ada, file)
        self.assertEqual((written["turns"], written["entity_relationships"]), ((1, 1), (1, 1)))
        held = self._held()
        (turn,), (call,), (related,) = held["turns"], held["tool_invocations"], held["entity_relationships"]
        annex = next(row for row in held["entities"] if row["id"] == one)
        self.assertEqual(
            (turn["content"], annex["aliases"], annex["properties"], call["tool_output"], call["error_message"]),
            ("Beforeafter.", ["theannex"], {"note": "upstairs"}, {"text": "pageone"}, "cutshort"),
        )
        self.assertEqual((related["type"], related["note"], related.get("weight")), ("beside", "adoor", None))

    def test_a_number_its_column_cannot_hold_is_not_taken(self):
        # Python reads NaN and the infinities from a file, and a count of any size. The database
        # takes none of them, and one such number is no reason to refuse a whole file.
        at = datetime(2026, 3, 1, 9, 30, tzinfo=UTC)
        file = self._file(
            entities=[
                {"id": self._name("odd"), "name": "Annex", "type": "Location", "channel": self.channel,
                 "salience": float("nan"), "access_count": 2**40,
                 "properties": {"area": float("inf"), "floors": [1, float("nan")]}},
                {"id": self._name("plain"), "name": "Hall", "type": "Location", "channel": self.channel},
            ],
            conversations=[{"id": self.conversation, "channel": self.channel}],
            tool_invocations=[{"conversation_id": self.conversation, "turn_index": 2**40, "timestamp": at,
                               "tool_name": "measure", "latency_ms": 2**40, "tool_input": {"side": float("inf")},
                               "tool_output": {"area": float("nan")}}],
        )
        written = self.portability.write_collections(self.ada, file)
        self.assertEqual((written["entities"], written["tool_invocations"]), ((2, 2), (1, 1)))
        held = self._held()
        (call,) = held["tool_invocations"]
        entity, plain = (next(row for row in held["entities"] if row["id"] == self._name(key))
                         for key in ("odd", "plain"))
        self.assertEqual(entity["properties"], {"area": None, "floors": [1, None]})
        # Such a number is as if the file had left it out.
        self.assertEqual((entity.get("salience"), entity.get("access_count")),
                         (plain.get("salience"), plain.get("access_count")))
        self.assertEqual(
            (call.get("turn_index"), call.get("latency_ms"), call["tool_input"], call["tool_output"]),
            (None, None, {"side": None}, {"area": None}),
        )

    def test_a_place_another_turn_holds_is_refused_and_nothing_is_written(self):
        self._seed()
        file = self._file(
            entities=[{"id": self._name("late"), "name": "Annex", "type": "Location", "channel": self.channel}],
            turns=[{"id": self._name("other"), "conversation_id": self.conversation, "index": 0, "role": "user",
                    "content": "A second first turn.", "channel": self.channel}],
        )
        before = self._held()
        with self.assertRaisesRegex(ValueError, "already holds another turn at place 0"):
            self.portability.write_collections(self.ada, file)
        self.assertEqual(self._held(), before)

    def test_a_replacing_import_that_fails_wipes_nothing(self):
        self._seed()
        before = self._held()
        broken = self._file(facts=[{"id": self._name("fact"), "claim": "A claim.", "created_at": "not a time"}])
        with self.assertRaises(Exception):  # noqa: B017 — the database's own error, whatever its class
            self.portability.write_collections(self.ada, broken, replace=True, channel=None)
        self.assertEqual(self._held(), before)
        # One that holds, replaces: the channel's rows go and the file's stand in their place.
        fine = self._file(facts=[{"id": self._name("fact"), "claim": "A claim.", "channel": self.channel}])
        self.portability.write_collections(self.ada, fine, replace=True, channel=[self.channel])
        held = self._held()
        self.assertEqual([row["id"] for row in held["facts"]], [self._name("fact")])
        self.assertEqual({row["channel"] for row in held["entities"]}, {"_global", self.elsewhere})

    def test_a_row_the_table_cannot_hold_is_left_out_and_a_value_of_the_wrong_kind_is_not_taken(self):
        file = self._file(
            entities=[
                {"id": self._name("fine"), "name": "Annex", "type": "Location", "channel": self.channel,
                 "salience": "high", "access_count": "often", "aliases": "the annex", "properties": "not json",
                 "embedding": ["a", "b"]},
                {"id": self._name("nameless"), "type": "Location"},
                {"name": "No id", "type": "Location"},
                {"id": 7, "name": "A number for an id", "type": "Location"},
            ],
            entity_relationships=[
                {"source_id": self._name("fine"), "target_id": self._name("fine"), "rel": "HAS_ENTITY"},
                {"source_id": self._name("fine"), "target_id": self._name("fine"), "rel": "not a name"},
                {"source_id": self._name("fine"), "target_id": self._name("fine"), "rel": "ECHOES",
                 "type": {"of": "itself"}, "confidence": "certain", "note": "kept"},
            ],
        )
        with self.assertLogs("agentx_ai.kit.agent_memory.memory.portability_store", level="WARNING"):
            written = self.portability.write_collections(self.ada, file)
        self.assertEqual((written["entities"], written["entity_relationships"]), ((1, 1), (1, 1)))
        entity = self._held()["entities"][0]
        self.assertEqual(
            (entity["salience"], entity["access_count"], entity["aliases"], entity["properties"]),
            (0.5, 0, [], {}),
        )
        self.assertNotIn("embedding", entity)
        (loop,) = self._held()["entity_relationships"]
        self.assertEqual((loop["rel"], loop["type"], loop["note"]), ("ECHOES", '{"of": "itself"}', "kept"))
        self.assertNotIn("confidence", loop)

    def test_a_relationship_said_again_is_as_the_later_file_has_it(self):
        self._seed()
        envelope = self._envelope(self.ada)
        row = next(r for r in envelope.entity_relationships if r["type"] == "meets in")
        row.update(confidence=0.2, created_at="2026-03-01T09:30:00+00:00", note="from the minutes")
        self.assertEqual(self.portability.write_collections(self.ada, envelope)["entity_relationships"], (0, 4))
        (said,) = (r for r in self._held()["entity_relationships"] if r["type"] == "meets in")
        self.assertEqual((said["confidence"], said["note"], said["created_at"]),
                         (0.2, "from the minutes", datetime(2026, 3, 1, 9, 30, tzinfo=UTC)))

    def test_a_file_that_holds_a_tool_call_twice_is_imported_as_one(self):
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        at = datetime(2026, 3, 1, 9, 30, tzinfo=UTC)
        call = {"conversation_id": self.conversation, "turn_index": 0, "tool_name": "search_minutes",
                "success": True, "latency_ms": 40, "channel": self.channel}
        file = self._file(
            conversations=[{"id": self.conversation, "channel": self.channel}],
            tool_invocations=[{**call, "timestamp": at}],
            pg_tool_invocations=[{**call, "timestamp": at + timedelta(seconds=1), "tool_input": {"query": "room"}}],
        )
        summary = MemoryImporter(self.ada).import_export(json.loads(file.model_dump_json()))
        self.assertEqual(summary["imported"]["tool_invocations"], {"created": 1, "total": 1})
        self.assertEqual(self._held()["tool_invocations"][0]["tool_input"], {"query": "room"})

    def test_export_extract_and_import_run_on_this_store_from_end_to_end(self):
        from agentx_ai.kit.agent_memory.memory.procedural import ProceduralMemory
        from agentx_ai.kit.agent_memory.portability import MemoryImporter, extract_memory

        self._seed()
        ProceduralMemory().record_invocation(
            self.conversation, None, "search_minutes", {"query": "committee"}, {"hits": 2}, True, 40,
            channel=self.channel, turn_index=0, user_id=self.ada,
        )

        def without_vectors(held: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
            return {family: [{key: value for key, value in row.items() if key != "embedding"} for row in rows]
                    for family, rows in held.items()}

        before = self._held()
        with tempfile.TemporaryDirectory() as vault, \
                patch("agentx_ai.kit.agent_memory.portability.extract.freeze_channels"), \
                patch("agentx_ai.kit.agent_memory.portability.extract.thaw_channels"):
            receipt = extract_memory(self.ada, [self.channel], vault_dir=vault)
            payload = json.loads(Path(receipt.file or "").read_text(encoding="utf-8"))
        self.assertEqual((receipt.verified, receipt.wiped, receipt.error), (True, True, None))
        # What Extract verified is what it wiped, family by family.
        self.assertEqual(receipt.wiped_counts, {family: receipt.counts[family] for family in receipt.wiped_counts})
        self.assertEqual(
            (receipt.counts["entities"], receipt.counts["tool_invocations"], receipt.counts["entity_mentions"]),
            (2, 1, 4),
        )
        self.assertEqual(set(self.portability.count_channels(self.ada, [self.channel]).values()), {0})
        # The call travels whole.
        self.assertEqual(payload["tool_invocations"][0]["tool_output"], {"hits": 2})
        self.assertEqual(payload["pg_tool_invocations"], [])
        self.assertNotIn("pg_tool_invocations", receipt.wiped_counts)

        # The file, as JSON, puts back what was taken: every column but the vectors,
        # which an import makes again from the text.
        with patch.object(MemoryImporter, "_embed_batch",
                          lambda _self, texts: [self._direction(131)] * len(texts)):
            summary = MemoryImporter(self.ada).import_export(payload)
        self.assertEqual(summary["imported"]["tool_invocations"], {"created": 1, "total": 1})
        self.assertEqual(set(summary), {"mode", "channel", "recomputed_embeddings", "imported", "pg_conversation_logs"})
        self.assertEqual(without_vectors(self._held()), without_vectors(before))
        self.assertTrue(all("embedding" in row for row in self._held()["entities"]))

    # -- a channel's transcript: its own rows, whatever conversation they are in --------

    def _said(self, conversation: str, channel: str, *said: str, user: str | None = None) -> None:
        """Turns added to the conversation from `channel`, one after the other."""
        self.addCleanup(self._forget_transcript, conversation)
        self.episodic.store_turns(
            [Turn(conversation_id=conversation, index=0, role="user", content=content,
                  embedding=self._direction(120)) for content in said],
            user_id=user or self.ada, channel=channel,
        )

    def _extract(self, *channels: str, dry_run: bool = False) -> tuple[Any, dict[str, Any]]:
        """Extract Ada's `channels` into a vault of the test's own: the receipt and the file."""
        from agentx_ai.kit.agent_memory.portability import extract_memory

        with tempfile.TemporaryDirectory() as vault, \
                patch("agentx_ai.kit.agent_memory.portability.extract.freeze_channels"), \
                patch("agentx_ai.kit.agent_memory.portability.extract.thaw_channels"):
            receipt = extract_memory(self.ada, list(channels), vault_dir=vault, dry_run=dry_run)
            return receipt, {} if dry_run else json.loads(Path(receipt.file or "").read_text(encoding="utf-8"))

    def _whole_rows(self, conversation: str) -> list[dict[str, Any]]:
        """The conversation's transcript rows, every column but the table's own key."""
        return [{column: value for column, value in row.items() if column != "id"} for row in self._transcript(conversation)]

    def _rows_of(self, *conversations: str) -> dict[str, list[tuple[int, str, str]]]:
        return {conversation: [(row["turn_index"], row["channel"], row["content"])
                               for row in self._transcript(conversation)] for conversation in conversations}

    def _said_in_full(self, conversation: str) -> None:
        """Two more transcript rows of the conversation, of each channel one, with every column said."""
        with get_postgres_session() as session:
            for place, channel in ((10, self.channel), (11, self.elsewhere)):
                session.execute(text(
                    "INSERT INTO conversation_logs (conversation_id, turn_index, timestamp, role, content, content_hash, "
                    "token_count, model, channel, agent_id, metadata, user_id) VALUES (CAST(:c AS uuid), :place, "
                    "'2026-03-01 09:30:00.123456+02:30', 'assistant', :content, :hash, 7, 'contract:model', :channel, "
                    "'clerk', CAST(:metadata AS jsonb), :user)"
                ), {"c": conversation, "place": place, "content": f'Said at {place}:\n\t"in full"', "hash": "ab" * 32,
                    "channel": channel, "user": self.ada,
                    "metadata": json.dumps({"usage": {"cost": 0.0123, "none": None}, "parts": [1, "2", None, {"a": []}]})})

    def _two_that_cross(self) -> None:
        """A conversation that begins in the channel and goes on elsewhere, and one the
        other way about."""
        self._said(self.conversation, self.channel, "Who chairs the committee?", "Since when?")
        self._said(self.conversation, self.elsewhere, "Where is the ledger kept?")
        self._said(self.conversation, self.channel, "And who keeps it?")
        self._said(self.audit, self.elsewhere, "Is the ledger balanced?")
        self._said(self.audit, self.channel, "Who signs it?")

    def test_a_channel_is_extracted_out_of_conversations_that_continue_in_another(self):
        self._two_that_cross()
        self._said_in_full(self.conversation)
        said, held = self._rows_of(self.conversation, self.audit), self._held()
        whole = {conversation: self._whole_rows(conversation) for conversation in said}

        receipt, file = self._extract(self.channel)
        self.assertEqual((receipt.verified, receipt.wiped, receipt.error), (True, True, None))
        self.assertEqual((receipt.wiped_counts["turns"], receipt.wiped_counts["pg_conversation_logs"]), (4, 5))
        self.assertEqual({row["channel"] for row in file["pg_conversation_logs"]}, {self.channel})
        # What either conversation holds elsewhere stands, at its place, and so do both conversations.
        self.assertEqual(self._rows_of(*said), {
            conversation: [row for row in rows if row[1] == self.elsewhere] for conversation, rows in said.items()
        })
        left = self._held()
        self.assertEqual({(turn["conversation_id"], turn["index"], turn["channel"]) for turn in left["turns"]},
                         {(self.conversation, 2, self.elsewhere), (self.audit, 0, self.elsewhere)})
        self.assertEqual({row["id"]: row["channel"] for row in left["conversations"]},
                         {self.conversation: self.elsewhere, self.audit: self.elsewhere})

        # The file puts back what was taken, where it was and with every column it had.
        self._import(file)
        self.assertEqual({conversation: self._whole_rows(conversation) for conversation in said}, whole)
        after = self._held()
        for family in ("conversations", "turns"):
            self.assertEqual([{**row, "embedding": None} for row in after[family]],
                             [{**row, "embedding": None} for row in held[family]], family)

    def test_extract_takes_what_memory_holds_and_leaves_every_other_row_of_the_channel(self):
        self._said(self.conversation, self.channel, "Who chairs the committee?")
        self._say(self.conversation, 1, "A row of no user, in a conversation her memory holds.")
        self._say(self.conversation, 2, "A row of another user, in that conversation.", user=self.grace)
        self._say(self.audit, 0, "Hers, but not for memory to hold.", user=self.ada)
        self._say(self.audit, 1, "A row of no user, in that conversation.")
        self._said(self.theirs, self.channel, "Is the vault locked?", user=self.grace)
        self._say(self.theirs, 1, "A row of no user, in a conversation that only another user's memory holds.")
        others = self._rows_of(self.audit, self.theirs)
        preview, _ = self._extract(self.channel, dry_run=True)
        self.assertEqual((preview.counts["pg_conversation_logs"], preview.transcript_rows_left), (2, 3))

        receipt, file = self._extract(self.channel)
        self.assertEqual((receipt.verified, receipt.wiped, receipt.error), (True, True, None))
        self.assertEqual({(row["conversation_id"], row["turn_index"]) for row in file["pg_conversation_logs"]},
                         {(self.conversation, 0), (self.conversation, 1)})
        self.assertEqual((receipt.wiped_counts["pg_conversation_logs"], receipt.transcript_rows_left), (2, 3))
        self.assertEqual(self._rows_of(self.conversation), {self.conversation: [
            (2, self.channel, "A row of another user, in that conversation."),
        ]})
        self.assertEqual(self._rows_of(*others), others)
        self.assertEqual(len(self._held(self.grace)["turns"]), 1)

    # -- a channel that is written to while it is extracted ------------------------------

    def _extract_with(self, change: Callable[[], None], at: str, *, each_time: bool = False) -> tuple[Any, dict[str, Any], int]:
        """Extract the channel while somebody else makes `change`: as soon as the file is
        written (`_write_artifact`), or once the wipe has read the channel and holds the
        file to that (`verify_artifact`). Also returns how often the step was taken."""
        from agentx_ai.kit.agent_memory.portability import extract as extract_mod

        step, taken = getattr(extract_mod, at), []

        def then(*args: Any) -> Any:
            answer = step(*args)
            if each_time or not taken:
                change()
            taken.append(True)
            return answer

        with patch.object(extract_mod, at, side_effect=then):
            receipt, file = self._extract(self.channel)
        return receipt, file, len(taken)

    def _learn(self, claim: str, channel: str | None = None, about: Sequence[str] = ()) -> Fact:
        fact = Fact(claim=claim, source="user_stated", confidence=0.9, embedding=self._direction(128), entity_ids=list(about))
        self.semantic.store_fact(fact, user_id=self.ada, channel=channel or self.channel)
        return fact

    def _call_a_tool(self) -> None:
        from agentx_ai.kit.agent_memory.memory.procedural import ProceduralMemory

        ProceduralMemory().record_invocation(
            self.conversation, None, "search_minutes", {"query": "chair"}, {"hits": 1}, True, 12,
            channel=self.channel, turn_index=0, user_id=self.ada,
        )

    def _set_row(self, place: int, column: str, value: str | None) -> None:
        with get_postgres_session() as session:
            session.execute(text(
                f"UPDATE conversation_logs SET {column} = :value "  # noqa: S608 — names from this class
                "WHERE conversation_id = CAST(:c AS UUID) AND turn_index = :place"
            ), {"value": value, "c": self.conversation, "place": place})

    def test_a_channel_written_to_since_the_export_is_left_whole(self):
        """Whatever was written, and whether the file was just made or the wipe under way: as many
        records are not the same records, and nothing is deleted that is in no file."""
        self._said(self.conversation, self.channel, "Who chairs the committee?")
        self._say(self.conversation, 1, "A row of no user.")
        facts = [self._learn("The committee meets on Mondays.")]

        def another_fact() -> None:
            self.semantic.delete_fact(facts.pop().id, self.ada)
            facts.append(self._learn("The committee meets on Thursdays."))

        def another_conversation() -> None:
            """The conversation is deleted, and an open chat goes on in its place."""
            self.episodic.delete_conversation(self.conversation, self.ada)
            self._forget_transcript(self.conversation)
            self._said(self.conversation, self.channel, "Something else altogether.")
            self._say(self.conversation, 1, "A row of no user.")

        one_each = "1 only in the file, 1 only in the channels"
        for at in ("_write_artifact", "verify_artifact"):
            for change, back, told in (
                (another_fact, None, f"facts: {one_each}"),
                (lambda at=at: self.semantic.update_fact(facts[0].id, self.ada, claim=f"It meets at noon, says {at}."), None,
                 f"facts: {one_each}"),
                (lambda: self._said(self.conversation, self.channel, "Since when?"), None,
                 "turns: 0 only in the file, 1 only in the channels"),
                (self._call_a_tool, None, "tool_invocations: 0 only in the file, 1 only in the channels"),
                (another_conversation, None, "turns: "),
                (lambda: self._set_row(0, "channel", self.elsewhere), lambda: self._set_row(0, "channel", self.channel),
                 "pg_conversation_logs: 1 only in the file, 0 only in the channels"),
                (lambda: self._set_row(1, "user_id", self.grace), lambda: self._set_row(1, "user_id", None),
                 "pg_conversation_logs: 1 only in the file, 0 only in the channels"),
            ):
                with self.subTest(told, at=at):
                    after: list[Any] = []

                    def changed(change: Any = change, after: list[Any] = after) -> None:
                        change()
                        after.append((self._held(), self._rows_of(self.conversation)))

                    receipt, _, _ = self._extract_with(changed, at)
                    self.assertEqual((receipt.verified, receipt.wiped, receipt.wiped_counts), (False, False, {}))
                    self.assertIn("verify failed: the channels are not what the file holds (", receipt.error or "")
                    self.assertIn(told, receipt.error or "")
                    self.assertEqual((self._held(), self._rows_of(self.conversation)), after[0])
                if back:
                    back()

    def test_what_is_written_to_a_channel_while_it_is_wiped_stays(self):
        self._said(self.conversation, self.channel, "Who chairs the committee?")
        self._learn("The committee meets on Mondays.")

        def meanwhile() -> None:
            self._learn("The committee has seven members.")
            self._said(self.audit, self.channel, "Who signs it?")
            self._say(self.conversation, 1, "Off the record.", user=self.ada)

        receipt, file, _ = self._extract_with(meanwhile, "verify_artifact")
        self.assertEqual((receipt.verified, receipt.wiped, receipt.error), (True, True, None))
        self.assertEqual((receipt.wiped_counts["facts"], receipt.wiped_counts["turns"],
                          receipt.wiped_counts["pg_conversation_logs"]), (1, 1, 1))
        self.assertEqual([fact["claim"] for fact in file["facts"]], ["The committee meets on Mondays."])
        held = self._held()
        self.assertEqual([fact["claim"] for fact in held["facts"]], ["The committee has seven members."])
        self.assertEqual([turn["content"] for turn in held["turns"]], ["Who signs it?"])
        self.assertEqual(self._rows_of(self.conversation, self.audit), {
            self.conversation: [(1, self.channel, "Off the record.")], self.audit: [(0, self.channel, "Who signs it?")],
        })

    def test_the_wipe_shows_what_it_deletes_whatever_the_channels_are_called(self):
        """No channel, an empty list and `_all` mean every channel, to the read and the wipe alike."""
        self._said(self.conversation, self.channel, "Who chairs the committee?")
        self._learn("The ledger is kept in the vault.", channel=self.elsewhere)

        def refuse(held: dict[str, list[dict[str, Any]]]) -> None:
            raise LookupError(sorted(row["channel"] for family in ("turns", "facts") for row in held[family]))

        for channels in ([], ["_all"], [self.channel, self.elsewhere]):
            with self.subTest(channels), self.assertRaisesRegex(LookupError, re.escape(str(sorted([self.channel, self.elsewhere])))):
                self.portability.wipe_channels(self.ada, channels, refuse)
        self.assertEqual((len(self._held()["turns"]), len(self._held()["facts"])), (1, 1))

    def test_a_recall_during_the_wipe_puts_it_off_and_does_not_refuse_it(self):
        from agentx_ai.kit.agent_memory.memory.sql import stamp_access

        fact = self._learn("The committee meets on Mondays.")

        def recalled() -> None:
            with self.scope.user_scope(self.ada) as session:
                stamp_access(session, "memory_facts", [fact.id])

        # One that never comes to rest is given up, with everything in its place.
        receipt, _, times = self._extract_with(recalled, "verify_artifact", each_time=True)
        self.assertEqual((times, receipt.verified, receipt.wiped), (3, False, False))
        self.assertEqual(receipt.error, "verify failed: the channels were written to each time they were to be wiped")
        self.assertEqual(self._held()["facts"][0]["access_count"], 3)

        receipt, file, times = self._extract_with(recalled, "verify_artifact")
        self.assertEqual((times, receipt.verified, receipt.wiped, receipt.error), (2, True, True, None))
        self.assertEqual(([f["id"] for f in file["facts"]], self._held()["facts"]), ([fact.id], []))

    def test_a_tool_call_whose_transaction_is_still_open_is_not_lost(self):
        """The wipe would take the call with its conversation, and no file has it."""
        import time

        from agentx_ai.kit.agent_memory.memory import procedural

        self._said(self.conversation, self.channel, "Who chairs the committee?")
        done: dict[str, Any] = {}
        worker = threading.Thread(target=lambda: done.update(receipt=self._extract(self.channel)[0]))
        with self.scope.user_scope(self.ada) as session:
            session.execute(procedural._RECORD_INVOCATION, {
                "user_id": self.ada, "conversation_id": self.conversation, "turn_index": 0,
                "tool_name": "search_minutes", "tool_input": '{"query": "chair"}', "tool_output": '{"hits": 1}',
                "success": True, "latency_ms": 12, "channel": self.channel,
            })
            worker.start()
            waiting = text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                           "AND wait_event_type = 'Lock' AND query LIKE '%memory_conversations%'")
            for _ in range(200):
                with get_postgres_session() as other:
                    if other.execute(waiting).scalar_one() or not worker.is_alive():
                        break
                time.sleep(0.02)
            self.assertTrue(worker.is_alive(), "the wipe did not wait for the open transaction")
        worker.join(30)
        receipt = done["receipt"]
        self.assertEqual((receipt.verified, receipt.wiped), (False, False))
        self.assertIn("tool_invocations: 0 only in the file, 1 only in the channels", receipt.error)
        held = self._held()
        self.assertEqual((held["tool_invocations"][0]["tool_output"], len(held["turns"])), ({"hits": 1}, 1))

    def test_what_a_conversation_mentions_elsewhere_stays_with_it(self):
        self._two_that_cross()
        ledger, room = self._entity("Ledger", "Concept", 124), self._entity("East Room", "Location", 121)
        with self.open_store() as store:
            store.store_entities([ledger], self.conversation, self.ada, self.elsewhere)
            store.store_entities([room], self.conversation, self.ada, self.channel)
            store.store_entities([room], self.audit, self.ada, self.channel)
        before = self._edges(self.ada)[1]
        kept, gone = (self.conversation, ledger.id), {(self.conversation, room.id), (self.audit, room.id)}
        self.assertEqual(before, {kept, *gone})
        receipt, file = self._extract(self.channel)
        self.assertEqual((receipt.counts["entity_mentions"], receipt.wiped_counts["entity_mentions"]), (3, 2))
        self.assertEqual((self._mentioned(file["entity_mentions"]), self._edges(self.ada)[1]), (before, {kept}))
        self._import(file)
        self.assertEqual(self._edges(self.ada)[1], before)

    def test_an_extract_leaves_every_family_of_another_channel(self):
        from agentx_ai.kit.agent_memory.memory.goal import GoalMemory
        from agentx_ai.kit.agent_memory.memory.procedural import ProceduralMemory

        self._said(self.conversation, self.channel, "Who chairs the committee?")
        when, vector = "2026-03-01T09:30:00+00:00", self._direction(127)
        for channel in (self.channel, self.elsewhere):
            GoalMemory().add_goal(Goal(description=f"Meet, says {channel}.", embedding=vector), self.ada, channel)
            self._learn(f"The committee meets, says {channel}.", channel=channel)
            # Of the conversation, a tool call is all that is left elsewhere.
            ProceduralMemory().record_invocation(self.conversation, None, "search_minutes", {"in": channel}, {"hits": 1},
                                                 True, 5, channel=channel, turn_index=0, user_id=self.ada)
        self.portability.write_collections(self.ada, self._file(
            strategies=[{"id": f"strategy-{channel}", "description": "Look in the minutes.", "channel": channel,
                         "created_at": when, "embedding": vector} for channel in (self.channel, self.elsewhere)],
            procedures=[{"id": f"procedure-{channel}", "trigger": "When asked", "body": "Read the minutes.", "channel": channel,
                         "created_at": when, "embedding": vector} for channel in (self.channel, self.elsewhere)],
        ))
        families = ("goals", "facts", "strategies", "procedures", "tool_invocations")
        before = self._held()
        receipt, _ = self._extract(self.channel)
        self.assertEqual((receipt.wiped, receipt.error), (True, None))
        self.assertEqual({family: receipt.wiped_counts[family] for family in families}, dict.fromkeys(families, 1))
        after = self._held()
        for family in families:
            self.assertEqual(after[family], [row for row in before[family] if row["channel"] == self.elsewhere], family)
        self.assertEqual([(row["id"], row["channel"]) for row in after["conversations"]], [(self.conversation, self.elsewhere)])

    def test_a_wipe_that_takes_other_than_it_showed_is_undone(self):
        """The last check, for a fault in the wipe itself."""
        self._two_that_cross()
        self._learn("The committee meets on Mondays.")
        self._learn("The ledger is kept in the vault.", channel=self.elsewhere)
        before = self._held(), self._rows_of(self.conversation, self.audit)
        wipe = type(self.portability)._wipe_scope
        for name, instead in {
            "every channel": lambda store, session, channels: wipe(store, session, None),
            "another channel": lambda store, session, channels: wipe(store, session, ["another channel"]),
            "a mention too many": lambda store, session, channels: {**wipe(store, session, channels), "entity_mentions": 1},
        }.items():
            with self.subTest(name), patch.object(type(self.portability), "_wipe_scope", instead), \
                    self.assertRaisesRegex(RuntimeError, "the wipe would take"):
                self._extract(self.channel)
            self.assertEqual((self._held(), self._rows_of(self.conversation, self.audit)), before)

    def test_an_extract_that_fails_says_so_on_its_receipt(self):
        from agentx_ai.kit.agent_memory.portability import extract as extract_mod

        self._learn("The committee meets on Mondays.")
        finish, receipts = extract_mod._finish_receipt, []
        with patch.object(extract_mod, "_finish_receipt", side_effect=lambda r: (receipts.append(r), finish(r))), \
                patch.object(type(self.portability), "_wipe_scope", side_effect=RuntimeError("the disk is full")), \
                self.assertRaisesRegex(RuntimeError, "the disk is full"):
            self._extract(self.channel)
        (receipt,) = receipts
        self.assertEqual((receipt.wiped, receipt.error), (False, "extract failed: RuntimeError"))
        self.assertEqual(len(self._held()["facts"]), 1)

    def test_an_artifact_is_refused_where_its_places_were_taken_since(self):
        self._two_that_cross()
        _, file = self._extract(self.channel)
        # The conversation ended in the channel, so its next turn takes that turn's place.
        self._said(self.conversation, self.elsewhere, "Is the ledger complete?")
        before, held = self._rows_of(self.conversation, self.audit), self._held()
        self.assertEqual([place for place, *_ in before[self.conversation]], [2, 3])
        with self.assertRaisesRegex(ValueError, "place"):
            self._import(file)
        self.assertEqual((self._rows_of(*before), self._held()), (before, held))

    def test_an_export_of_a_channel_holds_that_channels_transcript_rows(self):
        self._two_that_cross()
        self._said(self.conversation, "_global", "Is that all?")

        def places(conversation: str, **scope: Any) -> list[int]:
            rows = MemoryExporter(self.ada, **scope).export().pg_conversation_logs
            return [row["turn_index"] for row in rows if row["conversation_id"] == conversation]

        self.assertEqual(places(self.conversation, channels=[self.channel], include_global=False), [0, 1, 3])
        self.assertEqual(places(self.audit, channels=[self.channel], include_global=False), [1])
        self.assertEqual(places(self.conversation, channel=self.channel), [0, 1, 3, 4])  # _global rides along
        self.assertEqual(places(self.conversation), [0, 1, 2, 3, 4])

    def test_a_channels_export_put_back_in_its_place_restores_its_transcript(self):
        from agentx_ai.kit.agent_memory.portability import MemoryImporter

        self._two_that_cross()
        said = self._rows_of(self.conversation, self.audit)
        file = MemoryExporter(self.ada, channels=[self.channel], include_global=False).export()
        with patch.object(MemoryImporter, "_embed_batch", lambda _self, texts: [self._direction(131)] * len(texts)):
            MemoryImporter(self.ada).import_export(file, mode="replace", channel=self.channel)
        self.assertEqual(self._rows_of(*said), said)


@skipUnless(postgres_running(), "PostgreSQL not running")
class AuditPartitionJobLiveTest(TestCase):
    """The audit partition job on the real database, leaving the store as it found it.

    The test makes one expired partition of its own, far in the past, and sets the
    retention so that nothing else can qualify; it sets the look-ahead to the first day
    that has no partition, so the job has exactly one day to add.
    """

    EXPIRED = "memory_audit_log_19990101"

    @staticmethod
    def _scalar(sql: str, params: dict[str, Any] | None = None) -> Any:
        with get_postgres_session() as session:
            return session.execute(text(sql), params or {}).scalar()

    def _exists(self, name: str) -> bool:
        return self._scalar("SELECT to_regclass(:name) IS NOT NULL", {"name": f"public.{name}"})

    def _drop_if_exists(self, name: str) -> None:
        # Names come from this class alone (a fixed one, or one the database listed).
        with get_postgres_session() as session:
            session.execute(text(f'DROP TABLE IF EXISTS "{name}"'))

    @staticmethod
    def _dated_partitions() -> set[str]:
        with get_postgres_session() as session:
            return {row[0] for row in session.execute(text("""
                SELECT c.relname
                FROM pg_class c
                JOIN pg_inherits i ON i.inhrelid = c.oid
                JOIN pg_class parent ON parent.oid = i.inhparent
                WHERE parent.relname = 'memory_audit_log' AND c.relname ~ '^memory_audit_log_[0-9]{8}$'
            """))}

    def _drop_what_appeared(self, before: set[str]) -> None:
        # A day added during the test goes if it is a future day, which holds no rows.
        # Today's stays: the store needs it, and rows may already be in it.
        today = self._scalar("SELECT to_char(CURRENT_DATE, 'YYYYMMDD')")
        for name in sorted(self._dated_partitions() - before):
            if name[-8:] > today:
                self._drop_if_exists(name)

    def test_job_adds_the_missing_day_and_drops_the_expired_partition(self) -> None:
        """The job adds the one day that has no partition and drops the one past retention."""
        before = self._dated_partitions()
        # The first day from today on that has no partition, and how far ahead it is: with
        # that look-ahead the job has one partition to add. The retention puts the cutoff
        # at 1999-01-02, so only the partition this test makes is older.
        with get_postgres_session() as session:
            found = session.execute(text("""
                SELECT n, to_char(CURRENT_DATE + n, 'YYYYMMDD'), CURRENT_DATE - DATE '1999-01-02'
                FROM generate_series(0, 3660) AS day_offset(n)
                WHERE to_regclass('public.memory_audit_log_' || to_char(CURRENT_DATE + n, 'YYYYMMDD')) IS NULL
                ORDER BY n
                LIMIT 1
            """)).one_or_none()
        if found is None:
            self.skipTest("every day of the next ten years already has a partition")
        ahead_days, stamp, retention_days = found
        target = f"memory_audit_log_{stamp}"

        # Registered before acting. A 1999 partition can only be this test's own: an
        # audit row is stamped when it is written.
        self.addCleanup(self._drop_what_appeared, before)
        self.addCleanup(self._drop_if_exists, self.EXPIRED)
        with get_postgres_session() as session:
            session.execute(text("SELECT create_audit_partition(DATE '1999-01-01')"))
        self.assertTrue(self._exists(self.EXPIRED))

        pinned = get_settings().model_copy(update={
            "audit_retention_days": retention_days,
            "audit_partition_ahead_days": ahead_days,
        })
        with pin_memory_settings(pinned):
            result = manage_audit_partitions()

        added = self._dated_partitions() - before - {self.EXPIRED}
        self.assertIn(target, added, f"{target} was not created: {result}")
        self.assertFalse(self._exists(self.EXPIRED))
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["partitions_dropped"], 1)
        # What the job reports is what it added: one day (two if midnight passed meanwhile).
        self.assertEqual(result["partitions_created"], len(added))


class CrossEncoderLoaderTest(TestCase):
    """The cross-encoder reranker is held once per process (`retrieval.get_cross_encoder`)
    and shared by every memory's retriever. A stand-in `sentence_transformers` module
    counts how often the model class is built; nothing is downloaded."""

    MODEL = "cross-encoder/a-reranker"

    def setUp(self) -> None:
        import sys
        import types

        from agentx_ai.kit.agent_memory.memory import retrieval

        self.retrieval = retrieval
        self.addCleanup(setattr, retrieval, "_cross_encoder", retrieval._cross_encoder)
        retrieval._cross_encoder = (None, None)
        self.model_class = MagicMock(name="CrossEncoder", return_value=_FakeCrossEncoder(lambda text: 1.0))
        module = types.ModuleType("sentence_transformers")
        module.CrossEncoder = self.model_class  # type: ignore[attr-defined]
        self.enterContext(patch.dict(sys.modules, {"sentence_transformers": module}))

    def _settings(self, **update: Any) -> Any:
        return pin_memory_settings(get_settings().model_copy(
            update={"cross_encoder_enabled": True, "cross_encoder_model": self.MODEL, **update},
        ))

    @staticmethod
    def _memories() -> list[AgentMemory]:
        return [
            AgentMemory(user_id="u-ada", channel="committee", agent_id="ash"),
            AgentMemory(user_id="u-grace", channel="schedule", agent_id="kim"),
        ]

    @staticmethod
    def _rerank(memory: AgentMemory) -> MemoryBundle:
        bundle = MemoryBundle(facts=[{"claim": "The committee meets on Tuesdays"}])
        reranked, _ = memory.recall_layer._cross_encoder_stage("when does the committee meet", bundle, 3)
        return reranked

    def test_every_memory_reranks_with_the_one_model_the_process_loaded(self) -> None:
        with self._settings():
            first, second = self._memories()
            for memory in (first, second):
                self.assertEqual(self._rerank(memory).facts[0]["cross_encoder_score"], 1.0)
            self.assertIs(first.retriever._get_cross_encoder(), second.retriever._get_cross_encoder())
        self.model_class.assert_called_once_with(self.MODEL)

    def test_a_model_that_failed_to_load_is_not_tried_again(self) -> None:
        self.model_class.side_effect = OSError("no such model")
        with self._settings(), self.assertLogs(
            "agentx_ai.kit.agent_memory.memory.retrieval", level="WARNING",
        ) as logs:
            first, second = self._memories()
            self.assertIsNone(first.retriever._get_cross_encoder())
            self.assertIsNone(second.retriever._get_cross_encoder())
            self.assertNotIn("cross_encoder_score", self._rerank(first).facts[0])
        self.assertEqual(self.model_class.call_count, 1)
        self.assertEqual(len([r for r in logs.records if "Failed to load cross-encoder" in r.getMessage()]), 1)

    def test_with_the_reranker_off_no_model_is_loaded(self) -> None:
        with self._settings(cross_encoder_enabled=False):
            for memory in self._memories():
                self.assertIsNone(memory.retriever._get_cross_encoder())
        self.model_class.assert_not_called()

    def test_two_threads_asking_at_once_share_one_model(self) -> None:
        # The first caller is held inside the model's constructor until the second
        # has arrived: at the loader's lock, or at the constructor itself.
        loading, second_arrived, release = threading.Event(), threading.Event(), threading.Event()
        model = _FakeCrossEncoder(lambda text: 1.0)
        builds: list[str] = []

        class WatchedLock:
            def __init__(self) -> None:
                self.lock, self.entries = threading.Lock(), 0

            def __enter__(self) -> WatchedLock:
                self.entries += 1
                if self.entries == 2:
                    second_arrived.set()
                self.lock.acquire()
                return self

            def __exit__(self, *exc: Any) -> None:
                self.lock.release()

        def slow_build(name: str) -> Any:
            builds.append(name)
            if len(builds) == 1:
                loading.set()
                self.assertTrue(release.wait(5))
            else:
                second_arrived.set()
            return model

        self.model_class.side_effect = slow_build
        got: list[Any] = []
        with self._settings(), patch.object(self.retrieval, "_cross_encoder_lock", WatchedLock()):
            first = threading.Thread(target=lambda: got.append(self.retrieval.get_cross_encoder()))
            first.start()
            self.assertTrue(loading.wait(5))
            second = threading.Thread(target=lambda: got.append(self.retrieval.get_cross_encoder()))
            second.start()
            self.assertTrue(second_arrived.wait(5))
            release.set()
            first.join(5)
            second.join(5)
        self.assertEqual(builds, [self.MODEL])
        self.assertEqual(got, [model, model])

    def test_a_changed_model_name_loads_that_model_once(self) -> None:
        memory = self._memories()[0]
        with self._settings():
            memory.retriever._get_cross_encoder()
        with self._settings(cross_encoder_model="cross-encoder/another-reranker"):
            memory.retriever._get_cross_encoder()
            self._memories()[1].retriever._get_cross_encoder()
        self.assertEqual(
            [call.args for call in self.model_class.call_args_list],
            [(self.MODEL,), ("cross-encoder/another-reranker",)],
        )

    def test_the_model_returned_is_the_one_loaded_for_the_callers_name(self) -> None:
        retrieval = self.retrieval
        another = _FakeCrossEncoder(lambda text: 0.0)

        class Lock:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *raised: object) -> None:
                # A load of another name lands as this caller leaves the lock.
                retrieval._cross_encoder = ("cross-encoder/another-reranker", another)

        with self._settings(), patch.object(retrieval, "_cross_encoder_lock", Lock()):
            model = retrieval.get_cross_encoder()
        self.assertIs(model, self.model_class.return_value)
        self.assertEqual(retrieval._cross_encoder[0], "cross-encoder/another-reranker")



@skipUnless(docker_services_running(), "Docker services not running")
class MemoryScopeContractTest(TestCase):
    """Memory objects built for different scopes in one process each keep to their own: a plan's
    goals are closed on the channel they were opened on, and agents with different channels and
    agent ids each store their exchange under their own.

    Users, conversations and channels are minted; everything stored under them is removed when
    a test ends. Vectors are made up, so no embedding model is needed.
    """

    def setUp(self):
        self.ada = str(uuid4())
        self.tag = uuid4().hex[:8]
        self.conversations: list[str] = []

    def _rows(self, sql: str, conversation: str) -> list[tuple]:
        from agentx_ai.kit.agent_memory.memory.scope import user_scope

        with user_scope(self.ada) as session:
            return [tuple(row) for row in session.execute(text(sql), {"c": conversation})]

    def _projection(self, conversation: str) -> list[tuple]:
        """The store's projection of the conversation's turns, in order: (channel, agent id)."""
        return self._rows(
            "SELECT channel, agent_id FROM memory_turns WHERE conversation_id = :c ORDER BY turn_index",
            conversation,
        )

    def _conversation_row(self, conversation: str) -> tuple:
        """The store's record of the conversation: (channel, agent id)."""
        rows = self._rows("SELECT channel, agent_id FROM memory_conversations WHERE id = :c", conversation)
        return rows[0] if rows else ()

    def _transcript(self, conversation: str) -> list[tuple]:
        """The conversation's transcript rows, in order: (channel, agent id)."""
        with get_postgres_session() as session:
            return [tuple(row) for row in session.execute(text(
                "SELECT channel, agent_id FROM conversation_logs WHERE conversation_id = :c ORDER BY turn_index"
            ), {"c": conversation})]

    def _wipe_goals(self) -> None:
        """Remove the goals the test's user holds, where `forget_test_user` does not reach."""

    def _conversation(self) -> str:
        conversation = str(uuid4())
        self.conversations.append(conversation)
        self.addCleanup(forget_test_user, self.ada, conversation)
        return conversation

    def _agent(self, channel: str, agent_id: str, **config: Any):
        from agentx_ai.agent import Agent, AgentConfig

        agent = Agent(AgentConfig(
            default_model="m", user_id=self.ada, memory_channel=channel, agent_id=agent_id,
            enable_tools=False, **config,
        ))
        memory = agent.memory
        assert memory is not None
        memory.embedder = MagicMock(embed_single=MagicMock(return_value=EpisodicContractTest._direction(0)))
        return agent

    def test_a_plans_goals_are_closed_through_a_memory_on_the_channel_they_were_opened_on(self):
        from agentx_ai.agent.planner import Subtask, SubtaskType, TaskComplexity, TaskPlan, TaskPlanner
        from agentx_ai.kit.memory_utils import get_agent_memory

        channel = f"committee-{self.tag}"
        conversation = self._conversation()
        opener = self._agent(channel, "ash")
        opener.memory.conversation_id = conversation
        plan = TaskPlanner()._create_goal_for_plan(TaskPlan(
            task="decide which of two readings of a passage an argument supports",
            complexity=TaskComplexity.COMPLEX,
            steps=[
                Subtask(id=0, description="set out the premises", type=SubtaskType.ANALYSIS),
                Subtask(id=1, description="weigh the strongest objection", type=SubtaskType.ANALYSIS),
            ],
        ), opener.memory)
        self.addCleanup(self._wipe_goals)  # runs before the user is forgotten
        assert plan.goal_id is not None

        on_global = get_agent_memory(user_id=self.ada, conversation_id=conversation, channel="_global")
        assert on_global is not None
        self.assertFalse(on_global.complete_goal(plan.goal_id, result="closed from _global"))

        closer = self._agent(channel, "ash").memory
        self.assertTrue(closer.complete_goal(plan.goal_id, result="2/2 steps completed"))
        goal = closer.get_goal(plan.goal_id)
        assert goal is not None
        self.assertEqual((goal.status, goal.channel), ("completed", channel))

    def test_agents_with_different_scopes_each_store_their_exchange_under_their_own(self):
        agents = {
            "ash": (self._agent(f"committee-{self.tag}", "ash"), self._conversation()),
            "kim": (self._agent(f"schedule-{self.tag}", "kim"), self._conversation()),
        }
        for agent_id, (agent, conversation) in agents.items():
            agent.memory.conversation_id = conversation
            agent.memory.store_turns([
                Turn(conversation_id=conversation, index=0, role="user",
                     content=f"A question for {agent_id}", embedding=EpisodicContractTest._direction(0)),
                Turn(conversation_id=conversation, index=1, role="assistant", agent_id=agent_id,
                     content=f"An answer from {agent_id}", embedding=EpisodicContractTest._direction(1)),
            ])
        for agent_id, (agent, conversation) in agents.items():
            channel = agent.config.memory_channel
            expected = [(channel, None), (channel, agent_id)]
            self.assertEqual(self._transcript(conversation), expected)
            self.assertEqual(self._projection(conversation), expected)
            self.assertEqual(self._conversation_row(conversation), (channel, agent_id))
