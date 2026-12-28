"""
Extraction Service - LLM-based extraction for memory system.

Provides unified interface for entity, fact, and relationship extraction
using configured model providers. Supports multiple consolidation stages:
- Relevance filtering (skip low-value turns)
- Fact/entity extraction with condensation
- Contradiction detection
- User correction handling
"""

import asyncio
import json
import logging
import os
import re
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from ....providers.base import NO_REASONING, Message, MessageRole
from ....providers.registry import get_registry
from ....utils.async_bridge import run_coro_sync
from ....agent.output_parser import validate_json_output, parse_output, extract_yes_no_answer
from ....prompts.loader import get_prompt_loader
from ..config import get_settings

logger = logging.getLogger(__name__)


class ExtractionResult(BaseModel):
    """Result of an extraction operation."""
    entities: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    success: bool = True
    error: str | None = None
    tokens_used: int = 0


class RelevanceResult(BaseModel):
    """Result of relevance check."""
    is_relevant: bool = False
    reason: str | None = None
    success: bool = True
    error: str | None = None


class CorrectionResult(BaseModel):
    """Result of user correction detection."""
    is_correction: bool = False
    original_claim: str | None = None
    corrected_claim: str | None = None
    success: bool = True
    error: str | None = None


_WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# Three letters in a row of a script that writes a sentence without spaces, or can say one in
# a word: Japanese, Chinese, Thai, Korean.
_SPACELESS = re.compile("[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f\uac00-\ud7af]{3}")


@lru_cache(maxsize=4)
def _only_of(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Matches what is made only of these phrases, one after the other: "ok got it thanks"."""
    one = "|".join(re.escape(phrase) for phrase in sorted(phrases, key=len, reverse=True))
    return re.compile(rf"(?:{one})(?: (?:{one}))*")


class ContradictionResult(BaseModel):
    """What the check says of a new fact next to known ones: it repeats one of them,
    contradicts one, or does neither."""
    repeated_fact_id: str | None = None
    has_contradiction: bool = False
    contradicting_fact_id: str | None = None
    reason: str | None = None
    resolution: str = "flag_review"  # prefer_new, prefer_old, flag_review
    success: bool = True
    error: str | None = None


class CombinedExtractionResult(BaseModel):
    """
    Result of combined relevance check + extraction in a single LLM call.

    This reduces LLM calls by ~75% compared to separate relevance + extraction.
    Uses a reasoning model (lmstudio:nvidia/nemotron-3-nano by default) for better quality.
    """
    is_relevant: bool = False
    reason: str = ""  # "heuristic_skip", "llm_not_relevant", "llm_extracted"
    entities: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    tokens_used: int = 0
    success: bool = True
    error: str | None = None
    # True when the JSON was salvaged by the truncated-output repair — the
    # tail of the payload (typically the relationships array) may be missing.
    truncated: bool = False


class ProcedureDistillResult(BaseModel):
    """Result of distilling procedure candidates into a reusable Procedure (Slice 1)."""
    keep: bool = False
    trigger: str = ""
    body: str = ""
    rationale: str = ""
    success: bool = True
    error: str | None = None


# Stage name → model-role member key (agentx_ai.model_roles.ROLE_MEMBERS) for
# the implicit role tier in _resolve_stage_model.
_STAGE_MEMBERS: dict[str, str] = {
    "extraction": "extraction",
    "relevance": "relevance_filter",
    "contradiction": "contradiction",
    "correction": "correction",
    "entity_linking": "entity_linking",
    "combined": "combined_extraction",
    "procedural": "procedural_distill",
}


class ExtractionService:
    """
    Service for LLM-based extraction from text.

    Uses configured model provider to extract entities, facts,
    and relationships from conversation text.
    """

    def __init__(self):
        self._registry = None
        # Optional settings override (used by tests). When None, settings are
        # resolved live via get_settings() so runtime updates propagate.
        self._settings: Any = None

    @property
    def registry(self):
        """Lazy-load provider registry."""
        if self._registry is None:
            self._registry = get_registry()
        return self._registry

    @property
    def settings(self):
        # Resolve every access so runtime updates via save_memory_settings()
        # propagate without restarting the service. get_settings() has its own
        # TTL cache so this stays cheap. An explicit override (self._settings)
        # short-circuits this, which is how tests inject mock settings.
        if self._settings is not None:
            return self._settings
        return get_settings()

    def _get_provider_for_stage(self, stage: str) -> tuple[Any, str, float, int]:
        """
        Get provider, model, temperature, and max_tokens for a consolidation stage.

        Args:
            stage: One of 'extraction', 'relevance', 'contradiction', 'correction', 'entity_linking'

        Returns:
            Tuple of (provider, model_id, temperature, max_tokens)
        """
        s = self.settings

        stage_config = {
            'extraction': (s.extraction_model, s.extraction_temperature, s.extraction_max_tokens),
            'relevance': (s.relevance_filter_model, s.relevance_filter_temperature, s.relevance_filter_max_tokens),
            'contradiction': (s.contradiction_model, s.contradiction_temperature, s.contradiction_max_tokens),
            'correction': (s.correction_model, s.correction_temperature, s.correction_max_tokens),
            'entity_linking': (s.entity_linking_model, 0.2, 500),
            'combined': (s.combined_extraction_model, s.combined_extraction_temperature, s.combined_extraction_max_tokens),
            'procedural': (s.procedural_distill_model, s.procedural_distill_temperature, s.procedural_distill_max_tokens),
        }

        if stage not in stage_config:
            raise ValueError(f"Unknown stage: {stage}")

        model, temperature, max_tokens = stage_config[stage]

        # Inheritance (Slice 5 + roles overlay): an empty/"inherit" stage model
        # resolves through its model role, then the bulk `feature_default_model`,
        # then the global default chat model — so a fresh install follows the
        # user's main model instead of assuming a specific local provider.
        model = self._resolve_stage_model(model, member=_STAGE_MEMBERS.get(stage))

        try:
            # resolve_with_fallback adds the universal safety net: an unconfigured
            # or unreachable provider falls back to the default chat model rather
            # than hard-failing consolidation.
            provider, model_id, _ = self.registry.resolve_with_fallback(model)
            return provider, model_id, temperature, max_tokens
        except ValueError as e:
            logger.warning(f"Provider for {stage} not available: {e}")
            raise

    def _resolve_stage_model(self, model: str, member: str | None = None) -> str:
        """Resolve a stage's model through inheritance: explicit stage value
        (`role:` refs expanded) → the stage's model role (implicit tier) →
        `feature_default_model` (bulk) → global default chat model. Empty or the
        literal "inherit" means "not set"."""
        from ....model_roles import resolve_model_pref, role_model_for

        resolved = resolve_model_pref(model)
        if resolved:
            return resolved
        if member:
            role_model = role_model_for(member)
            if role_model:
                return role_model
        resolved = resolve_model_pref(getattr(self.settings, "feature_default_model", ""))
        if resolved:
            return resolved
        from ....config import get_config_manager
        dm = get_config_manager().get("preferences.default_model")
        if dm:
            return str(dm)
        # Still nothing (no role, no feature default, no global default model).
        # Return "" rather than leaking the "inherit"/"role:" sentinels — the
        # registry's own fallback chain appends the default chat model, and an
        # install with no default model at all is misconfigured regardless.
        return ""

    async def check_relevance(self, text: str) -> RelevanceResult:
        """
        Check if text contains memorable information worth extracting.

        Uses a fast LLM call to filter out low-value turns like "thanks", "ok", etc.

        Args:
            text: The text to check

        Returns:
            RelevanceResult indicating if extraction should proceed
        """
        if not self.settings.relevance_filter_enabled:
            return RelevanceResult(is_relevant=True, reason="filter_disabled")

        # Quick heuristic pre-filter (skip LLM for obvious cases)
        loader = get_prompt_loader()
        text_lower = text.strip().lower()
        skip_patterns = loader.get_list("constants.skip_patterns")
        if text_lower in skip_patterns or len(text.strip()) < 10:
            return RelevanceResult(is_relevant=False, reason="heuristic_skip")

        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('relevance')
        except ValueError as e:
            # If provider unavailable, default to allowing extraction
            return RelevanceResult(is_relevant=True, reason="provider_unavailable", error=str(e))

        # Use custom prompt if configured, otherwise use default
        if self.settings.relevance_filter_prompt:
            prompt = self.settings.relevance_filter_prompt.replace("{text}", text)
        else:
            prompt = loader.get("extraction.relevance", text=text)

        messages = [
            Message(role=MessageRole.USER, content=prompt),
        ]

        try:
            result = await provider.complete(
                messages,
                model_id,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            # Log raw response for debugging
            logger.debug(f"Relevance raw response:\n{result.content}")

            # Parse to strip thinking tags
            parsed = parse_output(result.content)
            logger.debug(f"Relevance parsed content: {parsed.content}")
            logger.debug(f"Relevance has_thinking: {parsed.has_thinking}")

            # Use robust YES/NO extraction that handles reasoning models
            is_relevant = extract_yes_no_answer(result.content)
            logger.debug(f"Relevance extracted answer: {is_relevant}")

            # If extraction failed, default to relevant to avoid missing data
            if is_relevant is None:
                logger.warning("Could not extract YES/NO from response")
                is_relevant = True
                reason = "parse_failed_default_yes"
            else:
                reason = f"llm_{'YES' if is_relevant else 'NO'}"

            logger.debug(f"Relevance check: '{text[:50]}...' -> {reason}")
            return RelevanceResult(is_relevant=is_relevant, reason=reason)

        except Exception as e:
            logger.warning(f"Relevance check failed: {e}, defaulting to relevant")
            return RelevanceResult(is_relevant=True, reason="error_default", error=str(e))

    @staticmethod
    async def _complete_with_room(
        provider: Any, messages: list[Message], model_id: str, temperature: float, max_tokens: int,
    ) -> Any:
        """The model's answer. One that thought past its room is asked once more, with twice as
        much and, where the provider can ask for that, without thinking."""
        result = await provider.complete(messages, model_id, temperature=temperature, max_tokens=max_tokens)
        if result.finish_reason in ("length", "max_tokens"):
            result = await provider.complete(
                messages, model_id, temperature=temperature, max_tokens=2 * max_tokens, extra_body=NO_REASONING,
            )
        return result

    async def check_correction(self, text: str) -> CorrectionResult:
        """
        Check if text contains a user correction of previously stated information.

        Routes every gated turn to the LLM — the previous regex pre-filter
        missed paraphrases ("scratch that", "that isn't what I said") and the
        correction prompt already returns ``CORRECTION: NO`` for non-corrections.
        A cheap length/skip-pattern guard still short-circuits trivial inputs so
        we don't burn an LLM call on "ok" / "thanks".

        Args:
            text: The text to check for corrections

        Returns:
            CorrectionResult with original and corrected claims if found
        """
        if not self.settings.correction_detection_enabled:
            return CorrectionResult(is_correction=False)

        # Cheap pre-filter, purely for cost.
        if self.is_heuristic_skip(text):
            return CorrectionResult(is_correction=False)

        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('correction')
        except ValueError as e:
            logger.warning(f"Correction model not available: {e}")
            return CorrectionResult(success=False, error=str(e))

        prompt = get_prompt_loader().get("extraction.correction", text=text)

        messages = [
            Message(role=MessageRole.USER, content=prompt),
        ]

        try:
            result = await self._complete_with_room(provider, messages, model_id, temperature, max_tokens)

            # Parse response
            parsed = parse_output(result.content)
            content = parsed.content

            # Check for CORRECTION: YES/NO
            if "CORRECTION: NO" in content.upper():
                return CorrectionResult(is_correction=False)

            if "CORRECTION: YES" not in content.upper():
                logger.debug(f"Unclear correction response: {content[:100]}")
                return CorrectionResult(is_correction=False)

            # Extract ORIGINAL and CORRECTED
            original = None
            corrected = None

            original_match = re.search(r"ORIGINAL:\s*(.+?)(?:\n|CORRECTED:|$)", content, re.IGNORECASE | re.DOTALL)
            if original_match:
                original = original_match.group(1).strip()

            corrected_match = re.search(r"CORRECTED:\s*(.+?)(?:\n|$)", content, re.IGNORECASE | re.DOTALL)
            if corrected_match:
                corrected = corrected_match.group(1).strip()

            logger.info(f"Correction detected: '{original}' -> '{corrected}'")
            return CorrectionResult(
                is_correction=True,
                original_claim=original,
                corrected_claim=corrected,
                success=True,
            )

        except Exception as e:
            logger.warning(f"Correction check failed: {e}")
            return CorrectionResult(success=False, error=str(e))

    async def distill_procedure(
        self, candidates: list[dict[str, Any]], scope: str
    ) -> ProcedureDistillResult:
        """Distill a same-scope batch of procedure candidates into one Procedure.

        Applies the baseline-deviation filter (discard what a competent agent does
        by default) with signal-aware deference (explicit user rules are kept unless
        already covered). Returns ``keep=False`` to discard the batch.

        Each candidate dict carries ``signal`` ('correction' | 'explicit_rule') and
        ``content`` (the steer / rule text).
        """
        if not candidates:
            return ProcedureDistillResult(keep=False)

        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('procedural')
        except ValueError as e:
            logger.warning(f"Procedural distill model not available: {e}")
            return ProcedureDistillResult(keep=False, success=False, error=str(e))

        signals = sorted({(c.get("signal") or "").strip() for c in candidates if c.get("signal")})
        candidates_text = "\n".join(
            f"- [{c.get('signal', 'event')}] {(c.get('content') or '').strip()}"
            for c in candidates
        )
        loader = get_prompt_loader()
        prompt = loader.get(
            "extraction.distill_procedure",
            scope=scope,
            signals=", ".join(signals) or "unknown",
            candidates=candidates_text,
        )

        messages = [Message(role=MessageRole.USER, content=prompt)]

        try:
            result = await asyncio.wait_for(
                provider.complete(
                    messages,
                    model_id,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ),
                timeout=self.settings.procedural_distill_timeout_s,
            )
            content = parse_output(result.content).content
            ok, parsed, err = validate_json_output(content)
            if not ok or not isinstance(parsed, dict):
                logger.debug(f"Distill response not valid JSON: {err}: {content[:120]}")
                return ProcedureDistillResult(keep=False, success=False, error=err or "parse_error")

            keep = bool(parsed.get("keep"))
            body = (parsed.get("body") or "").strip()
            if keep and not body:
                # Model said keep but gave nothing actionable — treat as discard.
                keep = False
            return ProcedureDistillResult(
                keep=keep,
                trigger=(parsed.get("trigger") or "").strip(),
                body=body,
                rationale=(parsed.get("rationale") or "").strip(),
                success=True,
            )
        except TimeoutError:
            msg = f"distill model timed out after {self.settings.procedural_distill_timeout_s}s"
            logger.warning(f"Procedure distillation failed: {msg}")
            return ProcedureDistillResult(keep=False, success=False, error=msg)
        except Exception as e:
            logger.warning(f"Procedure distillation failed: {e}")
            return ProcedureDistillResult(keep=False, success=False, error=str(e))

    async def check_contradictions(
        self,
        new_claim: str,
        existing_facts: list[dict[str, Any]],
        new_temporal: str | None = None,
        new_confidence: float | None = None,
    ) -> ContradictionResult:
        """
        Check if a new fact repeats or contradicts one of the existing facts.

        Args:
            new_claim: The new fact claim to check
            existing_facts: List of existing facts with 'id', 'claim', and optionally
                'confidence', 'temporal_context', 'similarity_score' keys
            new_temporal: Temporal context of the new fact (current/past/future/null)
            new_confidence: Confidence score of the new fact

        Returns:
            ContradictionResult. An id that names none of `existing_facts` is left out;
            ``success`` is False when no answer could be had.
        """
        if not self.settings.contradiction_detection_enabled:
            return ContradictionResult(has_contradiction=False)

        if not existing_facts:
            return ContradictionResult(has_contradiction=False)

        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('contradiction')
        except ValueError as e:
            logger.warning(f"Contradiction model not available: {e}")
            return ContradictionResult(success=False, error=str(e))

        # Format existing facts with temporal context and confidence
        facts_lines = []
        for f in existing_facts:
            if not f.get('claim'):
                continue
            temporal = f.get('temporal_context') or 'null'
            confidence = f.get('confidence', 'unknown')
            facts_lines.append(f"[{f['id']}] {f['claim']} (temporal: {temporal}, confidence: {confidence})")
        facts_text = "\n".join(facts_lines)

        loader = get_prompt_loader()
        prompt = loader.get(
            "extraction.contradiction",
            new_claim=new_claim,
            new_temporal=new_temporal or "null",
            new_confidence=new_confidence if new_confidence is not None else "unknown",
            existing_facts=facts_text,
        )

        messages = [
            Message(role=MessageRole.USER, content=prompt),
        ]

        try:
            result = await self._complete_with_room(provider, messages, model_id, temperature, max_tokens)

            # Parse response: some models set the labels and the ids in Markdown
            content = re.sub(r"[*`]", "", parse_output(result.content).content)
            answers = {word.upper() for word in re.findall(r"\bCONTRADICTION\s*:\W*(YES|NO)", content, re.IGNORECASE)}

            def named(label: str) -> str | None:
                """The first fact that the answer names on the line of `label`, of those the model was
                shown. A line that begins with a no names none, whatever it goes on to say."""
                shown = "|".join(re.escape(str(fact["id"])) for fact in existing_facts)
                for line in re.findall(rf"\b{label}\s*:\W*(.*)", content, re.IGNORECASE):
                    found = re.search(rf"(?<![\w-])({shown})(?![\w-])", line)
                    if found and not re.match(r"(no|none|nothing|neither|n/a)\b", line, re.IGNORECASE):
                        return found.group(1)
                return None

            if "YES" not in answers:
                repeated = named("REPEATS")
                if repeated is None and "NO" not in answers:
                    logger.debug(f"Unclear contradiction response: {content[:100]}")
                    return ContradictionResult(success=False, error="unclear answer")
                return ContradictionResult(repeated_fact_id=repeated)

            # Extract FACT_ID, REASON, RESOLUTION
            fact_id = named("FACT_ID")
            reason = None
            resolution = "flag_review"

            reason_match = re.search(r"REASON:\s*(.+?)(?:\n|RESOLUTION:|$)", content, re.IGNORECASE | re.DOTALL)
            if reason_match:
                reason = reason_match.group(1).strip()

            resolution_match = re.search(r"RESOLUTION\s*:\W*(PREFER_NEW|PREFER_OLD|FLAG_REVIEW)", content, re.IGNORECASE)
            if resolution_match:
                resolution = resolution_match.group(1).lower()

            logger.info(f"Contradiction detected: fact_id={fact_id}, resolution={resolution}")
            return ContradictionResult(
                has_contradiction=True,
                contradicting_fact_id=fact_id,
                reason=reason,
                resolution=resolution,
                success=True,
            )

        except Exception as e:
            logger.warning(f"Contradiction check failed: {e}")
            return ContradictionResult(success=False, error=str(e))

    def _apply_confidence_calibration(self, facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Map LLM certainty levels to calibrated confidence scores.

        The LLM provides a 'certainty' field (explicit/implied/inferred/uncertain)
        which we map to numeric confidence values based on settings.

        Args:
            facts: List of fact dictionaries with 'certainty' field

        Returns:
            Facts with 'certainty' replaced by calibrated 'confidence' score
        """
        mapping = {
            "explicit": self.settings.confidence_explicit,
            "implied": self.settings.confidence_implied,
            "inferred": self.settings.confidence_inferred,
            "uncertain": self.settings.confidence_uncertain,
        }

        for fact in facts:
            certainty = fact.pop("certainty", "inferred")
            fact["confidence"] = mapping.get(certainty.lower(), self.settings.confidence_inferred)

        return facts

    def _normalize_temporal_fields(self, facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Normalize temporal_context from extraction.

        Validates that temporal_context is one of the allowed values
        (current, past, future) or sets to None.

        Args:
            facts: List of fact dictionaries with optional 'temporal_context' field

        Returns:
            Facts with normalized temporal_context
        """
        valid_contexts = {"current", "past", "future"}

        for fact in facts:
            context = fact.get("temporal_context")
            if context and str(context).lower() in valid_contexts:
                fact["temporal_context"] = str(context).lower()
            else:
                fact["temporal_context"] = None

        return facts

    @staticmethod
    def _normalize_subject(
        facts: list[dict[str, Any]], default: str,
    ) -> list[dict[str, Any]]:
        """Normalize each fact's ``subject`` to user|agent|third_party.

        Consolidation routes a fact to a channel by its subject (user → user
        channel, agent → self channel). The LLM emits ``subject`` per fact; if it
        is missing or unrecognized we fall back to ``default`` (the turn-role
        subject), which preserves the pre-subject behavior for older prompts.
        """
        valid = {"user", "agent", "third_party"}
        for fact in facts:
            subject = str(fact.get("subject", "")).strip().lower()
            fact["subject"] = subject if subject in valid else default
        return facts

    @staticmethod
    def _render_roster(
        roster: list[dict[str, str]] | None,
        addressed_agent_id: str | None,
    ) -> tuple[str, str]:
        """Render the ``{agent_roster}`` and ``{addressed_agent}`` prompt blocks.

        ``roster`` is ``[{agent_id, name}, ...]``; ``addressed_agent_id`` is the
        agent that "you"/"I" resolves to (the addressed agent on user turns, the
        speaking agent on assistant turns).
        """
        roster = roster or []
        members = [m for m in roster if m.get("agent_id")]
        if not members:
            roster_block = "(no agents recorded — this is a single-agent conversation)"
        else:
            roster_block = "\n".join(
                f'- {m.get("name") or m["agent_id"]} (id: {m["agent_id"]})'
                for m in members
            )

        addressed = next(
            (m for m in members if m.get("agent_id") == addressed_agent_id), None
        )
        if addressed:
            addressed_block = f'{addressed.get("name") or addressed["agent_id"]} (id: {addressed["agent_id"]})'
        elif addressed_agent_id:
            addressed_block = f"(id: {addressed_agent_id})"
        else:
            addressed_block = '(unknown — resolve "you"/"I" only if a single agent is listed)'
        return roster_block, addressed_block

    @staticmethod
    def _resolve_agent_attribution(
        facts: list[dict[str, Any]],
        roster: list[dict[str, str]] | None,
        default_agent_id: str | None,
        default_subject: str,
    ) -> list[dict[str, Any]]:
        """Normalize ``subject`` and resolve ``subject_agent`` (a name) → ``agent_id``.

        ``agent_id`` is the durable source of truth; the LLM supplies the agent's
        *name* (which it sees in the roster) and we resolve it authoritatively:
          - subject is normalized to user|agent|third_party (fallback ``default_subject``);
          - ``subject_agent`` is matched case-insensitively against the roster and
            stored as transient ``fact["subject_agent_id"]``;
          - a bare ``subject="agent"`` with no resolvable name falls back to
            ``default_agent_id`` (the addressed/producing agent);
          - a name that is NOT in the roster is never coerced into an agent_id — the
            fact is demoted to ``third_party`` so it lands in the active channel as an
            ordinary mention.
        """
        valid = {"user", "agent", "third_party"}
        by_name: dict[str, str] = {}
        ids: set[str] = set()
        for m in roster or []:
            aid = m.get("agent_id")
            if not aid:
                continue
            ids.add(aid)
            nm = (m.get("name") or "").strip().lower()
            if nm:
                by_name[nm] = aid

        for fact in facts:
            subject = str(fact.get("subject", "")).strip().lower()
            subject = subject if subject in valid else default_subject

            raw_agent = str(fact.pop("subject_agent", "") or "").strip()
            resolved: str | None = None
            if raw_agent:
                low = raw_agent.lower()
                if low in by_name:
                    resolved = by_name[low]
                elif raw_agent in ids:  # LLM echoed an id that is in the roster
                    resolved = raw_agent
                elif subject == "agent":
                    # Named an agent we don't know — don't fabricate an id; store the
                    # (already name-bearing) claim as an ordinary mention instead.
                    subject = "third_party"

            if subject == "agent" and not resolved:
                resolved = default_agent_id  # addressed/producing agent

            fact["subject"] = subject
            if resolved:
                fact["subject_agent_id"] = resolved
        return facts

    @staticmethod
    def _render_scope_context(
        known_entities: list[dict[str, Any]] | None,
        known_facts: list[dict[str, Any]] | None,
        max_entities: int = 8,
        max_facts: int = 12,
    ) -> tuple[str, str]:
        """
        Render scope context for stateful extraction prompts.

        Returns (known_entities_block, known_facts_block). Either may be the
        literal string "(none)" when no items are supplied — the prompt template
        substitutes both variables unconditionally.
        """
        if not known_entities:
            entities_block = "(none)"
        else:
            lines = []
            for e in known_entities[:max_entities]:
                aliases = e.get("aliases") or []
                alias_str = f" aliases={aliases}" if aliases else ""
                desc = (e.get("description") or "").strip()
                desc_str = f' desc="{desc}"' if desc else ""
                lines.append(
                    f'- id={e.get("id")} name="{e.get("name")}" '
                    f'type={e.get("type")}{alias_str}{desc_str}'
                )
            entities_block = "\n".join(lines)

        if not known_facts:
            facts_block = "(none)"
        else:
            lines = []
            for f in known_facts[:max_facts]:
                temporal = f.get("temporal_context") or "current"
                conf = f.get("confidence")
                conf_str = f" confidence={conf:.2f}" if isinstance(conf, (int, float)) else ""
                lines.append(
                    f'- id={f.get("id")} "{f.get("claim")}" '
                    f"(temporal={temporal}{conf_str})"
                )
            facts_block = "\n".join(lines)

        return entities_block, facts_block

    @staticmethod
    def is_heuristic_skip(text: str) -> bool:
        """Cheap filter (no LLM) for messages with nothing to learn: short ones made only of
        pleasantries and go-aheads (`constants.skip_patterns`, whatever the case and punctuation),
        or a single short word, which says little without the question it answers. "I'm vegan" is read.

        Exposed so the windowed consolidation path can pre-filter turns BEFORE
        window assembly (a pleasantry must not consume window budget)."""
        said = " ".join(_WORDS.findall(text.lower().replace("\u2019", "'")))
        if " " not in said and len(said) < len("nevermind") and not _SPACELESS.search(said):
            return True
        # The length bounds the ways in which repeated phrases can be told apart.
        return len(said) <= 60 and _only_of(
            tuple(get_prompt_loader().get_list("constants.skip_patterns"))).fullmatch(said) is not None

    async def check_relevance_and_extract(
        self,
        text: str,
        source_turn_id: str | None = None,
        known_entities: list[dict[str, Any]] | None = None,
        known_facts: list[dict[str, Any]] | None = None,
        roster: list[dict[str, str]] | None = None,
        addressed_agent_id: str | None = None,
    ) -> CombinedExtractionResult:
        """
        Combined relevance check and extraction in a single LLM call.

        This reduces LLM calls by ~75% compared to separate relevance + extraction.
        Uses a reasoning model (lmstudio:nvidia/nemotron-3-nano by default) for better quality
        on the two-step analysis task.

        Args:
            text: The text to check and extract from
            source_turn_id: Optional source turn ID for attribution

        Returns:
            CombinedExtractionResult with relevance and extracted data
        """
        # Quick heuristic pre-filter (skip LLM for obvious cases)
        loader = get_prompt_loader()
        if self.is_heuristic_skip(text):
            return CombinedExtractionResult(
                is_relevant=False,
                reason="heuristic_skip",
                success=True,
            )

        # Get provider for combined extraction (uses reasoning model)
        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('combined')
        except ValueError as e:
            logger.warning(f"Combined extraction provider unavailable: {e}")
            return CombinedExtractionResult(
                is_relevant=True,  # Default to relevant when provider unavailable
                reason="provider_unavailable",
                success=False,
                error=str(e),
            )

        # Build prompt using the combined relevance+extraction template.
        # Pass scope context so the LLM can mark mentions as existing_entity_id
        # and emit refines_fact_id when a claim sharpens a known fact.
        entities_block, facts_block = self._render_scope_context(known_entities, known_facts)
        roster_block, addressed_block = self._render_roster(roster, addressed_agent_id)
        prompt = loader.get(
            "extraction.combined_with_relevance",
            text=text,
            known_entities=entities_block,
            known_facts=facts_block,
            agent_roster=roster_block,
            addressed_agent=addressed_block,
        )

        messages = [
            Message(role=MessageRole.USER, content=prompt),
        ]

        try:
            result = await provider.complete(
                messages,
                model_id,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            tokens_used = result.usage.get("total_tokens", 0) if result.usage else 0

            # Parse the response
            parsed = self._parse_combined_response(result.content)

            if not parsed.success:
                logger.warning(f"Failed to parse combined response: {parsed.error}")
                return CombinedExtractionResult(
                    is_relevant=True,  # Default to relevant on parse error
                    reason="parse_error_default_relevant",
                    tokens_used=tokens_used,
                    success=False,
                    error=parsed.error,
                )

            # Apply confidence calibration and normalize temporal fields
            if parsed.facts:
                parsed.facts = self._apply_confidence_calibration(parsed.facts)
                parsed.facts = self._normalize_temporal_fields(parsed.facts)
                # Default subject is the user (this is the user-turn extractor); a fact
                # about an agent/third party keeps its declared subject. Resolve the
                # LLM-supplied agent NAME → agent_id (source of truth); a bare agent
                # subject falls back to the addressed agent.
                parsed.facts = self._resolve_agent_attribution(
                    parsed.facts, roster, addressed_agent_id, default_subject="user",
                )

            # Add source turn ID to facts
            if source_turn_id:
                for fact in parsed.facts:
                    fact["source_turn_id"] = source_turn_id

            parsed.tokens_used = tokens_used
            parsed.reason = "llm_extracted" if parsed.is_relevant else "llm_not_relevant"

            logger.debug(
                f"Combined extraction: relevant={parsed.is_relevant}, "
                f"{len(parsed.entities)} entities, {len(parsed.facts)} facts"
            )

            return parsed

        except Exception as e:
            logger.exception(f"Combined extraction failed: {e}")
            return CombinedExtractionResult(
                is_relevant=True,  # Default to relevant on error
                reason="error_default_relevant",
                success=False,
                error=str(e),
            )

    @staticmethod
    def _render_registry(
        entities: list[dict[str, Any]] | None,
        facts: list[dict[str, Any]] | None,
    ) -> tuple[str, str]:
        """Render the window registry (prior-window extractions, no ids yet)."""
        ent_lines = [
            f'- name="{e.get("name")}" type={e.get("type")} aliases={e.get("aliases") or []}'
            for e in (entities or [])
        ]
        fact_lines = [f'- "{f.get("claim")}"' for f in (facts or []) if f.get("claim")]
        return ("\n".join(ent_lines) or "(none)", "\n".join(fact_lines) or "(none)")

    async def check_relevance_and_extract_window(
        self,
        turns: list[dict[str, Any]],
        known_entities: list[dict[str, Any]] | None = None,
        known_facts: list[dict[str, Any]] | None = None,
        registry_entities: list[dict[str, Any]] | None = None,
        registry_facts: list[dict[str, Any]] | None = None,
        conversation_overview: str | None = None,
        roster: list[dict[str, str]] | None = None,
    ) -> CombinedExtractionResult:
        """Windowed combined relevance + extraction over multiple user turns
        (§2.10 Slice 1 — one call sees the whole window, so recurring mentions
        resolve to ONE entity and relationships may span turns).

        ``turns`` items: {index (1-based), content, turn_id, addressed_agent_id,
        addressed_agent_name}. Each fact's LLM-emitted ``source_turn`` index is
        mapped to that turn's id → per-fact ``source_turn_id`` (fixes the
        user-fact provenance gap of the per-turn path). Pleasantry turns are
        expected to be pre-filtered by the caller via `is_heuristic_skip`.
        """
        if not turns:
            return CombinedExtractionResult(is_relevant=False, reason="empty_window",
                                            success=True)
        loader = get_prompt_loader()
        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('combined')
        except ValueError as e:
            logger.warning(f"Windowed extraction provider unavailable: {e}")
            return CombinedExtractionResult(
                is_relevant=True, reason="provider_unavailable",
                success=False, error=str(e),
            )
        # A window's JSON scales with the window, and reasoning models spend
        # output tokens thinking before it — give the window path more output
        # headroom than the per-turn stage default.
        max_tokens = max(max_tokens, self.settings.extraction_window_max_output_tokens)

        turns_block = "\n".join(
            f"[T{t['index']} | addressed: {t.get('addressed_agent_name') or '(unknown)'}] "
            f"{t['content']}"
            for t in turns
        )
        entities_block, facts_block = self._render_scope_context(known_entities, known_facts)
        registry_entities_block, registry_facts_block = self._render_registry(
            registry_entities, registry_facts)
        roster_block, _ = self._render_roster(roster, None)
        prompt = loader.get(
            "extraction.combined_window",
            turns=turns_block,
            conversation_overview=(conversation_overview or "(none)").strip(),
            known_entities=entities_block,
            known_facts=facts_block,
            registry_entities=registry_entities_block,
            registry_facts=registry_facts_block,
            agent_roster=roster_block,
        )
        messages = [Message(role=MessageRole.USER, content=prompt)]

        try:
            result = await provider.complete(
                messages, model_id, temperature=temperature, max_tokens=max_tokens,
            )
            tokens_used = result.usage.get("total_tokens", 0) if result.usage else 0
            parsed = self._parse_combined_response(result.content)
            if not parsed.success:
                logger.warning(f"Failed to parse windowed response: {parsed.error}")
                return CombinedExtractionResult(
                    is_relevant=True, reason="parse_error_default_relevant",
                    tokens_used=tokens_used, success=False, error=parsed.error,
                )
            if parsed.truncated and len(turns) > 1:
                # Repair salvaged a prefix — the tail (usually the relationships
                # array) is gone. Fail the multi-turn window so the caller's
                # split-retry produces smaller outputs; single-turn windows keep
                # the salvage (better than nothing).
                logger.warning(
                    f"Windowed response truncated ({len(turns)} turns) — "
                    "failing window for split-retry")
                return CombinedExtractionResult(
                    is_relevant=True, reason="truncated_retry",
                    tokens_used=tokens_used, success=False,
                    error="truncated output (repaired prefix discarded for retry)",
                )

            idx_to_turn = {t["index"]: t for t in turns}
            # Window-level fallback for "you"-resolution: the most common
            # addressed agent across the window's turns.
            addr_ids = [t.get("addressed_agent_id") for t in turns if t.get("addressed_agent_id")]
            window_default = max(set(addr_ids), key=addr_ids.count) if addr_ids else None

            if parsed.facts:
                parsed.facts = self._apply_confidence_calibration(parsed.facts)
                parsed.facts = self._normalize_temporal_fields(parsed.facts)
                resolved_facts = []
                for fact in parsed.facts:
                    source_turn = fact.pop("source_turn", None)
                    src = None
                    if isinstance(source_turn, int | float) or (
                            isinstance(source_turn, str) and str(source_turn).isdigit()):
                        src = idx_to_turn.get(int(source_turn))
                    if src is None and source_turn is not None:
                        logger.debug(f"windowed fact carries bad source_turn={source_turn!r}")
                    # Attribution resolves "you" against the SOURCE turn's
                    # addressed agent (windows can address multiple agents).
                    addressed = (src or {}).get("addressed_agent_id") or window_default
                    fact = self._resolve_agent_attribution(
                        [fact], roster, addressed, default_subject="user",
                    )[0]
                    fact["source_turn_id"] = (src or {}).get("turn_id")
                    resolved_facts.append(fact)
                parsed.facts = resolved_facts

            parsed.tokens_used = tokens_used
            parsed.reason = "llm_extracted" if parsed.is_relevant else "llm_not_relevant"
            logger.debug(
                f"Windowed extraction: turns={len(turns)} relevant={parsed.is_relevant}, "
                f"{len(parsed.entities)} entities, {len(parsed.facts)} facts, "
                f"{len(parsed.relationships)} relationships"
            )
            return parsed

        except Exception as e:
            logger.exception(f"Windowed extraction failed: {e}")
            return CombinedExtractionResult(
                is_relevant=True, reason="error_default_relevant",
                success=False, error=str(e),
            )

    # Confidence mapping for assistant self-extraction certainty levels
    _ASSISTANT_CONFIDENCE_MAP = {
        "definitive": 0.90,
        "analytical": 0.75,
        "speculative": 0.55,
    }

    def _apply_assistant_confidence_calibration(self, facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Map assistant certainty levels (definitive/analytical/speculative) to confidence scores."""
        for fact in facts:
            certainty = fact.pop("certainty", "analytical")
            fact["confidence"] = self._ASSISTANT_CONFIDENCE_MAP.get(certainty.lower(), 0.65)
        return facts

    async def check_relevance_and_extract_assistant(
        self,
        text: str,
        source_turn_id: str | None = None,
        known_entities: list[dict[str, Any]] | None = None,
        known_facts: list[dict[str, Any]] | None = None,
        roster: list[dict[str, str]] | None = None,
        addressed_agent_id: str | None = None,
    ) -> CombinedExtractionResult:
        """
        Extract self-knowledge from an assistant response.

        Uses the assistant_self prompt template which focuses on the agent's
        own reasoning: conclusions, hypotheses, plans, patterns, insights.

        Args:
            text: The assistant response text
            source_turn_id: Optional source turn ID for attribution

        Returns:
            CombinedExtractionResult with extracted self-knowledge
        """
        loader = get_prompt_loader()

        # Skip short/trivial responses
        if len(text.strip()) < 100:
            return CombinedExtractionResult(
                is_relevant=False,
                reason="assistant_too_short",
                success=True,
            )

        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('combined')
        except ValueError as e:
            logger.warning(f"Assistant extraction provider unavailable: {e}")
            return CombinedExtractionResult(
                is_relevant=False,
                reason="provider_unavailable",
                success=False,
                error=str(e),
            )

        entities_block, facts_block = self._render_scope_context(known_entities, known_facts)
        roster_block, addressed_block = self._render_roster(roster, addressed_agent_id)
        prompt = loader.get(
            "extraction.assistant_self",
            text=text,
            known_entities=entities_block,
            known_facts=facts_block,
            agent_roster=roster_block,
            addressed_agent=addressed_block,
        )
        messages = [Message(role=MessageRole.USER, content=prompt)]

        try:
            result = await provider.complete(
                messages,
                model_id,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            tokens_used = result.usage.get("total_tokens", 0) if result.usage else 0
            parsed = self._parse_combined_response(result.content)

            if not parsed.success:
                logger.warning(f"Failed to parse assistant extraction response: {parsed.error}")
                return CombinedExtractionResult(
                    is_relevant=False,
                    reason="parse_error",
                    tokens_used=tokens_used,
                    success=False,
                    error=parsed.error,
                )

            if parsed.facts:
                parsed.facts = self._apply_assistant_confidence_calibration(parsed.facts)
                # Default subject is the agent (this is the assistant-turn extractor);
                # a fact about the user/third party keeps its declared subject. Resolve
                # subject_agent NAME → agent_id; a bare agent subject is the speaking
                # (addressed) agent.
                parsed.facts = self._resolve_agent_attribution(
                    parsed.facts, roster, addressed_agent_id, default_subject="agent",
                )

            if source_turn_id:
                for fact in parsed.facts:
                    fact["source_turn_id"] = source_turn_id

            parsed.tokens_used = tokens_used
            parsed.reason = "assistant_extracted" if parsed.is_relevant else "assistant_not_relevant"

            logger.debug(
                f"Assistant extraction: relevant={parsed.is_relevant}, "
                f"{len(parsed.entities)} entities, {len(parsed.facts)} facts"
            )

            return parsed

        except Exception as e:
            logger.exception(f"Assistant extraction failed: {e}")
            return CombinedExtractionResult(
                is_relevant=False,
                reason="error",
                success=False,
                error=str(e),
            )

    @staticmethod
    def _repair_truncated_json(text: str) -> dict | None:
        """
        Attempt to repair truncated JSON from LLM output.

        Handles common truncation cases: unterminated strings, unclosed
        arrays/objects. Tries progressively aggressive truncation to find
        a parseable prefix.

        Returns:
            Parsed dict if repair succeeded, None otherwise.
        """
        # Strip trailing incomplete tokens (e.g. partial key/value after last comma)
        # Then close open brackets/braces
        for trim_pattern in [
            # Try as-is first, just closing brackets
            None,
            # Trim after last complete array element or object entry
            re.compile(r',\s*(?:"[^"]*":\s*)?(?:"[^"]*)?$', re.DOTALL),
            # Trim after last complete object in an array
            re.compile(r',\s*\{[^}]*$', re.DOTALL),
        ]:
            attempt = text
            if trim_pattern:
                attempt = trim_pattern.sub('', attempt)

            # Close unterminated string
            if attempt.count('"') % 2 != 0:
                attempt += '"'

            # Close open brackets/braces in reverse order
            open_stack = []
            in_string = False
            escape = False
            for ch in attempt:
                if escape:
                    escape = False
                    continue
                if ch == '\\' and in_string:
                    escape = True
                    continue
                if ch == '"':
                    in_string = not in_string
                    continue
                if in_string:
                    continue
                if ch in ('{', '['):
                    open_stack.append('}' if ch == '{' else ']')
                elif ch in ('}', ']') and open_stack:
                    open_stack.pop()

            attempt += ''.join(reversed(open_stack))

            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue

        return None

    def _parse_combined_response(self, content: str) -> CombinedExtractionResult:
        """
        Parse combined relevance+extraction LLM response.

        Handles reasoning model output with thinking tags — some models
        embed the JSON answer inside <think> blocks instead of after them.

        Args:
            content: Raw LLM response

        Returns:
            CombinedExtractionResult with parsed data
        """
        # Strip thinking tags from reasoning models
        parsed_output = parse_output(content)
        cleaned_content = parsed_output.content

        if parsed_output.has_thinking:
            logger.debug("Stripped thinking tags from combined response")

        # Normalize double braces (LLM sometimes outputs {{ }} instead of { })
        cleaned_content = cleaned_content.replace("{{", "{").replace("}}", "}")

        # A model's JSON can hold anything where a name was asked for. A number is taken as
        # one (a room, a year); what has no name after that is left out.
        def _name(value: Any) -> str:
            if isinstance(value, int | float) and not isinstance(value, bool):
                return str(value)
            return value if isinstance(value, str) and value.strip() else ""

        def _items(found: Any, required: tuple[str, ...], several: str | None = None) -> list[dict[str, Any]]:
            """The dicts in `found` that have a name under each of `required`, with only
            names in the list under `several`."""
            items = []
            for item in found if isinstance(found, list) else []:
                names = {key: _name(item.get(key)) for key in required} if isinstance(item, dict) else {}
                if not names or not all(names.values()):
                    continue
                item = {**item, **names}
                if several in item:
                    listed = item[several] if isinstance(item[several], list) else []
                    item[several] = [name for name in map(_name, listed) if name]
                items.append(item)
            return items

        def _make_result(parsed: dict) -> CombinedExtractionResult:
            return CombinedExtractionResult(
                is_relevant=parsed.get("is_relevant", False),
                entities=_items(parsed.get("entities"), ("name",), "aliases"),
                facts=_items(parsed.get("facts"), ("claim",), "entity_names"),
                relationships=_items(parsed.get("relationships"), ("source", "target", "type")),
                success=True,
            )

        def _try_extract_json(text: str) -> CombinedExtractionResult | None:
            """Try multiple strategies to extract JSON from text."""
            if not text or not text.strip():
                return None

            # Direct JSON parse
            is_valid, parsed, _ = validate_json_output(text)
            if is_valid and parsed:
                return _make_result(parsed)

            # Regex patterns for JSON extraction
            json_patterns = [
                r'```json\s*([\s\S]*?)```',
                r'```\s*([\s\S]*?)```',
                r'(\{[\s\S]*\})',
            ]

            for pattern in json_patterns:
                match = re.search(pattern, text)
                if match:
                    try:
                        json_str = match.group(1).strip()
                        parsed = json.loads(json_str)
                        if isinstance(parsed, dict):
                            return _make_result(parsed)
                    except json.JSONDecodeError:
                        continue

            # Try to repair truncated JSON
            json_start = text.find('{')
            if json_start >= 0:
                repaired = self._repair_truncated_json(text[json_start:])
                if repaired and isinstance(repaired, dict):
                    logger.debug("Repaired truncated JSON from combined response")
                    result = _make_result(repaired)
                    result.truncated = True
                    return result

            return None

        # 1. Try parsing the main content (after thinking stripped)
        result = _try_extract_json(cleaned_content)
        if result:
            return result

        _debug_llm = os.environ.get("DEBUG_LOG_LLM_REQUESTS", "").strip() not in ("", "0", "false")

        if _debug_llm:
            logger.info(
                f"JSON extraction failed on cleaned content ({len(cleaned_content)} chars). "
                f"Cleaned: {cleaned_content[:300]!r} | "
                f"Has thinking: {parsed_output.has_thinking}"
            )

        # 2. Fallback: search the raw response directly
        #    Handles edge cases where thinking tag stripping mangled the output
        if content != cleaned_content:
            result = _try_extract_json(content)
            if result:
                logger.debug("Found JSON in raw response (tag stripping may have mangled output)")
                return result

        # 3. No JSON found at all — check if the model just skipped JSON output.
        #    Relevant responses MUST contain JSON (entities/facts), so a response
        #    with no JSON-like content is almost certainly a "not relevant" answer
        #    where the model didn't follow the output format.
        has_json_content = '{' in content
        if not has_json_content:
            if _debug_llm:
                logger.info(
                    "No JSON in extraction response — treating as non-relevant. "
                    f"Raw response ({len(content)} chars): {content[:500]}"
                )
            return CombinedExtractionResult(
                is_relevant=False,
                reason="no_json_inferred_not_relevant",
                success=True,
            )

        # JSON-like content exists but couldn't be parsed — real failure
        msg = "Malformed JSON in extraction response"
        if _debug_llm:
            msg += f". Raw ({len(content)} chars): {content[:500]}"
        logger.warning(msg)
        return CombinedExtractionResult(
            success=False,
            error="JSON parse error: malformed JSON in response",
        )

    async def extract_all(
        self,
        text: str,
        source_turn_id: str | None = None,
    ) -> ExtractionResult:
        """
        Extract entities, facts, and relationships in a single call.

        Combines extraction for efficiency (one API call instead of three).

        Args:
            text: The text to extract information from
            source_turn_id: Optional source turn ID for attribution

        Returns:
            ExtractionResult containing entities, facts, and relationships
        """
        if not self.settings.extraction_enabled:
            logger.debug("Extraction is disabled")
            return ExtractionResult(success=True)

        if not text or len(text.strip()) < 20:
            logger.debug("Text too short for extraction")
            return ExtractionResult(success=True)

        try:
            provider, model_id, temperature, max_tokens = self._get_provider_for_stage('extraction')
        except ValueError as e:
            logger.warning(f"Extraction model not available: {e}")
            return ExtractionResult(success=False, error=str(e))

        prompt = self._build_combined_extraction_prompt(text)
        messages = [
            Message(role=MessageRole.SYSTEM, content=self._get_system_prompt()),
            Message(role=MessageRole.USER, content=prompt),
        ]

        try:
            result = await provider.complete(
                messages,
                model_id,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            parsed = self._parse_extraction_response(result.content)
            parsed.tokens_used = result.usage.get("total_tokens", 0) if result.usage else 0

            # Add source turn ID to facts
            if source_turn_id:
                for fact in parsed.facts:
                    fact["source_turn_id"] = source_turn_id

            logger.info(
                f"Extraction complete: {len(parsed.entities)} entities, "
                f"{len(parsed.facts)} facts, {len(parsed.relationships)} relationships"
            )

            return parsed

        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return ExtractionResult(success=False, error=str(e))

    def extract_entities(self, text: str) -> list[dict[str, Any]]:
        """Extract only entities from text."""
        result = run_coro_sync(self.extract_all(text))
        return result.entities

    def extract_facts(self, text: str) -> list[dict[str, Any]]:
        """Extract only facts from text."""
        result = run_coro_sync(self.extract_all(text))
        return result.facts

    def extract_relationships(
        self,
        text: str,
        entities: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Extract relationships given existing entities.

        Uses a focused extraction call when entities are already known.

        Args:
            text: The text to extract relationships from
            entities: List of entities found in the text

        Returns:
            List of relationship dictionaries
        """
        if not entities:
            return []

        # For relationship extraction with known entities,
        # we still do combined extraction but focus on relationships
        result = run_coro_sync(self.extract_all(text))
        return result.relationships

    def _get_default_system_prompt(self) -> str:
        """Get the default system prompt for extraction (used when no custom prompt set)."""
        loader = get_prompt_loader()
        entity_types = ", ".join(self.settings.entity_types)
        relationship_types = ", ".join(self.settings.relationship_types)
        condense_instruction = (
            loader.get("extraction.condense_instruction")
            if self.settings.extraction_condense_facts else ""
        )

        return loader.get(
            "extraction.system",
            entity_types=entity_types,
            relationship_types=relationship_types,
            condense_instruction=condense_instruction,
        )

    def _get_default_relevance_prompt(self) -> str:
        """Get the default relevance filter prompt (used when no custom prompt set)."""
        loader = get_prompt_loader()
        return loader.get("extraction.relevance")

    def _get_system_prompt(self) -> str:
        """Get the system prompt for extraction."""
        # Use custom prompt if configured
        if self.settings.extraction_system_prompt:
            # Allow template variables in custom prompt
            return self.settings.extraction_system_prompt.replace(
                "{entity_types}", ", ".join(self.settings.entity_types)
            ).replace(
                "{relationship_types}", ", ".join(self.settings.relationship_types)
            )

        return self._get_default_system_prompt()

    def _build_combined_extraction_prompt(self, text: str) -> str:
        """Build the user prompt with JSON output schema."""
        # Truncate very long texts to avoid token limits
        max_chars = 8000
        if len(text) > max_chars:
            truncated_chars = len(text) - max_chars
            logger.warning(
                f"Text truncated for extraction: {truncated_chars} chars removed "
                f"({len(text)} -> {max_chars})"
            )
            text = text[:max_chars] + "\n...[truncated]"

        loader = get_prompt_loader()
        return loader.get("extraction.combined", text=text)

    def _parse_extraction_response(self, content: str) -> ExtractionResult:
        """
        Parse LLM response into ExtractionResult.

        Handles various response formats including markdown-wrapped JSON.
        Strips thinking tags from reasoning models before parsing.

        Args:
            content: The raw LLM response content

        Returns:
            ExtractionResult with parsed entities, facts, and relationships
        """
        # Strip thinking tags from reasoning models (e.g., Nemotron)
        parsed_output = parse_output(content)
        cleaned_content = parsed_output.content

        if parsed_output.has_thinking:
            logger.debug("Stripped thinking tags from extraction response")

        # First try the output_parser utility
        is_valid, parsed, error = validate_json_output(cleaned_content)

        if is_valid and parsed:
            return ExtractionResult(
                entities=parsed.get("entities", []),
                facts=parsed.get("facts", []),
                relationships=parsed.get("relationships", []),
                success=True,
            )

        # Try to extract JSON directly from response
        # Handle cases where LLM adds extra text
        json_patterns = [
            r'```json\s*([\s\S]*?)```',  # Markdown code block
            r'```\s*([\s\S]*?)```',       # Generic code block
            r'(\{[\s\S]*\})',             # Raw JSON object
        ]

        for pattern in json_patterns:
            match = re.search(pattern, cleaned_content)
            if match:
                try:
                    json_str = match.group(1).strip()
                    parsed = json.loads(json_str)
                    return ExtractionResult(
                        entities=parsed.get("entities", []),
                        facts=parsed.get("facts", []),
                        relationships=parsed.get("relationships", []),
                        success=True,
                    )
                except json.JSONDecodeError:
                    continue

        # If all parsing attempts fail, log and return empty result
        logger.warning(f"Failed to parse extraction response: {error}")
        logger.debug(f"Raw response: {cleaned_content[:500]}...")
        return ExtractionResult(success=False, error=f"JSON parse error: {error}")


# Module-level singleton
_extraction_service: ExtractionService | None = None


def get_extraction_service() -> ExtractionService:
    """Get the global extraction service instance."""
    global _extraction_service
    if _extraction_service is None:
        _extraction_service = ExtractionService()
    return _extraction_service


def reset_extraction_service() -> None:
    """Reset the extraction service (useful for testing)."""
    global _extraction_service
    _extraction_service = None
