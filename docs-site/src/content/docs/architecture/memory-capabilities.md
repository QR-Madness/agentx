# Memory Capabilities Manifest

A single, scannable map of **what the memory system can do and how the pieces connect**.
This is the capability manifest — for the layer-by-layer build details (class signatures,
storage, indexes) see [Memory Architecture](./memory.md); for the user-facing feature
tour see [Memory (feature)](../features/memory.md).

The system is deliberately interconnected: a conversation turn flows through extraction →
consolidation → semantic facts/entities, all scoped by **channel**, and is later surfaced
by multi-technique recall. The matrix indexes every capability; the sections below explain
each one and how it feeds the others.

## Capability matrix

| Capability | Layer | Status | Entrypoint (code) | Channel scope |
|------------|-------|--------|-------------------|---------------|
| Conversation capture | episodic | shipped | `AgentMemory.store_turns` / `store_turn` (`memory/interface.py`); transcript row via `memory/turn_log.py`, then the projection (`memory/episodic.py`) | active (+ `agent_id` on assistant turns) |
| Transcript without memory | episodic | shipped | `EpisodicMemory.store_transcript`, for a background turn of an agent whose memory is off (`streaming/persistence.py::TranscriptOnly`) | active |
| Semantic facts & entities | semantic | shipped | `learn_fact`, `upsert_entity` (`memory/semantic.py`) | per subject |
| Procedural strategies | procedural | shipped | `record_tool_usage`, `detect_patterns` (`memory/procedural.py`) | active / `_self_` |
| Procedural distillation + key procedures | procedural | shipped | encode (`stage_procedure_candidate`) → distill (`distill_procedures`) → `learn_procedure` + `get_reflex_procedures` (`memory/procedural.py`) | `_self_{agent_id}` (corrections) / channel (rules) |
| Working memory | working | shipped | `WorkingMemory` (Redis, TTL) | active |
| Goal tracking | semantic | shipped | `add_goal` / `complete_goal` / `get_goals_for_conversation`; `TaskPlanner` | active, conversation-scoped |
| Relevance + extraction | extraction | shipped | `ExtractionService.check_relevance_and_extract[_assistant]` | — |
| Consolidation (episodic→semantic) | jobs | shipped | `consolidate_episodic_to_semantic()` (15-min) | global sweep |
| Subject-aware attribution | extraction/jobs | shipped | `_resolve_agent_attribution`, `_resolve_subject_channel` | routes to subject's channel |
| Multi-agent attribution | jobs | shipped | `_ensure_agent_entities`; Agent entities | `_self_{agent_id}` per agent |
| Fact verification | jobs | shipped | claim hash → the stored facts close to it → `check_contradictions` (repeats, contradicts or neither); the newest word counts | per channel, with `_global` |
| Remember and forget on request | semantic / jobs | shipped | the `remember_this` and `forget` tools (`mcp/internal_tools.py`) have the user's own messages read (`ExtractionService.what_is_asked_of_memory`); extraction marks what is new (`remember`), and the sweep keeps out what was said before a forgetting (`_says_what_was_forgotten`) | remember: active, with `_global`; forget: active, and all outside projects |
| Corrections / supersession | jobs | shipped | `check_correction`, `_handle_user_correction` | per channel |
| Recall (5 techniques) | recall | shipped | `RecallLayer.recall` (hybrid, entity-centric, query-expansion, HyDE, self-query) | `[active, _self_, _global]` |
| Two-stage rerank | recall | shipped | `RecallLayer._cross_encoder_stage` — 50-candidate pool → post-fusion cross-encoder, bounded demotion (cap 2); default-ON | `[active, _self_, _global]` |
| A follow-up asked again | recall | shipped | `RecallLayer._ask_again` + `memory/formulate.py`: a message that finds nothing by itself is restated by a fast model with the last turns and memory's own names; each question is ranked for itself; default-ON, needs a model for the Fast Utility role | `[active, _self_, _global]` |
| Key facts | recall | shipped | `AgentMemory.get_salient_core` → `get_salient_facts`/`get_salient_entities` (`memory/semantic.py`); injected as the prio-70 ledger block (`agent/context_ledger.py`) | `[active, _self_, _global]` |
| Past-conversation leads | recall | shipped | `AgentMemory.derive_conversation_leads` (fact `source_turn_id` → origin turn) → prio-28 pointer block; `read_conversation` pull tool (also `conversation_id="current"` — the digest-expandability path, served from the durable transcript so it works even with memory off) | leads: past conversations; pulls: any incl. current |
| Context gating | context | shipped | `ToolOutputCompressor`, `tool_output_chunker`, trajectory compression | active |
| Structured conversation state | working | shipped | `conversation_state_storage.py` (Redis hot cache + durable Postgres `conversation_state`); `update_conversation_state` tool + `GET/PATCH /api/conversations/{id}/state` | conversation (durable) |
| Conversation context ledger | context | shipped | `assemble_ledger` (`agent/context_ledger.py`) — priority blocks + verbatim budget | per turn |
| State compaction (rolling digest) | context | shipped | `SessionManager.maybe_compact_to_state` → `ConversationState.digest`; `_ensure_summary_coverage` (INV-CTX-1) | conversation |
| Memory-tool coaching | prompts | shipped | `memory-tools` built-in prompt layer (`prompts/layers.py`) — ASSUME INTERRUPTION, recall-gating, leads-vs-transcript, untrusted content | — |
| Poisoning defense (single-writer + provenance) | security | shipped | INV-8; `_coerce_author` (no forged `system` author), no auto-ingest of tool/web output; guard `MemoryPoisoningTest` | conversation state |
| Project memory scoping | channels | shipped | `_resolve_project_channel_workspace` (`views.py`) → `AgentConfig.memory_channel = _project_{ws_id}` | `_project_{workspace_id}` (opt-out: `memory.project_channels`) |
| Cross-channel promotion | lifecycle | shipped | `promote_to_global` | → `_global` |
| Salience decay | lifecycle | shipped | decay job (`consolidation/`) | all |
| Entity dedupe | lifecycle | shipped | `dedupe_entities` (mgmt cmd) | per/cross channel |
| Deterministic link backfill | lifecycle | shipped | `link_facts_to_entities` (`entity_linking` job, 30-min) | all |
| Turn embedding backfill | lifecycle | shipped | `_backfill_turn_embeddings` (`entity_linking` job; `turns_missing_embeddings` / `set_turn_embeddings` / `mark_turns_refused`) | all |
| Manual fact↔entity link | lifecycle | shipped | `link_fact_to_entity` / `unlink_fact_from_entity` (`memory/semantic.py`); `POST/DELETE /api/memory/facts/{id}/entities` | per fact |
| Agent-attribution backfill | lifecycle | shipped | `backfill_agent_attribution` (mgmt cmd) | `_self_{agent_id}` |
| Portability (export/import) | ops | shipped | `MemoryExporter` / `MemoryImporter` (v3 envelope: + procedures, + entity relationships and mentions) | channel set / `_all` |
| Extract (verified deletion) | ops | shipped | `extract_memory` (`portability/extract.py`); `POST /api/memory/extract` | exact channel set (never `_global`) |
| Debug harness | ops | shipped | `debug_attribution` (mgmt cmd) | scenario-scoped |

## How the pieces connect

```mermaid
graph TD
    WS[Project<br/>workspace membership] -->|"_project_&lt;ws_id&gt; = active channel"| T
    T[Conversation turn<br/>store_turns] --> LOG[(Transcript<br/>conversation_logs)]
    LOG -->|projection, best effort| EP[(Episodic<br/>memory_turns + vectors)]
    EP -->|15-min sweep| CON[Consolidation]
    CON --> EX[Extraction<br/>relevance + facts + subject_agent]
    EX --> ATTR[Attribution<br/>name → agent_id]
    ATTR --> ROUTE{Subject → channel}
    ROUTE -->|user / third_party| ACT[(active channel)]
    ROUTE -->|agent: subject_agent_id| SELF[(_self_&lt;agent_id&gt;)]
    EX --> VER[Fact verification<br/>hash → facts close to it → LLM]
    VER --> SEM[(Semantic<br/>facts + entities + Agent entities)]
    ACT --> SEM
    SELF --> SEM
    SEM -->|promote_to_global| GLOB[(_global)]
    SEM --> RECALL[RecallLayer<br/>5 techniques]
    GLOB --> RECALL
    RECALL -->|"[active, _self_, _global]"| AGENT[Agent prompt]
    T -->|"a follow-up: restated with the last turns"| RECALL
    T -->|steer / explicit rule| PC[(procedure_candidates<br/>encode)]
    PC -->|distill_procedures| PROC[(Procedures<br/>trigger + body)]
    PROC -->|key procedures: top-strength| AGENT
    AGENT -->|remember or forget what the user's message names| SEM
```

## Conversation context lifecycle (per turn)

The model is **stateless between turns** — every turn the server rebuilds the whole prompt
from scratch within a token budget (`assemble_ledger`, `agent/context_ledger.py`). Blocks
compete by priority: the system prompt is mandatory, then memory (key facts + the
structured Conversation State), then the verbatim recent transcript, then the new message;
low-priority blocks (query-driven recall) are dropped first under pressure.

<svg width="100%" viewBox="0 0 680 460" role="img" xmlns="http://www.w3.org/2000/svg" style="max-width:760px;height:auto;font-family:inherit">
<title>Per-turn context assembly and compaction</title>
<desc>The full conversation splits into recent turns kept verbatim and older turns compacted into the conversation-state digest; both feed the turn's prompt within the token budget, while every raw turn stays durable in Postgres.</desc>
<defs>
<marker id="cl-ah" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto" markerUnits="userSpaceOnUse">
<path d="M0,0 L7,3 L0,6 Z" fill="var(--color-text-dim)"/>
</marker>
</defs>
<rect x="40" y="20" width="600" height="44" rx="8" fill="var(--color-surface-2)" stroke="var(--color-border-2)" stroke-width="1.5"/>
<text x="340" y="47" text-anchor="middle" fill="var(--color-text)" font-size="15" font-weight="600">Full conversation — every turn, oldest → newest</text>
<path d="M220,64 L190,118" fill="none" stroke="var(--color-text-dim)" stroke-width="1.6" marker-end="url(#cl-ah)"/>
<path d="M460,64 L490,118" fill="none" stroke="var(--color-text-dim)" stroke-width="1.6" marker-end="url(#cl-ah)"/>
<rect x="40" y="122" width="290" height="66" rx="8" fill="var(--color-surface-2)" stroke="var(--color-warning)" stroke-width="1.5"/>
<text x="185" y="150" text-anchor="middle" fill="var(--color-text)" font-size="14.5" font-weight="600">Older turns → Compaction</text>
<text x="185" y="171" text-anchor="middle" fill="var(--color-text-muted)" font-size="12.5">one pass, rolled into the state digest</text>
<rect x="350" y="122" width="290" height="66" rx="8" fill="var(--color-surface-2)" stroke="var(--color-accent)" stroke-width="1.5"/>
<text x="495" y="150" text-anchor="middle" fill="var(--color-text)" font-size="14.5" font-weight="600">Newest turns → kept verbatim</text>
<text x="495" y="171" text-anchor="middle" fill="var(--color-text-muted)" font-size="12.5">the recent tail that fits the budget</text>
<path d="M185,188 L300,254" fill="none" stroke="var(--color-text-dim)" stroke-width="1.6" marker-end="url(#cl-ah)"/>
<path d="M495,188 L380,254" fill="none" stroke="var(--color-text-dim)" stroke-width="1.6" marker-end="url(#cl-ah)"/>
<rect x="40" y="258" width="600" height="72" rx="8" fill="var(--color-surface-3)" stroke="var(--color-accent)" stroke-width="1.5"/>
<text x="340" y="284" text-anchor="middle" fill="var(--color-text)" font-size="15" font-weight="600">This turn's prompt · fits ≈ 90% of the model window</text>
<text x="340" y="308" text-anchor="middle" fill="var(--color-text-muted)" font-size="12.5">System prompt · Memory (facts + Conversation State + digest) · Verbatim tail · Message</text>
<path d="M340,330 L340,356" fill="none" stroke="var(--color-text-dim)" stroke-width="1.6" marker-end="url(#cl-ah)"/>
<rect x="40" y="360" width="600" height="72" rx="8" fill="var(--color-surface-2)" stroke="var(--color-ok)" stroke-width="1.5"/>
<text x="340" y="386" text-anchor="middle" fill="var(--color-text)" font-size="15" font-weight="600">Durability &amp; the contract (INV-CTX-1)</text>
<text x="340" y="408" text-anchor="middle" fill="var(--color-text-muted)" font-size="12.5">Every raw turn is also saved to Postgres — durable and searchable.</text>
<text x="340" y="424" text-anchor="middle" fill="var(--color-text-muted)" font-size="12.5">A turn leaves the live window only once the digest (or a deterministic fallback) covers it.</text>
</svg>

**What "aged out" means.** Before assembly, `_ensure_summary_coverage` walks the transcript
newest→oldest, keeping the recent tail that fits the budget (always ≥ `recent_floor`). Older
turns beyond that tail are *aged out* — dropped from the live window, but never from durable
storage (`conversation_logs` in Postgres).

**Compaction (Slice 1c, INV-CTX-1).** Aged-out turns are folded, in exactly one pass, into
`ConversationState.digest` — a **rolling** summary re-summarized in place each time (bounded
without dropping old coverage), rendered in the state block every turn
(`SessionManager.maybe_compact_to_state`). A turn leaves the window only once the digest —
or a deterministic `history_digest` fallback, if the summarizer is unavailable — covers it.
Two triggers, both anchored to the turn's **real history budget** (what's left of the input
budget after the preamble blocks): a post-turn pre-warm (`context.summary_trigger_ratio`,
0.85 — pays the summarizer call in idle time) and a just-in-time backstop right before
assembly (within `context.verbatim_budget_ratio`, 0.9). One pass runs per over-budget turn
(state compaction by default; the legacy prose summary is the flag-off fallback — no
double-compression). Both compaction call sites — before a turn and after it — route through one
shared target gate, so they can never compact into different objects.

**Why rolling, not per-conversation.** Re-summarizing only the newly-aged-out turns (rather
than re-summarizing the whole window at a checkpoint) keeps compaction incremental, and —
because the digest lives beside the goals / decisions / open-threads slots — it preserves the
conversation's **active working state**, not just a narrative recap. The tradeoff is mild
summary drift over very long runs, hedged by rolling the prior digest in and by keeping the
raw turns durable.

### The techniques at a glance

Every technique below is tunable in **Settings → Memory → Conversation Context**. "Between
turns" techniques manage the conversation's transcript; "within a turn" techniques manage a
single turn's working space (tool rounds never enter the transcript, so the two never
double-compress the same content).

| Technique | Scope | Fires when | Writes / renders | Key settings |
|-----------|-------|-----------|------------------|--------------|
| **Verbatim window** | between turns | every turn | the recent transcript, word-for-word, newest-first | `context.verbatim_budget_ratio`, `context.recent_floor` |
| **Conversation-state slots** | between turns | agent tool call / user edit | goals · decisions · open threads · artifacts · narrative (provenance-stamped, bounded; Redis hot cache + durable Postgres) | `context.conversation_state_enabled` |
| **State digest (compaction)** | between turns | history nears its budget (pre-warm at `summary_trigger_ratio`; JIT backstop before assembly) | `ConversationState.digest`, re-summarized in place — durable, and **expandable**: `read_conversation("current")` pulls the verbatim turns behind it | `context.conversation_state_compaction_enabled`, `context.preassembly_summary_enabled`, `session.rolling_summary.*` |
| **Legacy prose summary** | between turns | only when state compaction is off (+ read-back for old chats) | `session.summary` (Redis) | `session.rolling_summary.enabled` |
| **`history_digest` fallback** | between turns | summarizer unavailable while over budget | deterministic one-line-per-turn digest block | (automatic) |
| **Checkpoints / scratchpad** | between turns | agent tool call | Redis notes re-injected every turn (compression can't strip them) | (always on) |
| **Rehydration** | conversation resume | cold session | reloads the durable transcript; beyond-cap turns → notice block pointing at `read_conversation("current")` + recall | `context.rehydrate_max_turns` |
| **Past-conversation leads** | between turns | episodic phrasing ("when did we…") | ≤5 pointers into past conversations; `read_conversation` pulls detail | `memory.episodic_leads_enabled` |
| **Trajectory compression** | within a turn | tool loop crosses `threshold_ratio` of the in-turn ceiling | older tool rounds → one `[KNOWLEDGE]` block | `trajectory_compression.*` |
| **Tool-output compression** | within a turn | one tool result is oversized | task-aware summary + structure index; full output stays retrievable | `compression.*` |
| **Input spend guard** | within a turn | set > 0 | caps the in-turn ceiling below the model window | `context.max_input_tokens` |

## Capabilities by area

### Storage layers

Every layer but working memory lives in PostgreSQL with pgvector; the memory tables force
row-level security by user. Working memory is in Redis. The tables are listed in
[Memory Architecture](./memory.md#database-schemas).

- **Episodic** — a turn (`store_turns` / `store_turn`) is stored when its transcript row
  commits (`conversation_logs`): the row names its turn and its
  user, and its position is allocated under the conversation's lock, one past the
  conversation's last turn (the position a turn arrives with is ignored). Memory's projection
  of the turn (a `memory_turns` row, with its vector) is written in the same transaction, best
  effort. A turn
  the embedder could not serve is stored without a vector, passed over by vector search, and
  given one by the turn embedding backfill; a text the embedder refuses twice, with a probe
  answered before and after, is marked and not asked for again until the embedder changes. A
  timeout ends the run's pass at once and marks nothing; a text that fails as transient (a rate
  limit, a connection failure) is passed over for the run, three in a row are followed by a probe
  that must be answered for the pass to go on, and sixteen with none served between them end it. Any other failure
  counts as a refusal of the text. An embedder that is down costs one request and one probe a
  run; one that fails every text while it answers probes, one request, six probes and sixteen
  texts (requests of the pass; the embedding queue and a provider's client may retry each). Assistant turns carry `agent_id` + `agent_name`;
  this is the write-path contract the rest of attribution relies on. → feeds **Consolidation**.
- **Semantic** — entities, facts, and relationships. They relate through rows of `memory_edges`, and a fact links to its entities by `ABOUT`;
  agents are first-class entities here (see **Multi-agent attribution**). → read by **Recall**.
- **Procedural** — tool-usage trajectories and learned strategies (`detect_patterns`), plus
  **distilled procedures** (the "how we work here" delta): the encode loop stages
  `procedure_candidates` from steers/corrections + explicit user rules, the `distill_procedures`
  consolidation job mints scoped procedures (trigger + replayable body, strengthened not
  duplicated), and the **key procedures** (`get_reflex_procedures`), the top-strength ones, go into
  every chat's prompt: with the key facts they are the agent's **always-on memory**. → feeds the **Agent prompt** directly.
- **Working** — short-lived Redis context with TTL refresh.
- **Goals** — `add_goal`/`complete_goal`, linked from `TaskPlanner` so plans track intent. A plan opens a goal for itself and one for each step; the plan executor closes a step's goal when the step ends and the plan's own goal when the plan ends (`completed`, `blocked` when no step completed, `abandoned` when the plan is cancelled, or stopped while steps are still to run). Each goal is stamped with the `conversation_id` that opened it, so `get_goals_for_conversation` attributes goals per conversation (surfaced in the ambassador's cross-conversation survey). Forward-looking: goals created before this carry no `conversation_id`.

### Extraction & consolidation
- **Extraction** turns raw text into candidate entities/facts in one LLM call
  (`check_relevance_and_extract`), with a separate self-knowledge extractor for assistant
  turns (`..._assistant`). It is **roster-aware**: given the conversation's agents, it
  names the specific agent a fact concerns.
- **Consolidation** (`consolidate_episodic_to_semantic`, every 15 min) sweeps unconsolidated
  turns through extraction → verification → storage. It is **global** (all pending
  conversations) — relevant when running the [debug harness](#debug-harness).
- **Off switch** (`extraction_enabled`, **Learn from chats** in Settings): the jobs that learn from
  chats, which are consolidation, strategies and procedures, do nothing. Messages stay unread and are
  learned from when it is on again; recall, linking, decay and promotion go on.

### Attribution & identity (interconnect: extraction ↔ channels ↔ semantic)
- **Subject-aware attribution** tags each fact `user | agent | third_party` and routes it to
  the matching channel, so the user's memory and an agent's self-knowledge never blend.
- **Multi-agent attribution** makes that agent-specific: the LLM names the agent
  (`subject_agent`), the server resolves the name → `agent_id` (the durable source of truth)
  in `_resolve_agent_attribution`, and `_resolve_subject_channel` homes the fact to that
  agent's `_self_{agent_id}`. Agents are registered as first-class `Entity(type="Agent")`
  in `_global` (`_ensure_agent_entities`), so facts link to them by name and survive renames
  (aliases). See [Multi-Agent](../features/multi-agent.md).

### Project scoping (interconnect: workspaces ↔ channels)
- **Project memory channels** — a conversation that belongs to a project (workspace) stores
  and recalls on `_project_{workspace_id}`, the "project" tier of the channel scope hierarchy
  (`_global → user → project → _self_ → conversation`). Knowledge learned inside a project
  stays with it; recall still layers `_self_` + `_global`, and **cross-channel promotion**
  lifts durable facts to `_global` over time. Precedence: workflow shared channel > project
  channel > `_default`; the reserved Home media space never scopes memory. Opt-out:
  config `memory.project_channels`. Resolution is best-effort
  (`_resolve_project_channel_workspace`) — memory scoping can never fail a turn.
- **One memory object per run** — each agent run builds its `AgentMemory` for its own user,
  channel, agent and conversation (`kit/memory_utils.get_agent_memory` returns a new object
  per call); a delegation's specialist works on the executor's channel within the delegating
  run's conversation.

### Verification (interconnect: extraction → semantic)
- **Fact verification** gates every new fact: claim-hash → the stored facts close to it → LLM
  adjudication (`check_contradictions`). The model says whether the new fact repeats one of them,
  contradicts one or neither; likeness alone never retires a fact. All checks run in the
  fact's *resolved* channel and `_global`, so a correction to one agent's directive is scoped to
  that agent.
- **Corrections** (`check_correction`) supersede prior facts rather than duplicating them.
- **The newest word counts.** A claim is as old as its message, and a fact as new as the last one that says it. What was replaced or forgotten can be
  learned again from a later message and not from an earlier one, and an older message that is read
  late replaces nothing. A promoted fact is replaced in `_global` too, and the new one is shared there.
- **Remember and forget on request.** Neither tool takes words from the agent: a model reads the user's
  own messages and says which known facts they mean, so neither an agent nor a web page can change one.
  A fact to remember is marked at once (salience 0.9, so it is a key fact). Extraction marks a new one in
  the message that asks to keep it. To forget works for what memory doesn't know yet, too.
  The fact goes out of use in the chat's own channel and in all
  outside projects, and so do the descriptions that say it. The agent is told what another project has
  learned by itself: that stays there. What a project has forgotten is not learned outside projects from older
  messages either, since that would come back to it. Forgetting covers what was said
  until then, in whatever words, also as a description or a relation; a model tells it apart from another value.

### Recall & retrieval (interconnect: semantic → agent prompt)
- **RecallLayer** offers five techniques (hybrid BM25+vector, entity-centric, query
  expansion, HyDE, self-query) over the channel list `[active, _self_{agent_id}, _global]`,
  so an agent sees the user's context, its own self-knowledge, and global facts together.
- **Entity-centric recall keeps the best match's facts.** The facts about the matched entities
  come by confidence, then salience, then the rank of the best-matched entity each is about, so
  when the technique holds more facts than it returns, the better match's facts are the ones kept.
- **Two-stage rerank** (default-ON): stage 1 over-fetches a ~50-candidate pool
  (`recall_candidate_pool`); stage 2 reranks the fused pool with a cross-encoder
  (`cross-encoder/ms-marco-MiniLM-L-6-v2`, loaded once per process and shared, failure-safe) and cuts back to top-k.
  The encoder promotes freely but demotes a fused candidate at most `recall_ce_max_demotion`
  (2) positions — a hedge against encoder blind spots. Eval: +20pp MRR on the `eval_recall`
  golden set. A first-person attribution guard exists behind `recall_first_person_guard`
  (default-OFF — failed its abstention gate; see Memory-Roadmap §2.11).
- **A follow-up is asked again** (default-ON; needs a fast model). "And where does she teach?"
  is understood only with the turns before it, and searched as it stands it finds little. When
  the first search finds no fact that the cross-encoder rates as relevant, a fast model (the
  Fast Utility role) restates the message with the last turns and with the names memory uses
  for who is meant, and each restated question is searched and ranked for itself
  (`memory/formulate.py`, `RecallLayer._ask_again`). A message that stands alone is searched
  once, as before, and without a model nothing changes.
    - **Measured** (`eval_recall --arms formulate`, 16 made-up follow-ups, four runs with Gemini
      3.1 Flash Lite): the best answer was first for 2 of them without it and for 7 or 8
      with it, and among the first five for 3 and for 15 or 16; MRR 0.18 and 0.68 to 0.70. The
      same two follow-ups move down a little in every run (from first place to second or
      third). The older categories carry no conversation and are therefore unchanged.
    - **What it costs.** For such a message, one small model call (a median of about 0.7 s)
      and the searches for its questions, before the answer starts. Together they took a
      median of 1.7 to 4.2 s in the four runs, each on a machine that was busy with other
      work; the searches are the larger part under load, and an idle machine was not
      measured. Most follow-ups are such messages. A model that fails three times in a row
      is left alone for ten minutes.
    - **What leaves the machine.** The last turns, the message and up to ten lines of
      memory go to the fast model's provider.
    - **Weaker models gain less.** Two other small models put the best answer among the
      first five for 59% and for 81 to 91% of the cases; one of them failed on a quarter of
      its calls and states where it should ask.
- **A long message is searched by its ends, and a failed search costs no key fact.** Of a
  message over 2,000 characters, memory is searched with the beginning and the end
  (`formulate.searched_as`); the local embedder needs longer for a pasted document than its
  time limit allows. Should a search fail all the same, the turn keeps its key facts and key
  procedures, which are read apart from it (`views._search_memory`).
- **Key facts** (`get_salient_core`) are a high-priority, *maintained-not-searched*
  block of the top-salience facts/entities (cheap non-vector `ORDER BY salience`, above a floor and
  up to a limit; superseded, forgotten and past facts are left out) in every chat turn, so durable
  knowledge no longer depends on the current message matching it. The query-driven RecallLayer rides along as a lower-priority **supplement** (deduped
  against the key facts); the **Context Ledger** (`agent/context_ledger.py`) budgets both — see
  *Conversation Context* in `Development-Notes.md`. If this block has to shrink, entities go
  first, then facts, and the key procedures last.
- Every knob named above is documented key-by-key — bounds, defaults, and when to move them — in
  the [Settings Reference](../getting-started/settings-reference.md), generated from the same
  declarations the settings screen reads.

### Context gating
- Oversized tool outputs are compressed and indexed (`ToolOutputCompressor`), chunked and
  queried on demand (`tool_output_chunker`), and long tool loops are compressed in-trajectory.
  The in-turn ceiling these work within derives from the model's **real** context window
  (minus the output reservation) — see the technique matrix in
  [Conversation context lifecycle](#conversation-context-lifecycle-per-turn); all knobs live
  in Settings → Memory → Conversation Context.

### Lifecycle & operations
- **Promotion** raises high-value facts to `_global`; **decay** ages salience; **dedupe**
  collapses duplicate entities (never agents — keyed by `agent_id` — and never a promoted
  `_global` copy, which stays promotion's), and the survivor keeps every distinct relationship
  its duplicates had; **link backfill** repairs
  orphaned fact→entity edges; **agent-attribution backfill** renames legacy generic "Agent …"
  facts to the agent's name. **Portability** round-trips a user's memory as JSON — the v3
  envelope carries every kind of record *including distilled procedures*, plus what relates two
  entities and which conversations mention one (an edge travels when either end is in the
  channels an export names, so entities come back related), and exports/wipes accept a channel
  **set** (the substrate for Memory Cores). A build refuses an envelope newer than its own
  rather than drop what it cannot hold. **Extract** takes a channel set
  *out* of the live system: export to the vault → verify the artifact, record for record →
  only then wipe exactly that (the memory tables and the transcript, in the transaction that
  verified it), with the channels consolidation-frozen for the duration. Every record goes by
  its own channel, so a conversation that continues in another channel keeps what it holds there. The
  **debug harness** (below) drives the whole pipeline end-to-end.

### Debug harness
- `python manage.py debug_attribution --scenario directive --agents "Mobius,Jeff"` seeds a
  scripted multi-agent conversation, runs **real** consolidation, and reports which channel
  every fact landed in (+ `ABOUT` links) with pass/fail expectations. It seeds under a
  throwaway user (`debug-` and eight hex digits) and wipes that user's memory when the run
  ends (the scripted transcript and its audit rows stay); `--keep` leaves it to inspect. A
  `--user-id` of any other shape is never wiped, and the scenario stays under it. See
  [Task Commands](../development/tasks.md#debug-attribution).

## Maintaining this manifest

This manifest must stay current as mechanisms land. **When you add or change a memory
capability, update its matrix row and its section in the same PR** — and add the new
behavior to the interconnection diagram if it introduces a new edge. This page is part of
the "keep docs updated alongside code" rule in `CLAUDE.md`. A future code-side capability
registry may generate/validate this page automatically (see `Todo.md` backlog).
