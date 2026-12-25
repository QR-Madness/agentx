# Memory Store Consolidation — Neo4j → PostgreSQL

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)
>
> **Status: the cut is made (2026-12-24, v0.21.340).** PostgreSQL is the only memory store.
> Ratified 2026-11-12 (decisions D1–D5, recorded as ADR-21 in
> [Decisions.md](../../Decisions.md)); amended 2026-11-28 by ADR-22, which made the conversion a
> hard cut (memory starts empty on the new store; no copy command, no deprecation window).
> The slices below are the record of how it was done, written as each one landed: "the graph" is
> Neo4j, and a "twin" is the PostgreSQL class that replaced a graph class: a `Pg…` class in
> `memory/postgres/` then, and the class of that name without the prefix in `memory/` now. Still
> open: the unticked rows of the [vocabulary](#vocabulary), what each slice lists as left, and the
> [open questions](#open-questions) that are not struck out.
> Supersedes the audit in [phase-19 §19.5](../phases/phase-19-cloud-operation.md), whose numbers
> were partly wrong (corrected under [What Neo4j did](#what-neo4j-did)).

---

### The call

Move the whole memory store into PostgreSQL — plain tables, pgvector and built-in text search —
behind the existing memory classes, prove it with the live test suite and a recall-parity gate, and
then cut over in one breaking release that removes Neo4j. No graph extension (Apache AGE) and no
new abstraction layer.

The cut resets memory: nothing is copied out of Neo4j (ADR-22). The project had no users with
saved memory, so the schema is designed for where the store is going, not around what the
prototype's graph happens to hold. Transcripts (`conversation_logs`) are already in PostgreSQL and
are not touched; anyone who wants to carry memory across can export before upgrading and import
after, since the envelope is text and re-embeds on import (INV-4). The steps:
[Self-Hosting](../../docs-site/src/content/docs/deployment/self-hosting.md#from-a-version-that-runs-neo4j).

### What Neo4j did

Measured on master `6c647966`, from the schema a fresh database ends up with and a scan of every
Cypher string in `api/agentx_ai/` (tests excluded).

| Job | Evidence | PostgreSQL equivalent |
|-----|----------|-----------------------|
| **Node storage** | 11 labels with a uniqueness constraint (`User`, `Conversation`, `Turn`, `Entity`, `Fact`, `Goal`, `Procedure`, `Strategy`, `Document`, `Artifact`, `AgentParticipant`), 5 more used in queries (`Tool`, `ToolInvocation`, `Outcome`, `Topic`, `Preference`); 37 range indexes | One table per type, real columns for what is filtered or indexed, `jsonb` for the long tail |
| **Vector search** | 6 vector indexes (`turn`, `entity`, `fact`, `procedure`, `strategy`, `document` embeddings); 8 `db.index.vector.queryNodes` sites | `vector(1024)` columns with HNSW indexes |
| **Full-text search** | 3 indexes (`fact_search`, `entity_search`, `document_search`); **1** query site (`recall.py`, `fact_search`) | Generated `tsvector` column + GIN, as conversation search already does (Alembic `0008`) |
| **Relationships** | 25 types. All are followed one hop at a time except one traversal: entity neighbourhood expansion, depth capped at 3 (`semantic.py:816`) | Foreign keys for the ownership edges (`HAS_*`, `SUBGOAL_OF`, `FOLLOWED_BY`); one `memory_edges` table for the many-to-many ones (`ABOUT`, `RELATES_TO`, `MENTIONS`, …); a recursive CTE for the one traversal |
| **APOC** | 4 sites: `apoc.text.replace` ×2 (entity-name slug match), `apoc.create.relationship` ×2 (entity merge) | `regexp_replace`; plain `INSERT` |
| Graph algorithms | 0 `shortestPath`, 0 GDS calls | — |

**Volume:** 188 Cypher strings in 22 files. Only 61 sit in the memory classes
(`memory/semantic.py` 28, `procedural.py` 16, `episodic.py` 8, `goal.py` 6, `recall.py` 2,
`interface.py` 1). The other 125 reach around them: `consolidation/jobs.py` 40, `views.py` 20,
`portability/` 35, management commands 26, `maintenance/entity_merge.py` 3,
`agent/profiles.py` 1. (The last 2 are the filter builder, `query_utils.py`.)

**Corrections to the 2026-09-20 audit (phase-19 §19.5):**
- Memory recall's vectors are **in Neo4j**. PostgreSQL's pgvector serves Document RAG
  (`kit/workspaces/retrieval.py`) and the conversation-log mirror, not semantic, episodic or
  procedural recall.
- There is one variable-length traversal, not zero; and 25 relationship types in queries, not 20.
- 188 Cypher strings, not 173 `MATCH` sites.

PostgreSQL then: 15 tables (conversation logs and state, audit log, timeline, procedure
candidates, tool invocations, usage events, workspaces and document chunks, auth). The repo already
had a working pgvector retrieval path and a working `tsvector` search to model on.

### Why move — ranked

1. **Tenant isolation.** Neo4j Community cannot enforce it in the engine, so isolation is an audit
   of 188 query sites, forever, and `CypherFilterBuilder` scoping is opt-in (a falsy `user_id`
   widens the query). PostgreSQL row-level security makes it structural. This is the prerequisite
   for the shared stack (19.4) and is far cheaper to build once, here, than to retrofit on Cypher.
2. **Search filters after ranking.** `db.index.vector.queryNodes` returns the top *k* across every
   user and channel, then the query filters by scope; the code over-fetches a fixed 2×
   (`k=top_k * 2`). A scoped query silently returns fewer results as other channels grow, and in a
   shared store other tenants' vectors crowd out yours. pgvector applies the filter during the index
   scan (iterative scan, pgvector ≥ 0.8; the compose image names 0.8.7).
3. **One stateful service fewer.** Neo4j holds 0.87 GB resident for a 33 MB store, Community has no
   online backup, and managed Neo4j starts at about $65/month. PostgreSQL is already required.
4. **One transaction.** Memory writes and their audit mirror live in different stores today;
   Extract's verify-then-wipe has to coordinate two databases (ADR-14). In one database it is one
   transaction.
5. **The graph features that would justify a graph engine are unbuilt and don't need one.**
   Personalized PageRank and Leiden (Memory-Roadmap §3.6/§3.7) run in-process at per-user scale; the
   PPR spike failed on graph *density* (median entity degree 1), not on storage
   ([memory-recall.md](memory-recall.md)).

### What it costs

- **About 3–5 weeks of focused work** as estimated at ratification (slice estimates below; the
  range is honest uncertainty, not padding). After Slice 2, with the copy command withdrawn, what
  remains is 9–15 days: the twins, the parity gate and the cut.
- **Tests coupled to Cypher.** `tests_memory.py` has about 90 references to the Neo4j connection
  or a mocked session, and about 27 assertions on call arguments, many of them on query text. They
  move to asserting on store calls and results.
- **Recall-parity risk.** Same vectors, different index and ranking behaviour (HNSW parameters,
  filtered scans, Lucene BM25 vs `ts_rank` on the one keyword query). Gated by `eval_recall`, not by
  inspection.
- **Opportunity cost.** It delays feature work. Nothing here is user-visible until the cut.
- **The cut resets memory** (ADR-22). Acceptable now, while nobody has memory saved; it would not
  be once somebody does, so the cut should not be left to drift behind a release with users.

### Decisions

Ratified 2026-11-12 as recommended. D1 and D4 were amended on 2026-11-28 (ADR-22): the user ruled
that the conversion may be a breaking, hard-cut release, because nobody has saved memory yet and
data-migration machinery would be complication without a beneficiary.

| # | Decision | Ruling |
|---|----------|----------------|
| D1 | End state | **PostgreSQL only.** ~~Neo4j stays selectable for a deprecation window, then is removed.~~ **Amended (ADR-22):** Neo4j is removed in the same release that makes PostgreSQL the store. Until that release the backend switch exists only so the twins can land one at a time and the suite can run on both. |
| D2 | Graph representation | **Plain tables + SQL.** AGE would preserve Cypher syntax for the relationship queries only; it provides neither vector nor full-text search (most of what Neo4j does here), stores properties as `agtype` (awkward for RLS and indexes), needs a custom self-hosted image, and limits managed providers. Neon does not list it (2026-11-04; private builds on request only). Snowflake Postgres does. |
| D3 | Provider | **Stay neutral.** Depend only on `vector` and `pg_trgm`. Then Neon, Snowflake Postgres, Supabase, RDS and a self-hosted container are all candidates, and the choice is a pricing decision made later. |
| D4 | Existing installs | ~~A direct copy command that carries the vectors.~~ **Amended (ADR-22): none.** Memory starts empty on the new store. Export before the upgrade and import after it is the route for anyone who wants to keep theirs; that is the existing text envelope (INV-4), not new machinery. The parity gate (Slice 4) seeds both stores from the same corpus instead of copying one into the other. |
| D5 | Sequencing | **Slice 1 first, whatever else is decided.** It changes no behaviour and is worth having even if the move stops there. The release does not need to wait for any of this. |

### Design

- **No new layer.** `AgentMemory` already delegates to `EpisodicMemory`, `SemanticMemory`,
  `ProceduralMemory` and the goal store. Those classes become the only door to the store
  (Slice 1); PostgreSQL twins implement the same public methods (Slice 3). Until the cut a
  boot-frozen setting, `memory_store`, picked the set; now there is one.
- **Ids belong to a user.** A row's identity is `(user_id, id)`: the ids the memory classes hand
  out stay what they are (so the audit mirror, exports and client links keep working), but two
  users may hold the same id, which is what an imported pack needs.
- **Schema.** Ten tables, built in Slice 2 ([the schema](#slice-2--the-schema)): one per kind of
  node that has a life of its own, and `memory_edges` for the many-to-many relationships. Each has
  `user_id` and `channel`, an `embedding vector(n)` with an HNSW cosine index where it is searched,
  and a generated `tsvector` where it is keyword-searched. Via Alembic revisions; the baseline
  stays frozen (ADR-9). The vector width follows the configured embedder, substituted at migration
  time as `0002_workspaces` already does.
- **Row-level security.** `ENABLE` + `FORCE ROW LEVEL SECURITY` on every memory table, with the
  policy `user_id = current_setting('agentx.user_id')`. The session helper sets it with
  `SET LOCAL` per transaction; a query that never set it sees nothing. Channel scope stays an
  application filter. Jobs that legitimately cross users (consolidation discovery, admin and eval
  commands) run under one explicit, named system scope — a separate database role — and nothing
  else may use it. Slice 2 found that this needs a second role, for ordinary queries
  ([row-level security](#slice-2--row-level-security)).
- **Cross-user operations have their own memory class** (decided 2026-11-17, Slice 1):
  `memory/cross_user.py::CrossUserStore`. Everything else in the memory classes works within a user;
  anything that spans users (cluster counts, wipes and snapshots, agent renames that reach every
  user's copy, and as Slice 1 proceeds consolidation discovery and the admin and eval commands) is a
  method there. Its PostgreSQL twin is then the one and only user of the system role, which makes
  "nothing else may use it" checkable rather than a convention.
- **Search.** Vector: cosine over HNSW with `hnsw.iterative_scan` and the scope in `WHERE`, or
  an exact ranking when few rows are admitted (`nearest_rows`, Slice 3a). Keyword: one pass over
  the user's facts, ranked by BM25 with the user's own statistics; the first design,
  `websearch_to_tsquery` with `ts_rank` through the GIN index, did not survive row-level security
  ([semantic memory](#slice-3b--semantic-memory)). Fusion and reranking are already
  store-independent Python and do not change.
- **API contract.** The memory endpoints and the graph view keep their response shapes; the store
  returns the same pydantic models (`models.py`).

### Vocabulary

Agreed with the user on 2026-11-29. The cut resets memory, so a stored name could change freely
until then; each rename lands where its code is next written, and is ticked off here.

| | Was | Is | Lands | Why |
|---|---|---|---|---|
| [x] | `AgentMemory.remember(query)` | `AgentMemory.recall(query)` | Its own change | "Remember this" keeps a fact (`POST /memory/facts/{id}/remember`, the `remember_this` tool); retrieval was already recall everywhere else |
| [x] | Forgotten, coded as `temporal_context = 'past'` and salience 0.05 | `memory_facts.forgotten_at`, beside `superseded_at` | Alembic `0012`, at the start of 3c | A fact that is truly about the past and not very salient read as forgotten |
| [x] | `memory_edges.label` | `predicate` | Alembic `0012` | It holds "works for" and "part of"; predicate is the standard word |
| [x] | `consolidated` and `self_consolidated` on a turn | One `consolidated_at` | Alembic `0013`, with the sweep's store (3d-1) | They are times named like flags, and a turn's role already says which applies |
| [x] | `Procedure.scope` | `channel` | 3c, in the kit; the listings return `scope` beside it until the client moves | Every other model says channel |
| [x] | "Thread", for a past conversation (`read_thread`, `thread_leads`) | "Conversation" (`read_conversation`, `conversation_leads`) | Its own change, after the cut (v0.21.344) | A thread is the Ambassador's. Agents see the tool, so the prompts changed with it, and its former name still works |

Also agreed, all for after the cut:

- [ ] A closed list for a fact's `source` (it is free text, with five values in use).
- [x] One prose name for what rides every turn, called salient core, reflex core and stable core
      until v0.21.353: **always-on memory**, which is the key facts and the key procedures. The name
      agreed first, "core memory", is too close to Memory Core, the exported file. The
      `salient_core_*` and `reflex_core_*` setting keys stay.
- [x] A memory glossary in `Development-Notes.md` (v0.21.353).

Spelling is American from here on, the repository's majority.

Names that stay: episodic, semantic, procedural and working memory; consolidation, salience,
supersede, promotion, channel; and the entity graph, which is still a graph whatever stores it.
"Twin" went with the cut, and the `Pg` prefix right after it.

### Slices

One PR per slice, or per sub-slice where one is named. From Slice 3 to the cut, CI's `backend-live`
job ran the suite against both backends.

- [x] **Slice 0 — live tests in CI** (PR #96, 2026-11-11). The database-backed tests now run
      against real services on every PR. Without this, nothing below could be verified.
- [x] **Slice 1 — one door** (4–6 days; done 2026-11-20, PRs #116 and #119–#125). Move the 125 Cypher strings outside the memory classes
      behind methods on them: 1a consolidation jobs, 1b `views.py`, 1c portability, 1d commands and
      maintenance. No behaviour change; tests move from query text to store calls. Schema-init and
      migration commands stay backend-specific. This is
      [Memory-Roadmap §1.5](../../Memory-Roadmap.md) (the repository layer) with a tighter line —
      the memory classes, not the whole kit — and it ships that section's guard: a boundary test
      that fails on a Cypher string or a Neo4j session outside the store modules, with a short
      allowlist that only shrinks.
  - [x] **The guard** (2026-11-17): `tests_memory.MemoryStoreBoundaryTest`. A ratchet of
        (Cypher strings, `Neo4jConnection.session`/`get_driver` openings) per module outside the
        memory classes, counted from tokens so comments don't count. Baseline: **127 strings and
        37 openings in 14 modules** (the earlier 125 used a looser regex). A new module with Cypher
        fails it; so does a lowered count that wasn't written back, so gains can't be spent again.
        Schema-init and migration commands are exempt (backend-specific by design).
  - [x] **The cross-user store** (2026-11-17): `CrossUserStore` with `count_conversations`,
        `list_user_ids`, `wipe_all` and `rename_agent_entities`; `portability/cluster.py` and the
        profile manager's rename propagation now call it (guard rows for both removed; 123 strings
        and 33 openings remain).
  - [x] **1c — portability** (2026-11-17): `memory/portability_store.py::PortabilityStore` holds
        every graph query of export, import and Extract (34 strings, 4 openings): `read_collections`,
        `write_collections` (one transaction: the replace-mode wipe, every family, the turn chains),
        `count_channels` and `wipe_channels`. Like the cross-user store it is a memory class of its
        own, because these operations move a whole user's memory against one envelope rather than
        one record at a time; its PostgreSQL twin reads and writes the same envelope. The exporter,
        importer and Extract keep envelope assembly, embedding regeneration, the PostgreSQL mirror,
        artifacts and receipts. Every moved query is unchanged apart from whitespace (checked
        string by string), and the full live suite passed against real databases (1,643 tests).
        89 strings and 29 openings remain, in 9 modules.
  - [x] **1b — `views.py`** (2026-11-17): the five memory handlers that queried Neo4j now call
        the store (21 queries, moved unchanged). The channel list, channel-existence check, channel
        delete and storage-size estimate went to `CrossUserStore`, because they span users today;
        conversation delete went to `EpisodicMemory.delete_conversation`; the stats view's counts went
        to a small `memory/overview.py::MemoryOverview`. 69 strings and 22 openings remain, in 8
        modules (the consolidation jobs and the management commands).
        **Found while moving, not fixed here (behaviour-neutral slice):** `GET/POST
        /api/memory/channels` and `DELETE /api/memory/channels/{name}` span every user's memory
        (the list, the existence check and the delete have no user filter), and the channel delete
        leaves the channel's procedures behind; `DELETE /api/memory/conversations/{id}` doesn't
        check the conversation's owner. All single-user today; each becomes a real leak with a
        second user. Scope them when RLS lands (Slice 2/3), or sooner if multi-user comes first.
  - [x] **1a, part 1 — the background jobs** (2026-11-19): decay, cleanup, reset, promotion to
        `_global`, pattern detection, the conversation-owner lookup and the entity-link backfill
        (with its embedding backfill) now call `CrossUserStore`, because each one spans every
        user; the backfill's per-scope name index reads `SemanticMemory.entity_name_rows`.
        25 queries moved unchanged apart from whitespace (checked string by string); the jobs
        keep their names, return dicts and log lines. The store's writes now consume their
        results: with one session per call, an error arriving after `run()` returns (a failed
        auto-commit) would otherwise be swallowed when the session closes. 44 strings and 14
        openings remain, in 8 modules: the consolidation sweep (1a part 2, whose helpers share
        one session) and the management commands (1d).
        **Gap for Slice 3:** no live test covers these methods. They span every user and some
        destroy data, so they can't run against a developer's live store. A one-off smoke on a
        throwaway stack passed (11 checks); the PostgreSQL twin needs them as live contract
        tests gated on a sterile store.
  - [x] **1a, part 2 — the sweep** (2026-11-20): `consolidate_episodic_to_semantic` and its
        helpers no longer touch Neo4j. Each phase opens a
        `memory/consolidation_store.py::ConsolidationStore` and threads it through the helpers
        as `store` (typed, so a leftover raw query fails type-checking); it holds the 14
        per-conversation queries (duplicate and contradiction checks, entity, relationship and
        provenance writes, the turn and conversation markers). Discovery (the census and the
        pending user and assistant conversations) spans every user, so it went to
        `CrossUserStore`. 17 queries moved unchanged apart from whitespace (checked string by
        string, the marker f-string included); `mark_turns` now refuses any marker but the two
        the sweep stamps; the writes consume their results, as in part 1. `jobs.py` holds no
        Cypher and opens no sessions, so its guard row is gone: 27 strings and 12 openings
        remain, in 7 modules (the management commands and `maintenance/entity_merge.py`, 1d).
        Same gap as part 1: no live test runs the sweep's queries; a store-level smoke on a
        throwaway stack passed (9 check groups, every moved query).
  - [x] **1d, part 1 — entity maintenance** (2026-11-20): `dedupe_entities`, the shared
        node merge (`maintenance/entity_merge.py`) and `backfill_agent_attribution` no longer
        touch Neo4j. Dedupe and merge run in one transaction held by
        `memory/entity_maintenance.py::EntityMaintenance`, which callers reach only through
        `CrossUserStore().entity_maintenance()`: its scans span every user unless one is given,
        and the cross-user store stays the one way into such work. Leaving that block without a
        commit, an exception included, rolls back, which is what a dry run relies on. The merge
        keeps its folding rules in `entity_merge.py` and calls the store for its three queries.
        The backfill's channel scan and claim rewrite went to `CrossUserStore`. 11 queries moved
        unchanged apart from whitespace; a throwaway-stack smoke passed (dry-run rollback,
        in-channel, cross-channel and semantic merges, the backfill). 16 strings and 10 openings
        remain, in 4 modules: the eval and debug harnesses and `bootstrap` (1d, part 2).
  - [x] **1d, part 2 — the harnesses and bootstrap** (2026-11-20): `eval_consolidation`,
        `eval_recall` and `debug_attribution` seed, read back and wipe through
        `memory/eval_harness.py::EvalHarness`, reachable only via `CrossUserStore().eval_harness()`
        (prefix wipes, channel readouts and user-less seeds span users). 16 queries moved
        unchanged apart from whitespace, but for one deliberate merge: the two copies of the
        user wipe (`$u` and `$uid`) are now one method. `bootstrap`'s readiness check reads the
        schema version and index states through `migrate_schema.neo4j_schema_state()`, beside the
        migrations, instead of opening a session itself. A throwaway-stack smoke passed (7 checks).
        **The guard's baseline is now empty: no module outside the memory classes holds Cypher
        or opens a Neo4j session**, schema tooling aside. Slice 1 is done.
- [x] **Slice 2 — schema and RLS** (done 2026-11-28). Alembic `0009_memory_store_tables` and
      `0010_memory_store_rls`: ten empty tables, their indexes, two roles and forced row-level
      security. Nothing reads them yet. Open question 1 (turns) is settled: two tables. The design
      and what it leaves for Slice 3 are recorded under [the schema](#slice-2--the-schema) and
      [row-level security](#slice-2--row-level-security).
- [x] **Slice 3 — PostgreSQL twins** (6–10 days). One memory class per PR, behind `memory_store`,
      each built on `memory/scope.py`. The contract is the existing suite, run on both backends,
      except where [Slice 3 inherits](#what-slice-3-inherits) says the twin does better on
      purpose. Since the cut resets memory (ADR-22), a twin owes the graph's behaviour, not the
      graph's leftovers. How the twins are built and tested: [the twins](#slice-3--the-twins).
  - [x] **3a — the seam and episodic memory** (2026-11-28): `memory/backend.py`,
        `memory/postgres/` and `PgEpisodicMemory` (conversations and turns), with the contract
        tests run on both stores.
  - [x] **3b — semantic memory** (2026-11-29): `PgSemanticMemory` (entities, facts and the
        `memory_edges` between them) behind `semantic_memory()`. The recall layer's two graph
        queries, the keyword search and the facts about matched entities, moved onto the semantic
        class, so they have twins too and `recall.py` holds no query. Alembic
        `0011_memory_store_fillfactor`. The contract (18 assertions) runs on both stores. Decisions
        and measurements: [semantic memory](#slice-3b--semantic-memory).
  - [x] **3c — procedural memory and goals** (2026-11-29): `PgProceduralMemory` (procedures,
        strategies, a user's tool statistics and tool calls) and `PgGoalMemory`, each with a
        contract that runs on both stores. Before them, Alembic `0012` and the first three names
        of the [vocabulary](#vocabulary). Decisions:
        [procedural memory and goals](#slice-3c--procedural-memory-and-goals).
  - [x] **3d — the sweep and the cross-user store**, in three pull requests (about 69 public
        methods in five classes; decisions under
        [the sweep and the cross-user store](#slice-3d--the-sweep-and-the-cross-user-store)):
    - [x] **3d-1 — the sweep's own store** (2026-11-29): `PgConsolidationStore` behind
          `consolidation_store()`, `PgMemoryOverview` behind `memory_overview()` (the stats counts
          and the user's profile, which moved out of `AgentMemory`), and Alembic `0013`, one
          `consolidated_at` per turn. Six of the eight classes have a twin.
    - [x] **3d-2 — the cross-user store** (2026-12-21): `PgCrossUserStore` behind
          `cross_user_store()`: discovery, decay, cleanup, reset, promotion, pattern detection,
          backfills, channels, wipe, agent renames. The first user of `system_scope()`, with a
          contract that runs on both stores wherever the store is sterile (the run says so
          and each database says so itself), and the channel endpoints scoped to their user.
          Seven classes have a twin.
    - [x] **3d-3 — behind its doors** (2026-12-22): `PgEntityMaintenance` (one transaction, the
          scans and the merge behind `dedupe_entities`) and `PgEvalHarness` (the seeding, readouts
          and wipes of the eval commands), opened through the cross-user twin's two doors. Every
          class but `PortabilityStore` has a twin.
  - [x] **3e — portability**: `PortabilityStore` (export, import, Extract), in two parts. The
        format changes first and on the graph, because the file made before the cut is the one
        that crosses it.
    - [x] **3e-1 — the envelope, version 3** (2026-12-22): an export carries what relates two
          entities and which conversations mention one, as two edge collections of their own
          (`entity_relationships`, `entity_mentions`). An edge is exported when either end is in
          the channels the export names (where `_global` rides along, also when both ends are in
          the file) and written when both ends are the user's; Extract counts and wipes those
          same edges (ADR-14). A forgotten fact's time crosses, where the import had
          dropped it. An older build refuses the file. `PortabilityContract` holds all of it on
          the graph, for the twin to join.
    - [x] **3e-2 — the twin** (2026-12-22): `PgPortabilityStore` under the same contract, with
          import statements of its own (note 13): a rule per column, held to the tables' real
          columns by a test. A tool call is read from and written to `memory_tool_invocations`
          whole, so on this store export, import and Extract leave the audit table alone, and a
          file made on the graph has its calls joined with their audit rows on the way in.
          `portability/` asks `portability_store()`, and `TWINS_MISSING` is empty: `postgres`
          can be selected, as a development seam. What the twin does differently on purpose is
          note 15.
  - [x] **3f — the log-first turn write and switching on**, in two parts:
    - [x] **3f-1 — the whole suite on both stores** (2026-12-22): CI's live job runs the suite a
          second time with `MEMORY_STORE=postgres`, on the databases as the first run leaves
          them. Tests of the graph store itself carry `test_utils.graph_store_only` and skip on
          that run; a test that mocks the graph session and still reaches the PostgreSQL
          store fails on a tripwire in `test_utils`; `forget_test_user` clears the PostgreSQL
          memory tables too, and the live tests that read the store back (the mutation
          endpoints, the eval snapshot, Extract, the portability counts) read the one the process
          runs on.
    - [x] **3f-2 — the log-first turn write** (2026-12-23): `conversation_logs` gains `turn_id`
          and `user_id` (Alembic `0015_conversation_log_identity`: nullable, unique together
          where `turn_id` is set, no backfill, no row-level security; `agentx_memory` may read
          and append). `memory/turn_log.py::append` is the one writer of a turn's transcript row
          and allocates positions under the conversation's advisory lock, one past the greater
          of the transcript's and the projection's highest. `store_turns` on both stores: the
          graph commits the transcript and then writes each node, best effort; PostgreSQL writes
          the transcript and, in a savepoint, the projection (`project_turn`) in one transaction.
          `AgentMemory.store_turns` embeds first and treats everything after the commit as best
          effort. Every caller takes the position the store returns. Turns stored without a
          vector get one from a bounded pass in the entity-linking job. Contract
          `tests_memory.TurnLogContract` (one class per store), `ConversationLogIdentityLiveTest`.
    - [x] **3f-3 — the import stamps the transcript rows it writes** (2026-12-23): every row an
          import writes into `conversation_logs` carries the importer's `user_id` and the
          `turn_id` the file has at that place (`importer.turns_by_place`, one to one, by the
          rule of `_placed`); on a merge a row of another user is left as it is, a turn the
          importer's own row names stays named, and a turn the transcript holds at another
          place is not written a second time. The export reads the rows that carry no user and
          the user's own.
    - Left out of 3f on purpose, with where each goes:
          - the import writing the transcript and the projection in one transaction on
            PostgreSQL (it needs `UPDATE` and `DELETE` for `agentx_memory`, the conversation
            lock for every conversation it writes, and a refusal for a conversation another user
            holds): the multi-user track, with row-level security on the transcript (see "Slice
            2 — the schema");
          - Extract and the audit rows of the graph era (`tool_invocations`) on PostgreSQL: the
            cut drops that table, and takes it out of `mirror_tables` and the exporter in the
            same change (Slice 5);
          - a marker on an exchange that could not be saved, and a notice for the client;
          - a command that rebuilds the projection from the transcript (it calls `project_turn`);
          - `turn_log.append` recognizing turns it already holds, so that a second try of turns
            that were committed after all counts as stored. *Done since:* a turn the user's
            transcript holds in the conversation comes back at its position with nothing
            inserted, and its projection is written if missing; one held in another
            conversation, one held with another role or text, and the same turn twice in one
            call are refused;
          - the turn embedding backfill giving up on a turn the embedder cannot take, and a
            vector of another size than the schema's (the transcript row leaves it out; on
            PostgreSQL the projection of that exchange is not written, and on the graph the
            node keeps the vector, which search passes over). *Done since:* a text the
            embedder refuses alone is set aside and the pass goes on; a timeout (of any
            class, or a full queue) ends the pass with nothing marked, as do a request that
            fails as transient followed by a probe that yields nothing, three texts in a row
            that fail as transient followed by a probe that yields nothing, sixteen such
            texts with none served between them (one alone is passed over for the pass and asked for on the
            next), and a request that yields no vector followed by a probe that yields none;
            any failure the embedding queue would not retry counts as a refusal of the text,
            a server error not marked as temporary included. A probe carries a
            token of its own, so the embedder's cache never answers it. At the end of the
            pass, between two probes that must both be answered, each text set aside is
            asked for once more and a text refused again is marked (a `memory_turns` row
            with no vector and an embedder named; the `Turn` node's `embedding_refused_by`),
            passed over while that embedder is in use. On PostgreSQL the projection row is
            written without a vector of another size, a projection written again with no
            vector and the same text keeps the vector the row holds (a mark included), and
            the backfill writes no vector of another size and ends its pass with one ERROR
            naming both sizes;
          - clearing a refusal mark beyond what clears it now: another embedder name, a
            projection written with a vector, or an import. The mark names the provider and
            the model only, so a change of endpoint under the same model name does not clear
            it, and no command clears marks;
          - a text whose request is never answered in time ends each pass at that request,
            so the turns after it wait; texts that keep failing without being refused are
            never marked, and once sixteen of them are the newest turns without a vector, they end every pass;
          - the chat stream checking that a session id it is given is a UUID. *Done since:*
            every view that takes an id under which turns are then stored (the chat stream,
            the non-streaming chat, plan resume, background chat jobs, and the Ambassador's
            relay and dispatch) refuses one that is not a UUID in its canonical form
            (lower-case, hyphenated; an upper-case digit is refused too) with a 400 and the
            flat error body before any work starts (`utils.responses.refuse_conversation_id`);
            a canonical UUID is used exactly as given, and no id is made by the server as
            before;
          - a transcript wipe by user: done in v0.21.351 (`turn_log.remove`, for a replace import
            and the two delete endpoints; Extract deletes the rows that its file holds).
- [x] **Slice 4 — parity gate** (done 2026-12-24, v0.21.339). `eval_recall` on both stores over
      the golden set (52 queries; the nine arms that need no language model), each store seeded
      from the same corpus by the same embedder, in alternating runs, compared with
      `eval_recall --compare`: quality against the graph's run-to-run noise, latency on pooled
      p95. The gate lets a miss stand when it is tuned or explained, and on those terms it is met.
      - **Quality is the same.** In every run made since the change below (twelve per store), 35
        of the 36 measures (MRR and recall@1, @5 and @10 of nine arms) are identical on the two
        stores. The 36th, the MRR of `fused_no_ce`, is 0.5897 or 0.5896 from run to run on both
        alike, which fits ids breaking the last tie where its limit of ten cuts: each run seeds
        the corpus with new random ids, and that arm's candidates differ as much between two
        runs of one store as between the stores. Every measure passes.
      - **What the first measurement found.** It missed on three quality measures (the MRR and
        recall@10 of `entity_only`, the MRR of `fused_no_ce`): entity-centric recall returned
        the facts about its matched entities in no set order among equally confident ones, on
        both stores, so a limit kept different facts from run to run. They now come by
        confidence, salience, the rank of the best-matched entity they are about, then id
        (`get_facts_about_entities`, both stores, one contract test).
      - **Latency: as fast or faster.** On an idle machine, over the three pairs of runs made
        before anything else ran on it, the comparer passes 44 of its 45 checks. Pooled p95 is
        12 to 20 % lower on PostgreSQL in five arms (`base_only` 266 ms against 312,
        `vector_only` 178 against 222, `entity_only` 226 against 258, `expansion_only` 366
        against 417, `fused_no_ce` 155 against 188) and within 3 % of the graph's in the other
        four (`hybrid_only` 304 against 305, `fused_default` 348 against 346, `fused_ce_pure`
        347 against 359, `fused_guard` 344 against 351). The one miss is `fused_default`, by
        1.9 ms. Two more pairs followed as the machine came into use: the graph's fourth run
        finished as that began and did not slow; PostgreSQL's fourth run and both fifth runs
        did. With all five pairs counted, five arms miss by 1 to 6 %; with the graph's fourth
        run added to the three pairs, the result stays one miss. The runs cannot say whether
        PostgreSQL slows more than the graph under load. Three earlier measurements, on a busy
        machine, all missed on p95: `entity_only` and `expansion_only` each time, other arms in
        turn, the same arm's p95 swinging up to fivefold between runs of one store. On the
        idle machine those two arms are 12 % faster on PostgreSQL.
      - **Why the fused arms are level and not faster.** Timed stage by stage on the idle
        machine, retrieval is about 20 to 45 ms faster on PostgreSQL in the fused arms, and the
        cross-encoder call that follows took about 17 to 32 ms longer in the PostgreSQL runs,
        on the same candidates. That call is not the store's work: no statement runs during
        it, and garbage collection, logging, the order of the candidates and pauses before the
        call were each measured and ruled out. The excess disappears when the process is
        confined to the fast cores of the test machine, which has fast and slow ones, with
        eight threads in place of twelve: the call then costs the same on both stores (93 ms
        against 95). So it comes from how the call's threads are laid out, or how many there
        are, and not from the candidates. The main thread began the call on a slow core in
        about 60 % of the queries after PostgreSQL's many short round trips and in about 10 %
        after the graph's, but that alone does not predict the call's time, and the other
        threads' cores were not recorded. Confined that way, a fused recall takes about 164 ms
        on PostgreSQL against about 230 ms on the graph in two of the three arms (221 against
        290 in the third, which ran first). `hybrid_only` also ends in the cross-encoder and
        is level at p95, with a median 8 % lower; its stages were not timed on the idle machine.
      - **Where the time goes.** On the idle machine the fused arms spend 84 to 94 ms executing
        statements on PostgreSQL against 144 to 156 ms on the graph, PostgreSQL issuing 64
        statements where the graph issues 15 (38 to 64 against 10 to 15 across the nine arms).
        Outside the statements themselves (commits, setting up the session, the driver)
        PostgreSQL spends about 34 ms of each recall where the graph spends next to nothing,
        which is why a gap of about 60 ms in statement time is a smaller gap in retrieval.
      - **Not measured here:** the two arms that need a language model (HyDE, self-query), and
        scale. PostgreSQL ranks a set as small as the golden one exactly (46 facts; it ranks
        exactly up to 2,000 rows), so the exact-scan threshold, the index's build parameters,
        the keyword index under row-level security and the cost of the scope's round trips are
        left for a measurement at scale, with the test against exact ground truth per size of
        user. Also left: how the models' threads are laid out on a processor with fast and
        slow cores, where the cross-encoder call takes 93 to 95 ms on the fast cores with eight
        threads against 163 to 192 ms with twelve over all of them.
- [x] **Slice 5 — the cut** (done 2026-12-24, v0.21.340; was Slices 5–7). One breaking release:
      PostgreSQL is the memory store, memory starts empty, and Neo4j went in the same change.
      - **What went.** The graph classes, the Neo4j connection and its settings (`neo4j_uri`,
        `neo4j_user`, `neo4j_password`, `neo4j_max_connection_lifetime`), the `memory_store`
        switch, the `neo4j` service with its image and APOC, `queries/neo4j_*`,
        `migrate_schema` and the schema loader, and the `neo4j` and `pytz` packages. Each
        module under `memory/` hands on its PostgreSQL class under the name it had
        (`memory/episodic.py`: `PgEpisodicMemory as EpisodicMemory`), and `memory/backend.py`
        builds those classes only.
      - **The schema.** Revision `0016_transcript_without_vectors` drops what the two-store
        design duplicated: `conversation_logs.embedding` and its index (the vector lives once,
        in `memory_turns`), the `tool_invocations` table (`memory_tool_invocations` carries
        its columns) and the never-written `memory_timeline`. Its downgrade brings the column
        and the tables back empty.
      - **The commands.** `init_memory_schema` changes nothing: it compares the vector columns
        with the embedder's configured size and pings Redis. `bootstrap` runs the Django
        migrations, Alembic and that check. `/api/health` reports PostgreSQL and Redis, and
        the size of the memory tables as `memory_size_mb`.
      - **Tests.** The suite is 2,105 tests and runs on PostgreSQL and Redis alone; seven skip
        without a model provider. Before the cut it was 2,327, run once per store, 207 of
        them on the graph only. Each of the ten store contracts keeps one runner.
      - **The upgrade, run end to end** on a throwaway install with made-up memory. The build
        before this one (v0.21.339, on Neo4j) stored and exported it. This build's `bootstrap`
        took the database from revision 0015 to 0016: the transcript kept its 8 rows, both
        conversations were listed with their messages, and memory was empty. The import
        brought back 5 entities, 9 facts, 2 goals, 8 turns, 2 relationships and 2 tool calls
        with their input and output; recall returned the expected fact first, a chat turn (with
        a stand-in model) was given the imported facts, and importing the file again created
        nothing. The same
        file cut down to the first envelope version (no procedures, relationships or
        mentions) imported too. The steps for a user: [From a version that runs Neo4j
        ](../../docs-site/src/content/docs/deployment/self-hosting.md#from-a-version-that-runs-neo4j).
      - **Recall is where the gate left it.** One `eval_recall` run on this build: each of the
        36 measures lies within the range of the gate's five PostgreSQL runs. Latency was not
        measured again.
      - **Footprint.** An empty, idle Neo4j 5.15 container with the removed service's settings
        (512 MB to 2 GB of heap, 1 GB of page cache, APOC) held about 820 MiB on the test
        machine, and its image is 799 MB; the service was limited to 4 GB with 2 GB reserved.
        Not measured: Neo4j holding data, and how much more PostgreSQL holds in its place.
      - **Not carried by an upgrade:** procedures from an export written before v0.21.251,
        relationships between entities from one written before v0.21.322, and the old log of
        tool calls unless it is exported. The graph's container and data folder are left
        where they are (open question 6).
      - **Left:** the names, done next (below); the import summary's `pg_tool_invocations`,
        which was always 0 (gone in v0.21.342); `eval_recall --compare`, which had one store left
        to compare (compares any two sets of runs since v0.21.343); Extract's refusal of a channel whose
        conversations continue elsewhere (open question 7), lifted (below); the per-tool statistics
        (`memory_tools`), which no envelope carries, so an import brings tool calls back
        without them (nothing in the product read them; the table and its code are gone since v0.21.352,
        Alembic `0017`); `/api/health` sent
        `postgres_size_mb` as text and the other sizes as numbers (all numbers since v0.21.342);
        a full test pass leaves rows in the audit log.
- [x] **After the cut — the names** (2026-12-24). The classes lost the `Pg` prefix and their
      second package: `memory/postgres/semantic.py::PgSemanticMemory` is
      `memory/semantic.py::SemanticMemory`, what they share is `memory/sql.py`, and nothing
      re-exports anything. Also `graph_size_mb()` → `size_mb()`, `wipe_pg_mirror()` →
      `wipe_transcript()`, `wipe_mirror_tables()` → `wipe_logs()`, and `WipeResult`'s fields →
      `memory_rows`, `log_rows`, `log_error`. In the tests, each contract and its one runner are
      one class (`SemanticContractTest`), without the waits and switches that only the graph
      needed. No statement, setting or response changed. The entity graph keeps its name.
- [x] **After the cut — Extract by each row's channel** (v0.21.341, 2026-12-24, open question 7).
      Extract accepts a channel whose conversations continue in another. The export, the count and
      the wipe read the transcript in the portability store, each row by its own channel, as they
      read the turns; a channel's export no longer carries another channel's transcript rows. The
      verify and the wipe became one transaction that sees the store at one moment: it reads the
      channels again, holds the artifact to that record for record, and deletes exactly that. The
      review of the first version showed why: it compared numbers, and a fact deleted and another
      learned in between left them equal; and a tool call recorded in a transaction still open went
      with its conversation, unseen. What an export holds of the transcript is as before: the conversations
      memory holds. A channel with rows of other conversations made Extract refuse; those rows now
      stay, and the receipt counts them (`transcript_rows_left`). *Rejected:* exporting every
      transcript row of the user's, which would put a conversation that is in the log alone
      ("No Memorization", ADR-6) into a memory file. Known limit, as before: a conversation that
      goes on after an extract can give its new turns the extracted ones' places, and the artifact
      then no longer imports into that store. **Left:** a fact of another channel about an entity
      that is extracted loses that link, and no file has it; and the import asks only memory
      whether a place is taken, so a later message that is in the transcript alone (its projection
      failed) would be written over.

~~Slice 5 — copy command~~ and ~~Slice 7 — removal after a deprecation window~~ are withdrawn
(ADR-22): there is nothing to copy and no window to wait out.

### Slice 2 — the schema

**Open question 1, settled: two tables.** `conversation_logs` stays the transcript and
`memory_turns` is memory's own projection of a turn. Reasons, from the code as it stands:

- **They are two contracts already.** The transcript is written even when the embedder or the
  graph fails (`views.py` falls back to a log-only write so a conversation can always be
  restored), and it is what history, restore, conversation search and the Ambassador read. A
  memory turn exists only once it has a vector, and is what recall searches and consolidation
  sweeps. "No Memorization" is a transcript row with no projection (ADR-6).
- **The transcript is not a memory table.** It has no `user_id`, and about forty call sites
  outside the memory classes read or write it unscoped. Forcing row-level security on it would
  change all of them at once; tenant isolation for transcripts is real work, but it belongs to
  the multi-user track, not to a store swap.
- **This is the direction already resolved** in Memory-Roadmap §1.1: the log is the record, and
  everything memory holds is a projection that can be rebuilt from it.

What makes the projection rebuildable rather than a second copy to keep in step:

- `memory_turns` is unique on `(user_id, conversation_id, turn_index)`, the transcript's own key.
  Re-storing a turn replaces it (the graph appended a duplicate), and a projection row maps to
  exactly one transcript row.
- It keeps its own text, so recall and consolidation depend on neither the transcript's shape nor
  its lifetime; the text is small next to the vector.
- The vector lives in the projection only. `conversation_logs.embedding` is written today and
  read by nothing; it and its index go at the cut.

**The tables** (Alembic `0009_memory_store_tables`). Column names are the model's field names, so
a row maps onto the pydantic models without a translation table; the two exceptions are
`memory_turns.turn_index` (the model's `index`, named as the transcript names it) and
`memory_procedures.channel` (the model's `scope`; the graph stored both, always equal).

| Table | Holds | Notes |
|-------|-------|-------|
| `memory_conversations` | A conversation as memory sees it: scope, consolidation markers, archive flag | Also the outcome (`outcome_success`, `outcome_task_type`) that was an `Outcome` node |
| `memory_turns` | The projection of a turn: text, vector, when it was consolidated (`consolidated_at`, since `0013`), archive flag | Cascades with its conversation. Partial indexes hold only the turns still to consolidate |
| `memory_entities` | Entities | HNSW; `(user_id, lower(name))` for the name lookup |
| `memory_facts` | Facts | HNSW; generated `claim_tsv` (`simple`) with GIN; `(user_id, claim_hash)` for the duplicate check |
| `memory_goals` | Goals | `parent_goal_id` is a foreign key that clears when the parent goes. Vector stored, not searched, so no index |
| `memory_strategies` | Strategies | HNSW. `tool_sequence` is the array; there are no `USES_TOOL` rows |
| `memory_procedures` | Procedures | HNSW |
| `memory_tools` | A user's running statistics for a tool | Per user; the graph's `Tool` nodes were shared by every user. Gone since Alembic `0017`: nothing read them |
| `memory_tool_invocations` | Tool calls | Cascades with its conversation. Carries the audit table's columns so `tool_invocations` can retire at the cut |
| `memory_edges` | Many-to-many relationships | `(src_type, src_id, rel, predicate, dst_type, dst_id)`, with `confidence`, `props` and an optional `channel` (`predicate` was `label` until `0012`) |

Every embedded table also has `embedder`, the model that produced the vector (Memory-Roadmap
§1.3), so a change of model can find the rows it has to redo.

**Kinds of node with no table**, and why:

- `User`: it is the `user_id` column.
- `AgentParticipant`: who took part in a conversation is a `SELECT DISTINCT agent_id` over its
  turns, and the latest non-empty `agent_name` is the display name, which is what the node held.
- `Outcome`: two columns on the conversation. Only the eval harness writes one today.
- `Preference` and `Topic`: read by `get_user_context`, written by nothing. The twin returns the
  empty shape.
- `Document` and `Artifact`: declared by a Neo4j migration, used by no query.

**Relationships.** Ownership and parentage are columns; the rest are rows in `memory_edges`.

| In the graph | In PostgreSQL |
|--------------|---------------|
| `HAS_CONVERSATION`, `HAS_ENTITY`, `HAS_FACT`, `HAS_GOAL`, `HAS_STRATEGY`, `HAS_PROCEDURE` | The `user_id` column |
| `HAS_TURN`, `USED_TOOL`, `PARTICIPATED_IN`, `RESULTED_IN` | `conversation_id`, as a foreign key where there is a row to point from |
| `FOLLOWED_BY` | Nothing stored: it is `turn_index + 1` in the same conversation |
| `SUBGOAL_OF` | `memory_goals.parent_goal_id` |
| `INVOKED`, `USES_TOOL` | `tool_name`; `tool_sequence` |
| `DERIVED_FROM` a turn | `memory_facts.source_turn_id` (not a foreign key: a fact outlives its turn) |
| `ABOUT`, `RELATES_TO` and any typed entity relationship, `MENTIONS`, `DERIVED_FROM` a conversation, `DISTILLED_FROM`, `SUCCEEDED_IN`, `FAILED_IN`, `SUPERSEDES` | `memory_edges` |

Two things the edge table has to get right, both from how the graph is written:

- **Two entities can be related in more than one way.** Consolidation merges on
  `RELATES_TO {type}`, so the meaning ("works for", "part of") is part of the key. It is the
  `predicate` column (`label` until `0012`), and it is in the primary key.
- **A deleted node takes its edges with it** (`DETACH DELETE`). A polymorphic table cannot have
  foreign keys, so a trigger does it (`memory_detach_edges`), for the five kinds of node an edge
  may join; a check constraint keeps any other kind out.

**References stay inside a user.** Foreign keys are composite, `(user_id, …)`. Row-level security
does not cover this on its own, because foreign-key checks bypass it: without the composite key a
turn could be attached to another user's conversation by anyone who knew its id.

### Slice 2 — row-level security

Alembic `0010_memory_store_rls`; the app enters a scope only through
`kit/agent_memory/memory/scope.py`.

**Finding: one role is not enough.** The plan named one system role. But the bundled stack logs
in to PostgreSQL as the image's superuser, and a superuser bypasses row-level security even when
it is forced (verified: a superuser session with no scope sees every user's rows). So ordinary
queries need a role of their own to drop into:

- `agentx_memory`: what every memory query runs as. `user_scope(user_id)` does
  `SET LOCAL ROLE agentx_memory` and names the user in `agentx.user_id`.
- `agentx_memory_system`: every user's rows. `system_scope()`, for `CrossUserStore` only.

Neither can log in. Both are entered with `SET LOCAL`, so they end with the transaction and work
behind a transaction-mode pooler. A scope re-enters at the start of every transaction its
session begins, so a commit part-way through does not leave the next statement running as the
login role. Where the login role is not a superuser, `FORCE` binds it as the
tables' owner and it gets nothing by owning them (verified by running the whole migration chain
and the tests as such a role).

**The policies**, on every table:

- `memory_tenant`: `user_id` equals the named user. The setting is read through `NULLIF(…, '')`,
  because a custom setting reads as an empty string, not as unset, once an earlier transaction on
  the connection has set it; `user_id` may never be empty (a check constraint), so an empty
  setting matches nothing. It sits in a scalar sub-select so it is evaluated once per statement.
- `memory_system`: everything, granted `TO agentx_memory_system`. Granting it to the role keeps
  it out of an ordinary query's filter, which stays a plain `user_id = …` that an index can serve.
  It also tests `current_user`, because a policy granted to a role reaches every role that
  inherits from it: a login role given membership with inheritance would otherwise see everything.

Measured on PostgreSQL 16.14 with pgvector 0.8.2, 4,000 entities across two users: a lookup by id
is an index scan on `(user_id, id)`, and a nearest-neighbour query is an HNSW index scan with
`user_id` as its filter, returning only the user's rows. That is the filtered search the move was
for (reason 2 above); how it behaves at scale is not measured yet: the golden set of Slice 4 is
small, and that slice's entry lists the tuning it leaves.

**Guards.**

- `tests_memory.MemoryScopeBoundaryTest`: no module but `scope.py` spells out the roles, the
  setting or a role switch, and only `memory/cross_user.py` may name the system scope (its twin's
  module joins that list in Slice 3).
- `tests_memory.MemoryStoreSchemaLiveTest`, in CI's live job: every table in
  `scope.MEMORY_TABLES` forces row-level security with both policies, and no other table holds
  memory rows; a transaction sees only the user it named, nothing if it named nobody, everything
  as the system role; a user cannot write into or move a row to another user; a reference cannot
  leave its user; a deleted node's edges go with it. Each test rolls back, so it is safe on a
  developer's database.

**Tenancy gaps this closes, once the twins are in:** the channel endpoints that span every user
and the conversation delete that doesn't check its owner (found in Slice 1b) cannot leak or
destroy another user's rows through a user scope. Their handlers still have to stop asking the
cross-user store for what is one user's business.

### Slice 3 — the twins

**The seam.** `memory/backend.py` decides which store a process runs on, once, from
`MEMORY_STORE` (`neo4j` by default). Callers build a memory class through its factory
(`episodic_memory()`), never by name. `postgres` is refused while `TWINS_MISSING` lists a class:
a half-moved store would keep turns in one database and the facts drawn from them in another, so
consolidation would find nothing to read. The list has been empty since 3e-2 (2026-12-22): every
class has its twin, `postgres` can be selected, and the refusal stays for a class added without
one. A test holds the list to the twins that exist, so it cannot be shortened by hand. Selecting
`postgres` is for development until the cut makes it the only store (Slice 5): the transcript and
the turn are written together (3f-2), and the parity gate is met (Slice 4).

**A twin** is a subclass in `memory/postgres/` with the same public methods, built on
`user_scope()`. Two guards (`tests_memory.MemoryTwinBoundaryTest`): no twin module holds a graph
query or names the graph connection, and a twin overrides every public method of its class except
the ones listed as inherited on purpose, so nothing is left running on the graph by omission.

**The contract** is a set of assertions written against the public methods and run twice, once
per store (`EpisodicContract`, with `EpisodicNeo4jContractTest` and `EpisodicPostgresContractTest`).
What the twin does differently on purpose is tested on the PostgreSQL class alone. The contract
found a fault in the graph class on its first run: deleting a conversation always reported one
turn removed, whatever its length. Fixed there, so both stores report the count.

**Search** (`memory/postgres/__init__.py::nearest_rows`, shared by every twin that ranks by
vector). The index knows distances, not owners: row-level security and every other condition
filter what it returns. Measured on these tables (pgvector 0.8.2, 1024 dimensions, 20,000 turns,
one user holding 60 of them):

| One query for that user's ten nearest turns | Rows returned | Of the true ten |
|---|---|---|
| Index, as the planner chose it | 0 | 0 |
| Index, iterative scan in strict order | 10 | 9 |
| Index, iterative scan in relaxed order, sorted again | 10 | 10 |
| Exact, over the rows the filters admit | 10 | 10 |

Over 20 random queries through the twin, the relaxed index path recalled 0.94 of the true ten at
39 ms a query; the exact pass recalled all of them at 12 ms (0.3 ms of it in the database).

So the twin counts the admitted rows (stopping at 2,001), ranks exactly when there are 2,000 or
fewer, and otherwise asks the index with relaxed iterative scans, falling back to the exact pass
if the index answers short. A short answer then always means there were no more rows. An exact
pass costs about 6 ms per 1,000 admitted rows; the index took 3 ms for the user holding nearly
the whole table. The threshold is a first setting from one machine: tuning it, and what the
scope's round trips cost each query, are left for a measurement at scale (Slice 4's entry).

**From the research of 2026-11-28** (a commissioned survey; what was checked here is marked):

| Finding | Status | Where it lands |
|---|---|---|
| Filters apply after the index ranks; small tenants get short or empty answers at default settings | Reproduced here (table above) | 3a, `nearest_rows` |
| Relaxed order recalls better than strict; sort again afterwards | Reproduced here | 3a |
| Small tenants are better served by an exact scan | Reproduced here | 3a; the threshold is left for a measurement at scale |
| pgvector 0.8.3 and 0.8.4 fixed HNSW corruption and errors during vacuum; 0.8.7 an IVFFlat build overflow | Confirmed in the upstream changelog | *Done (v0.21.321).* The stack's image floated on the `pg16` tag: 0.8.2 in the copy on the development machine, and in the registry pgvector 1.0.0 on Debian trixie since December 2026, which is what CI had been pulling. It now names `0.8.7-pg16`, in CI too, and Alembic `0014` brings the extension in a database that exists to that version, never past it; a database created from the newer image stays on it through `AGENTX_POSTGRES_IMAGE`. The HNSW indexes are the memory tables' own, empty until the cut, so the HNSW fixes need no rebuild. Not established: whether an IVFFlat index built before 0.8.7 (the transcript's, the documents', the timeline's) could have met the build overflow; a `REINDEX` of the three settles it. *Left:* moving to 1.0.0, a decision of its own. It turns iterative scans on by default for HNSW (the twins set their own mode) and raises IVFFlat's default probes to the square root of the lists, which changes what the transcript's and the documents' searches find and cost, since neither sets its own. Its image is built on Debian trixie, whose C library no longer matches the collation version a database made on bookworm recorded |
| `ts_rank` has no corpus statistics, so on one-sentence facts it cannot tell a rare name from a common word | Avoided in 3b | The twin does not use `ts_rank`: it weighs each keyword by its rarity among the user's facts. Slice 4 compared the two on the golden set: the hybrid arm (`hybrid_only`, keywords with vectors) scores the same on both stores |
| Under row-level security a keyword match that is not leakproof may not be usable as an index condition | Reproduced here: 1.7 ms through the index without row-level security, 19.5 ms as a filter with it | 3b: the search reads the user's facts once. What to do with the index is left for a measurement at scale ([semantic memory](#slice-3b--semantic-memory)) |
| Neo4j builds its index with `m` 16 and `ef_construction` 100; pgvector defaults to 64 | From the survey | Not needed for parity on the golden set, which PostgreSQL ranks exactly at that size; left for a measurement at scale, while a rebuild is cheap |
| Neo4j quantizes its vector index by default | Doubtful for this stack, which runs 5.15 | Not checked. On the golden set both stores score the same, so the graph's recall was not a degraded baseline there, and the question leaves with the graph at the cut |
| An acceptance test for parity: recall against exact ground truth with the user filter applied, per size of user, non-inferior within a stated margin | A proposal from the survey | Slice 4 ran the golden-set comparison (open question 2); this test is left for a measurement at scale |
| Keep vectors in a side table keyed by model, so a change of model can be backfilled and switched | A proposal from the survey | Not adopted. `embedder` on each row finds what to redo; a second model at a different width needs its own revision. Revisit with Memory-Roadmap §1.3 |

### Slice 3b — semantic memory

`memory/postgres/semantic.py::PgSemanticMemory`, built through `backend.semantic_memory()`. The
recall layer had two graph queries of its own: the keyword search, and the facts about the
entities a query matched. They are now methods of the semantic class (`keyword_search_facts`,
`get_facts_about_entities`), so they follow the store, and `recall.py` holds no query.

**What the twin does differently, on purpose.** The module's docstring is the full list, and each
entry has a test on the PostgreSQL class.

- Every call names a user, the salient core included. The graph read that by channel alone.
- An id belongs to its user. On the graph an entity or fact was matched by id alone, so one user's
  upsert could overwrite another's entity and a fact could be linked to it.
- A recalled fact carries its `source_turn_id`. The graph's searches left it out, so a lead back
  to a past conversation could be drawn only from a fact reached through an entity.
- The neighbourhood (`get_entity_graph`) follows relationships between entities, lists each
  related entity once by its shortest path, and returns live facts only. This settles item 5 of
  [what Slice 3 inherits](#what-slice-3-inherits).
- `merge_entity_aliases` adds the properties an entity lacks, as its docstring always said. The
  graph filled them in only when the entity had none.
- A name is matched in any script. The graph's pattern kept a–z and 0–9 while the Python side of
  the same comparison kept every letter, so an accented name could not be matched by its spelling.

**The keyword search cannot use its index.** Under row-level security PostgreSQL will use a
condition as an index condition only if evaluating it cannot reveal a row the policy hides
(a leakproof function). The text-search match is not marked that way, and neither is `lower()`.
Measured on 50,000 facts of one user among 100,000 (PostgreSQL 16.14):

| The same keyword match | Plan | Time |
|---|---|---|
| Without row-level security | The GIN index on `claim_tsv` | 1.7 ms |
| In a user scope | The user's rows by `user_id`, with the match as a filter | 19.5 ms |

So the search reads the user's facts once, and takes from that one pass what a ranking needs: how
many facts there are and how long they run. The score is BM25 with a keyword counted once per fact,
each keyword weighted by how rare it is among the user's own facts (the graph's index weighed it
by every user's). For the 50,000-fact user a search takes 27 ms when the keywords are rare and
102 ms when eight keywords each appear in about half the facts: roughly 0.5 ms per 1,000 facts.
What follows from that, for Slice 4 to decide against measured recall:

- `idx_memory_facts_claim_tsv` serves no scoped query. Drop it or replace it.
- If the keyword arm is too slow for large users: a table of `(user_id, word, fact_id)` with an
  ordinary index. Equality on text may be pushed into an index, so the lookup becomes an index
  scan, and the per-word counts the ranking needs come with it.
- `idx_memory_entities_name`, on `(user_id, lower(name))`, narrows to the user and no further, for
  the same reason. A stored lower-case name column would make the name lookup an index condition.

**Recall stamps what it returns, cheaply.** `last_accessed` and `access_count` feed decay and
promotion, so a search writes. Three choices keep that from costing the search
(`postgres/__init__.py::stamp_access`):

- It stamps the rows it returns. The graph also stamped the candidates it went on to discard.
- A row another transaction holds is skipped, not waited for, so a search never queues behind a
  writer and a missed stamp costs one count.
- The stamp's transaction does not wait for the disk (`synchronous_commit = off` for that
  transaction alone): 3.2 ms against 7.5 ms. A crash can lose the last moments of stamps and
  nothing else.

The tables also leave room on each page: Alembic `0011_memory_store_fillfactor` sets a fill factor
of 80 on `memory_facts` and `memory_entities`. An update writes a new copy of its row, and when
the copy does not fit on the row's own page every index gets a new entry, the vector index among
them. Measured on 20,000 facts with vectors, stamping the 50 rows of one search:

| Fill factor | A fact's first stamp | Facts recalled again and again |
|---|---|---|
| 100 (the default) | 65 ms | 9.4 ms |
| 90 | 32 ms | 6.5 ms |
| 80 | 13.5 ms | 3.4 ms |

At 80 a stamp costs about what its round trip costs (2.8 ms). The heap grows by a quarter, 37 MB
to 47 MB for 120,000 facts, beside 280 MB of vectors and indexes.

**The vector index ranks deleted rows too**, until a vacuum removes them. A Slice 2 live test asked
the index directly for a user's nearest entity, and began to get nothing back once the table had
seen deletions (1,685 dead rows). It now searches through `nearest_rows`, as the twins do: few
admitted rows are ranked exactly, and a short answer from the index is ranked exactly after all.
For Slice 4: how often these tables are vacuumed bounds how far the index path has to scan.

**The neighbourhood query**, on 5,000 entities with 11,000 relationships and one entity related to
1,000 of them: 10 to 36 ms at depth 2, the only depth the application asks for, and 43 to 151 ms
at depth 3.

**The salient core is read on every turn, and reads all of a user's facts to do it.** No index
holds `salience`, so the query fetches the user's rows in the channels and keeps the top few:
14.7 ms for a user with 50,000 facts, 5.0 ms for 10,000 entities. An index on
`(user_id, salience)` would answer it from its first few entries, and salience is a plain
comparison, so row-level security would let it. But an update that changes an indexed column
cannot stay on its page, and decay changes salience across a user's facts on every pass: each of
those updates would then be entered into every index again, the vector index included, which is
the cost the fill factor was set to avoid. For Slice 4, with the decay twin's numbers in hand:
leave the scan, or keep the core somewhere that decay does not rewrite.

### Slice 3c — procedural memory and goals

`memory/postgres/procedural.py::PgProceduralMemory` and `memory/postgres/goal.py::PgGoalMemory`,
built through `backend.procedural_memory()` and `backend.goal_memory()`. Four of the eight memory
classes had a twin after this slice.

**What the twins do differently, on purpose.** Each module's docstring is the full list, with a
test on the PostgreSQL class for each entry.

- Every call names a user, the reflex core included. The graph read that by channel alone,
  searched and counted procedures across users, and strengthened one by its id.
- A tool's statistics belong to a user (item 4 of [what Slice 3 inherits](#what-slice-3-inherits)).
  On the graph one node per tool was shared, so one user's latency moved everyone's average.
- A tool call in a conversation's first turn is recorded (item 3): the conversation's row is made
  if it is missing. And it is recorded once, in `memory_tool_invocations`; the twin does not also
  write the `tool_invocations` audit table, which retires at the cut.
- A goal says what it is part of wherever it is read. On the graph only `get_goal` reported the
  parent; the two listings fetched it and dropped it. A goal's deadline is kept as well.
- A strategy comes back with its channel. The graph's search dropped it, so every found strategy
  read as `_global`.

**A procedure's channel is called that** (the fifth name of the [vocabulary](#vocabulary)): the
model field and `learn_procedure(channel=…)`. The listings and the reflex core still return `scope`
beside `channel`, because the client reads it in four places; that key goes when the client moves,
at the cut.

**No fill factor for the procedural tables** (item 10). Strengthening a procedure is one row per
distilled batch, written by a background job: 9 to 11 ms a call on 2,000 procedures with vectors
at the default fill factor. That is not the per-search cost the fill factor of `0011` answered.

**Left for the slices that own them:**

- The staging table of procedure candidates (`procedure_candidates`) has no owner column, and
  the distillation job reads it with its own SQL. The twin inherits the three methods that use it.
  **Done in 3d-2**, and not as first written here: the job asks the store whose each candidate
  is before anything reaches the model, and distills two users' candidates apart. Candidates
  nobody can be named for are discarded and counted (`unowned`) rather than left pending, since
  nothing would ever name their owner and they would be read, and reported, on every run. Where
  the lookup itself fails they stay pending.
- The consolidation eval harness records tool calls without a user (3d, with `EvalHarness`).
  **Done in 3d-3:** it seeds its conversations and records their tool calls as the eval user.
- The exporter reads `tool_invocations` directly (3e-2).

### Slice 3d — the sweep and the cross-user store

**3d-1, the sweep's own store.** `memory/postgres/consolidation_store.py::PgConsolidationStore`,
opened through `backend.consolidation_store()`, and `memory/postgres/overview.py::PgMemoryOverview`,
built through `backend.memory_overview()`.

**What the twins do differently, on purpose.** Each module's docstring is the full list, with a
test on the PostgreSQL class for each entry.

- **No session is held for a phase.** The graph class holds one session while a phase waits on a
  language model, for minutes. In PostgreSQL that would be a transaction left idle, which holds
  vacuum back. The twin's `open()` yields a store that holds nothing, and each call is its own
  short transaction.
- **Every call names the user** whose conversation is being consolidated. Six methods found a
  node by id alone (`store_relationships`, `entity_exists`, `link_facts_to_conversation`,
  `mark_turns` and the two conversation marks); they take an optional `user_id` on the graph
  class, unused there, and the sweep passes the conversation's owner.
- **The similarity checks rank the user's own facts.** The graph ranked the nearest three (or
  ten) facts of every user and filtered afterwards, so another user's near neighbours could
  crowd out this user's match; its own docstring called that a known limit.
- **A forgotten fact stays forgotten** (item 12 of [what Slice 3 inherits](#what-slice-3-inherits)).
  The hash check and the similarity check still find it, so the same claim extracted again is
  not stored afresh. It is left out of the candidates a new claim is weighed against, out of the
  newest facts and out of the lookup for the fact a correction names: a forgotten fact cannot
  veto a new one, and is not brought back by being corrected.
- **A turn has one mark** (the fourth name of the [vocabulary](#vocabulary), Alembic `0013`).
  The marker a caller names says whose turns it is marking: `consolidated` marks user turns and
  `self_consolidated` assistant turns, and neither marks the other's. That keeps the graph's
  guarantee that the user sweep cannot settle an assistant's turn, with one column.
- **A turn is marked only while it holds the text that was read.** In these tables a turn
  stored again at its position keeps its id (3a), where the graph added a second turn. So a
  turn rewritten while the sweep was reading it would have been marked with its new text unread,
  and never read. The sweep now tells the store what it read of each turn (`mark_turns(read=…)`,
  unused on the graph), and the twin compares a digest of it with the row. Found by the
  independent review of this change. For the same reason a turn stored again by another speaker
  loses its mark: the mark said the other sweep had read it.
- **Relationships are written the way the semantic twin reads them** (item 9): `RELATES_TO`,
  the meaning in `predicate`, the confidence in its column, kept at the higher of two.
- **What a model sent in place of a value costs that value, not the batch.** A relationship's
  meaning that is not text is stored as none, and a confidence that is not a number as unknown.
  On the graph the first failed the whole batch and the second was stored as it came; a cast to
  a number would have failed the batch here, after which the turns are marked and the
  relationships never retried.
- **A limit keeps the newest**, and **a needle of nothing finds nothing.** The graph's
  entity-scoped read returned whichever facts it met first, and its text match treated an empty
  needle as matching every fact.
- **The counts are one query** where the graph asked nine, and **the user's profile costs
  none.** Nothing writes a user's preferences, expertise or interests and the tables have no
  home for them, so the twin answers with the user and three empty lists. The graph read them
  on every recall and always found none.

**Moved onto a memory class first.** `AgentMemory.get_user_context` held a graph query of its
own. It is now `MemoryOverview.user_context`, unchanged, and `interface.py` names no graph
connection (`MemoryBackendTest` holds it there).

**A fault found on the way, fixed for both stores.** A correction whose original claim was only
whitespace searched for the empty string, which the graph matches against every fact, and
superseded the newest one. The sweep now treats such a correction as naming no fact.

**Measured** (PostgreSQL 16.14, pgvector 0.8.2; one user holding 20,000 facts, 5,000 entities
and 20,000 turns among 50,000 facts, inside a user scope):

| Query | Time | How it reaches its rows |
|---|---|---|
| Hash check, and the check for a fact without a hash | 0.04 to 0.14 ms | `idx_memory_facts_claim_hash` |
| Facts about two named entities, one of them the subject of 1,000 facts | 7.2 ms | The user's entities filtered by name, then the edges by their target |
| The fact a correction names (a substring over 14,000 facts in reach) | 13 ms | A filter over the user's facts in the channel |
| The stats counts, all five families | 9.6 ms | One pass per table |
| Marking the 20 user turns of a conversation, each with a vector | 22 to 24 ms | By primary key |

**No fill factor for `memory_turns`.** A mark is never a same-page update, because the partial
indexes that list the turns still to read test the marked column, so each marked turn is entered
into the turn's indexes again, the vector index included: about 1 ms a turn. A turn is marked
once in its life, by a background sweep that has just waited seconds on a model. That is not
the per-search cost the fill factor of `0011` answered.

**Left by 3d-1, taken up in 3d-2 below:** discovery of the conversations to consolidate, decay
and promotion passing a forgotten fact by, the owner lookup the procedure distiller needs, and
the channel endpoints.

**3d-2, the cross-user store.** `memory/postgres/cross_user.py::PgCrossUserStore`, built through
`backend.cross_user_store()`. Its 32 methods (the two doors apart) are the store-wide work: what
the scheduled jobs find and maintain, the channel endpoints, the cluster snapshot's counts and
wipe, and the agent rename.

- **Two scopes, each for one thing.** Finding work spans every user, and so does maintenance that
  is the same for everyone (decay, archiving, a reset, a wipe): the system scope, which this
  module alone may name. Acting on one user's row runs in that user's scope. Of the 32 methods,
  19 use the system scope, 12 a user's, and one (what the store occupies) neither.
- **An id belongs to its user**, so an id alone no longer says which row. Every row a cross-user
  read returns names its owner, and every write to one row takes it (twelve methods gained an
  optional `user_id` on the graph class, two a `source_id`; the jobs pass what the read
  returned). Where two users hold a conversation with the same id, `owner_of_conversation`
  names neither.
- **Every row has an owner** (item 1). A promoted `_global` copy is made for the user whose row
  earned it and looked for among that user's rows; a detected strategy belongs to the owner of
  the conversation it was detected in, in that conversation's channel. On the graph both had no
  owner and were everyone's.
- **A promoted copy is the row it came from** (item 11): it keeps the vector, and a fact keeps
  its `source_turn_id` and claim hash, so it can be recalled, led back from, and found by the
  sweep's duplicate check. The graph's copy had no vector and could only be read by name.
- **A forgotten fact is passed by** (item 12) by decay, by promotion and by the link backfill;
  a forgotten `_global` copy still counts as the copy, so none is minted beside it.
- **Channels are a user's own** (the Slice 1b finding). `list_channels`, `channel_exists` and
  `delete_channel` take the requesting user; the handlers pass it. The delete now removes the
  channel's procedures too, on both stores, and reports them.
- **Discovery picks its ten conversations first** and reads only their pending turns, in order.
  The graph collected every pending turn in the store before it kept ten conversations, which
  after a reset is all of them.
- **A detected pattern's tools are in name order**, so the same tools are the same strategy
  next time; the graph kept whatever order it met them in.
- **A conversation counts once.** Two runs can read the same conversation (the worker and a run
  started by hand). The twin takes it only while it is unmarked, under a row lock, so the second
  finds it counted; the graph counts it twice. Nothing in the schema makes a strategy unique, so
  first sight of a pattern is taken one at a time, under an advisory lock on the pattern.
- **Decay goes in eight passes**, each its own transaction, a row falling in one pass by a hash
  of its key. A decay rewrites every stale row, and a row is cheap to rewrite only while its new
  version fits in the room its page keeps free (a fifth, `0011`). Measured on 5,000 entities and
  10,000 facts with vectors: one statement took 7.3 s and 18 s and held every row for it; eight
  passes took 0.09 to 0.13 s and 0.12 to 0.24 s each, every update staying on its page. What
  counts as stale is settled before the first pass, so a row decays once. A run that fails part
  way leaves the earlier passes decayed and the rest for the next run, which decays every row
  as any run does.

**Faults found in the graph class on the way, fixed there.** The channel delete reported one of
each kind however many it removed (it counted per row and read the first), and left the
channel's procedures behind. Pattern detection passed a missing task type on as nothing, which
neither store can key a strategy on; it is "general" now, as the description already said.

**The contract** (`CrossUserContract`, 14 assertions on both stores, 9 more on the twin, one on
the graph alone) runs only on a sterile store, and the gate has two halves. The run says so:
`test_utils.sterile_store()`, an explicit `AGENTX_TEST_STERILE_STORE=1` that CI's live job sets
and `task test:live` does not. Each database then says so itself, before a class touches
anything (`require_sterile_stores`): PostgreSQL by the comment on the database, the graph by a
constraint of a fixed name, neither of which a wipe removes. CI's live job marks its two service
containers in a step of its own. The second half is the review's finding: the flag alone could
outlive the databases it was set for, in a shell or a settings file, and the next run from there
would have emptied whatever stood on the same ports. Item 8 is closed by the contract. The
graph's own `wipe_all` is still not run live: it deletes the graph's schema markers with
everything else.

**Checked twice more.** A mutation pass over the twin (43 changes to its statements and scopes):
42 are caught. The one that is not, dropping the owner from the join that links a fact to the
entities it names, cannot be observed, because that statement runs in the owner's scope and
row-level security already shows it no one else's rows. Then an independent review of the whole
change, which found the gate above and these, all fixed here: the graph's pattern read returned
a conversation once per user who had written to it (the one edit that could have changed the
live store's results); the distiller took a whole scope's owner from its first candidate and
fell back to the default user when it could name none; one conversation that failed stopped
pattern detection for the rest; the twin could count a conversation twice and mint a pattern
twice under overlapping runs; channels were listed in the database's collation, not the
graph's order; and the decay test would have passed with every row in one pass.

**Found by the review and left, each where it belongs:**

- *A promoted copy is recalled beside its source* in the channel it came from: recall drops
  duplicates by id, and the copy is another row with the same claim. The graph has this through
  its keyword search; the twin adds the vector search, because the copy keeps its vector. A
  copy also does not follow its source when that is superseded or forgotten, on either store.
  Both belong to recall and to the semantic twin, and to Slice 4, where recall is measured.
- *The channel delete endpoint* removes the requesting user's memory, and since v0.21.351 only
  that user's transcript and working memory of the channel.
- *The storage endpoint* reports the memory tables under `neo4j_size_mb`, inside what
  `postgres_size_mb` already counts. The field is renamed at the cut.
- *A reset* rewrites every marked turn in one statement, the cost the decay passes avoid. It is
  an action an operator takes by hand, and it is all or nothing on purpose; not measured.
- *Promotion* reads every fact that already has its copy again on each run and finds the copy
  by claim rather than by its hash. Cost only.
- *Not yet tested on the twin:* which copy is preferred when a user has several with one
  claim; archiving, pruning and the vector backfill on an id two users share; promotion,
  pattern detection and the link backfill from job to rows (their jobs are tested against
  mocks, and Slice 4's run goes through all three).

**Noted, not changed.** Names and claims are compared in lower case, folded in Python by the
sweep and by `lower()` in the database, as in the semantic twin. In a database whose locale is
`C` only ASCII letters fold there, so a name with other letters would not match. The bundled
image is `en_US.utf8`; a check at startup belongs with the cut.

**3d-3, behind the doors.** `memory/postgres/entity_maintenance.py::PgEntityMaintenance`, opened
through `cross_user_store().entity_maintenance()`, and
`memory/postgres/eval_harness.py::PgEvalHarness`, handed out by
`cross_user_store().eval_harness()`. Twenty methods: the scans and the merge behind
`dedupe_entities`, and the seeding, readouts and wipes behind `eval_consolidation`,
`eval_recall` and `debug_attribution`.

**What the twins do differently, on purpose.** Each module's docstring is the full list.

- **The doors keep the system scope in one module.** The maintenance twin is given the session
  of a system scope the cross-user store opened, and the door rolls back whatever was not
  committed: a dry run over every user leaves nothing, and neither does a block left by an
  exception. The harness twin does one user's work in that user's scope and is handed its way
  across users for the rest (a prefix wipe, a channel readout, the run wipe); it cannot name
  the system scope itself (`MemoryScopeBoundaryTest`).
- **An entity is named by its owner and its id.** Every scan returns the owner, and every read
  or write of one entity or one group takes it (five methods of the graph class gained an
  optional `user_id`, and so did the harness's two seeds; unused there). `dedupe_entities`
  passes it through all three passes, and its semantic pass pairs and groups by owner and id:
  two users holding the same ids are two groups, where an id alone would have joined them.
- **Neighbors are the owner's own**, exact when the owner's entities are few (`nearest_rows`).
  The graph asks the index for the nearest of every user and leaves the caller to drop the
  others, so a user with few entities can find its real neighbors crowded out.
- **A relationship is moved, or folded.** One row holds a relationship (its two ends, its kind
  and what it says), so one the survivor already has is folded into that row as the
  duplicate's is moved. Of the two, the more confident is kept whole: its confidence, the
  channel it was asserted in, what else it carries and when it was made; the survivor's own
  stays when the duplicate's is no stronger. What joined the two entities goes with the
  duplicate. The graph moves every one and collapses the doubles afterwards, to the same end
  (between two equally confident it keeps either).
- **The counts differ by the ownership edge.** On the graph the owner's `HAS_ENTITY` edge moves
  with the duplicate's relationships and makes one more double: one more relationship
  rewritten for each duplicate, one more set collapsed for each survivor. Owning is a column
  here. The contract runs the same merges on both stores and asserts the same numbers with
  that one term apart, a merge of three included, where a relationship that took one in then
  goes with a later duplicate and is counted by neither store. (A relationship of a duplicate
  with itself is the one other difference: the graph moves and counts it before deleting it.)
- **A promoted copy takes no part in dedupe.** On PostgreSQL a user's `_global` copy has its
  source's owner, name, type and vector, so every scan would pair the two: the cross-channel
  pass would fold the source into its copy, and the semantic pass the copy into its source,
  which the next promotion would make again. The scans, the count of entities without a vector
  and the neighbor search leave promoted copies out (`promoted_at` is set); what becomes of a
  copy stays with promotion. On the graph a copy has no owner and no vector, so no scan of one
  user's entities returns it there either. Whether a channel's entity *should* one day be
  folded into its promoted copy is a decision about promotion, and is open.
- **An Agent is never merged, and the store says so** (INV-3). The graph trusts its caller.
- **Groups and their members come in a fixed order** (ties by id); the graph leaves both to
  chance.
- **A seeded conversation has an owner**, the eval user. The graph seeds it with none.
- **An access reset is a return to the beginning**: a count of zero and `last_accessed` back at
  first sight, because the column is never empty here. The graph clears it.
- **A live fact is neither superseded nor forgotten** (item 12); the graph's readout tests only
  the first.
- **A prefix is matched as it is written** (`starts_with`, as the graph's `STARTS WITH`). In a
  `LIKE` pattern the underscores of `_eval_` would each match any character, and a wipe would
  reach channels that only look alike.
- **A conversation has one outcome**, two columns of its row, so seeding one again replaces it.
  The graph adds an `Outcome` node at every call.
- **The eval user is its rows.** The run wipe removes every row the eval user owns, tool
  statistics included, and every row in the run's channels, relationships asserted there
  included. The graph deletes the user node and the named tools, which belong to nobody, and
  leaves what the run promoted to `_global`, ownerless.

**Faults found in the graph class on the way, fixed there.** Both are in code the live store
runs.

- *The collapse after a merge dropped relationships that said something else.* It grouped a
  survivor's relationships by kind and other end. Every extracted relationship has the kind
  `RELATES_TO`, with what it says in `type`. So when a survivor and its duplicate were related
  to the same entity in two ways ("knows", "worked with"), `dedupe_entities --apply` kept one
  and deleted the other, and which one was chance. It groups by what the relationship says as
  well now, and of a true double it keeps the more confident, as the twin does.
- *A wipe by prefix took any prefix.* `wipe_channel_prefix("")` would have deleted every node
  that has a channel, `"_"` or `"_global"` every user's built-in channels, and `wipe_eval_run`
  begins with that wipe. Both commands pass a constant, so this never happened. Both methods now
  refuse, on both stores, a prefix that does not begin with `_eval` (`eval_prefix`), which is
  what every channel the eval commands make begins with.
- *`eval_recall` never cleaned the transcript or the audit log.* Its cleanup asked the audit log
  for a `channel` column the table does not have (it is `source_channel`), in one session with
  the transcript's delete and under an `except` that passes: the statement failed, the session
  rolled back, and nothing said so. It names the column now. Both eval commands also matched
  their prefix with `LIKE` there, where `eval_consolidation`'s `_eval_%` takes `eval_recall`'s
  `_evalr_…` rows as well; both use `starts_with` now. A live test seeds a row in each table
  beside a channel that only looks alike, for each command.

**The contract** gains eleven tests for the two doors (`CrossUserContract` is now 25 on both
stores, 20 more on the twin, one on the graph alone): the groups and who survives, the order
among equals, a merge end to end with its counts, which of two relationships stays, a
relationship that goes with a later duplicate, a promoted copy left out of every scan, neighbors
nearest first, a user's reset and wipe, the fact readout, the prefix wipe beside a channel that
only looks alike, and a seeded conversation from its tool call to a learned strategy and the
run's wipe. It is the first time the graph's merge runs against a database in a test: until now
it was tested against mocks, which is how the collapse above stood.

**Checked twice more.** A mutation pass over the two twins, the statements this slice changed in
the graph classes, the merge helper, the command and the two eval commands' cleanup (109
changes): all are caught. Then an independent review of the whole change, which found these,
all fixed here:

- *A promoted copy was a dedupe candidate on the twin.* It has its source's owner, name, type
  and vector there, so the cross-channel pass would have folded the source into its copy and
  the semantic pass the copy into its source (above).
- *A fold kept the stronger confidence and the survivor's everything else.* The graph keeps the
  stronger relationship whole, and now the twin does.
- *The count of collapsed sets included a relationship that was no longer there*: one that took
  a double in from the first of two duplicates and then joined the survivor to the second,
  with which it went.
- *The wipes' guard stopped only the empty prefix* (above).
- *Three clauses no test held*: which of two relationships stays on the graph, the scans when
  no user is given, and what a moved relationship carries besides its confidence. Checking the
  commands' own cleanup against a database is how `eval_recall`'s fault was found.

A second independent read, of the fixes alone, confirmed each of them and found one more clause
no test held: that a fold takes two relationships for one only when they are of the same kind.
It has a test now.

**Found by the reviews, or on the way to these fixes, and left, each where it belongs:**

- *`debug_attribution --user-id` wiped the user it was given.* The command seeds under a
  throwaway user and wipes that user when it is done. Given a real user's id and no `--keep`,
  the wipe at the end took that user's whole memory, as it did before this slice, in a command
  whose docstring called it non-destructive. *Done since (v0.21.320):* the command wipes only
  an id of the shape it mints (`debug-` and eight hex digits), so a kept run can still be
  named and wiped; any other id is seeded and read, never wiped, and the run says so. *Left:*
  whether it should refuse to run under such an id at all. The scenario stays in that user's
  memory, and consolidating it can supersede one of the user's own facts. *Also left:* the
  wipe is not a complete undo, on a minted user either. `wipe_user` removes what carries the
  user's id in the memory store, so each run leaves the user's own `User` node (which
  `list_user_ids` then lists), the scripted conversation's rows in `conversation_logs`, the
  run's audit rows, and its working memory until that expires. The command says so now. It is
  the same gap as the test residue below, and one change should close both: the harness wipe
  removes the user's own node, and the command removes its conversation from the transcript.
- *Two of a user's promoted copies whose names differ only in case stay two.* Promotion finds a
  copy by its exact name, so "Kyoto" in one channel and "KYOTO" in another each get one, and
  with copies out of dedupe nothing folds them. On the graph a scan of every user's entities
  does: its copies have no owner and group among themselves. It belongs with the decision
  about promotion above.
- *The eval commands' cleanup outside the memory store still passes over any error*, which is
  how the fault in `eval_recall`'s stood. It should say what failed.
- *The live integration tests left what they stored.* `MemoryLifecycleIntegrationTest` and
  `PostgresAuditLogTest` minted a user for each test and wiped nothing: six turns, their
  conversations and their rows in the transcript and the audit log stayed after every run. On
  a store used for a second run that was enough to fail a test of the graph. Its turn search
  asks the index for twice what it was asked for, across every user, and then keeps the
  owner's, so `EpisodicNeo4jContractTest` found one turn where two are the owner's. A store
  that is new for each run, as CI's is, does not show it, and the twin's search is the owner's
  own. *Done since:* both classes extend `LiveMemoryTestBase`, which removes the user a test
  minted from the graph, the transcript, the audit log and Redis when the test ends
  (`test_utils.forget_test_user`, with a test of its own), and two runs over one store pass.
  The helper takes only an id a test minted, and it wipes the graph by hand: once the twins
  are switched on (3f) it has to wipe through the store. *Still left after a run, by other
  live classes:* a `User` node with nothing attached for each user whose wipe removes only
  what carries the user's id (the user's own node does not; three classes remove it as
  well), their audit rows, and working-memory and retrieval-cache keys that expire by
  themselves. No search ranks any of it.
- *The contract asked the graph for what it does not promise.* The graph hands a
  conversation's tools back in the order it met them (3d-2, above), and a strategy is its task
  and that list, so two conversations that used the same tools are nearly always one strategy
  and now and then two. 3d-2's test asked both stores for one, and failed once in several runs
  here, on a store that had been restarted; twelve runs of the test alone then passed, and why
  the order differed that once was not traced. It asks both stores now that both successes
  are counted, and the twin alone that they are one strategy's. The graph is left as it is.
- *The wipes' stem lets `_eval` alone through*, and with it any channel whose name begins that
  way. The commands pass `_eval_` and `_evalr_`. Whether a channel a user names may begin with
  an underscore at all is the rule that would close it, and it is not this slice's to make.
- *Not checked:* `dedupe_entities` over every user at once on a store that holds many, two
  dedupe runs at the same time, the index path of the neighbor search (the contract's rows are
  few, so the exact ranking runs), and the eval commands end to end, which need a model.

### What Slice 3 inherits

Things the twins should do on purpose, not reproduce from the graph. Each is a decision to
confirm when its class is built.

1. **Every row has an owner.** The graph has rows without one: `_global` entities and facts
   minted by promotion (no `user_id`, no vector), and strategies minted by pattern detection (no
   `user_id`, no channel). The tables refuse them. The twin gives a promoted copy its source's
   owner, and a detected strategy the owner of the conversation it was detected in.
   **Done in 3d-2.**
2. **The turn write becomes log-first** (Memory-Roadmap §1.1). Transcript row and projection in
   one transaction, the transcript first; a turn that cannot be embedded is still written and
   projected later. For a rebuild to keep ids stable the transcript needs to carry `turn_id` and
   `user_id` (§1.1, step 0), which is an additive revision of its own; the fallback in
   `views.py` then has nothing left to do.
3. **Tool invocations are recorded for a conversation's first turn too.** The graph matches the
   conversation and silently records nothing when it does not exist yet, which is every tool
   call of a first turn. The twin creates the conversation row first. **Done in 3c.**
4. **Tool statistics are per user.** `record_invocation` needs the user it is recording for.
   **Done in 3c.**
5. **Neighbourhood expansion says what it follows.** The graph's `(e)-[*1..3]-(related:Entity)`
   follows any relationship through any node, the user node included, so at depth 2 every entity
   a user has is "related" to every other. **Decided in 3b:** the twin follows relationships
   between entities. Co-mention through facts is one more branch of the same query, to add only
   if Slice 4 shows recall needs it.
6. **`embedder` is written with every vector.**
7. **pgvector 0.8 or later**, for iterative index scans. The bundled image has it; the twin
   should say so clearly at startup if a database does not.
8. **The cross-user maintenance methods get live tests** gated on a sterile store (the Slice 1
   gap), now that `system_scope()` gives them one way in. **Done in 3d-2** (`CrossUserContract`).
9. **Relationships are written the way the semantic twin reads them** (3d). An extracted
   relationship is `rel = 'RELATES_TO'` with its meaning in `predicate` and its confidence in the
   `confidence` column; the twin names a relationship by its label where it has one.
   **Done in 3d-1.**
10. **Tables whose rows are updated in place get room for it** (3c). The procedural tables keep
    counters as facts and entities do (`success_count`, `strength`, `last_used`). Measure, then
    give them the fill factor of `0011` and write the counters the way `stamp_access` does.
    **Measured in 3c, and not needed:** one row per background job, about 10 ms.
11. **A promoted copy keeps its source's `source_turn_id`** (3d), so a lead can be drawn from it
    as from any recalled fact. **Done in 3d-2.**
12. **A forgotten fact stays forgotten** (3d, 3e). `forgotten_at` is the state (`0012`), and the
    twin's searches leave such a fact out. The sweep's duplicate check must still find it, so the
    same claim extracted again is not stored afresh; decay and promotion pass it by; and an export
    carries the time, so an import does not bring the fact back to life. **The sweep's part is
    done in 3d-1, decay and promotion in 3d-2. The graph's import restores the time since 3e-1**
    (it had dropped it, so a forgotten fact came back with its low salience and no record of
    why); the twin's import is 3e-2's. The time is written as the file has it, like
    `superseded_at`: a merge import of a file made *before* the fact was forgotten restores the
    fact (raised with the user 2026-12-22).
13. **An import writes rows as they were exported** (3e). Loading a copy of a real graph into
    the twins through their public write methods (2026-12-22) showed what those methods and the
    v2 envelope leave behind, none of which mattered while export and import were one store.
    The public writes fold an entity type outside the `entity_types` setting into `Entity`,
    mint a procedure's id, and take none of the history columns (access counts, first seen,
    created, superseded and forgotten times, the sweep's marks), so the import twin needs
    statements of its own, as the graph's import has. The envelope carries a fact's entities
    and a goal's parent, but no relationship between entities and no mention of an entity in a
    turn; and it starts from the user, so a promoted `_global` fact that nobody owns on the
    graph is not in it. **Decided 2026-12-22, done in 3e-1:** the envelope gains both and
    becomes version 3, on the graph's export too, and an import writes each row as exported, so
    an entity type the setting does not list is kept. **Done in 3e-2:** the twin's own import
    statements, and a promoted copy, which has an owner on the twin and so travels like any
    other row. **Carried by neither version, on either store** (noted, not decided): tool usage
    statistics; which conversation a fact was drawn from (its turn survives as
    `source_turn_id`); and a link that travels as one record's helper key (a fact's entities,
    a strategy's and a procedure's conversations) when only the *other* end's channel is
    extracted, since the record that carries the key is not in that artifact.
14. **What the review of 3e-1 noted and left** (2026-12-22). The graph's sweep can relate two
    users' entities, and that edge goes with either end while being in nobody's export or count
    (ADR-14); the PostgreSQL store cannot hold one. And Extract does not compare what it wiped
    with what it verified, so an edge written from outside the frozen channels onto one of
    their records, between the verify and the wipe, would go without being in the artifact
    (not shown to happen; the receipt has both counts, and comparing them would say so).
15. **What the portability twin does differently, and why** (3e-2, 2026-12-22). Each is a
    place where repeating the graph would have repeated a loss.
    - *A row is written as the file has it.* The graph's import sets a fixed list of properties
      and drops the rest: a goal's completion and result, a conversation's flags and outcome,
      what a record was promoted from. The twin has a rule for every column of every table.
      What a file leaves out keeps the row's own times and marks, and clears what the file
      decides (superseded, forgotten, flagged, promoted).
    - *An id is the user's own.* A row's key is its user and its id together, so an import
      writes every row in the importing user's scope, whatever id the file gives it.
    - *Nothing is created to carry a link.* The graph mints a stub conversation or entity for a
      link whose other end is not in the file. The twin writes a link only between two of the
      user's rows, and makes a conversation only for a turn, which cannot be stored without one.
    - *A tool call is one row.* The graph keeps the call thin and its input and output in the
      audit table; the twin's row has all of it. A file made on the graph is paired on the way
      in, call by call in order of time, and an audit row with no partner is a call too.
    - *A wipe takes what the count counted.* The graph's wipe deletes a conversation with
      every turn in it, whatever channel a turn is in. On the twin a turn and a tool call go
      by their own channel, and a conversation that still holds another channel's is handed to
      that channel, so Extract's count and its wipe are of the same rows by construction.
    - *A place in a conversation holds one turn, and the place is the transcript's.* The graph
      has conversations with two turns at one position (open question 6). The next turn of a
      conversation is numbered from the transcript and stored over what holds its place, so
      an import moves no turn: of two in one place it keeps the one the file's transcript
      holds there, else the later, and the log says how many were left out (the file keeps
      both). An import is refused whole when the store already holds a different turn at a
      place the file names, or one of the file's turns at another place, since a turn would
      otherwise be lost or moved. **Ruled 2026-12-22:** the fold stands, and the store keeps
      no copy of the turn it leaves out. What an import carries is the memory of the
      experimental era, and a turn held outside the transcript's range would be a second kind
      of turn that every reader of a conversation, the export and the search would have to
      know about.
    - *Known limits.* A file made on PostgreSQL and imported on the graph keeps a tool call's
      outcome and latency only: the graph's import fills the audit table from
      `pg_tool_invocations`, which such a file leaves empty. The export reads each row's
      vector and the envelope then drops it; not reading it is a saving left for Slice 4's
      measurements. The audit table's rows of the graph era are no part of this store's
      memory, so Extract on PostgreSQL neither exports nor wipes them: the cut (3f) must
      empty that table or drop it. A later file of a conversation that folds differently (the
      store holds the turn the later file leaves out) is refused in merge mode, and replace
      mode takes it (kept so, 2026-12-22). A graph-made call takes the nearest audit row of its
      conversation and tool with the same outcome and latency, within a minute: two calls of
      one fast tool made at once with the same latency can take each other's input, and an
      audit row with no partner keeps the audit table's turn index, which is 0 where the
      graph had none.
    **Left as found, on both stores** (the first was lifted after the cut, open question 7):
    Extract refuses a channel one of whose conversations
    also holds rows of another channel (the file's transcript rows are read by conversation,
    the live count by each row's channel, so the two disagree and nothing is wiped). It is
    safe, and it is what keeps the graph's wipe from taking the other channel's turns, so it
    is corrected with the wipe or not at all (open question 7). And a fact's conversation is
    restored from `conversation_ids`, which only a file made on the twin has: a file made on
    the graph still gives a fact its turn (`source_turn_id`) and no conversation.

### Provider notes

Checked 2026-11-11; prices are list, on demand, and will drift.

- **Neon** — supported-extensions page (updated 2026-11-04): pgvector 0.8.x, `pg_trgm`, pgrouting;
  **no `age` row**. Unlisted extensions are private builds requested through support, with no
  guarantee.
- **Snowflake Postgres** — lists Apache AGE and pgvector. From the credit consumption table dated
  2026-11-06 (AWS US East, Standard edition, $2.00 per credit): `BURST_XS` 0.0068 credits/hour ≈
  **$9.93/month** always-on, `BURST_S` ≈ $19.86, `BURST_M` ≈ $39.71, `STANDARD_M` ≈ $51.98; high
  availability doubles it; Enterprise edition is 1.5×. A suspended instance uses no compute credits
  (per-second billing, one-minute minimum on resume). Storage $117.76/TB-month (≈ $0.12/GB). The
  compute table is footnoted as Preview. **Unknown:** whether instances suspend and resume
  automatically — that decides the cost of a dormant tenant.

### Confidence

High on the direction and on the slice order. Lower on two things: the Slice 3 estimate (the
consolidation job is the largest and least uniform consumer), and parity for filtered vector search
and the one keyword query, which only Slice 4 can settle. If Slice 4 shows a gap that tuning does
not close, the fallback is to stop before the cut with Neo4j still in place and nothing lost.

### Parked

- **Apache AGE** — see D2. Revisit only if a feature needs real multi-hop traversal that SQL
  expresses badly.
- **Kuzu** — archived upstream.
- **PPR / Leiden** — blocked on extraction density, independent of where the graph is stored.

### Open questions

Each names the slice that has to settle it.

1. ~~**Turns** (before Slice 2). `Turn` nodes (with embeddings and consolidation flags) duplicate
   much of `conversation_logs`. One table or two?~~ **Settled 2026-11-28: two**, the transcript
   and a projection keyed to it ([the schema](#slice-2--the-schema)).
2. ~~**Parity tolerance** (Slice 4). What difference in recall@k counts as "the same"? Propose: within
   the run-to-run noise of the current backend, measured first.~~ **Settled 2026-12-22:** the twin is
   no worse than the graph on recall@k and MRR beyond the graph's own run-to-run noise, which is
   measured first, and p95 latency is no worse. A miss is tuned or explained before the cut.
3. ~~**Deprecation window** (Slice 6). How many releases does the Neo4j backend stay
   selectable?~~ **Withdrawn 2026-11-28 (ADR-22): none.** Neo4j goes at the cut.
4. **Managed target** (with phase-19 §19.4). Per-tenant instances that suspend, or one shared
   instance with RLS? The schema supports both; the pricing differs by an order of magnitude.
5. **The login role** (before the shared stack, phase-19 §19.4). The bundled stack connects as
   the database superuser, which is why memory queries drop to `agentx_memory`. A shared
   deployment should connect as a role that is not a superuser, so that a query that forgets its
   scope sees nothing rather than everything; the migrations and the tests already run that way.
6. **Transcript rows a delegation overwrote** (before Slice 5). Until v0.21.319 a delegation's
   result was stored at a position counted from its executor, not from the conversation, so it
   replaced the text of the transcript row already there: the conversation's opening turns
   (`Development-Notes.md`, Agent Teams). The transcript is not reset at the cut, so those rows
   stay as they are. The graph still holds what was replaced, because it creates a `Turn` for
   every store and rewrites none: the original turn and the result sit at one position of one
   conversation. A one-off repair can put the original text back and give the result a position
   of its own, but only while the graph exists. Repair before the cut, or accept the loss?
   **Settled 2026-12-22: accept, and keep the graph's data.** Nothing is repaired now. The cut takes
   Neo4j out of the stack and leaves the graph's data folder where it is, so a repair from that
   folder stays possible; the self-hosting guide says the folder is kept.
7. **Conversations that hold more than one channel** (before 3f). A conversation begun in one
   channel and continued in a project has turns in both. Extract refuses such a channel today
   (note 15). On PostgreSQL the wipe is exact, so the refusal could be lifted there by reading
   the transcript by each row's channel as well; on the graph it cannot without changing the
   wipe. Lift it on PostgreSQL, or leave Extract refusing until the cut?
   **Settled 2026-12-22: after the cut.** Extract keeps refusing until PostgreSQL is the only
   store and the refusal is lifted then, so there is one behaviour to build and to test.
   **Done 2026-12-24** (v0.21.341, "After the cut — Extract by each row's channel").
