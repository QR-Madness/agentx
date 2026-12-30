# Active Memory Recall

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)
> Companion: [Memory-Roadmap.md](../../Memory-Roadmap.md) — the memory-system improvement roadmap.

---

### ⭐ PPR spike — §3.6 Personalized PageRank, run out-of-store `[SPIKE]`

> Companion roadmap entry: [Memory-Roadmap.md](../../Memory-Roadmap.md) §3.6.
> It was also to decide where memory is stored. That is settled: PostgreSQL is the only memory store
> (ADR-21; [memory-store-consolidation.md](memory-store-consolidation.md)).

**The shape.** §3.6 has to be built regardless — multi-hop is the weakest category in the golden set
and PPR is its identified fix. Build it **out-of-store**: read the subgraph from `memory_edges`, rank
in Python, return facts. The ranking then depends on no database feature.

#### Step 0 — RESULT: **GATE FAILS — spike stopped** `[measured 2026-09-20]`

Profiled the live dev graph (12 channels, 239 entities, 256 facts):

| Metric | Value |
|---|---|
| Entities | 239 |
| `ABOUT` (Fact→Entity) | 354 |
| **`RELATES_TO` (Entity→Entity)** | **113** — the edges PPR needs |
| **Median entity degree** | **1** (gate required ≥ 2) |
| Mean degree | 0.94 |
| **Isolated entities (degree 0)** | **111 — 46%** |
| Max degree | 3 in every channel except `_global` (15) |

One channel (`_self_bright-grand-fern`) has **100%** isolated entities. There is almost no path
longer than one hop anywhere in the graph, so **PPR has nothing to propagate over**. Do not build
§3.6 against this graph — any arm would score at noise for data reasons, not ranking reasons.

**This reclassifies the problem.** Multi-hop MRR is weak because the entity graph is barely
connected — an **extraction/density** problem, not a *ranking* problem and **not a storage problem**.
No graph database and no retrieval technique fixes a graph that has no edges.

**Root cause: narrowed, not established.** The pipeline is intact end-to-end — the extraction prompt
requests `relationships`, and `consolidation/jobs.py::_batch_store_relationships` MERGEs them. But
that function **drops** any relationship whose endpoints fail to resolve, at `debug` level, into
`metrics.relationships_dropped`. Endpoint resolution runs through semantic entity linking with
`entity_linking_auto_threshold = 0.90`; a likeness below that never links.

Tested the obvious hypothesis — that strict linking fragments entities so endpoints miss — and it is
**real but insufficient**: only ~14 near-duplicate pairs across 239 entities (~6%), several of which
are correctly separate (`'Section 1.1'` vs `'Section 1.2'` scores 0.91 on string similarity but are
different things). That cannot explain 46% isolation. *Caveat: this probe used string similarity as a
proxy; the linker uses embeddings, so true fragmentation may be lower still.*

Three candidates remain, and they are distinguishable by one measurement:
1. the extractor proposes few relationships at all (**yield**),
2. proposed relationships die at endpoint resolution (**drop rate**),
3. the corpus genuinely has few entity-entity relations.

**Blocking instrumentation gap:** `relationships_dropped` is computed in `ConsolidationMetrics` and
asserted in `tests_memory.py`, but **surfaced in no endpoint, log line above debug, or dashboard**.
There is no *proposed* counter to divide it by. Until both exist, cause (1) and (2) are
indistinguishable.

- **Next action — small and concrete:** surface `relationships_proposed` / `relationships_dropped`
  (consolidation metrics → `/metrics`), run a consolidation pass on a populated channel, read the
  ratio. A high drop rate ⇒ lower `entity_linking_auto_threshold` / improve resolution. A low drop rate with few
  proposals ⇒ the extraction prompt is the lever (§2.10).
- **Consequence:** PPR waits behind **graph density**. The storage decision did not wait for it: it
  was taken on tenancy, search and operations (ADR-21).

<details>
<summary>Original Step 0 plan (kept for provenance)</summary>

#### Step 0 — profile the entity graph first (≈½ day; may end the spike)

PPR propagates over `(:Entity)-[:RELATES_TO]->(:Entity)`; `ABOUT` only links `Fact → Entity`. If
consolidation is producing few `RELATES_TO` edges the graph is effectively bipartite, **no**
technique can do multi-hop, and the weak score is an *extraction* problem rather than a *ranking*
one. Measure on a real channel **and** on the eval corpus: entity count, `RELATES_TO` count, degree
distribution, share of entities at degree 0.

- **Gate:** median entity degree < 2 ⇒ stop. Fix extraction (Memory-Roadmap §2.10) before ranking.

</details>

#### Steps 1–4 — **BLOCKED** on Step 0's density fix. Retained below; re-run Step 0 before resuming.

#### Step 1 — re-baseline before comparing anything (≈½ day)

The recorded **multi-hop MRR 0.29** is the W1 run of 2026-07-05, taken *before* §2.11 stage 1 shipped
`recall_candidate_pool=50` `[v0.21.155]`. Arms were explicitly "within noise of each other at today's
`top_k*2`(=20) pool" — that confound is now fixed, so the old number is not a valid comparison point.
Re-run `manage.py eval_recall` on the current build first.

#### Step 2 — implement PPR out-of-store (≈2–3 days)

- New `RecallLayer` technique beside `_entity_centric_retrieval` (`memory/recall.py`).
- Materialize the channel's entity subgraph into `scipy`/`networkx`; seed on query-matched entities;
  rank facts by stationary probability over `ABOUT`/`RELATES_TO`/`SUPERSEDES`. Surface the **bridge
  facts** between the query's entities — what Tier-3 `deep_recall` hops on.
- Cache the materialized graph per channel on a **membership hash**, the same invalidation trick §3.7
  uses for `CommunitySummary` re-summarization. Materialization cost is the real risk: pulling the
  subgraph per query will dominate p95 if uncached.
- Gate behind `recall.ppr_enabled` — declared in `settings_registry` + `settings_help.yaml`, then
  `task docs:gen:settings` (ADR-17; undeclared settings are read-only by design).

#### Step 3 — measure it as an eval arm (≈1 day)

Add a `ppr` arm to `eval_recall` alongside the existing arms. Score multi-hop MRR + recall@k against
the Step 1 re-baseline, and **report p95 separately** — a quality win paid for with a latency
regression is not a win.

#### Step 4 — the decision (no code)

- **PPR lifts multi-hop at acceptable p95** ⇒ ship it behind its setting, and take Leiden community
  detection (§3.7), which is *also* an out-of-store algorithm on a ~10⁴-node graph, the same way.
- **Materialization dominates, or quality does not move** ⇒ keep the bounded traversal, and record
  *why* in [Decisions.md](../../Decisions.md) so the question stops being re-asked.

### ⭐ Active Memory Recall — close the query-formulation gap

> The real gap isn't *retrieval*, it's **query formulation**. Recall is `recall(query=message)` —
> the literal user turn is the query. But "should we go after this idea?" has near-zero overlap with
> the facts that matter (our goals, prior decisions, constraints, what we're mid-build on). A human
> partner first asks *themselves* "what are we trying to accomplish? what are we working on?" — an
> **implicit question** the LLM has to synthesize. HyDE only half-helps (it hypothesizes an *answer*;
> here there's no answer yet, only the implicit questions). Build recall in **three tiers** — the model
> needs memory in-context *before* it generates, so this can't be streamed in after the fact. Ties
> foundation #3 (stable memory core) + the Retrieval Quality items below.

- [x] **Tier 2, first part: a follow-up is restated** — when the message alone finds nothing
      convincing, one fast-model call restates it with the last turns and memory's own names, and
      each question is searched and ranked for itself (`memory/formulate.py`,
      `RecallLayer._ask_again`, settings `recall_formulate_*`, arm `formulate` of `eval_recall`
      with the corpus's `conversational` and `context_switch` cases).
- [ ] **Tier 2, what is left** — (1) **anchor on `get_active_goals()` and the conversation
      state's digest**: the restating model reads the last four turns and nothing else; (2) search
      the questions **at the same time**: they run one after the other, which on a loaded machine
      took about a second beside the model's own; (3) an **evaluation category for small talk**
      that checks the model stays quiet (`NONE`): a call for every "thanks" costs waiting time,
      and today only a unit test and a hand probe cover it; (4) **show the restated question** in
      the chat's memory row; (5) a restated question still ranks by its words, so it finds
      "Amara teaches…" only because the model was given the name: ranking by an entity's
      description would lift `multi_hop` as well (right fact first for half of them today);
      (6) **how often it asks**: the first search of most follow-ups is unconvincing, so a chosen
      fast model is called on most follow-up turns (0.5 to 1 s before the answer starts). Worth
      measuring on real chats whether a cheaper sign than the cross-encoder's score (a pronoun, a
      message of a few words) could decide; (7) **weaker models**: Nemotron Lightning passed the
      2 s limit on a third of its calls and wrote statements where questions were asked for, and
      a model that cannot switch its reasoning off (`gpt-5-nano`) refuses the call, so nothing
      changes with it: a firmer prompt, and a retry without the no-reasoning flag; (8) the 16
      cases vary by about 0.05 MRR between runs: more cases before any tuning of the threshold,
      among them cases held back from the prompt's wording, cases where nothing should be found,
      and conversations whose own turns are stored (the evaluation stores none, so only a unit
      test shows that an earlier turn must not count as something found); (9) the time limit
      covers the model call only where the provider awaits its network, and the searches after
      it have no limit: one deadline for the whole step, and the questions searched at once;
      (10) the pause after three failures is kept per model for the whole process: calls that
      were under way when it began still count afterwards, a repaired key does not lift it, and
      an evaluation of a weak model depends on the order of its cases.
      *Research levers to fold into the rewrite step* ([recall survey](../research/2026-07-memory-recall-research.md)):
      **time-aware query expansion** for temporal asks (parse a time range, restrict scope — +7–11%
      on temporal reasoning in LongMemEval), **session/round-level decomposition** granularity for
      episodic indexing, and **chain-of-note reading** (extract per-retrieved-memory supporting
      evidence before answering).
- [ ] **From the stress probe of 2026-12-30** (a throwaway store; what it repaired is in
      Development-Notes, "A long message, and a search that fails") — still open: (1) the
      consolidation skips a claim that is empty, and stores one that is only spaces
      (`jobs.py`, "Validate required fields": strip before the check); `learn_fact` itself
      checks nothing and is reached only through the consolidation; (2) a claim of 60,000
      characters passes the embedder's time limit: cap what extraction may store as one claim;
      (3) 800 facts took 173 s to store one at a time (4.6 a second): an import embeds in
      batches, `learn_fact` does not; (4) with 16 callers at once the slowest recalls took
      about 6 s on a 16-core machine: one embedder queue serves them all; (5) the probe is a
      script outside the repository: worth a `manage.py` command beside `eval_recall` if it is
      to run again.
- [x] **Fast recall model knob** — shipped as `recall_formulate_model`, which follows the Fast
      Utility role (nothing is asked again when no model is chosen). The original note:
      add `recall.expansion_model` (rewrite/step-back/expansion) defaulting
      to a fast tier (local `nemotron-nano` like `combined_extraction_model`, or a Haiku/Flash-class
      cloud model). The expensive chat model never touches recall; sub-queries parallelize.
- [ ] **Tier 1 — passive working-set watchdog (always-on, state-driven)** — a debounced background
      updater keeps a compact "here's our head right now" digest fresh as turns accumulate (goals +
      recent decisions + salient entities + open questions); piggyback the rolling-summary update that
      already fires. Injected as the **stable core** every turn (foundation #3); recall is the
      *supplement*. This is the "thinking in their own head" — maintenance, not search. Supersedes the
      **Working Memory Scratchpad** item below.
- [ ] **Tier 3 — agentic deep recall (on-demand, observable)** — an LLM-callable `deep_recall("what do
      we know bearing on this?")` that runs a **multi-hop compounding** loop (retrieve → read → the gaps
      become the next query → retrieve again; FLARE/IRCoT/self-RAG family), synthesizing a working
      brief. It "blocks" the turn only when the model *chooses* to think harder — the human behavior —
      and **streams its steps over the `status`/`delegation_*` SSE infra** so the user sees it think.
      **Implement as an Agent Alloy specialist** (a delegated "Memory" agent) to reuse delegation
      streaming + depth limits wholesale — which dissolves the "SSE vs blocking agent" question: it's a
      delegated agent that streams. (Decision to pin: Alloy specialist vs standalone internal tool.)
- [ ] **Compounding extraction — keep it ephemeral** — during multi-hop recall, synthesize a
      retrieval-time brief but **don't write durable facts inline** (pollution risk); instead *queue*
      interesting discoveries for the existing 15-min consolidation, which owns durable writes.

- [ ] **Taking a learned rule back from a chat.** "Forget that I prefer answers in French" forgets the fact.
      A procedure that was learned from it stays in every prompt, and the Memory drawer can't retire one
      either. `forget` could list the key procedures beside the facts; a rule that was taken back must then
      not be distilled again from what was said before.
- [ ] **Learning at once what the user asks to keep.** The mark is made by the next learning pass. A pass over
      this one conversation (`consolidate_episodic_to_semantic(only_conversation_id=…)`) right after the turn
      would make it seconds.
- [ ] **Making a key fact an ordinary one again.** The Memory page marks key facts with a star and can make
      one, not undo it. The endpoint takes `{to: 0.5}` for one fact, but its copies outside projects stay marked,
      and each chat reads the strongest of them. It has to lower them all, as `_FORGET` finds them.
- [ ] **Small gaps around a forgetting.** From messages before it, nobody whom the forgotten sentence names gets a
      description, also when only a detail was forgotten (`_stands_in`). A description that is added to a known
      person or thing keeps the vector of the name alone, so "forget who my sister is" may not find it among many
      others. What an agent says by itself about another value of the same thing is never promoted
      (`_OUT_OF_USE_SINCE`). And what a project knows and an ordinary chat has forgotten stays in the project, but
      "Delete & rebuild" does not learn it again there.
