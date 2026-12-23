
# AgentX Development To-do

**Project**: AgentX - AI Agent Platform
**Status**: Prototype
**Last Updated**: 2026-07-27

**NOTE**: UI must be highly responsive between PC and mobile devices.

**Versioning**: `versions.yaml` is the single source of truth (run `task versions:sync` after
editing it; it stops, and puts `uv.lock` back, if your uv is older than the one that wrote the lock,
since an older uv rewrites it in an older format). Completed work is tagged inline with the version it shipped in, e.g. `[v0.20.1]`.
Bump the version when a unit of work completes — patch for additive/back-compat features, and
bump `protocol_version` only on breaking API changes. Current: **0.21.338** (protocol 1).
Two pull requests written in parallel claim the same number, and the later one takes the next:
`task versions:resolve` settles it when the merge conflicts, and CI's version check
(`scripts/check_pr_version.py`) catches it when git merges the two silently.

> For completed phases and project history, see [roadmap.md](docs-site/src/content/docs/roadmap.md)

> **This file is an index.** The detail lives under [`todo/`](todo/) — one file per active phase
> and per backlog theme (see the map below). The **memory-system** backlog files pair with
> [`Memory-Roadmap.md`](Memory-Roadmap.md), the hardening/experimental roadmap reconciled against
> these items. Per `CLAUDE.md`, update the relevant `todo/` file (and version + release notes)
> alongside the work.

---

## Progress Tracker

| Phase | Status | Completion |
|-------|--------|------------|
| Phases 1-11, 13, 14, 17 | **Complete** | See [roadmap.md](docs-site/src/content/docs/roadmap.md) |
| Phase 12: Documentation | Partial | ~60% |
| Phase 15: Plan Execution | **Core Complete** | Core shipped; parallelism/resumption deferred |
| Phase 16: Multi-Agent Conversations | **In Progress** | ~90% (16.0–16.6 shipped; **16.7 Ambassador v2 shipped** incl. the stability/invariants close-out; **Ambassador v3 shipped `[v0.21.233–236]`** — belt + Deck/Memory desktop tabs + close-out/polish; **Agentic Organizations Slices 1+2 shipped `[v0.21.240]`** — org data model + chain of command, see [agentic-organizations.md](todo/backlog/agentic-organizations.md); **org-aware agent picker + Roster surface shipped `[v0.21.249]`**; **Organization surface shipped `[v0.21.280]`** (org Slice 4a); open: org Slices 3, 4b, 5 (threads, chart editing, live activity); capability modelling) |
| Phase 18: UX + Memory Tuning | **In Progress** | ~98% (18.9 done; eval procedural cases + run persistence done; memory import/export shipped `[v0.21.22]` → eval snapshot/restore now unblocked) |
| Phase 19: Cloud Operation | **Planned** | Scaling assessment done (2026-07-04); slices 19.1–19.5 queued — see [phase-19-cloud-operation.md](todo/phases/phase-19-cloud-operation.md) |

---

## Document Map

### Phases — [`todo/phases/`](todo/phases/)

| File | Contents |
|------|----------|
| [completed.md](todo/phases/completed.md) | Archived/complete phase stubs — **11** (deferred items), **12** (docs), **13** (UX overhaul), **14** (context gating), **17** (server management) |
| [phase-15-plan-execution.md](todo/phases/phase-15-plan-execution.md) | Plan Execution — core complete; deferred follow-ups (parallel subtasks, Alloy resume, mid-tool cancel) |
| [phase-16-multi-agent.md](todo/phases/phase-16-multi-agent.md) | Multi-Agent + Ambassador — 16.x deferred, 16.6 foundation, **16.7 Ambassador v2** (the live planning) |
| [phase-18-ux-memory.md](todo/phases/phase-18-ux-memory.md) | UX Improvements & Memory Tuning — prompt stack, ambassador-as-kind, profile control-center |
| [phase-19-cloud-operation.md](todo/phases/phase-19-cloud-operation.md) | Cloud Operation ("cloud mainframe") — deployment shapes, memory-bundle ingest, Neo4j strategy, cost model |

### Backlog — [`todo/backlog/`](todo/backlog/)

| File | Contents |
|------|----------|
| [foundation.md](todo/backlog/foundation.md) | The real next-session priority order |
| [v2-scope.md](todo/backlog/v2-scope.md) | ⭐ V2 scope — core, adopt, freeze, cut: what the platform keeps building and what it hands to a standard (direction set 2026-12-22) |
| [cognitive-os.md](todo/backlog/cognitive-os.md) | Cognitive OS — the north-star map (abstractive; pillars cross-reference the concrete tracks) |
| [workspaces.md](todo/backlog/workspaces.md) | ⭐ File Workspaces & Document RAG |
| [memory-recall.md](todo/backlog/memory-recall.md) | ⭐ Active Memory Recall (3 tiers) · pairs with `Memory-Roadmap.md` |
| [memory-store-consolidation.md](todo/backlog/memory-store-consolidation.md) | ⭐ Memory store consolidation — Neo4j → PostgreSQL (**ratified 2026-11-12**, ADR-21; a hard cut since 2026-11-28, ADR-22; Slices 0–2 shipped, every memory class with its PostgreSQL twin, the export envelope at version 3, the log-first turn write next) |
| [procedural.md](todo/backlog/procedural.md) | ⭐ Procedural Memory (encode → replay → activate) · pairs with `Memory-Roadmap.md` |
| [agentic-organizations.md](todo/backlog/agentic-organizations.md) | ⭐ Agentic Organizations — org manager canvas, chain of command, durable delegation threads |
| [retrieval-extraction.md](todo/backlog/retrieval-extraction.md) | Retrieval Quality · MCP Tools · Extraction Improvements · pairs with `Memory-Roadmap.md` |
| [conversation-context.md](todo/backlog/conversation-context.md) | Conversation Context & Checkpoints · Memory Area UX |
| [chat-ux.md](todo/backlog/chat-ux.md) | Chat UX & Tool-Call Rendering · Backend Observability · Live Steering · Streaming Stability |
| [interface-calm.md](todo/backlog/interface-calm.md) | A calmer interface — the audit of 2026-12-21 (what overwhelms, ranked), the rule (emphasis is for state), what is done and what is next |
| [deployment-manager.md](todo/backlog/deployment-manager.md) | ⭐ Deployment Manager v2 — self-contained gap-closure plan (spec editing, gateway-enable GUI, resumable jobs, Windows mount) |
| [engineering-hardening.md](todo/backlog/engineering-hardening.md) | Grounded tech-debt / consistency items |
| [misc.md](todo/backlog/misc.md) | Uncategorized backlog (defaults, scheduler, sharing, themes, packaging…) |
| [genome-advisor.md](todo/backlog/genome-advisor.md) | Agent Genome & Settings Advisor — the meta-layer |
| [cores.md](todo/backlog/cores.md) | ⭐ Cores — portable, extractable artifacts (Memory/Agent/Skill/Project cores → Constructs; the Extract op) |
| [open-platform.md](todo/backlog/open-platform.md) | De-walling the garden — outward contract, MCP server, egress (portability moved to `cores.md`) |
| [exhibits.md](todo/backlog/exhibits.md) | Rich agent-authored content (declarative protocol) |
| [multimodal.md](todo/backlog/multimodal.md) | Multi-modal fluency — media delegation routing, video input/streaming, speech namespace |
| [research.md](todo/backlog/research.md) | Research Mode follow-ups (form intake, delegated deep-research, Brave backends, spend ceiling) |
| [web-search-delegation.md](todo/backlog/web-search-delegation.md) | Web Search & Delegation |
| [logging.md](todo/backlog/logging.md) | Logging & Observability Overhaul (`logging_kit`) |
| [docs-site.md](todo/backlog/docs-site.md) | Docs site for newcomers — audit + slices (Get Started, concepts, first session, troubleshooting; service-facing pages wait on founder decisions) |

### Other

| File | Contents |
|------|----------|
| [known-future-issues.md](todo/known-future-issues.md) | Architectural concerns at scale + current Blockers |

### Research — [`todo/research/`](todo/research/)

Archived external research runs, **code-verified** (corrections in each file's header) and folded
into `Memory-Roadmap.md` + the backlog files above — the roadmap/backlog own the work items; these
hold the literature and citations.

| File | Contents |
|------|----------|
| [2026-07-extraction-research.md](todo/research/2026-07-extraction-research.md) | SOTA survey — memory extraction (write path); feeds Memory-Roadmap §2.10 |
| [2026-07-memory-recall-research.md](todo/research/2026-07-memory-recall-research.md) | SOTA survey — recall accuracy + stable long-term growth (read path); feeds §2.11 + enrichments |
| [2026-10-torch-free-inference-research.md](todo/research/2026-10-torch-free-inference-research.md) | Torch-free CPU inference — runtimes, int8 quality, image size; feeds phase-19 §19.2.6 (its translation half is moot: the kit was removed 2026-12-22) |
| [Archive/2026-07-conversation-context-research.md](todo/research/Archive/2026-07-conversation-context-research.md) | Prior-art benchmark — conversation memory & context management; drove the conversation-state/digest slices + the v0.21.203 compaction unification |
| [Archive/2026-07-extraction-research-raw.md](todo/research/Archive/2026-07-extraction-research-raw.md) | Raw deep-research report behind the extraction survey (unedited source) |
| [Archive/2026-07-memory-recall-research-raw.md](todo/research/Archive/2026-07-memory-recall-research-raw.md) | Raw deep-research report behind the recall survey (unedited source) |

> **Companion roadmap:** [`Memory-Roadmap.md`](Memory-Roadmap.md) — the memory-system hardening &
> experimental roadmap, reconciled against the ⭐ backlog tracks above.

---

> *Backlog items are things to consider after the prototype is complete.*
