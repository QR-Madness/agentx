# Engineering Hardening

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)

---

### Engineering Hardening (observed while in the code, Slices 5–6)

> Grounded tech-debt / consistency items noticed during the model-fallback + context work.

- [x] **Dependency CVE triage + bump** — **done (2026-10-24, v0.21.274).** 21 API packages
      bumped within their majors (django 5.2.18, pyjwt 2.15.1, mcp 1.30, cryptography 50, …), torch
      2.9.1 → 2.11.0 (its `weights_only` bypass sat on the bge-m3 `.bin` load path), manager deps
      audited for the first time, and the client's in-range JS fixes (a critical DOMPurify bypass).
      What's left needs a major and is triaged with a reason + review date in
      `security/audit-allowlist.toml`; `task audit` is now a blocking lock-based gate (ADR-20) run
      by `security-audit.yml` and `release:check`, with Dependabot proposing the bumps.
      Follow-ups: pin Hugging Face model revisions (transformers PYSEC-2026-2289); the manager
      image installs unpinned `fastapi`/`uvicorn` instead of its lock.
- [x] **Paid down the 48 pyright errors → baseline 0** — the file read `0` but the tree had 48
      pre-existing (proven at the pre-session commit), accumulated because the gate was wired into
      nothing that runs. Cleared all 48 + the +1 I'd introduced: hoisted the `generate_sse`
      persist-handler vars to bind on every path, narrowed `plan` via `assert`, cast the sync-redis
      `ResponseT`/`smembers` returns, fixed a **real** stale import (`_qa_persona` → `_answer_persona`,
      which would have `ImportError`'d the `/persona-defaults` endpoint live), and converted
      `PromptLayer`/`AmbassadorConfig` positional `Field(x, …)` → `Field(default=x, …)` (pyright only
      honors the keyword form). Baseline now 0 and CI-enforced. **Latent pattern worth a sweep:** any
      pydantic model built with omitted positional-`Field()`-default fields will re-trigger this —
      consider a repo-wide `Field(x,` → `Field(default=x,` pass.

#### Workspace DX gates (from Fable's Super-Refinements — see [Repo-Questions.md](../../Repo-Questions.md))

> Built already: anchor-aware link checking + CLAUDE.md context-budget gate (`check_docs.py`),
> the gate-script protocol doc (`scripts/README.md`). The rest, by leverage:

- [x] **(WS-1, highest) CI workflow (`ci.yml`)** — **shipped** (push to master + PRs): `uv sync
      --frozen` + `bun install --frozen-lockfile` (lockfile checks) → ruff · pyright-baseline · tsc ·
      docs:check (links/anchors/parity) · test:quick (WS-4 made it deterministic). Python pinned
      3.14 to match the baseline. **Remaining:** (a) the workflow is
      **unverified in Actions** (couldn't run CI locally) — first push may need an action-version
      bump (`setup-uv`/`setup-bun`/`setup-task`); (b) optionally turn on branch protection requiring
      the `gates` check.
- [x] **(WS-2) `task check:fast` + opt-in `task hooks:install`** — **shipped.** `check:fast`
      (~0.2s) = `docs:check` + `lint:python` + Release-Notes-marker check; `hooks:install` writes a
      plain 3-line `.git/hooks/pre-commit` calling it (no pre-commit framework — see Decisions
      "Rejected"; bypass via `git commit --no-verify`). Opt-in, so it's non-cumbersome. Catches drift
      at commit time, not release-time archaeology.
- [x] **(WS-6) `scripts/check_config_keys.py`** — **shipped** as `task lint:config-keys` (advisory
      scout, ast-parses `DEFAULT_CONFIG`). Read pattern is **scoped to `config.get()` handles** so the
      prompt-loader / plain-dict `.get("a.b")` calls don't masquerade as config reads (that scoping was
      essential — unscoped it flagged `loader.get("planner.decompose")` etc.). `--inventory` emits the
      75-leaf key list = the **Settings Manifest seed**. *Dead-knob axis is opt-in (`--dead-knobs`):
      noisy because many keys are read by f-string (`f"providers.{p}.{k}"`) — would need f-string-prefix
      detection to be gate-worthy.* Standalone/advisory, not wired into a gate.
- [x] **Declare the undeclared ambassador config keys** — **shipped `[v0.21.227]`.** Added
      `ambassador.{speech_model,voice,transcription_model}: None` to `DEFAULT_CONFIG`
      (behavior-preserving — the resolution chain still falls to the shipped code default);
      `lint:config-keys` no longer flags them as read-but-undefined.
- [~] **(WS-7) client static-analysis parity** — **`bun audit` shipped** (`task lint:client:audit`
      for raw triage; production deps are gated by `task audit`, ADR-20), and removed one dead barrel
      (`components/memory/index.ts`). **knip deferred:** its high-signal output here is mostly false
      positives needing an ignore-list — `@tauri-apps/plugin-opener` (used Rust-side), `react-hook-form`
      (staged for the planned `form` exhibit), `concurrently` (used by `task dev`, not client src),
      `@types/*` (needed by tsc) — and 152 "unused export/type" findings are noise for a typed API
      client. Worth adding *with* a tuned `knip.json` (rules: `files`+`dependencies` only, +
      `ignoreDependencies`) — not lean to force now.
- [x] **Client dependency CVE triage** — **done (2026-10-24).** Not all dev-only after all: the
      client ships DOMPurify (a critical sanitizer bypass, now 3.4.17), mermaid and katex. In-range
      fixes applied with `bun audit fix`; katex's low-severity advisory waits on a 0.18 line every
      dependent pins away from, and is allowlisted with a review date.
- [x] **(WS-4) `test:quick` deterministic + in CI** — the "7 pre-existing 401 failures" were **not
      inherent**: `MCPClientTest` inherited ambient `AGENTX_AUTH_ENABLED` (true in this dev's local
      `.env`) and didn't authenticate. Fixed the *real* way — not a baseline/`expectedFailure`, which
      would have gone red in clean CI on "unexpected success" — via `@override_settings(
      AGENTX_AUTH_ENABLED=False)` on `MCPClientTest`, matching the 4 sibling endpoint classes.
      `task test:quick` is now green regardless of local auth and **runs in CI**. *(If the full `task
      test` is ever CI-gated, sweep the same override onto any other endpoint test that 401s.)*
- [x] **Full backend suite + Vitest in CI** — **shipped** (2026-10-24). `ci.yml` splits into
      `gates` (lint/types/docs) · `backend-tests` (`task test:ci` = the whole `tests` + `tests_memory`
      run HF-offline) · `client-tests` (`task test:client`) · `manager`. The WS-4 sweep happened: 7
      endpoint classes 401'd without a local `.env` (auth defaults on) and now carry the override.
      The 8 tests that needed the translation models skipped offline instead of pulling them (they
      went with the Translation kit, 2026-12-22), so a fresh runner proves the rest. A fresh checkout
      has no `data/config.json`, so CI is config-sterile by construction (the `test:sterile` class).
- [x] **Live-database tests in CI** — **shipped** (2026-11-11). The suite's ~45 database-backed
      tests skipped in CI (no services), so nothing ran them on a clean checkout: two endpoint
      classes passed only where a local `.env` turned auth off, and SQLAlchemy 2.1 (new default
      PostgreSQL driver) merged on mocks alone. `ci.yml` gains `backend-live`: Neo4j + pgvector + Redis service containers, cached
      embedder/reranker, `task db:schemas:apply`, then `task test:live` — which sets
      `AGENTX_TEST_REQUIRE_LIVE=1` so a missing database or model **fails** instead of skipping.
      Also the safety net for the Neo4j → PostgreSQL consolidation (phase 19).
- [x] **Desktop shell build in CI** — **shipped** (2026-11-16). Nothing built the Tauri shell
      outside `release.yml`, and nothing updated its Rust crates. A grouped client update moved
      Tauri's npm packages to 2.12 while the crates stayed on 2.9, so `tauri build` refused to
      run from 2026-10-26 with every check green, and the crates carried CVE-2026-42184.
      `desktop.yml` now builds the shell (debug, no installers, `--locked`) on the release's Linux
      and Windows runners whenever the shell or the client's dependency manifests change;
      Dependabot gains a `cargo` entry and holds `@tauri-apps/*` minors so the npm half follows
      the crates (ADR-20).
- [x] **Advisory gate: Rust crates, OSV, an alarm** — **shipped** (2026-11-17). The gate never read
      `client/src-tauri/Cargo.lock`, which is how the Tauri CVE fixed in #113 went unseen; PyPI's
      feed missed a Mako advisory that OSV had; and a red weekly run on master had already sat nine
      days unnoticed. `audit_deps.py` now checks the Rust lock and the Python pins against OSV, and
      `security-audit.yml` opens an issue when master fails and closes it on the next pass (ADR-20).
- [ ] **Mermaid 13** — held for the client and the docs site (`.github/dependabot.yml`), tried in both on
      2026-12-30. Worth it: all the client's scripts together shrink from 8.2 to 5.7 MB. Wait until
      `astro-mermaid` accepts it (2.2 takes 10 to 12), then:
      - *Client* (`exhibits/MermaidElement.tsx`): text is measured on a canvas, which ignores
        `fontFamily: 'inherit'`, so labels leave their boxes (7 of 38 test diagrams): name the family.
        `dark` is a new theme, ours is `classic-dark` now; `look` is ignored; `flowchart.curve: 'basis'`
        keeps the curved lines. The precache exception for `elk-*.js` (`vite.config.ts`) has no file left.
      - *To decide:* in a label only plain formatting (`b`, `strong`, `i`, `em`, `u`, `ins`, `s`, `strike`,
        `del`, `sub`, `sup`, `br`) and links are still drawn; `code`, `span`, `small`, `p` and `div` show as text. `@mermaid-js/plugin-html-labels` brings it back if the component also calls
        `bindFunctions`. Math, icons, the hand-drawn look and ELK are packages of their own.
      - *Docs site:* group titles take the page's own background as their color (set `titleColor`), and
        `.mermaid` matches the drawing itself too, which gives it a second frame (`pre.mermaid`).
- [×] **(WS-5) TODO-comment pointer-or-perish** — **won't build (doesn't earn its keep).** The whole
      codebase has **2** inline `TODO`s (`mcp/client.py` config-search, `views.py:4095` auth placeholder);
      a gate + ratchet for 2 markers is over-tooling. Revisit only if `grep -rE "TODO|FIXME"` climbs into
      the dozens.
- [~] **Type the plan executor's subtask status (kill stringly-typed sentinels)** — **derivation
      centralized `[v0.21.227]`.** Added a typed `SubtaskStatus(StrEnum)` + shared `classify_result()`/
      `subtask_status()`/`build_plan_card()` in `planner.py`; the scattered `result.startswith("[FAILED")`
      reads (`plan_executor.py` `_completed_count`/`_subtask_status`/`_resume_plan_summary`/synthesis/
      dependency-skip + the byte-identical `views.py` plan-card duplicate) now route through them, and the
      two duplicated plan-card builders collapsed into one `build_plan_card`. **Deferred (own pass):** the
      *authoritative `status` field on `Subtask`* — the result string still carries the sentinel; making
      the field authoritative means threading it through every mutation, a riskier change kept out of the
      housekeeping bundle.
- [x] **Unify the plan executor's sync/async engines** — **settled.** `execute_streaming()` is the only
      engine: the sync `execute()` had no caller left and is gone.
- [x] **Extend the universal model fallback to the remaining feature sites** — **shipped `[v0.21.92]`
      (Foundation #4a).** Routed the chat stream, reasoning (CoT/ToT/ReAct/Reflection), drafting
      (candidate + pipeline stages), `agent/planner.py`, `plan_executor.py`, `agent/core.py`,
      conversation summarization, the prompt enhancer, and `alloy/executor.py` through
      `resolve_with_fallback`/`complete_with_fallback`. Specialized roles (speculative draft/target,
      ambassador TTS/STT) and the explicit availability probes (`validate()`, cost estimation) stay
      strict by design. **Two follow-ups split out below** (sub-model `preferred_fallback` threading;
      streaming first-call resilience).
- [x] **Thread the agent model as `preferred_fallback` at reasoning/drafting sub-model sites** —
      **dropped 2026-12-22:** the offline reasoning kit and `drafting/` were removed, so these sites no
      longer exist. Original note:
      Foundation #4a routed these through `resolve_with_fallback` but with **no `preferred_fallback`**,
      so a broken sub-model (`cot_config.model`, a drafting `stage.model`, `verifier_model`) falls
      straight to the *global* default rather than the agent's own working model. The reasoner/drafter
      classes hold only their own config (`CoTConfig` etc.), no handle to the agent's `default_model` —
      threading one is a constructor-signature change across the reasoning + drafting subsystems
      (deferred from #4a as scope creep). Worth it so a sub-feature degrades to the *active agent* model,
      not the global floor. Cross-file; own pass.
- [ ] **Streaming model-fallback is first-call-fragile** — the streaming sites (chat `views.py`, plan
      resume, Alloy specialists) use `resolve_with_fallback`, which only skips providers **already
      cached-unhealthy**; unlike `complete_with_fallback` it has no runtime-retry, and a stream-only path
      never *feeds* the health cache. So the **first** turn against a configured-but-down provider still
      hard-fails (it's only caught once a failed call or a `/providers/health` poll marks it unhealthy).
      Minimal fix: wrap the stream kickoff so a provider/connection error **before first token** marks the
      provider unhealthy + retries `resolve_with_fallback` once. Full **mid-stream** failover is the
      separate deferred "hard interrupt" work (abort + resume the in-flight provider stream). Pairs with
      the proactive provider-health refresh item below (a background refresh would also pre-empt this).
- [x] **Consolidate token estimation (4 copies)** — messages, the prompt's blocks and stored turns
      are counted by `api/agentx_ai/tokens.py` (`tiktoken`; `len/4` where it can't be loaded or a text
      has over 20,000 characters). Still by length: tool schemas and the cut of tool results
      (`streaming/helpers.py`), the Ambassador's two read limits, a turn whose provider reports no
      usage, and figures for display.
- [x] **Retire dead/legacy context knobs** — `Session.auto_summarize_at`, `Session.max_messages`,
      `tokens_per_message_estimate` and `ContextManager.prepare_context` are gone, and the budget
      header names the configured `context.verbatim_budget_ratio`.
- [ ] **Proactive provider-health refresh for the fallback path** — `registry._provider_health` (used to
      skip a known-down provider) is only populated when something calls `/api/providers/health` (the
      dashboard poll). A small periodic background refresh would make the "unreachable" fallback tier
      proactive instead of only learning from a failed call.
- [ ] **Decouple transcript persistence from memory extraction (optional)** — "No Memorization"
      conversations persist **nothing** to `conversation_logs`, so they can't be rehydrated or browsed
      after a restart. A transcript-only durable record (independent of memory *extraction*) would let
      them survive a cold session while still honoring "don't learn from this." Weigh against the
      toggle's intent (some users may want zero persistence).

- [x] **Bulletproof fact→entity linking** — root cause of facts not showing under their entities was a
      silent name-resolution gap in consolidation: facts linked entities only via an exact batch-map
      lookup, dropping cross-batch / alias / variant names with no log. Fixed with
      `_resolve_fact_entity_ids` (batch map → `find_entity_by_name_or_alias` → auto-create stub entity)
      wired into both the user and self fact-storage paths, plus `fact_entity_links_recovered` /
      `fact_entity_stubs_created` metrics and a `link_autocreate_stub_entities` flag. (The "use an LLM to
      map relations" idea was the hacky path — the deterministic resolver already existed.)
- [x] **Subject-aware attribution** — consolidator was mixing the user up with the agent because it
      mapped turn-role → subject rigidly (assistant self-extractor absorbed relayed user facts; user
      extractor force-prefixed every claim with "User"). Now both extractors emit a per-fact
      `subject` (user|agent|third_party) and consolidation routes each fact to the matching channel
      (agent → `_self_{agent_id}`, user/third-party → active channel), so either turn role can
      contribute correctly-attributed facts.
- [x] **Subject-aware attribution → per-agent** — the singleton "agent" subject couldn't tell
      Mobius from Atlas (every directive stored as the generic "User wants agent to …"). Now the
      extractor names the specific agent (`subject_agent` → resolved `subject_agent_id`, agent_id =
      source of truth) and consolidation homes each fact to *that* agent's `_self_` channel; agents
      are first-class entities; legacy "Agent …" facts are renamed by a deterministic backfill. (See
      Phase 16 multi-agent attribution.)
- [x] **Backfill orphaned facts** — reworked `link_facts_to_entities` (the scheduled
      `entity_linking` job) into a deterministic, full-history repair: per-(user,channel) name/alias/slug
      index + claim n-gram matching → `(Fact)-[:ABOUT]->(Entity)` edges (`method='backfill_namematch'`),
      no 7-day window, channel-scoped, reports `facts_still_orphan`. Dropped the broken entity-embedding
      dependency (consolidation entities have no embeddings). Remaining (optional): a `task memory:relink`
      / admin endpoint to trigger it on demand instead of only on the 30-min schedule.
- [ ] **Type-check the test suite (django-stubs)** — `tests.py` / `tests_memory.py` currently disable
      pyright framework-noise rules at file level (Django test-client return types, Optional model
      getters, mocked sessions) because no stubs are configured. Add `django-stubs` (+ a pyright/mypy
      config, settings module wiring) and `types-redis` so the test suite gets real type coverage, then
      drop the file-level `# pyright: ...=false` directives. Watch for new stricter-typing fallout on
      Django models. Source already type-checks clean at baseline 0.
- [x] **Memory panel: Fact→Entity display** — shipped. `list_facts` now returns `entities[]`
      ({id,name,type}) alongside `entity_ids`; `FactDetail` renders a clickable "Mentioned entities"
      section that navigates to the entity (`MemoryPanel` onNavigateEntity). Folded together with the
      link tool below.
- [x] **Entity-relationship type consistency** — shipped. Doc'd the canonical edge as
      `(:Entity)-[:RELATES_TO {type, …}]->(:Entity)` in `queries/neo4j_schemas.cypher` (the named
      types `WORKS_FOR`/`RELATED_TO`/… were never written — zero live readers). Also fixed
      `get_entity_facts_and_relationships` to surface the semantic `r.type` property via
      `coalesce(r.type, type(r))` so the graph view stops labelling every edge "RELATES_TO".

### Streaming engine — code-health report (2026-07-14, post-goldens review)

> State assessment from the golden-corpus session (v0.21.222). **Verdict: mid-refactor healthy.**
> The load-bearing seams are real, small, and now contract-tested — the event bus as the single
> transport is the architecture's best decision (the goldens exploited it directly), the driver
> now owns termination, steering/work-order folds are isolated pure-ish helpers, and
> `streamReducer.ts` (195 lines, pure) + `dispatchSseEvent` (one exported switch) are exemplary.
> The debt is concentrated in two fat generators — and the corpus's strategic value is precisely
> that it converts them from "scary monolith" into "refactorable monolith". Ranked:

- [ ] **`_run_tool_loop` is ~430 lines of one async generator** (`streaming/tool_loop.py`, 1510
      total) — round loop + steer folds + work-order barrier + auto-continue + finalize nudge +
      exhaustion synthesis as inline branches. At the edge of readability; the NEXT feature that
      touches it should first extract the would-end branch (steers → length → barrier → nudge)
      into helpers. Sibling `_execute_and_emit_tools` mixes SSE emission, persistence capture, and
      exhibit derivation — same treatment.
- [ ] **`views.py generate_sse` is the real monolith** (views.py 8.5k lines; the chat generator is
      its biggest block, with recurring "factored out to stay under the type-checker's complexity
      budget" comments admitting it). Streaming concerns keep accreting in views.py (executor
      attach, persist orchestration, plan branch). Long-term: extract a `streaming/chat_turn.py`
      family — a big, risky move to be done BEHIND the golden corpus, which now makes it safe.
- [ ] **`useChatStream.ts` (800) / `ChatPanel.tsx` (1750)** — the hook mirrors state into 9 refs
      (documented, but it's a hand-rolled sync layer) and now carries two parallel delegation id
      maps; the append/update message-store semantics are re-implemented as a test double in the
      goldens. Extract a tiny shared message-store module (one implementation, used by
      `useTabMessages` and the tests) before the next handler lands.
- [ ] **Small duplications**: `_sse()` exists in both `alloy/executor.py` and
      `streaming/tool_loop.py`; `formatDuration` is modal-local in
      `AlloyRunTraceModal` + `WorkOrderCard` vs the shared `lib/format.ts` (unify on lib/format;
      `formatCost` is shared since v0.21.386);
      the second SSE endpoint's own `close` (views.py ~4400) is driver-deduped like the chat one
      but the pattern deserves one shared terminator.
- [ ] **Prices that are not prices** (found when v0.21.386 was read). OpenRouter lists `-1` for nine
      router models (`openrouter/auto` among them), which means "varies"; `openrouter_provider.py`
      takes it as a price, so 1,000 tokens in and 200 out cost -1,200 dollars. A work order whose
      specialist counts no tokens (pictures), or that failed before its usage arrived, is estimated at
      0 and shows `$0` (`alloy/executor.py`): estimate only if tokens were counted. And
      `/metrics/usage` sums an unknown price as 0; it should say "unknown", so that the dashboard
      need not guess from a zero.

### Overlay layering — follow-ups from the palette fix (2026-11-27, PR #174)

> Found while making the command palette the top app layer `[v0.21.307]`. The ladder and the
> Escape rule are in Development-Notes → Client Surface Map → Layering. Each item is a small,
> standalone client PR.

- [ ] **Escape in the model picker also closes the surface beneath it.** Open the profile editor,
      click its model field, and press Escape: both the picker and the editor close (confirmed in
      the browser, and on master too). `ModelPickerModal` is not a modal-stack entry. It handles
      its keys on a `window` bubble-phase listener, registered after the surface's
      `useEscapeToClose`, so the surface's listener runs first. Fix: take Escape in the capture
      phase and `stopPropagation()`, skipping `isFromCommandPalette` events, as `ImageLightbox`
      does. Leave ↑↓ and Enter in the bubble phase; in capture they would beat the palette's keys.
      Done when a vitest holds it and the Layering note's "known gap" sentence is gone.
- [ ] **"Settings: <section>" from the palette while Settings is open — reproduce first.** The
      commands reopen the same `unified-settings` entry with a new `initialSection`, but
      `useSettingsNavigation` reads it only in its `useState` initializers. Only `initialFocus` is
      tracked, with a `seq` counter. Found in the code and not yet reproduced. If confirmed, make a
      deep link that arrives after mount navigate, including the same section twice in a row (a
      nonce or `seq` like `focus.seq`). Keep `ChatPanel`'s `onOpenSettings(section, setting)`
      working.
- [ ] **Navigating from a modal surface leaves it open.** The palette's "Go to …" commands and ⌘T
      dismiss only the tab-surfaces (Deck, Memory, Projects). Over Settings, Connectors & Tools,
      Organization, the Roster or the profile editor, the page changes underneath and stays
      hidden until the surface closes. This is deliberate for now: those surfaces can hold unsaved
      work, and Organization guards it ("Discard unsaved changes?") in its own close path.
      Closing them on navigation first needs a close *request* on the modal stack, which each
      surface can confirm or veto. **That request exists since v0.21.311** (`closeModal` runs the
      entry's dismissal guards; `hooks/useDismissGuard.ts`). What is left: move Organization's
      own guard onto `useDismissGuard`, give Settings' secret fields and the profile editor a guard
      where they hold unsaved input, then widen `dismissTabSurfaces` (or a sibling) to them.

### Overlay layering — follow-ups from the unsaved-edit guard (2026-11-28, review of PR #174)

> From the independent review recorded on PR #174. Its first finding (navigation silently
> discarding an edit) and the preview's Escape closing the whole Projects drawer were fixed in
> v0.21.311 (dismissal guards; innermost `useEscapeToClose` wins). These stand.

- [ ] **A command run over an above-stack overlay lands beneath it.** The image lightbox (3000),
      the model picker (2999/3000) and the Connectors & Tools form overlay (2200) are body
      portals above `.modal-layer` (2000). With a chat image open, ⌘K → "Open Settings" closes the
      palette and nothing visible changes until the lightbox is dismissed. Either close those
      overlays when the palette runs a command, or refuse to open the palette over them, as
      `canOpenCommandPalette` does for Radix modal layers. Done when a vitest holds it.
- [ ] **The Connectors & Tools form overlays have no Escape handling.** Same family as the model
      picker item above; fix them together if the capture-phase approach is taken.
- [ ] **RootLayout's wiring is untested.** Removing `canOpenCommandPalette()`, the ⌘T dismissal or
      the TopBar pills' dismissal fails no test (the palette's commands are covered in
      `CommandPalette.test.tsx`; the guard itself in `components/modals/dismissGuard.test.tsx`).
      Extract the shortcut handler or render RootLayout with mocked contexts, and hold: ⌘K
      refused over a Radix modal; ⌘T dismisses the tab-surfaces and adds a tab only when they
      left; a page pill navigates only when they left.
- [ ] **Test-harness gaps from the same review.** `ModalPortal.test.tsx` uses stand-in surfaces
      only, and `styles/zLayers.test.ts` misses a `z-index` inside a TSX `<style>` string and a
      `zIndex={n}` prop. Widen the scanner; add one real surface to the stack test.
- [ ] **Changing the selection in Memory still drops an open entity or fact edit.** Picking
      another row, another area tab or "view entity" from a fact resets the editor (its
      `useEffect` on the id) without asking. The detail pane's own X and every dismissal of
      Memory now ask. Fix: let the workbench ask its entry's guards before it changes the
      selection (a `mayLeave()` over the entry's registered guards, beside `closeModal`).

- [ ] **Found by the update rehearsal of 2026-12-30, not built.** (1) `task db:restore` over a
      database that holds data reports "Restore complete!" after hundreds of errors, and doubles
      the rows of tables without a key: stop at the first error (`ON_ERROR_STOP`), refuse a
      database that is not empty or recreate it first, and say what was done. (2) The API reports
      itself healthy on a database that was not migrated, and Memory then shows zeros: compare
      the schema's revision in `/api/health`. (3) Memory settings that no longer have an effect
      stay in `memory_settings.json` without a message. (4) An import writes memory before the
      transcript, so one that fails at the transcript leaves memory written; a second run makes
      no doubles.
