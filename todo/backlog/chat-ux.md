# Chat UX, Observability & Live Steering

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)

---

### Chat UX & Tool-Call Rendering (density + observability)

> Tool calls — and everything that inherits the tool-call block (checkpoints, exhibit fallbacks,
> web-search cards) — dominate the transcript and hide what matters. Make the chat readable.

- [x] **Compact tool-call rendering** — shipped. `ToolExecutionBlock` is now a slim one-row card by
      default (tool-type lead icon + name + key arg/query + folded `· N results · 1.2s` meta; status =
      colored left border; Call ID / args JSON / result footer + View Output relocated into the
      expanded view). Every inheritor (tool_call/tool_result bubbles, delegation nested tools,
      checkpoints, `recall_user_history`) gets it.
- [x] **Web-search shows its query inline** — shipped. `web_search`/`web_research` surface the quoted
      `query` + parsed result count on the collapsed row (`ToolExecutionBlock` `primaryPreview` +
      `resultCount`). The auto-captured Sources/citation exhibit stays a separate row (linking them is
      a follow-up).
- [ ] **Full tool-call outputs (persisted)** — only a small slice of a tool result is shown today,
      but full outputs are valuable for debugging agent thinking. Persist complete outputs
      (PostgreSQL or similar) and let the UI expand to the whole thing (lazy-loaded), beyond the
      streamed/truncated preview.

- [x] **A calmer transcript** `[v0.21.327]` — shipped. Reasoning, memory and tool calls are quiet
      inline rows on the answer's text column, and their details open as an indented aside. Emphasis
      is kept for state (reasoning in flight, a tool running, a failed call), and the live
      reasoning folds when the answer starts. Platform tools show display names
      (`chat/toolDisplay.ts`), in their rows and in the line that says a tool is running. Rows and
      actions are reachable by touch and keyboard.
      Notes: [Development-Notes](../../Development-Notes.md) → Client Surface Map → Transcript rows.
      Left for later, found on the way:
  - [ ] **A failed turn has no place in the transcript** — the error is a toast only. The turn
        should end in a row that says what failed and offers Retry.
  - [ ] **One turn, one block** — a turn that calls tools is drawn as separate parts: the agent's
        name appears above the tool rows and again above the answer. Draw the parts of a turn under
        one name.
  - [ ] **Reasoning and memory rows live only in the tab that ran the turn** — the stored turn keeps
        a flag that the agent reasoned (`had_thinking`), not the text, and no record of what recall
        supplied. Opening the conversation from the list replaces the tab with the server's copy
        (`reconcileTabWithServer`), and both rows are gone. Decide whether to store them.
  - [ ] **An internal tool's error can show as a success** — `execute_internal_tool` pretty-prints
        the result, so a `{"error": …}` result never starts with `{"error"` (the test in
        `streaming/tool_loop.py`), and `success` defaults to true. Seen with `read_stored_output`
        on a key that does not exist.
  - [ ] **Display names for connected servers' tools** — MCP's tool definition has an optional
        `title` (display precedence: `title`, then `annotations.title`, then `name`). Carry it
        through `ToolInfo` and the `tool_call` event so `toolLabelFor` can use it.
  - [ ] **A fact's confidence is drawn where it cannot be seen** — `ConfidenceBar` puts the
        percentage inside the 5px bar, which clips it. Read from the code: no fact was on screen
        to confirm it.
  - [ ] **Tokens and cost behind a disclosure** — the footer still gives four figures under every
        answer; a per-turn inspector could hold them.
  - [ ] **`ToolResultBlock` is rendered nowhere** — `chat/index.ts` re-exports it and nothing
        draws it: a result row is a `ToolExecutionBlock`. Remove it and its stylesheet.
  - [ ] **The transcript's icon-only buttons are hand-rolled** — the code block's copy button,
        the message actions and the rows' toggles predate `IconButton`. Move them to it.
  - [ ] **Undefined style variables outside the transcript** — 57 uses remain
        (`styles/tokens.test.ts` → `KNOWN_UNDEFINED`); each is a background or a border that does
        not paint.

- [x] **`<think>` tags leak into the DOM on reasoning-model turns** `[v0.21.222]` — root-caused
      via the golden corpus: two unguarded cuts of the live buffer. (1) `flushLiveContent`/`onDone`
      stripped with `isStreaming=false`, so an **unclosed** think block (flushes fire mid-thought
      on delegation starts/steers/exhibits; `max_tokens` truncates inside one) survived into an
      appended message; both now strip in streaming mode and `extractThinking` captures the
      unclosed tail into the ThinkingBubble. (2) A tag **split across SSE chunk boundaries**
      (buffer ending `<thi`) flashed literal text; `stripThinkingTags(…, true)` now trims a
      trailing fragment prefixing any known opener. Pinned by `thinkTags.test.ts` incl. a
      cut-position sweep across the recorded deepseek-r1 fixture. (Nested `<think>` inside a
      block remains a theoretical gap — no model in the corpus emits it.)

### Backend Observability — live operation status over SSE

- [x] **Per-phase status events (coarse)** — shipped. A typed `status` event
      (`{phase, label, detail?, group?, progress?}`) gives the chat a live activity line
      (`recalling` → `composing` → `thinking` → `running_tool` → `reading`) instead of a silent
      "thinking". **Key realization:** the chat path doesn't go through `Agent.run` — `generate_sse`
      inlines the phases and the live client *tails the run's Redis event bus* (`chat_run`), not the
      generator. So all status routes through one ambient `emit_status()` (`streaming/status.py`, run
      resolved from a `ContextVar` set in `chat_run._drive_run`) that appends straight to the bus —
      replays on re-attach for free, throttled/coalesced. Emit points: `views.py::generate_sse`
      (recalling/composing) + `streaming/tool_loop.py` (thinking/running_tool/reading, shared with plan
      exec). Client: `onStatus` → `streamReducer` `activity` → the `ChatPanel` spinner line.
- [ ] **Per-phase status events (deep sub-phases)** — the deferred fine grain: `embedding` /
      `reranking` inside `recall()`/`RecallLayer`, `reasoning_step N` inside the reasoner. Now a
      **drop-in** `emit_status("embedding", …)` — phases are reserved in `STATUS_PHASES` and the
      `{detail, group, progress}` contract fields + client `activity` shape already carry them. Only
      real work: the **embedding daemon thread** can't see the `ContextVar`, so its queued job must
      carry `run_id` → `emit_status(…, run_id=job.run_id)` (the explicit arg already exists). Rides the
      **same tool-loop boundary as Live Steering** (below); build the boundary once.
- [ ] **Context Inspector ("what's in the model's head this turn")** *(my idea, from the Slice-6
      context work)* — now that `assemble_turn_context` builds one well-defined message list, expose it:
      a per-turn debug view showing exactly what was sent to the model (system preamble blocks:
      checkpoints / scratchpad / summary / memory; the verbatim transcript that fit; the new turn) with
      **per-block token counts** and the budget breakdown (verbatim vs reserved vs window). Pairs with
      the per-tab context bar + the "full tool outputs" item — the single best lens for debugging agent
      behavior. Cheap to surface (the assembler already has all of it); gate behind a dev/inspect toggle.

### Live Steering — message interruption & queue (steer a running agent)

> Today a turn is fire-and-forget: once it starts you can only let it finish or **hard-cancel** it
> (`/runs/{run_id}/cancel`). You can't say "wait, also check X" or "stop — you're off track, do Y
> instead" without throwing away the whole run. Steering mid-run is essential for long/agentic turns,
> and it's the most-forgotten gap. Foundation #2 — this is the design cluster for it.

- [x] **Inject-into-running-turn** — shipped. `POST /api/agent/chat/runs/{run_id}/steer` (`{message,
      mode}`, owner-only) pushes to a per-run **steer queue** (`chat_run.push_steer` →
      `chat_run:{run_id}:queue`) **and** echoes a `steer` bus event so all clients render the bubble.
- [x] **Drain at safe boundaries** — shipped. `streaming_tool_loop` drains (`streaming/steering.py`,
      run resolved via the `current_run_id` contextvar) at the **tool-result boundary** *and* at the
      **would-end** (folds the answer-so-far + steer, then `continue`s instead of ending), so the agent
      re-plans mid-trajectory or keeps going after a steer.
- [ ] **Two modes** — only **queue** (fold at the next safe boundary) shipped; the `mode` field is
      carried but **interrupt** (abort the in-flight provider stream / tool wait + re-prompt) is a
      follow-up.
- [x] **Client** — shipped. Composer stays **live during streaming** (`ChatPanel` shows Stop **+**
      Steer; Enter routes to `stream.steer`); the `steer` event appends a `steered` user bubble via
      `useChatStream.onSteer` (flush-then-append, dedupe by id) so live + re-attached clients match.
- [x] **Persist the steer as a real turn** — shipped. Folded steers are captured on
      `ToolLoopResult.steers` and persisted as `user` turns (`metadata.steered` + `steer_round`/
      `after_tools`/`phase` — a procedural-memory signal); restored on reload (`mapServerMessages`
      `steered`). Turn-shaping extracted to pure builders in `streaming/persistence.py`.
- [x] **Hard-stop persists the partial turn** — shipped. A Stop (`GeneratorExit` in `generate_sse`)
      saves progress up to the stop (user + completed tools + steers + partial assistant text,
      `metadata.interrupted`) via the same `_persist_turns` orchestrator; the assistant bubble restores
      with a "stopped" tag. Detach/tab-close still persists normally (run plays on). **Follow-ups:**
      procedural *consumption* (consolidation mining `metadata.steered`), plan-execution-path steer +
      partial capture, background chat-queue jobs, richer `tool_call_id` linkage.
- [ ] **Shares plumbing** — the same boundary still wants to power **Blocking tool-call approval** +
      the in-run **Exhibit `choice`** round-trip (see Future Enhancements). The drain boundary +
      `current_run_id` contextvar are now in place to build on.
- [ ] **Run-aware conversation opens (StartPage/selector)** — v0.21.214 gave the Relay inbox
      run lifecycle truth (liveness beacon settles orphans; Stop; resume falls back + seeds the
      in-flight user bubble), but opening a conversation from **StartPage Recent / the selector**
      still restores history only — it doesn't check `listChatRuns` for a live run on that
      session, so a running turn stays invisible there until it completes. Extend those opens to
      consult the runs index (or expose runs via context) and route through `resumeRun`.

### Streaming Engine Stability & Golden Tests

> The most annoying bugs live in conversation-streaming hiccups — the engine is loved but not yet
> *provably* stable. Foundation for the Process Continuity pillar of
> [cognitive-os.md](cognitive-os.md). The golden corpus + harness shipped `[v0.21.222]` and
> immediately caught three real bugs (double close, buried crash errors, the think-tag leak).

- [~] **Deep review of the frontend streaming engine** — shipped so far `[v0.21.222]`: the
      detached-run driver now owns stream termination (ONE close per run; a crash's `error` event
      precedes the close instead of landing after it where no tail ever read it —
      `ChatRunCloseSemanticsTest`), the think-tag leak below, and (v0.21.221) the auto-scroll
      pin. **Still open:** the full re-attach stability matrix (mid-run reopen, tab switch,
      multi-client) beyond what live-vs-restored parity covers — same seam as "Run-aware
      conversation opens" (Live Steering above); replay-from-offset tests over the corpus are the
      ready-made harness for it.
- [x] **Fold in the `<think>` tag leak** `[v0.21.222]` — see the resolved item above.
- [x] **Golden transcript test set (API + frontend)** `[v0.21.222]` — 9 REAL recorded runs frozen
      as fixtures (`scripts/capture_stream_fixture.py`: verbatim bus stream + persisted
      conversation payload; scenarios: plain, think-heavy R1, web-search, blocking fan-out,
      steered ×2, hard-stop work order, background work order, plan, cancelled plan — driven
      headlessly over the API, steers/cancel timed off the bus). Client: `streamGoldens.test.tsx`
      replays each through the production wiring (`attach` → exported `dispatchSseEvent` →
      handlers → reducer), pinning transcript structure + restored structure + the
      **delegation-family live⊆restored parity invariant**. Backend: `SseContractCorpusTest`
      validates every recorded event against a per-event required-field registry — stream drift
      fails loud on both sides.

