# V1 Scope — Core, Adopt, Freeze, Cut

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)

---

V1 is version 1.0.0. Documents written before 2027-01-01 call this release V2.

### The call

**Direction set 2026-12-22.** V1 is the release where AgentX gets narrower. It is the target of the
memory store consolidation ([memory-store-consolidation.md](memory-store-consolidation.md)) and of
the interface work, with developer experience included. Before it ships, the platform stops
maintaining its own version of what a standard already does well, and spends that effort on the two
things that are its own: **memory** and **agent control** (profiles, the prompt stack, Agent Teams
and delegation, the Ambassador, context assembly).

Three rules decide every subsystem:

1. **Core** if it is memory or agent control. Invest.
2. **Adopt** if a standard protocol or a maintained library does it: at an edge, behind a seam this
   codebase owns, so that it can be swapped. Never a framework that owns the agent's control flow.
3. **Freeze or cut** if it is off-core: frozen when someone uses it and keeping it costs nothing,
   cut when nothing does.

One rule decides every dependency, a model and a service image included: **its license has to
permit commercial use and redistribution.** Permissive licenses pass (MIT, Apache-2.0, BSD, ISC,
PostgreSQL), and so does a weak-copyleft library used unmodified. A non-commercial license does
not, and neither does a source-available license on a service the stack ships. A new dependency
names its license in the pull request that adds it.

### The verdicts

Each verdict is the three rules applied to what was measured. The two cuts were approved and are
done; every other verdict is a recommendation until the work under it is picked up.

Measured on `master` at v0.21.323. Lines are Python without tests; commits are the six months to
2026-12-22.

| Area | Lines | Commits | Verdict | What happens |
|---|---|---|---|---|
| `kit/agent_memory/` | 25,953 | 49 | **Core** | One store, then recall quality. Its own plan. |
| `agent/` · `streaming/` · `prompts/` · `alloy/` | 13,231 · 4,258 · 2,428 · 1,975 | 65 · 23 · 15 · 17 | **Core** | The agent loop stays here (see [No framework](#no-framework)). |
| `mcp/` | 6,546 | 35 | **Core**, already standard | On the official SDK. Most of it is the built-in tool belt, which is agent control. |
| The HTTP API contract | about 24,600, kept by hand in four places | 92 (`views.py`) · 63 (client) | **Adopt**, in two steps | Generate the client's types from the spec now; decide ADR-8 later. |
| The chat stream | 4,258, and about 2,200 in the client | 23 · 14 | **Core** contract, tightened | One typed event module. A standard adapter when someone outside needs one. |
| `providers/` | 5,326 | 22 | **Core** seam, adopt the data | Capabilities and prices from the providers' own APIs. |
| `reasoning/` | 2,641 | 2 | **Core** (about 570, the chat patterns) · **Cut** the rest | Done: the offline kit went with `/agent/run` ([#212](https://github.com/QR-Madness/agentx/pull/212)). |
| `drafting/` | 1,097 | 0 | **Cut** | Done ([#212](https://github.com/QR-Madness/agentx/pull/212)). It was switched off, and nothing set the switch. |
| `kit/translation.py` | 184, and about 720 in the client | 0 | **Cut** | Done ([#213](https://github.com/QR-Madness/agentx/pull/213)). The chat model translates. |
| `kit/workspaces/` | 1,397 | 9 | **Core** retrieval · **Adopt** the parser | A document-conversion library behind `parse_to_text`. |
| `agent/skills.py` | 335 | 2 | **Core** · **Adopt** the format | Skills as `SKILL.md` folders. |
| `logging_kit/` | 1,553 | 0 | **Freeze** | OpenTelemetry export beside it, when hosting needs it. |
| `kit/shell/` | 836 | 0 | **Freeze** | A sandbox service behind the `Sandbox` seam, when hosting. |
| `auth/` | 885 | 5 | **Freeze** | An identity provider in front of it, when hosting. |
| `manager/` | 1,791, and about 2,100 of interface | 31 | **Freeze** | Self-hosted clusters only (ADR-10). |
| Service images | | | **Adopt** | A permissively licensed Redis drop-in. Neo4j left with the memory store consolidation (2026-12-24). |
| Client surfaces | | | Not audited here | The interface track owns them. |

### The work, in order

Ranked by maintenance removed for the effort. The two cuts are done. Everything after them is
proposed work in the recommended order: an item starts when it is picked up, and the ones under
[Decisions this needs](#decisions-this-needs) wait for their decision.

- [x] **Cut drafting, the offline reasoning kit and `/agent/run`**: done 2026-12-22
      ([#212](https://github.com/QR-Madness/agentx/pull/212), v0.21.325), 4,845 lines removed across
      code, tests and documents. The thinking patterns compiled into the chat turn stay.
- [x] **Cut the Translation kit**: done 2026-12-22
      ([#213](https://github.com/QR-Madness/agentx/pull/213), v0.21.326), 1,938 lines removed, and
      with them a model that held 3.03 GB once loaded. Its license is non-commercial, and the chat
      model translates.
- [x] **Finish the memory store consolidation** (its own plan): done 2026-12-24 (v0.21.340).
      PostgreSQL is the only memory store; Neo4j, its image and its driver left with it.
- [ ] **Generate the client's API types from `OpenApi.yaml`** (two to four days). ADR-8's decision
      stands: the spec stays hand-written and the authority, and nothing generates it from code.
      One sentence of ADR-8 reads wider than that ("code is checked against it, never generated
      from it"), so this step amends that sentence to allow client types generated from the spec.
      `client/src/lib/api/types.ts` (about 1,850 lines) becomes generated output, so a drift
      between spec and client is a compile error, and the response-shape check ADR-8 already plans
      (schemathesis) covers the server's side. The parity script today compares paths only.
- [ ] **One typed module for chat-stream events** (three to five days). The stream's event types (28
      in the contract test) are written through several `_sse()` helpers and inline in `views.py`,
      and typed again by hand in the client.
      One module of event models on the server, from which the client's event types are generated.
      The wire contract does not change.
- [ ] **Provider capabilities and prices from the providers' own APIs** (two to three days), with a
      maintained public catalog as the fallback. The hand-kept capability tables and the stale
      defaults in `models.yaml` go. Direct Anthropic and OpenAI calls record no cost today.
- [ ] **Skills as `SKILL.md` folders** (two days): the open Agent Skills format, with a migration
      for `data/skills.yaml`. The design already matches its progressive disclosure.
- [ ] **A document-conversion library behind `parse_to_text`** (one to two days), with OCR optional.
      The only parser today reads PDFs with a text layer.
- [ ] **A permissively licensed Redis drop-in** (unsized; waits for the Redis image decision
      below). The stack's `redis:7-alpine` tag now resolves to a source-available release. Existing
      installs hold state in Redis, so the swap needs a tested path for that data before it is
      sized.

**When hosting begins** ([phase 19](../phases/phase-19-cloud-operation.md)), and not before: an identity
provider in front of `auth/`, a sandbox service behind `Sandbox`, and OpenTelemetry export beside
`logging_kit`.

### Decisions this needs

- **ADR-8.** Generating the client's types (above) keeps the decision and amends one sentence of
  it. A code-first contract (one typed schema per route, the spec generated from it) would remove
  the hand-listed response fields as well, at three to five weeks for about 160 routes, and it
  reverses ADR-8, which says only a public or multi-tenant API flips that call. Keep spec-first,
  or supersede the ADR when hosting makes the API public?
- **A standard agent-to-interface stream.** AG-UI maps well onto the run lifecycle, text, tool
  calls, reasoning and delegation. It has no word for steering, exhibits, work orders, the
  Ambassador sidecar or re-attaching to a run; those would travel as its custom events.
  Recommended: an adapter endpoint beside the native stream, and only when an outside consumer
  exists.
- **The Redis image.** `redis:7-alpine` now resolves to a source-available release, which the
  license rule above does not pass for a stack that ships it. Recommended: Valkey, once the path
  for existing Redis data is tested. Not decided.
- **MCP's 2026-07-28 revision** is reported to change the transport (sessions, the `initialize`
  handshake and SSE resumability). Check it against `mcp/` before planning anything on it.

### No framework

The agent loop stays in this codebase. Pydantic AI, LangGraph and the OpenAI Agents SDK would each
take over the tool loop, and that is where AgentX's own behavior lives: steering a turn in flight,
recovering an interrupted turn, compressing a long trajectory, compiling a thinking pattern into the
live turn, enforcing the chain of command, the Ambassador's proposal-only writes, the surfaced
fallback of ADR-5. Each would have to be rebuilt as that framework's hooks, to save an estimated
1,500 to 2,500 lines and take on its release cadence for good. A single model gateway is out for a
similar reason: bring-your-own-key and local models need the `ModelProvider` seam.

What stays custom on purpose: the memory kit; the tool loop and its guards; the layered prompt
stack; Agent Teams; the Ambassador; context assembly; the settings registry (ADR-17); and, in the
stream, exhibits, steering, work orders and detached-run replay.

### Done means

- Memory runs on one store, and the parity gate has passed.
- The cuts have landed, and no document promises what was removed.
- The client's API types and stream event types are generated, not typed twice.
- Every dependency, model and service image the product ships passes the license rule.
- The first rows of the interface track have landed.

### Evidence

Three read-only passes on 2026-12-22: the backend subsystems, the two protocol surfaces, and
licenses. The candidates' versions and licenses were read that day from their own repositories:

| Candidate | For | License |
|---|---|---|
| [openapi-typescript](https://github.com/openapi-ts/openapi-typescript) 7.13 · [orval](https://github.com/orval-labs/orval) 8.55 · [hey-api](https://github.com/hey-api/openapi-ts) 0.99 | Client types from the spec | MIT |
| [schemathesis](https://github.com/schemathesis/schemathesis) 4.36 | Response shapes against the spec | MIT |
| [Django Ninja](https://github.com/vitalik/django-ninja) 1.8 | A code-first contract, if ADR-8 is superseded | MIT |
| [AG-UI](https://github.com/ag-ui-protocol/ag-ui) 1.0 | An agent-to-interface stream adapter | MIT |
| [models.dev](https://github.com/anomalyco/models.dev) | A model catalog fallback | MIT |
| [Agent Skills](https://agentskills.io/specification) | The skills format | Open specification |
| [Docling](https://github.com/docling-project/docling) 2.159 | Document conversion | MIT |
| [Valkey](https://github.com/valkey-io/valkey) | A Redis drop-in | BSD-3-Clause |

Not verified: who governs AG-UI; who has adopted Agent Skills; that a code-first router mounts
cleanly beside the existing routes; the Redis data path; and whether anything outside this
repository called `/agent/run` before it was removed.
