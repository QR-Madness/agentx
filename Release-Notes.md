<!-- release-version: 0.21.391 -->
<!--
  Human-written body for the NEXT release. The release action injects everything
  below the markers verbatim into the GitHub Release notes, between the title and
  the auto-generated "Supported server" / "Downloads" / "Docker image" sections.

  Before releasing:
    1. Bump `release-version` above to match versions.yaml (api.version / client.version).
    2. Replace the body below with the highlights/fixes for this version.
    3. `task release:check` verifies the marker matches versions.yaml.

  KEEP IT TIGHT — release notes, not a changelog. Limits:
    • Each bullet ≤ ~200 chars (one sentence). Lead in **bold**.
    • ≤ ~12 highlights + ≤ ~10 fixes. Consolidate related changes into ONE bullet
      (don't add a new bullet per patch — fold it into the existing one).
    • Whole body should fit on one screen (~2 KB). If it's longer, trim.
-->

AgentX is a self-hostable AI agent platform — Django API + Tauri client.
**Mobile-Ready Alpha**: bring your own server and providers.

### Highlights

- **Memory lives in PostgreSQL alone; Neo4j is gone** — memory starts empty after updating (transcripts stay): export before, import after, as the self-hosting guide shows.
- **A calmer Chat** (once “Agents”) — reasoning, memory and tool calls fold into quiet rows; tools show plain names; web pictures wait for a click.
- **Settings that explain themselves** — a gear opens them, search finds any; learning can be off.
- **Model Providers, rebuilt** — link OpenRouter in one click or connect any OpenAI-compatible endpoint as `yourid:model`; a supply line shows where turns go.
- **The whole organization on one chart** — managers, teams and independents; drag to arrange, edit in place.
- **Extract: move memory out, safely** — a channel goes to the server vault, verified, with a receipt.
- **Agents read the web more cheaply** — only the passages a query needs; per-turn budgets cap cost.
- **The server image is CPU-only, ~85% smaller** — GPU hosts use `latest-gpu`; `docker run --gpus` users must switch tags; external Redis needs 6+.
- **Removed** — Translation (your chat model translates), drafting, offline reasoning, and two API routes: `/api/agent/run` and a plan's `resume`.

### Fixes

- **An agent is the same wherever it works** — in the background, delegated or by API.
- **Claude and OpenAI work again with your own key** — each message is answered, and sent once.
- **Turns and plans are recorded reliably** — delegating keeps earlier turns; a plan closes its goal.
- **Settings** — asks for a default model once a provider connects; audio, speech and search lists save.
- **Memory keeps what you say** — the newest word wins; an agent can be told to forget; follow-ups and long pastes are understood.
- **The release bundle starts again**; its databases listen locally: take its files.
- **Security updates** — libraries, HTML in messages, the manager's page; some connectors ask to sign in.
