<!-- release-version: 0.21.366 -->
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
- **A calmer chat** — reasoning, memory and tool calls fold into quiet rows; built-in tools show plain names.
- **Settings that explain themselves** — a gear opens them, search finds any; learning from chats can be off.
- **Model Providers, rebuilt** — link OpenRouter in one click or connect any OpenAI-compatible endpoint as `yourid:model`; a **supply line** shows where turns go.
- **The whole organization on one chart** — managers, teams and independents; drag to arrange, edit in place.
- **Extract: move memory out, safely** — evict a channel to the server vault: export → verify → wipe → receipt.
- **Agents read the web more cheaply** — only the passages a query needs; per-turn budgets cap *calls and dollars*.
- **The server image is CPU-only, ~85% smaller** — GPU hosts use `latest-gpu`; `docker run --gpus` users must switch tags; external Redis needs 6+.
- **Removed** — Translation (your chat model translates), `/api/agent/run`, drafting and offline reasoning.

### Fixes

- **An agent is the same wherever it works** — background and delegated work keeps its prompt, tools and project.
- **Claude and OpenAI work again with your own key** — each message is answered, and sent once.
- **Turns and plans are recorded reliably** — delegating no longer overwrites earlier turns; a plan closes its own goal.
- **Settings** — asks for a default model once a provider connects; audio, speech and Web Search lists save.
- **Memory keeps what you say** — short messages count; no fact replaces an unrelated one.
- **The release bundle starts again**, and its databases listen locally only: take its compose files.
- **Security updates** — a critical DOMPurify bypass; Tauri, torch, Django, PyJWT and MCP OAuth fixes.
