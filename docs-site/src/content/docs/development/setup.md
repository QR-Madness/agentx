# Development Setup

Set up your development environment for contributing to AgentX.

## Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| **Python** | 3.14+ | Backend runtime (matches `requires-python` in `pyproject.toml`; check there if this drifts) |
| **uv** | latest | Python package manager ([install](https://docs.astral.sh/uv/getting-started/installation/)) |
| **Node.js** | 24.15+ (or 22.23.4+) | Client and docs-site tooling (jsdom 31 and Astro 7 set the floor) |
| **bun** | latest | Client package manager ([install](https://bun.sh/docs/installation)) |
| **Docker** | 24+ | Database services (PostgreSQL, Redis) |
| **Docker Compose** | v2+ | Multi-container orchestration |
| **Task** | 3+ | Task runner ([install](https://taskfile.dev/installation/)) |
| **Git** | 2.30+ | Version control |

Optional for Tauri desktop builds:

| Tool | Purpose |
|------|---------|
| **Rust** (stable) | Tauri native compilation |
| **System libs** | `libwebkit2gtk-4.1-dev`, `libssl-dev`, etc. — see [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) |

!!! warning "On Windows, develop inside WSL2"
    WSL2 (Ubuntu) is the recommended **primary dev environment** on Windows. Native Windows is
    bumpy around process lifecycle — the dev supervisor can leave orphaned processes holding the
    app ports, and `Ctrl-C` teardown is flaky — whereas under WSL2 the Unix process tooling
    (`task dev:kill`, signal handling) behaves correctly. See the [Windows Setup](../getting-started/windows.md)
    guide for the WSL2 walkthrough.

### Linux: voice (Ambassador TTS/STT) codecs

On Linux the desktop client renders in **webkit2gtk**, which routes all in-app
audio through GStreamer. The Ambassador's voice features need the codec plugins
installed system-wide, or audio silently no-ops (TTS playback won't decode MP3;
push-to-talk recording produces an empty clip):

```bash
sudo apt install \
  gstreamer1.0-plugins-good \   # opus / vorbis / webm — push-to-talk (STT) capture
  gstreamer1.0-plugins-bad \    # silences the WebVTT-encoder / fakevideosink warnings
  gstreamer1.0-plugins-ugly \   # MP3 (with libav) — spoken-briefing (TTS) playback
  gstreamer1.0-libav
```

Microphone capture also needs the webview to grant `getUserMedia`: the client
enables `enable-media-stream` and auto-grants the user-media permission in
`src-tauri/src/lib.rs` (Linux), and ships the macOS mic usage string + entitlement.
Browser dev mode (`task dev:web`, localhost) is a secure context and needs none of this.

## First-Time Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/agentx-source.git
cd agentx-source

# 2. Run the automated setup (installs deps, creates data dirs, verifies env)
task setup

# 3. Copy and configure environment variables
cp .env.example .env
# Edit .env — at minimum set POSTGRES_PASSWORD

# 4. Start database services
task db:up

# 5. Initialize database schemas (PostgreSQL tables and indexes)
task db:init:schemas

# 6. Start the full development stack
task dev
```

`task setup` runs `task install` (uv sync + bun install), `task db:init` (creates `data/` directories), and `task check` (verifies prerequisites).

## Docker Services

`task db:up` starts two containers defined in `docker-compose.yml`:

| Service | Container | Port | Data Directory |
|---------|-----------|------|----------------|
| PostgreSQL + pgvector | `agent-postgres` | 5432 | `data/postgres/` |
| Redis | `agent-redis` | 6379 | `data/redis/` |

Data is **bind-mounted** to `./data/` (not Docker volumes). Run `task db:init` to create the directory structure if it doesn't exist.

```bash
task db:status          # Check container health
task db:down            # Stop all services
task db:shell:postgres  # psql shell
task db:shell:redis     # redis-cli
```

If the stack ran Neo4j before, its container is not removed by `task db:up`. Remove it with
`docker stop -t 60 <name>-neo4j && docker rm <name>-neo4j`, where `<name>` is `AGENTX_CLUSTER_NAME`
in `.env` (`default` in `.env.example`; `agent` when it is not set). Its data folder, `data/neo4j/`,
is kept.
To carry its memory over, see
[Updating from a version that runs Neo4j](../deployment/self-hosting.md#from-a-version-that-runs-neo4j).

## Environment Variables

Copy `.env.example` to `.env`. See [Configuration](../getting-started/configuration.md) for the full reference.

Key variables for development:

```bash
# Database password — must match docker-compose.yml
POSTGRES_PASSWORD=changeme

# Default model (used by agent chat)
DEFAULT_MODEL=llama-3.2-1b-instruct

# Provider API keys (optional — only needed for cloud models)
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
OPENROUTER_API_KEY=
AI_GATEWAY_API_KEY=

# Embedding provider: "local" (sentence-transformers) or "openai"
EMBEDDING_PROVIDER=local
```

## Running the Dev Stack

```bash
# Full stack: Docker + API + Tauri client (hot reload)
task dev

# API only (assumes Docker is already running)
task dev:api

# Client only in browser mode (no Tauri, port 1420)
task dev:web
```

`task dev` uses `concurrently` to run Docker services, the Django API (port 12319), and the Tauri client in parallel. All three support hot reload.

## Verification

After setup, verify everything is working:

```bash
# 1. Check prerequisites are installed
task check

# 2. Verify database schemas exist
task db:verify:schemas

# 3. Run fast tests (no model loading)
task test:quick

# 4. Hit the health endpoint
curl http://localhost:12319/api/health?include_memory=true
```

A healthy response includes `"status": "healthy"` with database connection statuses.

## Common Issues

**Docker containers won't start, or a dev server can't bind its port**
Check whether something else already holds one of the stack's ports: PostgreSQL 5432, Redis 6379, the API 12319, or the Vite dev server 1420 (HMR 1421). Stop the conflicting service, or adjust the ports in `docker-compose.yml`.

**`task: command not found`**
Install Task: `sh -c "$(curl --location https://taskfile.dev/install.sh)" -- -d -b /usr/local/bin`

**`uv: command not found`**
Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`

**Schema initialization fails**
Ensure Docker containers are healthy (`task db:status`) before running `task db:init:schemas`.

**Model-backed tests are slow on first run**
Tests that use the local embedding model download it on first execution. Use `task test:ci` to run the full suite offline (model-dependent tests skip until the models are cached), or `task test:quick` for a small fast subset.

**Embedding dimension mismatch errors**
If you switch `EMBEDDING_PROVIDER` between `local` and `openai`, the vector dimensions differ. Reset the memory tables with `task db:init:schemas` or use the memory reset API endpoint.

## Next Steps

- [Contributing Guide](contributing.md) — Branch naming, commit style, PR checklist
- [Task Commands](tasks.md) — Full list of available `task` commands
- [Configuration](../getting-started/configuration.md) — All environment variables and config files
- [Architecture Overview](../architecture/overview.md) — System design and module layout
