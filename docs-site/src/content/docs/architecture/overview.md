# Architecture Overview

AgentX is a two-tier system: a Django REST API backend and a Tauri desktop client. This document covers the backend architecture.

## Technology Stack

| Layer           | Technology               | Purpose                                   |
| --------------- | ------------------------ | ----------------------------------------- |
| **Frontend**    | Tauri v2 + React 19      | Desktop application shell                 |
| **Build**       | Vite + TypeScript        | Fast development and bundling             |
| **Backend**     | Django 5.2               | REST API framework                        |
| **AI/ML**       | HuggingFace Transformers · sentence-transformers | Local embeddings + reranking |
| **Database**    | PostgreSQL 16 + pgvector | Memory, vector search and transcripts     |
| **Cache**       | Redis 7                  | Working memory and session state          |
| **Task Runner** | Task (Taskfile)          | Development automation                    |
| **Python**      | uv                       | Fast dependency management                |
| **Client**      | bun                      | Client package management                 |

## System Architecture

```mermaid
graph TB
    subgraph Views["Views Layer"]
        V[views.py<br/>HTTP dispatch]
    end

    subgraph Agent["Agent Core"]
        AC[Agent]
        TP[TaskPlanner]
        SM[SessionManager]
        CM[ContextManager]
        OP[OutputParser]
    end

    subgraph Reasoning["Thinking Patterns"]
        TPL[ThinkingPlan]
        SEL[Auto selection]
    end

    subgraph Providers["Model Providers"]
        PR[ProviderRegistry]
        LMS[LM Studio]
        ANT[Anthropic]
        OAI[OpenAI]
        ORT[OpenRouter]
        VRC[Vercel AI Gateway]
    end

    subgraph MCP["MCP Client"]
        MCM[ClientManager]
        SR[ServerRegistry]
        TE[ToolExecutor]
        subgraph Transports
            STDIO[stdio]
            SSE[SSE]
            HTTP[Streamable HTTP]
        end
    end

    subgraph Prompts["Prompt System"]
        PM[PromptManager]
        Prof[Profiles]
        Sect[Sections]
        Comp[Composer]
    end

    subgraph Memory["Memory System"]
        MI[AgentMemory Interface]
        EP[Episodic]
        SEM[Semantic]
        PROC[Procedural]
        WM[Working]
        EXT[Extraction]
        CON[Consolidation]
        REC[RecallLayer]
    end

    subgraph Data["Data Layer"]
        PG[("PostgreSQL<br/>+ pgvector")]
        Redis[("Redis")]
    end

    V --> AC
    V --> MCM
    V --> PR
    V --> PM
    V --> MI
    V --> TPL

    V --> SM

    AC --> TE
    AC --> MI
    SM --> CM

    TPL --> SEL
    TPL --> PR

    PR --> LMS & ANT & OAI & ORT & VRC
    MCM --> SR --> Transports

    MI --> EP & SEM & PROC & WM
    MI --> EXT & CON & REC
    EP & SEM & PROC --> PG
    WM --> Redis
    CON --> EXT
```

## Request Lifecycle

Every chat turn follows this path, however it was asked for. `POST /api/agent/chat/stream` sends its
events as they happen, `POST /api/agent/chat` answers once the turn has ended and is stored, and a
background job records what came of it.

```mermaid
sequenceDiagram
    participant C as Client
    participant V as views.chat_turn
    participant S as SessionManager
    participant A as Agent
    participant PM as PromptManager
    participant M as AgentMemory
    participant L as Context Ledger
    participant P as Provider
    participant MCP as ToolExecutor

    C->>V: message, session_id, agent_profile_id
    V->>A: Agent(config from the request and the profile)
    V->>S: get_or_create(session_id), read back from the transcript if cold
    V->>A: resolve_model()
    A-->>V: provider, model

    V->>PM: get_system_prompt(profile_id)
    PM-->>V: composed system prompt
    V->>M: recall(message)
    M-->>V: MemoryBundle
    V->>L: prompt, memory, state, transcript
    L-->>V: what fits the model's window

    loop Tool-use loop (max_tool_rounds)
        V->>P: stream(messages, tools)
        P-->>V: text, tool calls
        V-->>C: chunk, tool_call and tool_result events
        alt has tool_calls
            V->>MCP: call_tool_sync(name, args)
            MCP-->>V: ToolResult
            V->>V: append tool result to messages
        else no tool_calls
            Note over V: break loop
        end
    end

    V->>V: parse_output() → extract <think> tags
    V->>S: add_message(assistant)
    V-->>C: done event
    V->>M: store_turns(user, tools, assistant)
```

## Module Index

| Module | Path | Purpose | Init |
|--------|------|---------|------|
| Agent | `agent/core.py` | Carries a turn's model, tools, memory and prompts | Per-request |
| TaskPlanner | `agent/planner.py` | Decomposes tasks into subtasks with goal tracking | Per-request |
| SessionManager | `agent/session.py` | Maintains conversation context across messages | Lazy singleton |
| Context Ledger | `agent/context_ledger.py` | Decides what fits into a turn's prompt | Stateless |
| ContextManager | `agent/context.py` | Writes the digest of a conversation's older turns | Per-pass |
| OutputParser | `agent/output_parser.py` | Extracts `<think>` tags from model output | Stateless |
| Thinking patterns | `reasoning/chat_patterns.py` | Resolves the turn's thinking pattern (directives, pre-call, output floor) | Per-turn |
| Providers | `providers/registry.py` | Model-to-provider resolution, model registry | Lazy singleton |
| MCP | `mcp/client.py` | External tool server connections and execution | Lazy singleton |
| Prompts | `prompts/manager.py` | System prompt composition from profiles + sections | Lazy singleton |
| Memory | `kit/agent_memory/memory/interface.py` | Unified API for episodic/semantic/procedural/working memory | Lazy |
| RecallLayer | `kit/agent_memory/recall/layer.py` | Multi-strategy retrieval (hybrid, HyDE, entity-centric) | Per-query |
| Extraction | `kit/agent_memory/extraction/service.py` | LLM-based entity/fact extraction | Per-consolidation |
| Consolidation | `kit/agent_memory/consolidation/worker.py` | Background jobs for memory processing | Background thread |
| Config | `config.py` | Runtime config persistence to `data/config.json` | Lazy singleton |
| Auth | `auth/` | Optional session auth (root user, bcrypt, Redis sessions) — Phase 17 | Lazy singleton |
| Multi-Agent | `alloy/` | Supervisor + specialist workflow orchestration (Agent Alloy) | Per-request |
| Background | `background/` | Background chat job queue (Redis Streams) + worker | Background thread |
| Management | `management/` | Django management commands (schema init, migrations, auth setup, warmup) | CLI |

## Design Decisions

**Lazy singletons** — Heavy subsystems (MCP, Providers, Prompts) use `@lazy_singleton` to defer initialization until first use. Callers can probe without triggering initialization via `get_if_initialized()`.

**Sync Django + async MCP** — Django runs synchronously. MCP client uses `asyncio` internally. The bridge is `MCPClientManager.call_tool_sync()`, which runs async tool calls on a background event loop thread. The streaming chat endpoint (`agent_chat_stream`) is the only async view.

**Per-request Agent** — Each chat/run request creates a fresh `Agent` instance with its own config. Shared state (sessions, providers, MCP connections) lives in singletons. This keeps the Agent stateless and thread-safe.

**Memory is optional** — All memory operations are wrapped in try/except. The system degrades gracefully when databases are unavailable. `enable_memory=False` skips all memory operations.
