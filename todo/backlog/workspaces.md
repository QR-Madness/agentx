# Workspaces & Document RAG

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)

---

### ⭐ Workspaces & Document RAG (shipped as Projects)

> **Slices 1–2 shipped (v0.21.103–104)** — Slice 1: backend foundation
> (`workspaces`/`documents`/`document_chunks` schema via Alembic `0002`, content-addressed blob store,
> CRUD + multipart upload API, background ingestion parse→chunk→embed→auto tag+summary, quotas). Slice 2:
> two-tier retrieval (`retrieval.py`: manifest catalog + pgvector semantic), three agent tools
> (`workspace_search`/`document_query`/`read_document`, workspace-scoped via the internal-tool context),
> auto `doc` citations, and a stable **workspace-manifest ledger block** so the agent knows its corpus.
> Verified end-to-end by `api/agentx_ai/scripts/rag_e2e.py`. **Slice 3 shipped (v0.21.105)** — client UX:
> Workspaces drawer (`components/workspaces/WorkspacesPanel.tsx`, surface `workspaces`) with CRUD,
> drag-drop/picker upload + live ingest status, and conversation→workspace attach
> (`conversationMeta.workspaceId`); `lib/api/workspaces.ts` (+ FormData support in `core.ts`); the chat
> stream sends `workspace_id`. v1 complete. See `kit/workspaces/` + Development-Notes.
>
> ⭐ **Projects v1 — shipped v0.21.149.** Workspaces surface to users as **Projects**
> (Claude-Projects-style, one entity — the workspace was extended, not wrapped): `description` +
> `instructions` columns (Alembic `0005`; instructions injected every turn as a stable ledger block at
> priority 88, above the manifest), **durable conversation membership** (`workspace_conversations`,
> one project per conversation, `PUT/DELETE /workspaces/{id}/conversations/{conv}`; turn precedence =
> request `workspace_id` > stored membership, self-healing on explicit sends; `ws_home` guarded out),
> the client **Projects hub** (description/instructions editors, conversations list, "new chat in this
> project", Home pinned as personal media), sidebar **project sections** + "Move to project", and a
> one-time localStorage→server membership sync. Also fixed the pre-session meta orphan
> (`setSessionId` now migrates `tab.id`-keyed meta to the session id). **v0.21.150:**
> project **memory channels** (`_project_{ws_id}` = the turn's channel; workflow > project >
> profile; opt-out `memory.project_channels`), agent-facing **project terminology** (manifest
> block + tool descriptions), and a startup **ingestion sweep** for `pending` docs stranded by
> restarts (plus sliced background-timeout embedding + `/reingest`, v0.21.149). **Projects
> follow-ups:** default agent profile per project; multi-workspace projects; project
> archives/templates.
>
> ⭐ **Agent-writable project documents + project prompting — shipped v0.21.161.**
> `create_document`/`update_document` internal tools + `POST/PUT …/documents/text` endpoints
> (service-layer `create_text_document`/`update_text_document`: collision→409-with-id, ETag
> `expected_sha256`, no-op short-circuit, quota `used−old+new`, blob **refcount** on release —
> also fixed the unconditional-delete dedup bug — and a stale-ingest guard). Prompting fix for
> "agent doesn't know projects": builtin `project-collaboration` layer, **always-on**
> `project_identity` ledger block (prio 90; empty projects announce themselves), and the
> model-visible rename finished — **`workspace_search` → `project_search`** with `_TOOL_ALIASES`
> (legacy name + `_internal.workspace_search` profile entries keep working). Client preview/edit
> = Slice C (v0.21.162). **Write-path follow-ups:** lightweight doc version
> history (content-addressing makes retained shas cheap); agent-generated PDFs (fpdf2 +
> markdown) if client-side export proves insufficient; skip Haiku re-enrich on near-identical
> edit-saves; **Google Drive import (long-term)** — seam is the source-agnostic
> `service.upload_document(filename, content_type, raw)`; a future `kit/workspaces/imports/gdrive.py`
> fetches bytes and calls it (MCP OAuth's token-store/callback machinery is reusable; note Google
> does NOT support RFC 7591 dynamic registration — use pre-registered client credentials).
>
> ⭐ **Agent shells spawn *inside* the workspace — shipped v0.21.108** (`kit/shell/`): opt-in
> per project, bubblewrap-jailed `run_command` + path-jailed `write_file`/`read_file`/`list_files`,
> with the workspace materialized into a per-conversation work dir as the CWD (network off, FS jailed, env
> scrubbed). See Development-Notes → "Agent Shells". **Shell follow-ups:** sync agent edits back into the
> workspace; per-agent "Allow shell" checkbox + terminal-style rendering;
> seccomp/egress allow-list; per-command confirmation. **Workspace follow-ups:** code-aware/AST chunking,
> folder/repo ingestion, `web_crawl → workspace`, cross-workspace search, Alloy-team shared workspaces,
> sha256 snapshots/restore.

> **The pattern behind it:** a persistent *workspace* with a searchable **manifest**, and a
> conversation→workspace link that **injects the file list**, so the agent is *aware* of its corpus (a
> mini data-warehouse) rather than blindly semantic-searching a blob.

#### Shipped

- [x] **Workspace as a first-class entity** — a named, persistent container of files + metadata (CRUD),
      **not** per-conversation. A conversation belongs to at most one project
      (`workspace_conversations`); attaching and switching are UI actions.
- [x] **Workspace manifest (the catalog / "data-warehouse index")** — per file `{filename, type, size,
      auto-generated tags, short summary}`, kept queryable. Retrieval is **two-tier** (`retrieval.py`):
      (1) **manifest search** by filename/tag/summary → the right *file*; (2) **semantic chunk search**
      → the right *passage*.
- [x] **Manifest injected into context (stably)** — the project's **file list** rides the ledger as a
      **stable** block (names, tags and short summaries, bounded), so the agent always knows *what it
      has* before retrieving.
- [x] **Ingestion** — multipart upload → parse (pdf/text/md/code) → **chunk** → **embed** → **pgvector**
      (`document_chunks`), then **auto-tag + summarize** into the manifest row. Files are added in the
      Projects hub, or from a chat through the Relay.
- [x] **Retrieval tools + citations** — `project_search` (manifest), `document_query` (semantic chunks),
      `read_document` (paginated); a `document_query` hit auto-captures a `citation` exhibit
      (`source_type: "doc"`) → the conversation's **Sources**.
- [x] **Storage + quota** — **three-store separation** (no bytes in Postgres): **(1) bytes → a blob
      store** on local disk, content-addressed by **sha256** (dedup + integrity), at
      `${AGENTX_DB_DIR:-./data}/workspaces/{workspace_id}/{sha256}`; **(2) manifest/metadata →
      Postgres** (`workspaces` + `documents`); **(3) vectors → Postgres + pgvector**
      (`document_chunks`, ivfflat index). A per-workspace byte quota, a per-file size limit and a
      file-type allow-list are enforced at upload.
- [x] **Follow-ups that have landed** — the Memory drawer names a project's channel after the project
      (`Project: <name>`); documents can be renamed (`PATCH …/documents/{id}`, the hub and the
      `rename_document` tool); "Allow shell" is a switch on each project in the hub.

#### Still open

- [ ] **Drop zone in the chat composer** — files reach a chat through the Relay's file picker today; the
      Projects hub has the only document drop target.
- [ ] **S3-compatible blob store** — e.g. a **MinIO** container in `docker-compose` on the production /
      multi-cluster path (Phase 17 `prod:*`/`cluster:*`). Callers only see an opaque `storage_key`, so
      the store can be swapped behind `storage.py`.
- [ ] **Per-user quotas** — the byte budget is per workspace only.
- [ ] **`workspaces` in `task db:init` and `db:status`** — the directory is created on the first upload
      instead, and `db:status` lists containers only.
- [ ] **A project shared by an Agent Team** as a common knowledge base.
- [ ] *(later)* code-aware/AST chunking, folder/repo ingestion, `web_crawl` → workspace (crawl a site
      *into* a workspace), cross-workspace search.
- [ ] *(future)* **Content-addressed store doubles as snapshots / restore points** — because blobs are
      keyed by sha256 (Git-like), a "snapshot" is just a manifest of hashes and **incremental snapshots
      are cheap** (only changed blobs written). Generalizes today's bespoke snapshot/restore
      (`eval_consolidation --snapshot`, memory export/import) into one uniform primitive across **config
      + memory graph + workspaces + genomes**. This is the **safety net for the meta-layer**: it's what
      makes the autonomy envelope / evolution *reversible* (the parents can experiment because a bad
      mutation rolls back). Ties [[autonomy-envelope]] ↔ restore.

