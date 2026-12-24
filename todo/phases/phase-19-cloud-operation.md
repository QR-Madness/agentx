# Phase 19 — Cloud Operation ("Cloud Mainframe")

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)

---

## Phase 19: Cloud Operation (Planned)

> Run AgentX clusters in the cloud (Fly.io / AWS / one big box) so clients anywhere can
> connect, with a **memory-bundle ingest** flow: a user exports their memory locally,
> uploads the bundle to a freshly provisioned cloud cluster, and picks up where they
> left off. Grounded in the 2026-07-04 scaling assessment (cost projection + bottlenecks);
> chip away slice by slice — each slice is independently shippable.

### What we already have (the head start)

- `POST /api/memory/export` / `import` (`kit/agent_memory/portability/`) — text-only JSON
  envelope (conversations/turns, facts, entities, strategies, goals, tool invocations +
  the transcript), stable-id MERGE import, **embeddings regenerated on import** (records
  `embedder_info`), per-user + optional channel scope. The right foundation for ingest.
- Cluster provisioning is scripted (manager, ADR-10; per-cluster compose projects), the
  gateway ships shared-secret auth + rate limiting + cloudflared tunnel overlays, boot is
  a fast single-process bootstrap (`manage.py bootstrap`), and the client already does
  multi-server (`ServerContext`, per-server settings) with version/protocol guards.
- Auth is multi-user-capable plumbing (PG `agentx_auth` + Redis sessions) and the memory
  tables confine **every** query to one user by row-level security — but the app resolves `user_id="default"`
  everywhere in practice. That gap is the fork between per-tenant and shared tenancy.

**Not in the envelope today** (portability gaps): workspace blobs + document chunks (the
RAG three-store), agent profiles (`agent_profiles.yaml`), `config.json`, prompt layers,
conversation meta.

### Deployment shapes (in order of effort)

1. **One big box, many clusters** (~zero code): a large host (Hetzner CPX41-class
   ~€28/mo or EC2 t3.xlarge ~$120/mo) running the existing manager with N isolated
   clusters, each behind its own tunnel/gateway port. ~3–5 active tenants per 16 GB
   (the API process with its local models is the RAM constraint). The friends-and-family alpha shape.
2. **Per-tenant Fly apps** (moderate): one app per tenant (api/postgres/redis
   machines on volumes, private networking, Fly proxy TLS). `autostop/autostart` on the
   API machine is the cost lever (the largest resident model, NLLB-200, was removed 2026-12-22).
3. **Shared multi-tenant stack** (most code, the real cost win): one API fleet + shared
   PG/Redis keyed by `user_id`. Marginal tenant ≈ storage + embeddings (pennies).
   Requires 19.4.

### The memory store and tenancy

- **One database.** Memory, transcripts and accounts live in PostgreSQL (ADR-21), so a deployment has
  one stateful database to provision, back up and price, and any provider with `vector` and `pg_trgm`
  is a candidate. Provider notes and prices:
  [memory-store-consolidation.md](../backlog/memory-store-consolidation.md#provider-notes).
- **Isolation is the database's.** Every memory table forces row-level security: a query sees the
  rows of the user it named, and nothing if it named nobody. What a shared stack still needs is the
  same for the transcript, and a login role that is not a superuser
  ([known-future-issues.md](../known-future-issues.md)).
- **Open:** per-tenant instances that suspend, or one shared instance (the plan's open question 4).
  The schema supports both.

### Ingest flow (bundle → fresh cluster)

```
client                    control plane                   tenant cluster
  │ upload bundle ────────► S3/R2 presigned URL
  │                         │ provision (Fly API / manager / Terraform)
  │                         │ boot: manage.py bootstrap (seconds)
  │                         │ POST /api/memory/import ◄─ pull bundle
  │                         │   └─ async job: MERGE → re-embed all text
  │ poll /api/jobs/{id} ◄───┘
  │ connect (multi-server entry: https://{tenant}.… + token)
```

Re-embedding is the only expensive ingest step — trivial via API embeddings; hours on
shared-CPU local BGE-M3. **Cloud embedding is locked to `baai/bge-m3` via OpenRouter**
(`EMBEDDING_PROVIDER=openai` + `EMBEDDING_BASE_URL=https://openrouter.ai/api/v1`, shipped
with the batching PR): same model + 1024 dims as local ⇒ one vector space everywhere — a
cluster can switch local↔cloud without re-embedding, and mixed vectors coexist in one
index. At $0.01/M tokens, 100k items × ~100 tok ≈ 10M tok ≈ **$0.10**. Import batches
re-embeds in 128-text chunks (`_IMPORT_EMBED_CHUNK`). The envelope's `embedder_info`
re-embed plumbing remains the fallback for any future model/dimension change.

### Cost projection (approximate, per always-on tenant cluster)

| Component | Fly.io ~/mo | AWS Fargate ~/mo | Notes |
|---|---|---|---|
| API (2 vCPU shared / 4 GB) | ~$24 | ~$72 | Fly autostop cuts 50–70% |
| Postgres (1 GB + vol) | ~$8 | ~$30 (RDS t4g.micro ~$15) | Supabase/Neon free tiers viable |
| Redis (256 MB) | ~$3 | Upstash paygo ≈ $0–2 | sessions/runs/sidecars |
| TLS/ingress | $0 (Fly proxy) | ALB ~$18 + LCU | ALB idle timeout must be ≥600s for SSE |
| **Total / tenant** | **~$32–42** (≈$18–23 w/ autostop) | **~$80–120** | the 2026-07 estimate less its Neo4j row |

**Autostop does not apply to the stateful half (verified against Fly pricing, 2026-09-20).**
Fly bills volumes at $0.15/GB/mo of *provisioned* capacity "whether they are attached to a Machine
or not, including when an attached Machine is stopped", plus $0.15/GB/30d of rootfs for each
stopped Machine. A per-tenant cluster's PG volume + three machine rootfs floors
a **fully dormant tenant at roughly $2/mo** (the 2026-09-20 estimate of $3–4 less Neo4j's 10 GB
volume and its rootfs) — autostop cuts the compute, never the storage. The
per-tenant machine rate above remains accurate (shared-cpu-4x/4GB = $23.66), so the
"~$18–23 w/ autostop" figure holds for an *active* tenant and understates the cost
of an idle roster: 100 dormant users ≈ $200/mo before a single request. This is the strongest
argument for 19.4 over 19.3 — and it is also the lock-in, since those economics are Fly's pricing,
not a portable property of the workload.

Shape 1: ~$30–120/mo total for a handful of tenants. Shape 3: fixed ~$100–200/mo floor,
marginal tenant <$1/mo + their LLM spend. **LLM/API usage dwarfs hosting in every shape**
— metering per-user spend (existing `usage_ledger` + `/metrics/usage`) is the control lever.

### Measured resource budget (2026-10-11 — dev machine, real dev data)

| Component | Resident | When resident | Lever |
|---|---|---|---|
| ~~NLLB-200-distilled-600M + language detection~~ | ~~3.03 GB~~ | — | **removed 2026-12-22** (the Translation kit) |
| Docker Desktop VM (Linux only) | **~2.0 GB** above the containers | whenever Desktop runs | native Docker Engine has no VM |
| bge-m3 local embedder | **1.44 GB** (lower bound) | default — `embedding_provider=local` | cloud bge-m3 is already vector-compatible |
| ~~Neo4j~~ | ~~0.87 GB~~ | — | **removed 2026-12-24** (ADR-21) |
| python + torch + transformers | **0.68 GB** | always — solely because models run in-process | torch-free runtime if the models move |
| ms-marco-MiniLM reranker | 0.04 GB | default on | — |
| Postgres + Redis | 0.12 GB, measured before memory moved to PostgreSQL | always | — |

*Method:* per-model RSS deltas with every model held at once (`HF_HUB_OFFLINE=1`, one warm-up
inference each); containers via `docker stats` at idle; VM via host `ps` (qemu RSS contains the
containers, so the tax is qemu minus their ~1.0 GB). Embedding-heavy models are **lower bounds**:
weights are memory-mapped and only touched vocabulary rows become resident, so bge-m3 grows toward
~2.3 GB with diverse text.

### Bottlenecks (ranked)

1. ~~**Translation models**~~ — **gone (2026-12-22).** The Translation kit, the largest consumer
   measured (3.03 GB once loaded), was removed: NLLB-200's license is non-commercial and the chat model
   translates ([Decisions.md](../../Decisions.md), "Rejected").
2. ~~**Neo4j**~~ — **gone (2026-12-24).** PostgreSQL is the only memory store (ADR-21), so one
   database engine carries a tenant's memory, transcripts and accounts.
3. **SSE through cloud proxies** — Fly proxy fine; AWS ALB default 60s idle timeout kills
   quiet streams (rounds can go minutes between events). Raise timeout + rely on detached
   runs/re-attach; a periodic SSE heartbeat comment would make it bulletproof.
4. **Local embeddings** — solved for the *cloud profile* (OpenRouter bge-m3 via
   `EMBEDDING_BASE_URL`, vector-compatible with local; see Ingest flow above). But the **default**
   is still `embedding_provider=local`, so every self-hosted API process carries bge-m3 at 1.44 GB+.
5. **Agent Shells** — `container` backend needs dind (EC2/Fly-machines only, never
   Fargate); bubblewrap needs privileges PaaS won't grant. Cloud clusters ship
   `allow_shell` off (already the default); treat shells as an EC2-only feature.
6. **File-based state** (`config.json`, `agent_profiles.yaml`, prompt layers, `data/`
   bind mounts) — pins a tenant to one node/volume. Fine for shapes 1–2; the main
   migration item for shape 3 (→ PG).
7. **Single background worker + single-process bootstrap** — fine per tenant; the shared
   stack eventually wants the `chat_jobs` worker split from the web process.

---

### 19.1 Shape 1 — one big box, manager-packed (config, not code)

- [ ] Provision a large host; run the manager + N isolated clusters, one tunnel each.
- [ ] Document the per-tenant resource curve observed (RAM/CPU/disk per active tenant)
      to calibrate 19.3/19.4 sizing.
- [ ] Backup/restore runbook: volume snapshots + `memory/export` as the logical backup.

### 19.2 Cloud-profile prerequisites (needed by every later shape)

- [x] **19.2.1 Lazy/optional translation** — resolved by removal (2026-12-22): the Translation
      kit is gone, so there is no flag to build and nothing to unload.
- [ ] **19.2.6 Footprint track — torch-free inference** (research:
      [2026-10-torch-free-inference-research.md](../research/2026-10-torch-free-inference-research.md)).
      Two separate problems, with separate fixes:
      - **Image size — the install funnel.** ✅ **Slice 0 shipped `[v0.21.273]`** (ADR-19): torch moved
        into `cpu` (default) / `gpu` dependency groups; `:latest` is CPU-only and `:latest-gpu`
        carries CUDA 12.8, selected by `docker-compose.gpu.yml`. Measured: the Python dependency
        layer **7.97 → 1.73 GB**, every other layer unchanged; estimated pull **~4.4 → ~0.65 GB**.
        *Correction:* the "13.1 GB" figure — and the "other ~5 GB outside the Python layer" once
        noted here — was Docker Desktop's accounting, which counts compressed blobs *plus* the
        unpacked snapshot. The real image was ~8.5 GB unpacked; its non-Python layers are ~0.5 GB.
        `[v0.21.274]` moved the pin to **torch 2.11.0** (the `torch.load` `weights_only` bypass,
        PYSEC-2026-2286, sat on bge-m3's pickled `.bin` load path); the `gpu` group stays CUDA 12.8.
      - **Security debt this track retires.** The transformers 4.x advisories triaged in
        `security/audit-allowlist.toml` (ADR-20) clear when the steps below drop transformers, or
        with a transformers 5 migration, whichever lands first.
      - **Resident RAM** (measured budget above), ordered so the vector index is touched last:
        1. ~~Language ID → fastText lid.176 / GlotLID~~ — moot: the detector served only
           translation and went with it (2026-12-22).
        2. Reranker → fastembed `TextCrossEncoder` (ONNX). Already 0.04 GB; the point is losing torch.
        3. ~~NLLB → CTranslate2 `int8_float32`~~ — moot: NLLB was removed (2026-12-22).
        4. bge-m3 → ONNX int8 **with the embedding table quantized** (include `Gather`; Linear-only
           int8 stalls near 1.3 GB). Shadow index, an `eval_recall` recall@10 gate, then re-embed
           through the portability envelopes. Re-check cloud↔local parity: int8 is ~0.999, not 1.0.
        5. Optional — EmbeddingGemma-300M A/B on `eval_recall`: 62.49 vs 54.60 multilingual retrieval
           (MMTEB v2, Google's own paper) at about half the size. It breaks cloud parity outright, so
           the cloud path would need a provider for it too.
      Once 2 and 4 land, torch leaves the dependency set entirely.
- [ ] **19.2.2 Async memory import** — `/api/memory/import` becomes a `/api/jobs/*` job
      (it's synchronous today): progress reporting, size limits, and validation of the
      envelope's `embedder_info` against the target cluster's embedding config
      (dimension mismatch = known pgvector failure mode).
- [ ] **19.2.3 A wider envelope** (memory's own is at version 3) — fold in agent profiles, prompt layers, config,
      conversation meta; optional sidecar tarball for workspace blobs + document
      re-ingest. (Profiles/config are trivial YAML/JSON; blobs are the bulky part.)
- [ ] **19.2.4 SSE heartbeat** — periodic comment frame on `/agent/chat/stream` so idle
      proxies (ALB) can't kill a quiet round.
- [ ] **19.2.5 OpenRouter account linking (OAuth PKCE)** — OpenRouter is the *primary*
      provider, yet first-run setup still means "go generate an API key by hand" — the
      worst possible cloud-onboarding step. Replace it with a guided link flow
      ([OpenRouter OAuth docs](https://openrouter.ai/docs/guides/overview/auth/oauth)):
      the client opens `https://openrouter.ai/auth?callback_url=…&code_challenge=<S256>`,
      the user approves in their browser, and the callback `code` is exchanged
      (`POST https://openrouter.ai/api/v1/auth/keys` `{code, code_verifier,
      code_challenge_method}` → `{key}`) for a **fresh app-provisioned key** stored as the
      cluster's `providers.openrouter.api_key` (the existing per-server seam — nothing
      downstream changes). The exchange is secret-less PKCE, so no server-side app secret.
      **Detach**: one-click unlink deletes the stored key (point at openrouter.ai/keys for
      full revocation) — the account link is never load-bearing. **Credits badge**: a linked
      key lets us poll the key-info/credits endpoints (`GET /api/v1/auth/key`,
      `GET /api/v1/credits` — verify exact shapes at build time) and badge remaining
      credits in Settings → Providers (surfacing "you're about to run dry" *before* the
      keyed-but-broke fallback dance). Callback shapes to design: web/PWA = normal
      redirect; Tauri = localhost loopback or deep link; cloud cluster = gateway domain.
      Useful in every deployment shape, vital for 19.3+ tenant onboarding.

### 19.3 Shape 2 — per-tenant Fly apps

- [ ] Fly app template (api/pg/redis machines + volumes + private networking);
      provisioning driver (Fly Machines API) — could live in the manager as a new
      cluster backend.
- [ ] API machine autostop/autostart; measure cold-start.
- [ ] Bundle-ingest control-plane flow (presigned upload → provision → import job →
      ready signal → client multi-server entry).

### 19.4 Shape 3 — shared multi-tenant stack

- [ ] Session → `user_id` threading everywhere `"default"` is assumed (chat stream,
      workspaces Home store, jobs, metrics).
- [ ] File-state → PG migration: per-user agent profiles, prompt layers, config.
- [ ] Row-level security on the transcript (`conversation_logs`), as the memory tables have it, and a
      login role that is not a superuser (see [known-future-issues.md](../known-future-issues.md)).
- [ ] Per-user rate + spend limits over `usage_ledger`.
- [ ] Split the background worker from the web process; scale independently.

### 19.5 The memory store (settled)

> **Decided 2026-11-12 (ADR-21), carried out 2026-12-24 (v0.21.340).** Memory lives in plain
> PostgreSQL tables (no Apache AGE), with row-level security by user, and Neo4j is gone. Plan and
> slices: [memory-store-consolidation.md](../backlog/memory-store-consolidation.md). It re-measured
> the audit below and corrected it: recall's vectors and full-text index were in Neo4j (6 vector
> indexes, 3 full-text), with one bounded variable-length traversal, 25 relationship types and 188
> Cypher strings. The item below is kept as the record of how the question was framed.

- [x] Research slice: migrate the graph to Postgres (Apache AGE or relational adjacency)
      — deletes the RAM floor, the licensing constraint, and a stateful service.
      **Closed 2026-11-12:** relational tables, not AGE. The migration itself is tracked in the
      plan, not here.
      **Cypher audit done 2026-09-20:** the workload is not graph-shaped — **0** variable-length
      paths, **0** `shortestPath`, **0** `gds.`, 5 APOC calls; all 20 relationship types are
      single-hop parent/child or labelling edges. Port size: **173 raw `MATCH` sites** and **9
      Neo4j-only node labels** (`Entity`, `Fact`, `Goal`, `Strategy`, `Procedure`, `Topic`,
      `Preference`, `Outcome`, `AgentParticipant`) — `Conversation`/`Turn`/`Tool`/`ToolInvocation`/
      `User` are already mirrored in Postgres, which also already holds the pgvector index.
      Migration tool already exists: the portability envelopes are text-only and regenerate
      embeddings on import.
      **Do not decide this on the audit alone.** What the graph is *for* is unbuilt: Memory-Roadmap
      §3.6 (Personalized PageRank) and §3.7 (Leiden community summaries) are the planned fix for
      multi-hop recall, the weakest category in the golden set. Both are *algorithm* capabilities,
      not *storage* capabilities, on a ~10⁴-node per-user graph. **Gate:** the PPR spike in
      [memory-recall.md](../backlog/memory-recall.md) settles it empirically — build §3.6
      out-of-store, measure it, and let the result decide this slice.
      Sequencing note: if the graph does move, do it **before** 19.4, not after — fail-closed tenant
      scoping is far cheaper on Postgres (RLS enforces it at the engine) than as an audit of 173
      Cypher sites, so doing 19.4 first means paying for scoping twice.
