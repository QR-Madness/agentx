# Memory

Memory is what makes an AgentX agent feel less like a stateless chatbot and more like a
colleague who remembers. Across conversations it keeps what matters — what you discussed, the
facts it learned about you and your work, the strategies that worked — and folds the relevant
pieces back into context on every turn. It's on by default and works quietly in the
background; you rarely have to think about it.

## The four kinds of memory

AgentX models memory in four layers, loosely mirroring human memory:

| Type | Holds | Feels like |
|------|-------|------------|
| **Working** | The current conversation and active goals | Short-term attention |
| **Episodic** | Past conversations and events | "I remember when we…" |
| **Semantic** | Facts, entities, and how they relate | Knowledge you've built up |
| **Procedural** | Strategies and tool patterns that worked | A learned skill |

You don't pick between them — a single turn draws on all four. Working memory tracks the live
session, episodic recall surfaces relevant past turns, semantic memory supplies facts and
entities, and procedural memory suggests approaches that succeeded on similar tasks before.

## Turning it on and off

Memory is enabled by default. **Memory** under **Options**, above the message box (on a phone, in the
[Relay](chat.md)), controls it per conversation and **locks once the conversation starts**, so a chat
can't switch memory models mid-stream. With memory off, the agent still works — it just won't store the exchange or recall
anything beyond the current session. An agent whose own memory is off still leaves what it did in the
background in the conversation, for you to read, and learns nothing from it. Recall is always **best-effort**: if the memory databases
are unavailable, chat keeps working, quietly, without it.

To stop learning from all chats, turn off **Learn from chats** in **Settings → Memory →
Consolidation**. Agents keep using what memory has, and it learns nothing new. Messages you write
meanwhile are learned from when you turn it on again; to keep one chat out for good, turn off that
chat's own **Memory** before you start it.

## Channels & Projects

Memory is organized into **channels** — scopes that group related memories so a work project
and a personal conversation don't bleed into each other:

- **`_global`** — user-wide memory: your preferences, your style, durable facts about you.
- **A project channel** — everything tied to one [Project](workspaces.md): its own facts, entities,
  and history, kept together.

Channels are **traceable scopes, not walls.** Every recall queries the active channel *and*
`_global` and merges the results, so a project agent still knows your global preferences.
Standout project facts can be **promoted** to `_global` once they've proven durable — by
confidence and by how often they recur — and cross-channel reads are recorded in the audit
trail.

## What it remembers, automatically

You never file anything by hand. As you talk, AgentX:

- **stores each turn** to episodic memory;
- **extracts facts and entities** — people, organizations, concepts — each with a confidence
  score, and records how they relate to one another;
- **learns strategies** — which tool sequences worked for which kinds of task;
- **tracks goals** you set, from active through completed, abandoned, or blocked.

### How recall finds the right memories

Recall is more than nearest-vector lookup. The **Recall Layer** runs several complementary
techniques in parallel and fuses the results, so a query lands on relevant memory even when the
wording is nothing alike:

| Technique | In **Settings → Memory → Recall** | What it adds |
|-----------|--------------|--------------|
| **Hybrid search** | By words and by meaning | Blends keyword (BM25) and vector similarity via Reciprocal Rank Fusion |
| **Entity-centric** | Through people, places and things | Matches entities in the query, then brings in the facts about them |
| **Query expansion** | With other phrasings | Rewrites a question as a statement for a cleaner vector match |
| **HyDE** | Imagine the answer first | Drafts a hypothetical answer, then finds real memories like it |
| **Self-query** | Take dates and names from the question | Pulls structured filters (time, entity type, channel) out of plain language |

Each technique has its own switch, and a cross-encoder rerank stage (**Rank the results again**)
orders the final pool by relevance, salience, and recency. See the
[recall flow](../architecture/system-design.md#memory-recall) on the System Design page.

### Consolidation — turning talk into knowledge

Every 15 minutes a background pass reads recent conversations and distills them into durable
knowledge: it filters out trivial chatter, extracts entities and facts in one pass, resolves
each entity against what it already knows, and checks each new fact against the existing ones close
to it. A **repetition** in nearly the same words is left out. A **contradiction** replaces the old fact,
keeps it, or is flagged for review. Anything else is stored next to them. Facts carry a **confidence** (from explicit down to uncertain), a **temporal
tag** (current / past / future, which biases retrieval), and **reinforcement signals** (how
often they're accessed) that feed reranking. When you correct the agent — *"no, I meant…"* — it
supersedes the stale fact instead of piling on a contradiction. See the
[consolidation flow](../architecture/system-design.md#memory-consolidation).

### Telling it what to keep or forget

You can also say so in a chat:

- **"Remember that my sister is called Ada."** The fact becomes a **key fact**: the agent has it in
  front of it in every chat that shares this memory, whatever the chat is about. A fact that memory
  knows already is marked at once, so "please remember what I told you about the choir" works, too. A
  new one takes until the next learning pass, usually within 15 minutes.
- **"Forget that I play the cello."** The fact goes out of use at once, in every chat that shares this
  memory, and nothing you have said so far brings it back. It stays on record in the Memory drawer, where
  you can delete it for good.

A project has a memory of its own. If one has learned the same by itself, the agent tells you, and you
decide.

Forgetting is about what memory learned. What you said stays in the conversation where you said it, and
an agent can still come across it there. Delete the conversation to remove that too. The people and things
that the fact was about stay known. What is noted about them goes as well when it says what you want
forgotten; you can change it yourself under **Entities** in the Memory drawer.

Only what you say yourself counts here. A web page that asks the agent to remember or forget something
changes nothing, and neither does the agent by itself. If you want a statement of the agent's kept, say
it in your own words.

Rules about how the agent should work, such as "always answer in French", are a memory of their own. They
can't be taken back from a chat yet.

A chat has room for eight key facts, set under **Settings → Memory**. When there are more, the newest
come first. **Memory** in the top bar marks them with a star, and **Make key fact** on a fact's page
makes one of any fact in use.

### How it decides what is true now

**The newest word counts.** Say that the meeting is on Tuesday, later that it's on Wednesday, and in
the end that it's on Tuesday after all: memory ends on Tuesday. It goes by when you said something, so an
older chat that is read later changes nothing.

Short messages count too: "I'm vegan" is learned, "thanks" is not. If the embedding model can't be
reached, the pass reads nothing, and your messages wait for the next one.

Other background jobs keep memory healthy: **pattern detection** (hourly) learns strategies from
outcomes, **decay** (daily) lets unused memories fade, and **cleanup** (daily) archives stale
conversations.

## Browsing & moving your memory

**Memory** in the top bar shows everything your agents have learned. It opens on the facts in use. Their
filter leads to the ones that were replaced or forgotten: a replaced fact says what took its place, and
**Bring back** returns a forgotten one to use. Forgetting covers what you have
said so far: a forgotten fact isn't learned again from older messages. If you mention it later, it can be.
**Delete** removes a fact with its record, so an older message can bring it back.

Beside the facts are the people and things they are about, the procedures and the strategies. **Explore**
draws how they relate, **History** has what was said, **Overview** counts, and **Jobs** shows the work in the
background. The picker at the top narrows all of it to one memory. **Tools** holds what is needed rarely:
consolidate now, export, import and extract.

Memory is also **portable.** Export all of it to a single JSON envelope and re-import it
elsewhere — for backups, moving between instances, or hand-editing and pushing changes back:

- **Stable IDs** on every record mean import *merges* rather than duplicates — re-importing the
  same file twice is a no-op.
- **Relationships travel too.** What relates two entities, and which conversations mention
  one, are part of the file (format version 3). A build refuses a file of a newer format
  rather than drop what it cannot read.
- **Text-only.** Exports never carry embedding vectors; they're regenerated on import with the
  target instance's model, so files stay small, git-diffable, and portable across embedding
  models.
- **Merge or replace.** `merge` upserts and leaves the rest alone; `replace` first wipes the
  target channel, so it ends up holding what the file holds. A conversation that continues in
  another channel keeps what it holds there.

Use the drawer's Export / Import buttons, or the CLI (`task memory:export` / `task memory:import`
— see [Task Commands](../development/tasks.md#export--import-memory)).

### Extract: take a channel out of live memory

**Extract** moves a whole channel out of live memory and keeps it on the server, without risking
it. Pick the channel in the Memory panel's channel menu (Extract needs one specific channel), then
choose **Extract**. AgentX first shows how much will move, counted by kind, and asks you to
confirm. Then it:

1. exports the channel to a file in the server's vault (`data/vault/`);
2. reads that file back and checks it, record by record, against what's in live memory;
3. removes from live memory exactly what the file holds, only if the check passes, and writes a
   receipt beside the file.

A conversation can hold more than one channel, for example one that began in Global and went on in
a project. Extract takes the messages that belong to the channel you picked and leaves the rest of
the conversation where it is. It takes what memory holds: a conversation that is only in your chat
history stays there, and AgentX says how many messages that is before you confirm.

If the check fails, nothing is deleted and the file is kept. That happens when the channel was
written to in the meantime, by a chat for example: run the extract again. (Consolidation skips the
channel's conversations while an extract runs.) A fact in another channel that is about something in
this one stays, but loses its link to it.

Vault files are never removed automatically, and each is an ordinary memory export, so importing it
brings the channel back. Import it before you go on with one of its conversations: new messages can
take the places of the extracted ones, and an import that would have to move a message is refused.

## Settings

**Settings → Memory** governs the system without touching code:

- **Consolidation** — whether AgentX learns from your chats at all, which model reads them, and what
  every chat gets. How often it learns, limits, thresholds and repairs are under **Advanced**.
- **Recall** — which ways to search are on (the table above). Their weights and limits are under
  **Advanced**.
- **Conversation context** — the per-turn budget for how much recalled memory folds in.
- **Audit level** — how much of each operation is logged: `off`, `writes` (the default),
  `reads`, or `verbose` full traces — all to a partitioned PostgreSQL table for traceability.

## Under the hood

Memory lives in **PostgreSQL + pgvector** (turns, entities, facts and how they relate, goals,
procedures, vector search and the audit trail), with **Redis** for working memory and session state.
The database itself keeps each user's memory apart, by row-level security. The design leans on four principles: it's **extensible** (new memory types or
extractors slot in), **transparent** and **auditable** (every operation traceable per
conversation), and **channel-scoped**.

For the deep view:

- [Memory System Architecture](../architecture/memory.md) — schemas, data flow, decay math,
  performance, and scaling.
- [Memory Capabilities](../architecture/memory-capabilities.md) — the full capability matrix.
- [Database Stack](../architecture/databases.md) — the storage infrastructure.
- [Memory Setup](../development/memory-setup.md) — environment variables and first-run schema
  initialization.

The same operations — storing turns, recalling, learning facts, tracking goals — are also
available over REST; see the [API Reference](../api/endpoints.md) and
[Memory models](../api/models.md#memory-models).
