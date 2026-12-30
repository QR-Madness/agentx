# Chat

Chat is the everyday way you work with an agent — a multi-turn conversation with memory,
tools, and live streaming. You talk, the agent thinks and acts (calling tools when it needs
to), and everything it does streams back as it happens.

## Talking to an agent

Type your message in the **message box** and send. The agent you're talking to is shown right
beside it — switch agents there, or `@-mention` another to hand it a single turn. Each turn, the
agent recalls relevant memory, composes its prompt, and works through a tool-use loop until it has
an answer.

### The Relay — the conversation's command center

The **Relay** <span class="ax-icon ax-icon--orbit" aria-hidden="true"></span>, opened from the
button beside the message box, holds what you can do with *this* conversation:

- **Attach or record:** an image, an audio clip, a voice note, or a file for the agent to search.
  In a chat without a [project](workspaces.md), adding a file starts one.
- **Conversation:** its project, its goals, decisions and threads, **Rewrite draft** for the
  message you're writing, and **Generate chat title**.
- **Background:** run the next message in the background, and collect the runs that have finished.

Above the message box you pick the agent. **Options**, beside it, sets how this chat runs: its
**model**, **Memory** on or off, whether the agent may hand work to its
[teammates](multi-agent.md), and its [thinking](reasoning.md) (the thinking patterns and Research
Mode). What you change stays in view beside the button. The agent you pick is the same in all your
chats. The rest applies to this conversation only.

!!! note "On mobile"
    There is no room for this row on a phone, so the Relay has the options there, as its first
    group: **Chat controls**. The agent is the picture beside the message box.

## Reading a turn

The answer is the main thing on the page. What the agent did to reach it sits above the answer as
quiet one-line rows, and each row opens when you want the detail:

- **Memory** — what recall supplied for this turn: how many past turns, facts and entities. Open it
  to read them.
- **Thinking** — the agent's reasoning, when the model shares it. It streams in amber while the
  agent is still reasoning, then folds to one line.
- **Tool calls** — one row per call, under a plain name (**Web search**, **Working note**,
  **Read document**) with its main argument, and how long it took if that was a second or more.
  Two or more calls in a row fold into a single **Ran N tools** row. Open a call for its arguments,
  the function name the agent called, and a button for its full output. A tool from a connected
  server keeps the name its server gave it.

An answer that uses tools on the way stays one answer, with the agent's picture and name at its
start. Color marks state only: a call that **failed** is the one row that stands out.

**Pictures from the web** wait for you. In a picture's place is a button that names its site, such as
**Show pictures from example.com**, and shows that site's pictures in this message. Loading a picture
tells its site that somebody is looking at it, and an answer can repeat a picture from any page the
agent has read, so nothing goes to another site before you agree. If a site passes the request on to
another one, you are asked about that one, too. Your server fetches the picture, from public addresses
only; one in your own network opens in the browser instead. The same holds for a Markdown file that
you open in a project. A diagram never loads anything from another site, and one that is built around
such a picture is not drawn.

Under the answer, a footer names the model and gives the tokens, the estimated cost and the time
taken. Copy and the other message actions appear when you point at the answer; on a touch screen
they are always there.

## Streaming, and picking up where you left off

Responses stream in token by token, and the run is **detached from your connection** — it keeps
generating on the server and saves its turns even if you close the tab or drop your network.

Walked away from one? Any run still going shows up for you to **resume** — in the Relay's runs
inbox and atop the conversation list — so you can jump straight back into it, live.

!!! tip "Background sends"
    Turn on **Run next message in background** in the Relay before you send, and the turn runs
    detached from the start — fire off a long task, close the tab, and collect the result from the
    Relay later. It works while the agent is still answering, too: the message then runs on its own,
    and doesn't wait for that answer or steer it. Only text can go to the background.

## Sessions & memory

A **session** carries context across the turns of one conversation — keep chatting and the agent
sees everything said earlier in it.

With **Memory** on (the default), each turn also reaches beyond the current session: the agent
saves the exchange to [memory](memory.md) and recalls relevant past turns, facts, and strategies to
fold into its context. Memory is best-effort — if its databases are unavailable, chat still works,
just without recall.

## Under the hood

A turn is a single streaming pipeline. Everything above is what it looks like; here's what it
does — the full [chat-turn sequence diagram](../architecture/system-design.md#the-chat-turn) lives
on the **System Design** page.

### Two modes

- **Simple chat** — the everyday path: direct provider completion with a tool loop, no
  planning. Flow: prompt composition → provider completion → tool-use loop → output parsing →
  memory storage.
- **Full agent** — the complete pipeline with task planning and reasoning. Flow: task
  decomposition → reasoning-strategy selection → execution → memory storage.

### Prompt composition

Each request composes a system prompt from the **global prompt** (core persona, always applied),
the auto-generated **MCP tools prompt**, the selected **profile's sections** (via `profile_id`),
and the injected **memory context**. See [Prompts](prompts.md) for the full layering.

### Tool-use loop

When MCP servers are connected, their tools are exposed to the model as function-calling tools,
and the agent loops:

1. The provider returns a completion with `tool_calls`.
2. The agent executes each tool call.
3. Tool results are appended as tool messages.
4. The provider is called again with the updated messages.
5. Repeat until there are no more tool calls, or `max_tool_rounds` (30) is reached.

### Output parsing

Any `<think>…</think>` content the model emits is split out into the message's **thinking**
(what powers the thinking bubble); the remaining text becomes the visible **answer**.

### Building on the API

Everything above is available programmatically, too. The REST contract — request schema,
streaming (SSE) events, and the re-attach / cancel mechanics for detached runs — lives in the
[API Reference](../api/endpoints.md) and [Streaming & Detached Runs](../integrate/streaming.md).

## Related

- [Agent Profiles](agent-profiles.md) — configure the agent you're chatting with
- [Prompts](prompts.md) — the prompt composition system
- [Connectors & Tools](mcp.md) — tool integration
- [Memory](memory.md) — the memory system
