# A calmer interface

> Part of the AgentX TODO — index: [Todo.md](../../Todo.md)

---

### The audit (2026-12-21)

**The brief:** make the interface more professional, better tuned, and less overwhelming to look at.

**How it was done:** a scratch instance on made-up data (six conversations, 46 facts, 10 entities),
walked at 1440×900 and at phone width: Start, Dashboard, the chat page, the composer's Relay,
Memory, Settings, Connectors & Tools and the command palette.

**The finding in one line:** no surface is badly built. What tires the eye is that almost
everything is emphasized at once, so nothing is. The accent color, a tinted tile, a border, a
gradient or a glow appears on things that are at rest, and the one thing that is selected,
running or in need of attention has nothing left to stand out with.

**The rule this track applies:** emphasis is for state. A thing at rest is plain: neutral text,
no fill, no accent. The accent is spent only on what is selected, on, running, or wrong. Chrome
that a control needs to read as a control (the field and chip borders) stays.

#### What overwhelms, ranked

| # | Surface | What the eye meets | Why it costs | Size of the fix |
|---|---|---|---|---|
| 1 | Chat: conversation sidebar | Every row had a tinted icon tile, up to five lines of text, and a meta line that broke after "3 days"; section names sat in boxed bars | The list is on screen for every message sent, and competes with the transcript beside it | Small. **Done here** |
| 2 | Chat: composer row | Five chips, each with a violet icon whether on or off, above a composer that has its own accent button | An accent on every chip says nothing about which are on | Small. **Icons done here.** v0.21.369: two buttons at rest, the agent and **Options** (`ChatOptionsMenu`); a chip only for what was changed in this chat |
| 3 | Settings: navigation | Each row's icon and label were centered in the column, so every label began at a different place | A list is read down its left edge; a ragged one has to be read row by row | One line. **Done here** (it was a fault: the base button style centers content, and the row never said otherwise) |
| 4 | Chat: the Relay | Fourteen tiles of equal weight in two columns, with unavailable ones dimmed among the rest; four of them repeat the chips beside the composer | A control center with no grouping is a menu to be read in full each time | Medium. Group under three headings (this conversation · attach · tools), and decide which of chip or tile owns each of the four repeated controls |
| 5 | Titles of the full-screen surfaces | "Settings" and "Connectors & Tools" are set in a blue-to-violet gradient at display size | The largest, most colorful text on the screen is a label the user already chose | Small. Plain text at a heading size; keep the gradient for the brand mark and the Start greeting |
| 6 | Memory: header | Six actions in a row, one of them a wide gradient button (Consolidate) | The loudest control is one used rarely; Export, Import and Extract are rarer still | Small. Consolidate as an ordinary primary button; the three transfers behind one "Transfer" menu |
| 7 | Settings: Overview | Two search fields on one screen (the navigation's and the Overview's) | Two ways to do one thing, side by side, ask the user to choose | Small. One field; the navigation's filters the list as it does today |
| 8 | Top bar | Six pills, with the chat page called "Agents" there and "Chat" in the palette | One place, two names | Trivial once a name is chosen. **Done** in v0.21.379: Chat |
| 9 | Start, Dashboard, Connectors & Tools, the palette | Nothing that needs attention | — | — |

#### In this change

- [x] **Conversation rows are plain at rest.** A quiet glyph, no tile; the filled accent tile is
      kept for the row in use, and the tint for a conversation that is running. The meta line
      stays on one line. The preview is one line at rest and two on the row in use. Titles keep
      their two lines.
- [x] **Section names are labels,** in the sidebar's own color, not bars. They still stick and
      still hide the rows that scroll beneath them. *Desktop sidebar only:* the phone drawer keeps
      its bar. A drawer's surface carries its theme's texture (`styles/expression.css`: a glass
      tint in Cosmic, scanlines in Ugentx, a dot grid in Blackhawk), and a flat strip in "the
      surface's color" shows on it as a faint band. Found by looking at the drawer in the dark
      theme, where the first attempt did exactly that.
- [x] **A composer chip's icon takes the chip's color;** the accent is kept for a chip that is on.
      The chips keep their borders and fill (a control without chrome reads as washed out).
- [x] **Settings navigation starts every row at the left edge.**

#### The second round (2026-12-22): the composer, the sidebar, the top bar

**How it was done:** the chat page was photographed at 1440×900 and at phone width, dark and
light, at rest, focused, drafting and while an answer streamed (42 pictures). The pictures were
evaluated independently of the author, the same views were taken again after the change, and
the pairs were evaluated once more.

**The rule, extended to motion:** at rest nothing moves on its own. Motion is spent on a change
of state, once, or on the pointer.

- [x] **One focus ring on the composer.** The container draws it. The global field ring drew a
      second one inside, around the text alone.
- [x] **A one-line draft sits on the buttons' center line.** The text box is as tall as the
      buttons beside it (36 px, 44 px on a phone) and padded evenly, so the text does not shift
      when a second line arrives.
- [x] **The line under the composer says nothing about a draft until there is one.** The draft's
      size and the key hint arrive with the first character; context usage and the conversation's
      state, when there are any, are there throughout. The row is one line at every width, so
      nothing above it moves: in a narrow column the hint is cut short first, then the figures.
      The placeholder says who is addressed and nothing about keys.
- [x] **The send button is a plain tile while there is nothing to send.** The gradient arrives
      with the draft, which is the state it reports.
- [x] **A locked Memory chip reads as a fact, not as switched off:** full strength, with a lock.
      Its Relay tile likewise, with a plain "Locked" pill (a hairline keeps it a chip on a tile
      that is on, where a plain fill disappears into the tile's own tint).
- [x] **The Relay menu is as tall as the room above the composer allows,** so its last row is no
      longer cut through on a 900 px window. `DropdownPortal` publishes that room as
      `--dropdown-room`, for any panel to use.
- [x] **"Close others" is plain at rest.** The error color arrives on hover or keyboard focus.
- [x] **A stored conversation shows the conversation glyph,** not a download arrow.
- [x] **A row's actions show when the keyboard focus is inside the row,** not for the pointer
      only.
- [x] **On a phone:** the expand handle is a larger chevron with no empty capsule around it, the
      jump-to-latest button is solid, and the dock's search button takes no accent.

**Four calls on things that were built to move.** Each was a deliberate delight, and each is one
rule in one stylesheet if it is wanted back:

| What | Before | Now | Where |
|---|---|---|---|
| The active page's sheen | Swept every 4 s | Sweeps once, as the page becomes active | `layouts/TopBar.css`, `.nav-pill.active::after` |
| The galaxy and Memory glyphs in the top bar | Moved always, the galaxy faster on its own page | Still; they move under a pointer or keyboard focus. The galaxy stops where it is. The Memory glyph rests in one still form instead (stopped mid-twinkle, its four synapses stand at four strengths). On a phone or a tablet they stay still | `layouts/TopBar.css`, "Galaxy and Memory glyphs" |
| The Relay icon | Breathed every 3.2 s | A steady glow; breathes under the pointer or while its menu is open. The armed and unread pulses are unchanged | `chat/relay/RelayMenu.css`, `.relay-trigger svg` |
| The send button | Drifted and glowed for as long as a draft existed | Does so once, as a draft makes it able to send | `chat/ChatPanel.css`, `send-ready` |

A fifth call is not about motion: **"Close others" no longer grows redder with the number of open
conversations.** The count beside it says how many are open, and open conversations are not a
fault.

**Still moving at rest, deliberately:** the faint background stars (still for someone who
prefers reduced motion), and the orb of an empty conversation's welcome.

**One known limit of the pointer's rules:** they apply where a pointer can hover
(`any-hover: hover`). A laptop with a touch screen has such a pointer, and a tap there cannot be
told from its trackpad in a stylesheet, so a tap can leave a glyph or the Relay icon moving until
the next tap. Telling them apart needs the pointer's type from script; not done for a glyph.

**Looked at and left alone:**

- *The chips keep their chrome, and none is hidden in its default state.* A control without
  chrome reads as washed out, and a chip that shows only when it differs from the default would
  move the others.
- *The red Stop button.* It reports that something is running.
- *The welcome's starters keep their gradient icons.* It is the one screen with nothing else on it.
- *"0% context" on a new conversation stays.* The figure is shown whenever the model's window is
  known, by design (`lib/contextChip.ts`).
- *The Relay menu may cover the conversation's title on a short window.* The alternative is the
  cut-through last row this round removed. Hiding the menu's empty section (below) would end the
  overlap at 900 px.

#### Next, in the order recommended

- [x] **The Relay, grouped** (item 4). Rows in three groups instead of fourteen tiles. The
      decision it needed: the chip is the control for thinking mode, memory, team and model, so
      the menu has those four only on a phone, where the chips are hidden. An action that isn't
      there yet says why.
- [x] **Page titles in plain text** (item 5). Settings, Connectors & Tools, Agent Profiles and the
      model picker have the same quiet title at every width. The gradient stays on Start and on
      the sign-in page, where nothing else competes with it.
- [x] **Memory's header** (item 6). The picker, one "Tools" menu and the close; on a phone they fit one
      row. The page opens on the facts instead of the numbers, and what memory holds stands before the
      ways to look at memory itself.
- [x] **One search field in Settings** (item 7): on a wide screen only the navigation's. A phone,
      where the navigation is a page of its own, keeps the Overview's.
- [x] **One name for the chat page** (item 8). It is **Chat**, in the bar and in the palette, which
      take it from one place. A search for "agents" leads to the agents' own page.
- [x] **The palette shows what Enter runs.** It scrolled to the entry chosen for the text before, which
      hid the new first one, or a part of it, for 12 of the 20 words tried on a wide screen. And
      "memory" opens Memory; it used to turn memory off for the chat.
- [x] **The palette finds a page by either verb, whatever was typed before.** "go to tools" and "close
      chat" chose the switch that turns off the team for the chat. And cmdk sorts only the entries that
      were already on the list, so a word typed after another one chose a different entry than a fresh
      search in 124 of 341 random tries. The palette finds and ranks by itself now, with cmdk's scores,
      and a table of 200 everyday phrases says where each one leads. Tried and dropped: a scoring of our
      own (each typed word by itself, or a least score); both lost ordinary phrases, and a search engine
      is not what we want to maintain.
- [ ] **The palette tells a screen reader the old choice.** After typing, `aria-activedescendant` names
      the entry that was chosen for the text before, until an arrow key is pressed (cmdk 1.1.1).
- [ ] **Where the focus goes after something was opened by the keyboard.** After Enter opens a stored
      conversation, after a settings entry is chosen with Enter, and after the settings menu is closed
      with its button, the focus falls back to the page, and the next Tab starts at the top bar. It
      belongs in what opened: the conversation's message box, the settings page, the button that had
      opened the menu. Found by the reading of the focus ring change (2026-12-30).
- [x] **Keyboard focus and full-page surfaces.** It goes into a page, drawer or dialog when that opens,
      and back to the button when it closes, also from a menu, the command palette or a question. The
      Relay menu takes it too. After a click in a page the keys scroll what was clicked. Every surface
      has a name to read out.
- [x] **Whoever uses the keyboard sees where they are.** On 22 surfaces, 298 of 431 controls looked
      the same with the focus and without, since `base.css` took the outline from every button. One
      ring now, at least 3.8 to 1 against its background in all six themes.
- [x] **Every row opens by keyboard.** Conversations, facts, entities, procedures, strategies, jobs
      and plan steps took a click only.
- [x] **The jobs table on a phone.** Its columns were wider than the screen, so "Run now" and "Disable"
      lay outside. Below 640 px the figures take lines of their own (v0.21.390).
- [x] **The Tab key stays in what is open.** It walked out of every page, drawer and dialog, and out of the
      palette, into the page behind. What lies behind is `inert` now, for a screen reader as well.
      The top bar above Memory and the Deck is not covered, so Tab goes there too.
- [ ] **The same for what is not in the modal stack:** the model picker, the image lightbox and the forms of
      Connectors & Tools. Tab goes on into the surface beneath, and those forms don't take the focus when they
      open. `useCovering` has the means.
- [ ] **What is selected is marked three times.** The active page in the phone dock (fill, glow
      and underline), the open conversation in the sidebar (gradient tile, bar and fill) and the
      top bar's active pill (fill and underline). One mark each would do; which one is a choice.
- [x] **The Relay's empty "Background runs" section** is gone; runs are listed when there are some.
      They arrive after the menu has opened, so they stand where they move no row: above the groups
      in the popover, which grows upward, and below them in a phone's sheet, which scrolls.
- [x] **One language for "on" between a chip and its Relay row.** Memory is plain when it is on and
      warns when it is off, in both. A team that is on has the accent in both, and so has a model or
      a thinking mode that was chosen for the chat.
- [x] **A pass on the same rule in the transcript,** with tool calls on screen. An answer that uses
      tools has one picture and name instead of one per round, the opened Memory row is a plain
      list, and a tool's time is on its row from one second on. Left alone: a failed call is still
      the one loud row, and the footer keeps its chip for the thinking mode.
- [ ] **The other formulas.** A formula of several lines that a model writes right beside its own `$$` still
      takes the rest of the answer with it, and so does a line that begins with a price level (`$$ casual`).
      A `\[ \]` formula on one line is drawn inside the text, with a `\tag` in it as an error. For the
      last one, `displayFormulas` (`MessageContent.tsx`) has the means. The first two belong in the parser (an
      extension for micromark, which knows lists, quotes and code): two versions that rewrote every `$$` in
      the text were refused in review on 2026-12-29, because prices, shell and SQL use it too. Compare old
      and new on many messages, and on every prefix of an arriving one.
- [ ] **Type scale.** Meta text is 11 px in several places. Worth a look on a phone, where it is
      the same 11 px.
- [ ] **Section names in the phone drawer.** To lose the bar there too, the label has to stop
      being an opaque strip: either it stops sticking in the drawer (plain text on the surface,
      at the cost of the orientation a stuck label gives a long list), or the drawer's list
      gets a flat surface of its own. A choice, not a fix.

#### How to check a change in this track

The scratch-instance recipe (developer notes, the client surface map) with the built-in recall
corpus as data. Look at each surface at rest first: if anything on it is colored, filled or
glowing, ask what state that reports. Motion does not show in a still: ask the page
(`document.getAnimations()`, filtered to `playState === 'running'`) at rest and again under the
pointer.
