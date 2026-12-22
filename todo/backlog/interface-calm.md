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
| 2 | Chat: composer row | Five chips, each with a violet icon whether on or off, above a composer that has its own accent button | An accent on every chip says nothing about which are on | Small. **Icons done here**; see below for the rest |
| 3 | Settings: navigation | Each row's icon and label were centered in the column, so every label began at a different place | A list is read down its left edge; a ragged one has to be read row by row | One line. **Done here** (it was a fault: the base button style centers content, and the row never said otherwise) |
| 4 | Chat: the Relay | Fourteen tiles of equal weight in two columns, with unavailable ones dimmed among the rest; four of them repeat the chips beside the composer | A control center with no grouping is a menu to be read in full each time | Medium. Group under three headings (this conversation · attach · tools), and decide which of chip or tile owns each of the four repeated controls |
| 5 | Titles of the full-screen surfaces | "Settings" and "Connectors & Tools" are set in a blue-to-violet gradient at display size | The largest, most colorful text on the screen is a label the user already chose | Small. Plain text at a heading size; keep the gradient for the brand mark and the Start greeting |
| 6 | Memory: header | Six actions in a row, one of them a wide gradient button (Consolidate) | The loudest control is one used rarely; Export, Import and Extract are rarer still | Small. Consolidate as an ordinary primary button; the three transfers behind one "Transfer" menu |
| 7 | Settings: Overview | Two search fields on one screen (the navigation's and the Overview's) | Two ways to do one thing, side by side, ask the user to choose | Small. One field; the navigation's filters the list as it does today |
| 8 | Top bar | Six pills, with the chat page called "Agents" there and "Chat" in the palette | One place, two names | Trivial once a name is chosen |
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

#### Next, in the order recommended

- [ ] **The Relay, grouped** (item 4). The largest single reduction left on the chat page. It
      needs one decision first: for thinking mode, memory, team and model, is the chip or the tile
      the control, and the other a shortcut to it?
- [ ] **Surface titles in plain text** (item 5), and **Memory's header** (item 6).
- [ ] **One search field in Settings** (item 7), and **one name for the chat page** (item 8).
- [ ] **A pass on the same rule in the transcript:** tool-call cards, step groups and the metadata
      bar, with real traffic on screen. Not looked at here: the made-up data had no tool calls.
- [ ] **Type scale.** Meta text is 11 px in several places. Worth a look on a phone, where it is
      the same 11 px.
- [ ] **Section names in the phone drawer.** To lose the bar there too, the label has to stop
      being an opaque strip: either it stops sticking in the drawer (plain text on the surface,
      at the cost of the orientation a stuck label gives a long list), or the drawer's list
      gets a flat surface of its own. A choice, not a fix.

#### How to check a change in this track

The scratch-instance recipe (developer notes, the client surface map) with the built-in recall
corpus as data. Look at each surface at rest first: if anything on it is colored, filled or
glowing, ask what state that reports.
