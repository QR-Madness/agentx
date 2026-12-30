import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, renderHook, screen, fireEvent, waitFor } from '@testing-library/react';
import { CommandPalette } from './CommandPalette';
import { findCommands, useCommands, type Command } from '../../hooks/useCommands';

const setTheme = vi.fn();
const modal = vi.hoisted(() => ({
  openModal: vi.fn(),
  // Resolves whether the entry closed; a dismissal guard can keep it open.
  closeModal: vi.fn(async (_id: string) => true),
  openIds: new Set<string>(),
}));
const addTab = vi.hoisted(() => vi.fn());

vi.mock('../../contexts/ModalContext', () => ({
  useModal: () => ({
    openModal: modal.openModal,
    closeModal: modal.closeModal,
    isOpen: (id: string) => modal.openIds.has(id),
  }),
}));
vi.mock('../../contexts/ConversationContext', () => ({
  useConversation: () => ({
    addTab,
    closeTab: vi.fn(),
    activeTabId: 't1',
    activeTab: { sessionId: null, messages: [], noMemorization: false },
    updateTab: vi.fn(),
  }),
}));
vi.mock('../../contexts/UIChromeContext', () => ({
  useUIChrome: () => ({ focusMode: false, toggleFocusMode: vi.fn() }),
}));
vi.mock('../../contexts/AuthContext', () => ({
  useAuth: () => ({ authRequired: false, isAuthenticated: false, logout: vi.fn() }),
}));
vi.mock('../../contexts/ThemeContext', () => ({
  useTheme: () => ({ preference: 'cosmic', setTheme }),
}));
vi.mock('../../contexts/AmbassadorDockContext', () => ({
  useAmbassadorDock: () => ({ dockCapable: false, open: false, setOpen: vi.fn() }),
}));

const allCommands = () => renderHook(() => useCommands({ onNavigate: vi.fn(), onClose: vi.fn() })).result.current;

/**
 * What everyday words lead to: the command that Enter runs. A word added to one command can
 * take a search away from another, so a change of a keyword is held against all of these.
 */
const LEADS_TO: Record<string, string> = {
  'Go to Chat': 'c, chat, chats, open chat, go to chat, go to c, go to agents',
  'Go to Start': 'start, home, open start, go to start, open home, go to home, go to s',
  'Go to Dashboard': 'dashboard, open dashboard, go to dashboard, metrics, open metrics, status, go to d',
  'New conversation': 'new chat, new conversation, create chat, new tab, start a new chat',
  'Open Conversations': [
    'conversations, open conversations, go to conversations, all chats, saved chats, save chat',
    'chat history, list chats, old chats, switch chat, search chats, open sessions, rename chat',
    'delete chat',
  ].join(', '),
  'Close conversation': 'close, close chat, close conversation, close tab',
  'Open the Relay': 'relay, open relay, go to relay, open the relay',
  'Turn off memory for this chat': 'turn off memory, disable memory, memory off, private, temporary',
  'Turn off the team for this chat': 'turn off the team, turn off team, disable delegation, solo',
  'Turn on Research mode': 'research mode, turn on research',
  'Open Settings': 'open settings, go to settings, open s, preferences, config, open preferences',
  'Settings: Overview': 'settings',
  'Open Connectors & Tools': [
    'tools, open tools, go to tools, connectors, open connectors, go to connectors, mcp, open mcp',
    'go to mcp, skills, open skills, go to skills, servers, integrations, open tool, add tool',
    'add server',
  ].join(', '),
  'Open Memory': [
    'memory, open memory, go to memory, open m, facts, open facts, go to facts, entities, open entities',
    'memories, open memories, go to memories, export memory, memory export, import memory',
    'memory import, import, export, edit memory, edit fact, delete memory, forget',
  ].join(', '),
  'Open Sources': 'sources, open sources, go to sources, citations, references, open references, bibliography',
  'Memory Consolidation': [
    'consolidate, memory consolidation, open memory consolidation, go to memory consolidation',
    'consolidate memory',
  ].join(', '),
  'Open Ambassador': 'ambassador, open ambassador, go to ambassador, briefing',
  'Open Command Deck': 'deck, open deck, go to deck, command deck, open command deck, go to command deck',
  'Open Plans': 'plans, open plans, go to plans, tasks, open tasks, go to tasks',
  'Open Logs': 'logs, open logs, go to logs, console, open console',
  'Open Tool Outputs': 'tool outputs, open tool outputs, go to tool outputs, outputs',
  'Open Projects': [
    'projects, open projects, go to projects, project, files, open files, go to files, documents',
    'open documents, go to documents, upload, new file, new project, create project, workspaces',
    'create new project, new files, create file, delete file, instructions',
  ].join(', '),
  'Open Organization': [
    'organization, open organization, go to organization, org, open org, go to org, teams, open teams',
    'go to teams, team, open team, create team, new team, agent teams, org chart, edit team',
    'chain of command',
  ].join(', '),
  'Open Agent Roster': [
    'roster, open roster, go to roster, agent roster, open agent roster, browse agents',
    'browse agent roster, team roster',
  ].join(', '),
  'Agent profiles': [
    'agents, agent, open agent, open agents, agent profiles, open agent profiles, go to agent profiles',
    'profile, profiles, open profile, open profiles, go to profiles, go to profile, edit agent',
    'edit agents, edit profile, create agent, create an agent, new agent, find agent, persona',
    'open persona, create new profile, new profile, create profile, edit an agent, edit profiles',
    'agent instructions, profile editor, model, bot',
  ].join(', '),
  'Enter focus mode': 'focus, focus mode, zen',
  'Theme: Light': 'light mode, light theme, theme light',
  'Theme: Cosmic Dark': 'dark mode',
};

describe('findCommands', () => {
  const first = (commands: Command[], words: string) => findCommands(commands, words)[0]?.[1][0].label;

  it.each(Object.entries(LEADS_TO))('leads to "%s"', (label, list) => {
    const commands = allCommands();
    // A phone's keyboard adds a space after a word.
    for (const phrase of list.split(', ')) for (const words of [phrase, `${phrase} `]) expect([words, first(commands, words)]).toEqual([words, label]);
  });

  it('finds every page and surface by either verb', () => {
    const commands = allCommands();
    const places = commands.filter(c => /^(nav|open)-/.test(c.id));
    expect(places.length).toBeGreaterThan(15);
    for (const { label } of places) {
      const place = label.replace(/^(Open|Go to) /, '').toLowerCase();
      for (const words of [`open ${place}`, `go to ${place}`]) expect([words, first(commands, words)]).toEqual([words, label]);
    }
  });

  it('finds nothing where no command has the letters', () => {
    expect(findCommands(allCommands(), 'qqqq')).toEqual([]);
  });

  it("does not prefer the last of a command's words", () => {
    const command = (id: string, keywords: string[]) => ({ id, keywords, label: id, group: 'Workspace' as const, icon: null, run: vi.fn() });
    expect(findCommands([command('one', ['word', 'other']), command('two', ['other', 'word'])], 'word')[0][1].map(c => c.id)).toEqual(['one', 'two']);
  });
});

describe('CommandPalette', () => {
  beforeEach(() => {
    setTheme.mockClear();
    modal.openModal.mockClear();
    modal.closeModal.mockReset();
    modal.closeModal.mockResolvedValue(true);
    modal.openIds.clear();
    addTab.mockClear();
    localStorage.clear();
  });

  it('renders nothing when closed', () => {
    const { container } = render(
      <CommandPalette isOpen={false} onClose={vi.fn()} onNavigate={vi.fn()} />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it('lists navigation, workspace, and theme actions when open', () => {
    render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
    expect(screen.getByText('Go to Chat')).toBeInTheDocument();
    expect(screen.getByText('Open Settings')).toBeInTheDocument();
    expect(screen.getByText('Open Logs')).toBeInTheDocument();
    expect(screen.getByText('Theme: Light')).toBeInTheDocument();
  });

  it('takes the keyboard focus, and gives it back', () => {
    const page = (isOpen: boolean) => <><button>Before</button><CommandPalette isOpen={isOpen} onClose={vi.fn()} onNavigate={vi.fn()} /></>;
    const { rerender } = render(page(false));
    screen.getByText('Before').focus();
    rerender(page(true));
    expect(screen.getByPlaceholderText(/type a command/i)).toHaveFocus();
    rerender(page(false));
    expect(screen.getByText('Before')).toHaveFocus();
  });

  it('runs a navigation action and closes on click', async () => {
    const onNavigate = vi.fn();
    const onClose = vi.fn();
    render(<CommandPalette isOpen onClose={onClose} onNavigate={onNavigate} />);
    fireEvent.click(screen.getByText('Go to Dashboard'));
    expect(onClose).toHaveBeenCalled();
    await waitFor(() => expect(onNavigate).toHaveBeenCalledWith('dashboard'));
  });

  it('switches theme from the Theme group', () => {
    const onClose = vi.fn();
    render(<CommandPalette isOpen onClose={onClose} onNavigate={vi.fn()} />);
    fireEvent.click(screen.getByText('Theme: Light'));
    expect(setTheme).toHaveBeenCalledWith('light');
    expect(onClose).toHaveBeenCalled();
  });

  it('offers the Solo/Team delegation toggle for the active conversation', () => {
    render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
    // noDelegation is falsy on the mocked tab → the command offers to disable.
    expect(screen.getByText('Turn off the team for this chat')).toBeInTheDocument();
  });

  it('puts Open Organization first for "team", even with a chat open', () => {
    // The chat's delegation toggle also has a "team" keyword, and its group comes first.
    render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
    fireEvent.change(screen.getByPlaceholderText(/type a command/i), { target: { value: 'team' } });
    expect(screen.getAllByRole('option')[0]).toHaveTextContent('Open Organization');
  });

  it('shows what the search finds, in its order, whatever was typed before, and Enter runs the first', () => {
    render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
    const commands = allCommands();
    for (const words of ['agents', 'agentsq', 'agents', 'open m', 'server', 'server ', 'server', 'qqqq', 'team', 'tools']) {
      fireEvent.change(screen.getByPlaceholderText(/type a command/i), { target: { value: words } });
      const shown = [...document.querySelectorAll('.cmdk-item-label')].map(label => label.textContent);
      expect([words, shown]).toEqual([words, findCommands(commands, words).flatMap(([, found]) => found.map(c => c.label))]);
      const chosen = screen.queryByRole('option', { selected: true });
      expect([words, chosen?.querySelector('.cmdk-item-label')?.textContent]).toEqual([words, shown[0]]);
    }
  });

  it('shows the results from the top, where the one is that Enter runs', async () => {
    const frame = () => new Promise(requestAnimationFrame);
    render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
    await frame();
    const list = screen.getByRole('listbox');
    list.scrollTop = 300;
    fireEvent.change(screen.getByPlaceholderText(/type a command/i), { target: { value: 'model' } });
    await frame();
    expect(list.scrollTop).toBe(0);
  });

  it("finds the chat's switches by the names they had before", () => {
    render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
    const typed = (value: string) => {
      fireEvent.change(screen.getByPlaceholderText(/type a command/i), { target: { value } });
      return screen.getAllByRole('option')[0];
    };
    expect(typed('disable delegation')).toHaveTextContent('Turn off the team for this chat');
    expect(typed('Disable delegation for this chat')).toHaveTextContent('Turn off the team for this chat');
    expect(typed('disable memorization')).toHaveTextContent('Turn off memory for this chat');
    expect(typed('Disable memorization for this chat')).toHaveTextContent('Turn off memory for this chat');
  });

  it('closes on Escape', () => {
    const onClose = vi.fn();
    render(<CommandPalette isOpen onClose={onClose} onNavigate={vi.fn()} />);
    fireEvent.keyDown(screen.getByPlaceholderText(/type a command/i), { key: 'Escape' });
    expect(onClose).toHaveBeenCalled();
  });

  // The palette is the top layer (lib/paletteLayer.ts). The surfaces, drawers and
  // the model picker beneath it listen for keys on window and document.
  describe('as the top layer', () => {
    const onWindow = vi.fn();
    const onDocument = vi.fn();
    beforeEach(() => {
      onWindow.mockClear();
      onDocument.mockClear();
      window.addEventListener('keydown', onWindow);
      document.addEventListener('keydown', onDocument);
    });
    afterEach(() => {
      window.removeEventListener('keydown', onWindow);
      document.removeEventListener('keydown', onDocument);
    });

    it('closes on Escape without the layers beneath hearing it', () => {
      const onClose = vi.fn();
      render(<CommandPalette isOpen onClose={onClose} onNavigate={vi.fn()} />);
      fireEvent.keyDown(screen.getByPlaceholderText(/type a command/i), { key: 'Escape' });
      expect(onClose).toHaveBeenCalled();
      expect(onDocument).not.toHaveBeenCalled();
      expect(onWindow).not.toHaveBeenCalled();
    });

    it('puts all beneath it out of reach while it is open, but not the toasts and the gates', () => {
      const beneath = document.createElement('div');
      beneath.innerHTML = '<div id="root"><div class="root-layout"></div><div class="gate"></div></div><div id="modal-root"></div><div id="toast-root"></div><div class="picker"></div>';
      const rest = [...beneath.children];
      document.body.append(...rest);
      const outOfReach = () => [...document.querySelectorAll('[inert]')].map(el => el.id || el.className).filter(Boolean);
      try {
        const palette = (isOpen: boolean) => <CommandPalette isOpen={isOpen} onClose={vi.fn()} onNavigate={vi.fn()} />;
        // The app keeps it mounted and closed.
        const { rerender } = render(palette(false));
        expect(outOfReach()).toEqual([]);
        rerender(palette(true));
        expect(outOfReach()).toEqual(['root-layout', 'modal-root', 'picker']);
        expect(screen.getByPlaceholderText(/type a command/i).closest('[inert]')).toBeNull();
        rerender(palette(false));
        expect(document.querySelector('[inert]')).toBeNull();
      } finally {
        rest.forEach(el => el.remove());
      }
    });

    it('keeps typing and list navigation to itself', () => {
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
      const input = screen.getByPlaceholderText(/type a command/i);
      for (const key of ['a', ' ', 'ArrowDown', 'ArrowUp', 'Tab']) fireEvent.keyDown(input, { key });
      expect(onDocument).not.toHaveBeenCalled();
      expect(onWindow).not.toHaveBeenCalled();
    });

    it('lets ⌘/Ctrl chords through to the app shortcuts on document', () => {
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
      const input = screen.getByPlaceholderText(/type a command/i);
      fireEvent.keyDown(input, { key: 'k', ctrlKey: true });
      fireEvent.keyDown(input, { key: 'k', metaKey: true });
      expect(onDocument).toHaveBeenCalledTimes(2);
    });
  });

  describe('navigation', () => {
    // Deck, Memory and Projects are tab-surfaces: the palette opens over them, and
    // the TopBar's page pills already dismiss them on navigation.
    it('dismisses the open tab-surfaces, as the TopBar does', async () => {
      modal.openIds = new Set(['memory', 'ambassador-deck', 'workspaces-drawer']);
      const onNavigate = vi.fn();
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={onNavigate} />);
      fireEvent.click(screen.getByText('Go to Dashboard'));
      await waitFor(() => expect(onNavigate).toHaveBeenCalledWith('dashboard'));
      expect(modal.closeModal.mock.calls.map(([id]) => id).sort()).toEqual(
        ['ambassador-deck', 'memory', 'workspaces-drawer'],
      );
    });

    it('dismisses them for "New conversation" too, which lands on the chat page', async () => {
      modal.openIds = new Set(['memory']);
      const onNavigate = vi.fn();
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={onNavigate} />);
      fireEvent.click(screen.getByText('New conversation'));
      await waitFor(() => expect(onNavigate).toHaveBeenCalledWith('agentx'));
      expect(modal.closeModal).toHaveBeenCalledWith('memory');
      expect(addTab).toHaveBeenCalledTimes(1);
    });

    // A tab-surface holding unsaved work can keep itself open (useDismissGuard).
    // Then the command does nothing else: no new tab, no page change beneath it.
    it('stays put when a tab-surface keeps itself open', async () => {
      modal.openIds = new Set(['workspaces-drawer']);
      modal.closeModal.mockResolvedValue(false);
      const onNavigate = vi.fn();
      const onClose = vi.fn();
      render(<CommandPalette isOpen onClose={onClose} onNavigate={onNavigate} />);
      fireEvent.click(screen.getByText('New conversation'));
      await waitFor(() => expect(modal.closeModal).toHaveBeenCalledWith('workspaces-drawer'));
      await Promise.resolve();
      expect(onClose).toHaveBeenCalled();
      expect(onNavigate).not.toHaveBeenCalled();
      expect(addTab).not.toHaveBeenCalled();
    });

    it('leaves the modal surfaces open: they may hold unsaved work', () => {
      modal.openIds = new Set(['unified-settings', 'org-manager']);
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
      fireEvent.click(screen.getByText('Go to Dashboard'));
      expect(modal.closeModal).not.toHaveBeenCalled();
    });
  });

  describe('settings section commands', () => {
    // Registry-driven, one per section — so they must not bury the handful of
    // commands worth seeing when the palette opens.
    it('stays out of the resting list', () => {
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
      expect(screen.queryByText('Settings: Recall')).not.toBeInTheDocument();
      expect(screen.queryByText('Settings: Web Search')).not.toBeInTheDocument();
      // The plain entry point is still there.
      expect(screen.getByText('Open Settings')).toBeInTheDocument();
    });

    it('appears once the user searches', () => {
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
      fireEvent.change(screen.getByPlaceholderText(/type a command/i), {
        target: { value: 'recall' },
      });
      expect(screen.getByText('Settings: Recall')).toBeInTheDocument();
    });

    it('is reachable by a section keyword, not just its label', () => {
      render(<CommandPalette isOpen onClose={vi.fn()} onNavigate={vi.fn()} />);
      fireEvent.change(screen.getByPlaceholderText(/type a command/i), {
        target: { value: 'tavily' },
      });
      expect(screen.getByText('Settings: Web Search')).toBeInTheDocument();
    });
  });
});
