/**
 * useCommands — the command registry.
 *
 * Assembles the palette's actions from app contexts, decoupled from how the
 * palette renders them. Both the registry and the TopBar's live icons open
 * surfaces through `SURFACES` (see `lib/surfaces.ts`) so the two can't drift.
 *
 * Scope discipline: groups are fixed to Navigation / Conversation / Workspace /
 * Settings / Theme / Account. We deliberately do NOT generate per-conversation,
 * per-agent, or per-server entries — those have their own surfaces and would
 * turn the palette into a state browser.
 *
 * The Settings and Theme groups are generated, which is not a breach of that
 * rule: both iterate a *static registry* (SECTION_HIERARCHY, THEMES), not live
 * application state. The entries are the same on every launch. Settings
 * sections are `searchOnly` so ~20 of them don't bury the resting list.
 */

import {
  Home, LayoutDashboard, Bot, Plus, X, Settings, Wrench, ListChecks,
  BookMarked, BrainCircuit, Eye, EyeOff, Zap, KeyRound, LogOut, Radio,
  ScrollText, Monitor, MessageSquare, MessagesSquare, FileStack, FolderOpen, Users,
  Orbit, Telescope, SlidersHorizontal, Network,
} from 'lucide-react';
import { getAllSections } from '../components/unified-settings/sections';
import { MemoryIcon } from '../components/common/MemoryIcon';
import { useMemo } from 'react';
import { defaultFilter } from 'cmdk';
import { useModal } from '../contexts/ModalContext';
import { useConversation } from '../contexts/ConversationContext';
import { useUIChrome } from '../contexts/UIChromeContext';
import { useAuth } from '../contexts/AuthContext';
import { useTheme } from '../contexts/ThemeContext';
import { useOpenAmbassador } from './useOpenAmbassador';
import { PAGES, SURFACES, dismissTabSurfaces, type SurfaceKey } from '../lib/surfaces';
import { shortcutHint } from '../lib/platform';
import { RESEARCH_MODE, thinkingModeOf, thinkingModeTabPatch } from '../lib/thinkingModes';
import { THEMES, type ThemePreference } from '../lib/theme';
import { THEME_ICONS } from '../components/common/themeIcons';
import type { PageId } from '../layouts/TopBar';

export type CommandGroup =
  | 'Navigation' | 'Conversation' | 'Workspace' | 'Settings' | 'Theme' | 'Account';

const GROUP_ORDER: CommandGroup[] = [
  'Navigation', 'Conversation', 'Workspace', 'Settings', 'Theme', 'Account',
];

export interface Command {
  id: string;
  group: CommandGroup;
  label: string;
  keywords?: string[];
  icon: React.ReactNode;
  hint?: string;
  run: () => void;
  isActive?: boolean;
  /**
   * Hide from the resting palette; only offer it once the user has typed.
   * For long registry-driven families (one command per settings section) that
   * would otherwise bury the handful of commands worth seeing on open.
   */
  searchOnly?: boolean;
  /**
   * What the search takes for this command's own name; it stands in the `id`'s place.
   * A match at its start scores above one in a keyword, so give it the everyday words a
   * user types when a keyword that other commands have too would otherwise tie them.
   */
  searchValue?: string;
}

/**
 * The commands for a text, the best group and the best command first; Enter runs that one.
 * The scores are cmdk's. Filtering and sorting are ours: cmdk (1.1.1) never reorders groups,
 * and it leaves an entry that comes back into the list, say after a typo, where it lands.
 * It joins a command's words into one text and looks for the letters in order, so a word
 * added to one command can take a search away from another: the table in
 * `CommandPalette.test.tsx` says what everyday words lead to.
 */
export function findCommands(commands: Command[], search: string): [CommandGroup, Command[]][] {
  const query = search.trim(); // a phone's keyboard adds a space after a word
  // The last word of all would score a little higher than the others: the '' takes that place.
  const score = (c: Command) => defaultFilter(c.searchValue ?? c.id, query, [c.label, ...(c.keywords ?? []), '']);
  const found = commands
    .filter(c => query || !c.searchOnly)
    .map(c => ({ c, score: query ? score(c) : 1 }))
    .filter(({ score }) => score > 0)
    .sort((a, b) => b.score - a.score); // ties keep the registry's order, and below GROUP_ORDER
  return GROUP_ORDER
    .map(group => ({ group, items: found.filter(({ c }) => c.group === group) }))
    .filter(({ items }) => items.length > 0)
    .sort((a, b) => b.items[0].score - a.items[0].score)
    .map(({ group, items }) => [group, items.map(({ c }) => c)]);
}

/**
 * A page or a surface is found by "open" and by "go to", whichever its label says, if any:
 * nobody who types "go to memory" can know that the entry says "Open". The verbs stand
 * before the other keywords, so that they go with those too ("open facts").
 */
function withBothVerbs(cmd: Command): Command {
  if (!/^(nav|open)-/.test(cmd.id)) return cmd;
  const place = cmd.label.replace(/^(Open|Go to) /, '');
  const verbs = [`Open ${place}`, `Go to ${place}`].filter(phrase => phrase !== cmd.label);
  return { ...cmd, keywords: [...verbs, ...(cmd.keywords ?? [])] };
}

/**
 * The themes that "dark mode" and "light mode" mean, the two that the system's setting picks
 * from. On every theme, these words led searches like "add tool" to one, and Enter switches at once.
 */
const MODE_WORDS: Record<string, string[]> = { cosmic: ['dark mode'], light: ['light mode'] };

interface UseCommandsArgs {
  onNavigate: (page: PageId) => void;
  onClose: () => void;
}

export function useCommands({ onNavigate, onClose }: UseCommandsArgs): Command[] {
  const { openModal, isOpen, closeModal } = useModal();
  const { addTab, closeTab, activeTabId, activeTab, updateTab } = useConversation();
  const { focusMode, toggleFocusMode } = useUIChrome();
  const { authRequired, isAuthenticated, logout } = useAuth();
  const { preference, setTheme } = useTheme();
  const openAmbassador = useOpenAmbassador();

  return useMemo<Command[]>(() => {
    // Every command that changes the page leaves the tab-surfaces (Deck, Memory,
    // Projects), exactly as the TopBar's page pills do. The palette opens over
    // them, and left open they would cover the page it just switched to. A
    // surface holding unsaved work may stay open; then the page does not change.
    const navigate = (page: PageId) =>
      dismissTabSurfaces({ isOpen, closeModal }).then(left => {
        if (left) onNavigate(page);
        return left;
      });
    const go = (page: PageId) => () => { void navigate(page); onClose(); };
    // `props` rides through ModalContext → ModalPortal's spread, so a command
    // can open a surface *at* something (Settings at a section, say) rather
    // than only opening it.
    const open = (key: SurfaceKey, props?: Record<string, unknown>) => () => {
      openModal(props ? { ...SURFACES[key], props } : SURFACES[key]);
      onClose();
    };
    const theme = (pref: ThemePreference) => () => { setTheme(pref); onClose(); };
    const memLocked = !!(activeTab && (activeTab.sessionId || activeTab.messages.length > 0));

    const cmds: Command[] = [
      // Navigation
      { id: 'nav-chat', group: 'Navigation', label: `Go to ${PAGES.agentx}`, searchValue: 'chat', icon: <MessageSquare size={16} />, keywords: ['agentx', 'conversation', 'chats', 'go to agents'], run: go('agentx') },
      { id: 'nav-start', group: 'Navigation', label: `Go to ${PAGES.start}`, icon: <Home size={16} />, keywords: ['home'], run: go('start') },
      { id: 'nav-dashboard', group: 'Navigation', label: `Go to ${PAGES.dashboard}`, icon: <LayoutDashboard size={16} />, keywords: ['metrics', 'status'], run: go('dashboard') },

      // Conversation
      { id: 'conv-new', group: 'Conversation', label: 'New conversation', hint: shortcutHint('T'), icon: <Plus size={16} />, keywords: ['tab', 'create', 'chat', 'start a new chat'], run: () => { void navigate('agentx').then(left => { if (left) addTab(); }); onClose(); } },
      { id: 'open-conversations', group: 'Conversation', label: 'Open Conversations', icon: <MessagesSquare size={16} />, keywords: ['tabs', 'switch', 'list', 'sessions', 'sidebar', 'all chats', 'saved chats', 'chat history', 'rename chats', 'delete chats'], run: open('conversations') },

      // Workspace
      { id: 'open-settings', group: 'Workspace', label: 'Open Settings', hint: shortcutHint(','), icon: <Settings size={16} />, keywords: ['config', 'preferences', 'providers'], run: open('settings') },
      { id: 'open-tools', group: 'Workspace', label: 'Open Connectors & Tools', icon: <Wrench size={16} />, keywords: ['toolkit', 'mcp', 'servers', 'connectors', 'integrations', 'skills', 'registry', 'catalog', 'add tools', 'add servers'], run: open('tools') },
      { id: 'open-memory', group: 'Workspace', label: 'Open Memory', searchValue: 'memory', icon: <MemoryIcon size={16} />, keywords: ['facts', 'entities', 'recall', 'memories', 'export memory', 'import memory', 'edit memory facts', 'delete memory', 'forget'], run: open('memory') },
      { id: 'open-sources', group: 'Workspace', label: 'Open Sources', icon: <BookMarked size={16} />, keywords: ['citations', 'bibliography', 'references', 'links'], run: open('sources') },
      { id: 'open-consolidation', group: 'Workspace', label: 'Memory Consolidation', searchValue: 'memory consolidation', icon: <Zap size={16} />, keywords: ['consolidate', 'memory', 'extract', 'facts', 'entities'], run: open('consolidation') },
      { id: 'open-ambassador', group: 'Workspace', label: 'Open Ambassador', icon: <Radio size={16} />, keywords: ['briefing', 'summarize', 'interpret', 'turn', 'parallel', 'ambassadors'], run: () => { void navigate('agentx').then(left => { if (left) openAmbassador(); }); onClose(); } },
      { id: 'open-ambassador-deck', group: 'Workspace', label: 'Open Command Deck', icon: <LayoutDashboard size={16} />, keywords: ['ambassador', 'deck', 'agents', 'overview', 'survey', 'roster', 'discovered'], run: open('ambassadorDeck') },
      { id: 'open-plans', group: 'Workspace', label: 'Open Plans', icon: <ListChecks size={16} />, keywords: ['tasks', 'subtasks', 'progress'], run: open('plans') },
      { id: 'open-logs', group: 'Workspace', label: 'Open Logs', icon: <ScrollText size={16} />, keywords: ['console', 'debug', 'server', 'trace'], run: open('logs') },
      { id: 'open-tool-outputs', group: 'Workspace', label: 'Open Tool Outputs', icon: <FileStack size={16} />, keywords: ['debug', 'stored', 'cache', 'outputs', 'tool', 'results'], run: open('toolOutputBrowser') },
      { id: 'open-workspaces', group: 'Workspace', label: 'Open Projects', icon: <FolderOpen size={16} />, keywords: ['workspaces', 'projects', 'create new files', 'delete files', 'documents', 'upload', 'rag', 'pdf', 'corpus', 'knowledge', 'instructions', 'create new project'], run: open('workspaces') },
      { id: 'open-teams', group: 'Workspace', label: 'Open Organization', searchValue: 'teams organization', icon: <Network size={16} />, keywords: ['open teams', 'org', 'org chart', 'agent teams', 'team', 'teams', 'create new team', 'edit team', 'manage', 'manager', 'lead', 'members', 'chain of command', 'delegation', 'a2a', 'a2a manager', 'alloy', 'workflow'], run: open('teams') },
      { id: 'open-roster', group: 'Workspace', label: 'Open Agent Roster', searchValue: 'roster of agents', icon: <Bot size={16} />, keywords: ['open roster', 'browse agent roster', 'team roster', 'org', 'organization', 'chart', 'manager', 'lead', 'chain of command', 'dossier', 'who'], run: open('roster') },
      { id: 'open-profile', group: 'Workspace', label: 'Agent profiles', searchValue: 'agents agent profiles', icon: <BrainCircuit size={16} />, keywords: ['profile', 'profiles', 'agent', 'open agents', 'create new agent profile', 'edit an agent profile', 'persona', 'bots', 'model', 'temperature', 'prompt', 'instructions'], run: open('profileEditor') },
      { id: 'focus', group: 'Workspace', label: focusMode ? 'Exit focus mode' : 'Enter focus mode', hint: 'Zen', icon: focusMode ? <EyeOff size={16} /> : <Eye size={16} />, keywords: ['zen', 'immersive', 'hide', 'chrome'], run: () => { toggleFocusMode(); onClose(); } },

      // Theme — registry-driven: adding a theme to THEMES surfaces it here automatically.
      ...Object.values(THEMES).map((t): Command => {
        const Icon = THEME_ICONS[t.icon];
        return {
          id: `theme-${t.name}`,
          group: 'Theme',
          label: `Theme: ${t.displayName}`,
          icon: <Icon size={16} />,
          keywords: ['appearance', ...(MODE_WORDS[t.name] ?? []), ...t.description.toLowerCase().split(/[^a-z]+/).filter(Boolean)],
          isActive: preference === t.name,
          run: theme(t.name as ThemePreference),
        };
      }),
      { id: 'theme-system', group: 'Theme', label: 'Theme: System', icon: <Monitor size={16} />, keywords: ['auto', 'appearance'], isActive: preference === 'system', run: theme('system') },

      // Settings sections — registry-driven, exactly like Theme above: a section
      // added to SECTION_HIERARCHY is reachable from the palette with no edit
      // here. `searchOnly` keeps ~20 of them out of the resting list.
      ...getAllSections().map((section): Command => ({
        id: `settings-${section.id}`,
        group: 'Settings',
        label: `Settings: ${section.label}`,
        icon: <SlidersHorizontal size={16} />,
        keywords: ['settings', 'preferences', 'config', ...(section.keywords ?? [])],
        searchOnly: true,
        run: open('settings', { initialSection: section.id }),
      })),
    ];

    // Conversation actions that depend on an active tab. The long keywords are the names
    // they had before, whole: the search wants what is typed in one order.
    if (activeTabId && !memLocked) {
      cmds.push({
        id: 'toggle-mem', group: 'Conversation',
        label: activeTab?.noMemorization ? 'Turn on memory for this chat' : 'Turn off memory for this chat',
        icon: <Zap size={16} />,
        keywords: activeTab?.noMemorization
          ? ['memory on', 'enable memorization for this chat']
          : ['memory off', 'disable memorization for this chat', 'private', 'temporary'],
        run: () => { updateTab(activeTabId, { noMemorization: !activeTab?.noMemorization }); onClose(); },
      });
    }
    if (activeTabId) {
      // Solo/Team: per-conversation ad-hoc delegation toggle. Unlike memory it
      // never locks — delegation is per-turn. Ignored while a workflow is active.
      cmds.push({
        id: 'toggle-delegation', group: 'Conversation',
        label: activeTab?.noDelegation ? 'Turn on the team for this chat' : 'Turn off the team for this chat',
        icon: <Users size={16} />, keywords: ['solo', 'disable delegation for this chat', 'enable delegation for this chat', 'delegate', 'roster'],
        run: () => { updateTab(activeTabId, { noDelegation: !activeTab?.noDelegation }); onClose(); },
      });
      cmds.push({ id: 'conv-close', group: 'Conversation', label: 'Close conversation', hint: shortcutHint('W'), icon: <X size={16} />, keywords: ['tab', 'remove', 'close chat'], run: () => { closeTab(activeTabId); onClose(); } });

      // Relay bridge: these reach ChatPanel state via window events (the
      // registry can't hold refs into the composer). Navigate to the chat
      // page first so the panel is mounted to hear the event.
      const fire = (evt: string) => () => {
        void navigate('agentx').then(left => {
          if (left) setTimeout(() => window.dispatchEvent(new Event(evt)), 80);
        });
        onClose();
      };
      cmds.push({
        id: 'open-relay', group: 'Conversation',
        label: 'Open the Relay',
        icon: <Orbit size={16} />,
        keywords: ['relay', 'command', 'center', 'orbit', 'background', 'attach', 'mode', 'tiles'],
        run: fire('agentx:relay-open'),
      });
      const researchOn = thinkingModeOf(activeTab) === RESEARCH_MODE;
      cmds.push({
        id: 'toggle-research', group: 'Conversation',
        label: researchOn ? 'Turn off Research mode' : 'Turn on Research mode',
        icon: <Telescope size={16} />,
        keywords: ['research', 'deep', 'cited', 'mode', 'thinking'],
        run: () => {
          updateTab(activeTabId, thinkingModeTabPatch(researchOn ? '' : RESEARCH_MODE));
          onClose();
        },
      });
    }

    // Account (only when auth is enabled + signed in)
    if (authRequired && isAuthenticated) {
      cmds.push({ id: 'change-password', group: 'Account', label: 'Change Password', icon: <KeyRound size={16} />, keywords: ['account', 'security', 'login'], run: open('changePassword') });
      cmds.push({ id: 'sign-out', group: 'Account', label: 'Sign Out', icon: <LogOut size={16} />, keywords: ['logout', 'log out', 'exit', 'session', 'account'], run: () => { onClose(); logout().then(() => onNavigate('start')); } });
    }

    return cmds.map(withBothVerbs);
  }, [openModal, isOpen, closeModal, openAmbassador, onNavigate, onClose, addTab, closeTab, activeTabId, activeTab, updateTab, focusMode, toggleFocusMode, preference, setTheme, authRequired, isAuthenticated, logout]);
}
