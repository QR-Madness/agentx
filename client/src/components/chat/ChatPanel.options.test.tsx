/**
 * The composer's options, from the panel to what a chat sends. The chat, the panel and the
 * model picker are real, their surroundings are not.
 */

import { useSyncExternalStore } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => {
  const nothing = () => {};
  const ada = { id: 'p', name: 'Ada', agentId: 'ada', kind: 'agent', defaultModel: 'openai:gpt-own', enableMemory: true, reasoningStrategy: 'auto' };
  const bo = { id: 'q', name: 'Bo', agentId: 'bo', kind: 'agent', availableForDelegation: true };
  const listeners = new Set<() => void>();
  const store = { tab: {} as Record<string, unknown>, listeners, nothing, ada, sent: [] as object[], preferences: {} as object };
  const patch = (over: object) => { store.tab = { ...store.tab, ...over }; listeners.forEach(tell => tell()); };
  const known: Record<string, unknown> = {
    updateTab: (_: string, over: object) => patch(over),
    setActiveTabModel: (modelOverride: string | null) => patch({ modelOverride }),
    appendMessage: (message: object) => patch({ messages: [...store.tab.messages as object[], message] }),
  };
  return {
    ...store, store, patch, known,
    createWorkspace: vi.fn(async () => ({ workspace: { id: 'ws_new' } })), uploadDocument: vi.fn(async () => ({})),
    agents: { activeProfile: ada as object, profiles: [ada, bo], getAgentName: () => 'Ada', getProfileById: () => null },
    stream: {
      state: { phase: 'idle', liveContent: '', activeDelegations: new Map(), activity: null },
      send: (request: object) => { store.sent.push(request); },
      steer: nothing, stop: nothing, attach: nothing, detach: nothing,
    },
    stable: { modal: { openModal: nothing }, ambassador: { briefingForMessage: nothing, ask: nothing }, plans: { upsertPlan: nothing, patchPlan: nothing }, notify: { notify: nothing, notifyError: nothing, notifySuccess: nothing } },
    teams: { getWorkflowById: () => null, workflows: [] },
  };
});
vi.mock('../../contexts/ConversationContext', () => ({
  useConversation: () => {
    const tab = useSyncExternalStore(tell => { m.listeners.add(tell); return () => m.listeners.delete(tell); }, () => m.store.tab);
    return new Proxy({ ...m.known, activeTab: tab, tabs: [tab], activeTabId: 't1' } as Record<string, unknown>, {
      get: (known, name: string) => (name in known ? known[name] : m.nothing),
    });
  },
}));
vi.mock('../../contexts/AgentProfileContext', () => ({ useAgentProfile: () => m.agents, useAgentProfileOptional: () => m.agents }));
vi.mock('../../contexts/AlloyWorkflowContext', () => ({ useAlloyWorkflow: () => m.teams }));
vi.mock('../../contexts/ModalContext', () => ({ useModal: () => m.stable.modal }));
vi.mock('../../contexts/AmbassadorContext', () => ({ useAmbassador: () => m.stable.ambassador }));
vi.mock('../../contexts/PlansContext', () => ({ usePlans: () => m.stable.plans }));
vi.mock('../../contexts/NotificationContext', () => ({ useNotify: () => m.stable.notify }));
vi.mock('../../hooks/useOpenAmbassador', () => ({ useOpenAmbassador: () => m.nothing }));
vi.mock('../../lib/hooks', async (original) => ({ ...(await original<object>()), useIsMobile: () => false }));
vi.mock('../../lib/storage', async (original) => ({ ...(await original<object>()), getActiveServerId: () => 's1' }));
vi.mock('../../lib/api', async (original) => {
  const real = await original<{ api: object }>();
  return { ...real, api: {
    ...real.api,
    createWorkspace: m.createWorkspace, uploadDocument: m.uploadDocument,
    getWorkspace: async (id: string) => ({ workspace: { id, name: 'Field study' } }),
    getConfig: async () => ({ preferences: m.store.preferences }), getContextLimits: async () => null,
    listModels: async () => ({ models: [{ id: 'openai:gpt-other', name: 'Other', provider: 'openai' }] }),
    listProviders: async () => ({ providers: [] }), listBackgroundChats: async () => ({ jobs: [] }), listChatRuns: async () => ({ runs: [] }),
  } };
});
vi.mock('./useChatStream', () => ({ useChatStream: () => m.stream }));
vi.mock('./AgentSelectorDropdown', () => ({ AgentSelectorDropdown: () => null }));
vi.mock('./WelcomeProjectRow', () => ({ WelcomeProjectRow: () => null }));
vi.mock('./CheckpointsBadge', () => ({ CheckpointsBadge: () => null }));
vi.mock('./ConversationStateBadge', () => ({ ConversationStateBadge: () => null }));
vi.mock('./MessageBubble', () => ({ MessageBubble: () => null }));
import { ChatPanel } from './ChatPanel';
import { UPLOAD_ACCEPT } from '../../lib/api';
import { patchMeta } from '../../lib/conversationMeta';
import { SURFACES } from '../../lib/surfaces';

const settled = () => act(async () => { await new Promise(resolve => setTimeout(resolve, 30)); });
const start = async (tab: object = {}, agent: object = {}) => {
  m.store.tab = { id: 't1', title: 'Moral luck', sessionId: null, messages: [], ...tab };
  m.agents.activeProfile = { ...m.ada, ...agent };
  const user = userEvent.setup();
  render(<ChatPanel />);
  await settled();
  const press = async (role: string, name: string | RegExp) => { await user.click(screen.getByRole(role, { name })); await settled(); };
  const keys = async (typed: string) => { await user.keyboard(typed); await settled(); };
  const send = async (text: string) => { await user.type(document.querySelector('.input-container textarea')!, text); await keys('{Enter}'); return m.store.sent.at(-1) as Record<string, unknown>; };
  await press('button', 'Options');
  return { press, keys, send };
};
const panel = () => screen.queryByRole('dialog', { name: 'Options for this chat' });
/** A setting as the panel shows it: its value and the line that explains it. */
const setting = (name: string) => {
  const control = screen.queryByRole('switch', { name }) ?? screen.getByRole('button', { name: new RegExp(`^${name} `) });
  const value = control.getAttribute('aria-checked') ?? control.textContent;
  return [value, document.getElementById(control.getAttribute('aria-describedby')!)?.textContent];
};

describe('the options of a chat', () => {
  beforeEach(() => {
    Element.prototype.scrollTo = m.nothing as never;
    Element.prototype.scrollIntoView = m.nothing;
    m.store.sent.length = 0;
    m.store.preferences = {};
  });
  afterEach(cleanup);

  it('take effect: in the panel, on the chat and in what is sent', async () => {
    const { press, keys, send } = await start();
    await press('switch', 'Memory');
    await press('switch', 'Teammates');
    await press('button', /^Thinking/);
    await press('menuitemradio', /^Step-by-step/);
    expect([setting('Memory')[0], setting('Teammates')[0], setting('Thinking')[0]]).toEqual(['false', 'false', 'Step-by-step']);
    expect(document.querySelector('.no-memo-banner')).toHaveTextContent('Memory is off.');
    await press('button', /^Model/);
    await press('button', /Other/);
    await press('button', /Use this model/);
    await keys('{Escape}');
    expect(await send('Is luck a moral matter?')).toMatchObject({
      model: 'openai:gpt-other', use_memory: false, disable_delegation: true, thinking_pattern: 'cot',
    });

    await press('button', 'Options');
    expect(screen.getByRole('switch', { name: 'Memory' })).toBeDisabled();
    await press('button', /^Thinking/);
    await press('menuitemradio', /^Research/);
    await press('switch', 'Teammates');
    await keys('{Escape}');
    const second = await send('And in law?');
    expect(second).toMatchObject({ research_mode: true, use_memory: false });
    expect([second.thinking_pattern, second.disable_delegation]).toEqual([undefined, undefined]);
  }, 20_000); // two chats' worth of clicks: near the usual 5 s when the machine is busy

  it('say what the agent itself is set to', async () => {
    m.store.preferences = { default_model: 'anthropic:claude-default', default_reasoning_strategy: 'reflection' };
    await start({}, { defaultModel: undefined, enableMemory: false, reasoningStrategy: 'cot' });
    expect(setting('Model')).toEqual(['claude-default', 'The default from Settings']);
    expect(setting('Memory')).toEqual(['false', 'This agent has no memory. The chat is gone once you close it']);
    expect(screen.getByRole('switch', { name: 'Memory' })).toBeDisabled();
    expect(setting('Thinking')).toEqual(['Step-by-step', "The agent's own"]);
    expect([...document.querySelectorAll('.composer-chip')].map(chip => chip.textContent)).toEqual(['Options']);
  });

  it('say what Settings are set to, for an agent that has no way of its own', async () => {
    m.store.preferences = { default_reasoning_strategy: 'reflection' };
    await start({}, { defaultModel: undefined });
    expect(setting('Model')).toEqual(['Default model', 'Settings name no default yet']);
    expect(setting('Thinking')).toEqual(['Reflect', 'The default from Settings']);
  });

  it('leave Research out of a team’s chat, and out of what it sends', async () => {
    const { keys, send } = await start({ workflowId: 'w1', thinkingMode: 'research' });
    expect(setting('Thinking')).toEqual(['Auto', 'Picked for each message']);
    await keys('{Escape}');
    expect((await send('Who weighs which side?')).research_mode).toBeUndefined();
  });

  it('can be used with the keyboard: one Escape for one layer, and the picker keeps the focus', async () => {
    const { press, keys } = await start();
    await press('button', /^Thinking/);
    expect(screen.getAllByRole('menuitemradio').length).toBeGreaterThan(2);
    await keys('{Escape}');
    expect(screen.queryByRole('menuitemradio')).toBeNull();
    expect(panel()).toBeInTheDocument();
    await keys('{Escape}');
    expect(panel()).toBeNull();
    const options = screen.getByRole('button', { name: 'Options' });
    expect(options).toHaveFocus();

    await keys('{Enter}');
    act(() => screen.getByRole('button', { name: /^Model/ }).focus());
    await keys('{Enter}');
    expect(panel()).toBeNull();
    expect(screen.getByRole('dialog', { name: 'Choose a model' })).toHaveFocus();
    await keys('{ArrowDown}{ArrowDown}{Enter}');
    expect(m.store.tab.modelOverride).toBe('openai:gpt-other');
    expect(panel()).toBeNull();
    expect(options).toHaveFocus();
  });
});

describe('the project of a chat', () => {
  const openModal = vi.fn();
  beforeEach(() => {
    Element.prototype.scrollTo = m.nothing as never;
    Element.prototype.scrollIntoView = m.nothing;
    openModal.mockClear();
    m.stable.modal = { openModal };
    m.store.tab = { id: 't1', title: 'Moral luck', sessionId: null, messages: [] };
  });
  afterEach(() => { cleanup(); patchMeta('t1', { workspaceId: undefined }); m.stable.modal = { openModal: m.nothing }; });
  const openRelay = async () => {
    await userEvent.click(screen.getByRole('button', { name: 'Open Relay menu' }));
    await settled();
  };
  const hubOn = (initialWorkspaceId?: string) => [[{ ...SURFACES.workspaces, props: { initialWorkspaceId } }]];

  it('is where its badge and the Relay open the hub', async () => {
    patchMeta('t1', { workspaceId: 'ws_7' });
    render(<ChatPanel />);
    await settled();
    await userEvent.click(screen.getByTitle(/^Project: Field study/));
    expect(openModal.mock.calls).toEqual(hubOn('ws_7'));
    openModal.mockClear();
    await openRelay();
    await userEvent.click(screen.getByText('Project', { exact: true }));
    expect(openModal.mock.calls).toEqual(hubOn('ws_7'));
  });

  it('is none in a new chat: the hub opens as it is', async () => {
    render(<ChatPanel />);
    await settled();
    await openRelay();
    await userEvent.click(screen.getByText('Browse or attach a project'));
    expect(openModal.mock.calls).toEqual(hubOn(undefined));
  });

  // jsdom has no picker. The stand-in does what a browser may do: clearing the input empties the
  // very list that the change event handed out.
  it('gets the files picked before it existed', async () => {
    render(<ChatPanel />);
    await settled();
    const input = [...document.querySelectorAll<HTMLInputElement>('input[type=file]')].find(i => i.accept === UPLOAD_ACCEPT)!;
    const list = [new File(['x'], 'a.md'), new File(['y'], 'b.md')];
    Object.defineProperties(input, {
      files: { value: list },
      value: { get: () => '', set: () => { list.length = 0; } },
    });
    fireEvent.change(input);
    expect(list).toEqual([]);
    await waitFor(() => expect(m.uploadDocument).toHaveBeenCalledTimes(2));
    expect(m.createWorkspace).toHaveBeenCalledTimes(1);
    expect((m.uploadDocument.mock.calls as unknown as [string, File][]).map(([id, { name }]) => [id, name]))
      .toEqual([['ws_new', 'a.md'], ['ws_new', 'b.md']]);
  });

  it('takes the files the server takes', async () => {
    render(<ChatPanel />);
    await settled();
    const accepted = [...document.querySelectorAll<HTMLInputElement>('input[type=file]')].map(input => input.accept);
    expect(accepted).toContain(UPLOAD_ACCEPT);
    expect(UPLOAD_ACCEPT).toMatch(/^\.pdf,.*,\.text,text\/\*,application\/pdf$/);
    expect(accepted.join()).not.toMatch(/\.(xml|cc|hpp|rb|php)\b/);
  });
});

describe('the view of a chat', () => {
  afterEach(cleanup);

  it('stays on the greeting until there is something to follow, and then follows it', async () => {
    const follow = vi.fn();
    Element.prototype.scrollIntoView = follow;
    m.store.sent.length = 0;
    m.store.tab = { id: 't1', title: 'Moral luck', sessionId: null, messages: [] };
    render(<ChatPanel />);
    await settled();
    expect(follow).not.toHaveBeenCalled();

    // A small window: the greeting is longer than the view, and the user reads it from the top.
    const list = document.querySelector('.chat-panel-messages')!;
    Object.defineProperties(list, { scrollHeight: { value: 900 }, clientHeight: { value: 300 } });
    act(() => { list.dispatchEvent(new Event('scroll')); });
    expect(screen.queryByRole('button', { name: 'Jump to latest message' })).toBeNull();
    act(() => { m.patch({ messages: [{ id: 'u1', type: 'user', content: 'Is luck a moral matter?' }] }); });
    await settled();
    expect(follow).toHaveBeenCalled();

    act(() => { list.dispatchEvent(new Event('scroll')); });
    expect(screen.getByRole('button', { name: 'Jump to latest message' })).toBeInTheDocument();
  });
});
