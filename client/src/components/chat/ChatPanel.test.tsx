/**
 * What a press on Send does with "Run next message in background" on, and what adding a
 * file does in a chat whose only place is Home. The panel is real, its surroundings are not.
 */

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => {
  const nothing = () => {};
  const calls: string[] = [];
  const tab = { id: 't1', title: 'Moral luck', sessionId: null as string | null, messages: [] as object[] };
  const conversation = new Proxy({ activeTab: tab, tabs: [tab], activeTabId: 't1' } as Record<string, unknown>, {
    get: (known, name: string) => (name in known ? known[name] : (known[name] = nothing)),
  });
  return {
    calls, tab, conversation, nothing, offline: false, answered: Promise.resolve(),
    stream: {
      state: { phase: 'idle', liveContent: '', speaker: null as string | null, activePlan: null as object | null, activeDelegations: new Map(), activity: null },
      send: (r: { message: string; images?: unknown[] }) => { calls.push(`turn: ${r.message}, images: ${r.images?.length ?? 0}`); },
      steer: (text: string) => { calls.push(`steer: ${text}`); },
      stop: nothing, attach: nothing, detach: nothing,
    },
    agents: { activeProfile: { id: 'p', name: 'Ada', agentId: 'ada', kind: 'agent' }, profiles: [] as object[], getAgentName: () => 'Ada', getProfileById: () => null },
    notify: { notify: nothing, notifyError: nothing, notifySuccess: nothing },
    modal: { openModal: nothing },
    ambassador: { briefingForMessage: nothing, ask: nothing },
    plans: { upsertPlan: nothing, patchPlan: nothing },
    teams: { getWorkflowById: () => null, workflows: [] },
  };
});
vi.mock('../../contexts/ConversationContext', () => ({ useConversation: () => m.conversation }));
vi.mock('../../contexts/AgentProfileContext', () => ({ useAgentProfile: () => m.agents, useAgentProfileOptional: () => m.agents }));
vi.mock('../../contexts/AlloyWorkflowContext', () => ({ useAlloyWorkflow: () => m.teams }));
vi.mock('../../contexts/ModalContext', () => ({ useModal: () => m.modal }));
vi.mock('../../contexts/AmbassadorContext', () => ({ useAmbassador: () => m.ambassador }));
vi.mock('../../contexts/PlansContext', () => ({ usePlans: () => m.plans }));
vi.mock('../../contexts/NotificationContext', () => ({ useNotify: () => m.notify }));
vi.mock('../../hooks/useOpenAmbassador', () => ({ useOpenAmbassador: () => m.nothing }));
vi.mock('../../lib/hooks', async (original) => ({ ...(await original<object>()), useIsMobile: () => false }));
vi.mock('../../lib/storage', async (original) => ({ ...(await original<object>()), getActiveServerId: () => 's1' }));
vi.mock('../../lib/api', async (original) => {
  const real = await original<{ api: object }>();
  return { ...real, api: {
    ...real.api,
    getConfig: async () => ({}), getContextLimits: async () => null, listModels: async () => ({ models: [] }),
    listBackgroundChats: async () => ({ jobs: [] }), listChatRuns: async () => ({ runs: [] }),
    uploadChatImage: async () => ({ workspace_id: 'ws_home', doc_id: 'd1', media_type: 'image/png' }),
    getWorkspace: async (id: string) => ({ workspace: { id, name: id } }),
    createWorkspace: async (name: string) => { m.calls.push(`new project: ${name}`); return { workspace: { id: 'ws_1', name } }; },
    uploadDocument: async (id: string) => { m.calls.push(`file to: ${id}`); },
    enqueueBackgroundChat: async (r: { message: string; session_id?: string }) => {
      await m.answered;
      if (m.offline) throw new Error('offline');
      m.calls.push(`background: ${r.message}, in ${r.session_id}`);
    },
  } };
});
vi.mock('./useChatStream', () => ({ useChatStream: () => m.stream }));
vi.mock('../common/modelCatalog', () => ({ fetchGlobalDefaultModel: async () => null, fetchModelsOnce: async () => [] }));
vi.mock('../common/ModelPickerModal', () => ({ ModelPickerModal: () => null }));
vi.mock('./AgentSelectorDropdown', () => ({ AgentSelectorDropdown: () => null }));
vi.mock('./WelcomeProjectRow', () => ({ WelcomeProjectRow: () => null }));
vi.mock('./CheckpointsBadge', () => ({ CheckpointsBadge: () => null }));
vi.mock('./ConversationStateBadge', () => ({ ConversationStateBadge: () => null }));
vi.mock('./WorkspaceBadge', () => ({ WorkspaceBadge: () => null }));
vi.mock('./MessageImages', () => ({ MessageImages: () => <i data-testid="image" /> }));
import { ChatPanel } from './ChatPanel';
import { patchMeta } from '../../lib/conversationMeta';
import { AVATAR_OPTIONS } from '../../lib/avatars';

const step = (what: () => void) => act(async () => { what(); await new Promise((resolve) => setTimeout(resolve, 5)); });
const box = () => screen.getByRole('textbox');
const sendButton = () => document.querySelector<HTMLButtonElement>('.send-button')!;
const chip = () => document.querySelector('.bg-armed-chip');
const pick = (accept: string, file: File) => step(() => {
  fireEvent.change(document.querySelector(`input[type="file"]${accept}`)!, { target: { files: [file] } });
});
const relay = () => step(() => fireEvent.click(screen.getByRole('button', { name: 'Open Relay menu' })));
const write = (value: string) => step(() => fireEvent.change(box(), { target: { value } }));
const backgroundOn = async () => {
  await relay();
  await step(() => fireEvent.click(screen.getByRole('switch', { name: /^Run next message/ })));
  await relay();
};

describe('ChatPanel', () => {
  beforeEach(() => {
    Element.prototype.scrollTo = m.nothing as never;
    Object.assign(m, { offline: false, answered: Promise.resolve() });
    m.calls.length = 0;
    Object.assign(m.stream.state, { phase: 'idle', liveContent: '', speaker: null, activePlan: null });
    Object.assign(m.tab, { sessionId: null, messages: [] });
    patchMeta('t1', { workspaceId: undefined });
  });
  afterEach(cleanup);

  it('keeps a message with an image that cannot go to the background, and says so', async () => {
    render(<ChatPanel />);
    await backgroundOn();
    await pick('[accept*="image/png"]', new File(['x'], 'a.png', { type: 'image/png' }));
    await write('Which of the two is it?');
    expect(chip()).toHaveTextContent("Images and audio can't go to the background");
    expect(sendButton()).toBeDisabled();
    expect(sendButton().title).toBe("Images and audio can't go to the background");
    await step(() => fireEvent.keyDown(box(), { key: 'Enter' }));
    expect(m.calls).toEqual([]);
    expect(box()).toHaveValue('Which of the two is it?');
    expect(screen.getByTestId('image')).toBeInTheDocument();

    await step(() => fireEvent.click(screen.getByRole('button', { name: 'Cancel background mode' })));
    await step(() => fireEvent.click(sendButton()));
    expect(m.calls).toEqual(['turn: Which of the two is it?, images: 1']);
  });

  it('gives an answer that uses tools one name, while it is written and after', async () => {
    const timestamp = '2026-05-28T00:00:00.000Z';
    const names = () => [...document.querySelectorAll('.message-bubble.assistant')].map((part) => part.querySelector('.assistant-name')?.textContent ?? '');
    const asked = { id: 'q', type: 'user', content: 'Is it so?', timestamp };
    const said = { id: 'a', type: 'assistant', content: 'Let me look.', timestamp };
    const used = { id: 't', type: 'tool_call', toolName: 'checkpoint', toolCallId: 'c', arguments: {}, status: 'completed', timestamp };
    m.tab.messages = [asked];
    m.stream.state.phase = 'streaming';
    const { rerender } = render(<ChatPanel />);
    const show = (messages: object[], liveContent = '') => { m.tab.messages = messages; m.stream.state.liveContent = liveContent; rerender(<ChatPanel />); };
    expect(names()).toEqual(['Ada']);  // it thinks
    show([asked], 'Let me');
    expect(names()).toEqual(['Ada']);
    show([asked, said, used]);
    expect(names()).toEqual(['Ada', '']);
    show([asked, said, used], 'It is');
    expect(names()).toEqual(['Ada', '']);
    m.stream.state.phase = 'idle';
    show([asked, said, used, { ...said, id: 'b', content: 'It is so.' }, { ...asked, id: 'r' }, { ...said, id: 'd', content: 'Still.' }]);
    expect(names()).toEqual(['Ada', '', 'Ada']);
    // The same within a step of a plan.
    const planStep = { planId: 'p', subtaskId: 0, subtaskIndex: 1, subtaskCount: 2, subtaskTitle: 'Look' };
    show([asked, { ...said, planStep }, { ...used, planStep }, { ...said, id: 'b', planStep }, { ...said, id: 'd' }]);
    fireEvent.click(screen.getByRole('button', { name: /Step 1/ }));
    expect(names()).toEqual(['Ada', '', 'Ada']);
    // What is written now in a step that runs goes on with it.
    Object.assign(m.stream.state, { phase: 'streaming', activePlan: { subtasks: [{ subtaskId: 0, status: 'running' }] } });
    show([asked, { ...said, planStep }, { ...used, planStep }], 'And');
    expect(names()).toEqual(['Ada', '']);
    m.stream.state.activePlan = { subtasks: [{ subtaskId: 0, status: 'completed' }] };
    show([asked, { ...said, planStep }, { ...used, planStep }], 'So');
    expect(names()).toEqual(['Ada', 'Ada']);
  });

  it('gives the answer of an agent that was called with "@" its own name and picture', async () => {
    const timestamp = '2026-05-28T00:00:00.000Z';
    const heads = () => [...document.querySelectorAll('.message-bubble.assistant')].map((part) => part.querySelector('.assistant-name')?.textContent ?? '');
    const asked = { id: 'q', type: 'user', content: '@Bo, is it so?', timestamp };
    const said = { id: 'a', type: 'assistant', content: 'Let me look.', agentName: 'Bo', timestamp };
    const used = { id: 't', type: 'tool_call', toolName: 'checkpoint', toolCallId: 'c', arguments: {}, status: 'completed', timestamp };
    const picture = () => document.querySelector('.assistant-avatar svg')?.getAttribute('class');
    m.agents.profiles = [{ id: 'p', name: 'Ada', agentId: 'ada', kind: 'agent' }, { id: 'b', name: 'Bo', agentId: 'bo', kind: 'agent', avatar: AVATAR_OPTIONS[3].id }];
    m.tab.messages = [asked];
    m.stream.state.phase = 'streaming';
    const { rerender } = render(<ChatPanel />);
    const show = (messages: object[], state: object) => { m.tab.messages = messages; Object.assign(m.stream.state, state); rerender(<ChatPanel />); };
    const ada = picture();
    show([asked], { speaker: 'Bo' });  // it thinks
    expect(heads()).toEqual(['Bo']);
    const bo = picture();
    expect(bo).not.toBe(ada);
    show([asked], { liveContent: 'Let me' });
    expect([heads(), picture()]).toEqual([['Bo'], bo]);
    show([asked, said, used], { liveContent: 'It is' });
    expect([heads(), picture()]).toEqual([['Bo', ''], bo]);
    m.agents.profiles = [];
  });

  it('sends to the background while an answer is written, as the chip says', async () => {
    m.stream.state.phase = 'streaming';
    const { rerender } = render(<ChatPanel />);
    await backgroundOn();
    await write('And what would it cost?');
    expect(sendButton()).toBeDisabled();  // the conversation has no id yet
    expect(chip()).toHaveTextContent('This chat is still starting');
    m.tab.sessionId = 'c1';
    rerender(<ChatPanel />);
    expect(chip()).toHaveTextContent('Next message runs in the background');
    await step(() => fireEvent.click(sendButton()));
    expect(m.calls).toEqual(['background: And what would it cost?, in c1']);
    expect(chip()).toBeNull();

    await write('Shorter, please');
    await step(() => fireEvent.click(sendButton()));
    expect(m.calls.at(-1)).toBe('steer: Shorter, please');
  });

  it('puts the text back when the background cannot be reached', async () => {
    let answer = m.nothing;
    Object.assign(m, { offline: true, answered: new Promise<void>((resolve) => { answer = resolve; }) });
    const log = vi.spyOn(console, 'error').mockImplementation(m.nothing);
    render(<ChatPanel />);
    await backgroundOn();
    await write('Weigh both options');
    await step(() => fireEvent.click(sendButton()));
    await write('Briefly.');
    await step(() => answer());
    expect(box()).toHaveValue('Weigh both options\nBriefly.');
    expect(chip()).not.toBeNull();
    log.mockRestore();
  });

  it('starts a project for a file when the chat only has media in Home', async () => {
    patchMeta('t1', { workspaceId: 'ws_home' });
    render(<ChatPanel />);
    await relay();
    expect(screen.getByRole('button', { name: /^Add file ?Starts a project/ })).toBeEnabled();
    expect(box()).toHaveAttribute('placeholder', 'Message Ada…');
    await pick(':not([accept*="image/png"]):not([accept*="audio/"])', new File(['x'], 'notes.txt', { type: 'text/plain' }));
    expect(m.calls).toEqual(['new project: Moral luck', 'file to: ws_1']);
  });
});
