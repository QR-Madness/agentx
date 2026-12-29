/**
 * What the Deck calls its two actions: "Send to chat" and "Start task". The code calls them
 * relay and dispatch, and a person never reads that. The panel is real, its surroundings are
 * not. After every step of these walks, the whole screen is read.
 */

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => {
  const nothing = () => {};
  const tab = { id: 't1', title: 'Moral luck', sessionId: 'c1' as string | null, messages: [], activeRun: null };
  const echo = { id: 'p2', name: 'Echo', agentId: 'echo', kind: 'ambassador', isDefaultAmbassador: true, ambassador: { voiceMode: false } };
  return {
    tab, echo, nothing,
    offline: false,
    toasts: [] as string[],
    thread: [] as unknown[],
    heard: {} as object,
    say: nothing as (text: string) => void,
    conversation: {
      activeTab: tab, tabs: [tab], relayToConversation: () => true, refreshHistory: async () => {},
      // A new conversation has nothing stored yet, and the server says 404.
      restoreConversation: async () => { throw new Error('not found'); },
      addTab: () => ({ id: 't2' }), updateTab: nothing, switchTab: nothing,
    },
    agents: { profiles: [{ id: 'p1', name: 'Ada', agentId: 'ada', kind: 'agent' }, echo], getAgentName: () => 'Ada' },
    speech: { playingId: null, loadingId: null, speak: nothing, stop: nothing, unlock: nothing },
  };
});
const answer = async <T,>(value: T) => {
  if (m.offline) throw new Error('offline');
  return value;
};
vi.mock('../../contexts/ConversationContext', () => ({ useConversation: () => m.conversation }));
vi.mock('../../contexts/AgentProfileContext', () => ({ useAgentProfile: () => m.agents }));
vi.mock('../../contexts/AmbassadorContext', () => {
  const value = {
    briefingsFor: () => [], qaFor: () => [], threadFor: () => m.thread, titleFor: () => '', refresh: async () => {},
    cancel: m.nothing, cancelQa: m.nothing, ask: m.nothing, renameThread: m.nothing, clearThread: m.nothing,
    listInquiries: async () => {},
  };
  return { useAmbassador: () => value };
});
vi.mock('../../contexts/NotificationContext', () => {
  const value = {
    notifySuccess: (message: string) => { m.toasts.push(message); },
    notifyError: (err: Error, title: string) => { m.toasts.push(`${title}: ${err.message}`); },
  };
  return { useNotify: () => value };
});
vi.mock('../ui/ConfirmDialog', async (original) => ({ ...(await original<object>()), useConfirm: () => async () => true }));
vi.mock('../../hooks/useSpeech', () => ({ useSpeech: () => m.speech }));
vi.mock('../../hooks/useDictation', () => ({
  useDictation: ({ onTranscript }: { onTranscript: (text: string) => void }) => {
    m.say = onTranscript;
    return { supported: true, recording: false, transcribing: false, error: null, start: m.nothing, stopAndTranscribe: m.nothing, cancel: m.nothing };
  },
}));
vi.mock('../../lib/api', async (original) => ({
  ...(await original<object>()),
  api: {
    getConfig: async () => ({}),
    listConversations: async () => ({ conversations: [{ conversation_id: 'c2', title: 'Garden plan' }] }),
    relayAmbassador: () => answer({ ok: true }),
    dispatchAmbassador: () => answer({ ok: true, conversation_id: 'c3' }),
    voiceCommand: async () => m.heard,
  },
}));
import { AmbassadorPanel } from './AmbassadorPanel';

const TASK = 'Compare the three accounts of moral luck.';
const proposal = { proposal_id: 'prop_1', action: 'dispatch', agent_id: 'ada', agent_name: 'Ada', task: TASK };

/** All that is read, or read out: text, tooltips, labels, placeholders, toasts. */
const words = () => [
  document.body.textContent,
  ...[...document.querySelectorAll('*')].flatMap((el) => ['title', 'aria-label', 'placeholder'].map((name) => el.getAttribute(name))),
  ...m.toasts,
].filter(Boolean).join('\n');

const step = async (what: () => void) => {
  await act(async () => { what(); await new Promise((resolve) => setTimeout(resolve, 5)); });
  expect(words()).not.toMatch(/relay|dispatch|worker/i);
};
const openDeck = () => step(() => { render(<AmbassadorPanel deckThreadId="deck:default" />); });
const press = (name: string) => step(() => { fireEvent.click(screen.getAllByRole('button', { name })[0]); });
const write = (value: string) => step(() => { fireEvent.change(screen.getByRole('textbox'), { target: { value } }); });
const choose = async (picker: string, name: string) => {
  await step(() => { fireEvent.keyDown(screen.getByRole('button', { name: picker }), { key: 'Enter' }); });
  await step(() => { fireEvent.click(screen.getByRole('menuitem', { name })); });
};
const say = (heard: object) => step(() => { m.heard = heard; m.say('and the second one?'); });

describe('the names of the Deck’s two actions', () => {
  beforeEach(() => {
    localStorage.clear();
    Object.assign(m, { offline: false, thread: [] });
    m.toasts.length = 0;
    m.tab.sessionId = 'c1';
    m.echo.ambassador.voiceMode = false;
  });
  afterEach(cleanup);

  it('Send to chat: from the choice of a conversation to the note that it was sent', async () => {
    await openDeck();
    await press('Send to chat');
    expect(screen.getByRole('textbox')).toHaveAttribute('placeholder', 'Choose a conversation, then write your message…');
    await write('Which of the two came first?');
    await press('Send your message to the chat');
    expect(screen.getByText('Choose a conversation to send to.')).toBeInTheDocument();

    await choose('Send to: choose a conversation…', 'Garden plan');
    expect(screen.getByRole('button', { name: 'Send to: Garden plan' })).toBeInTheDocument();
    m.offline = true;
    await press('Send your message to the chat');
    expect(screen.getByText('The message could not be sent. Try again.')).toBeInTheDocument();
    m.offline = false;
    await press('Send your message to the chat');
    expect(screen.getByText(/^Sent to Garden plan/)).toBeInTheDocument();
  });

  it('Start task: from the choice of an agent to the note that it has started', async () => {
    await openDeck();
    await press('Start task');
    expect(screen.getByRole('textbox')).toHaveAttribute('placeholder', 'Choose an agent, then describe the task…');
    await choose('Start with: choose an agent…', 'Ada');
    expect(screen.getByRole('button', { name: 'Start with: Ada' })).toBeInTheDocument();
    await write(TASK);
    m.offline = true;
    await press('Start the task');
    expect(screen.getByText('The task could not be started: offline')).toBeInTheDocument();
    m.offline = false;
    fireEvent.click(screen.getByRole('button', { name: 'Start the task' }));
    expect(screen.getByText('Starting the task with Ada…')).toBeInTheDocument();
    await step(() => {});
    expect(screen.getByText('Task started with Ada. It runs in a new conversation.')).toBeInTheDocument();
  });

  it('a task that the ambassador proposes starts with a button of the same name', async () => {
    m.thread = [{ kind: 'qa', id: 'q1', qa: {
      qa_id: 'q1', question: 'Who could compare them?', answer: 'Ada could.', status: 'done',
      toolCalls: [{ tool: 'dispatch_task', done: true, proposal }],
    } }];
    await openDeck();
    expect(screen.getByText(`Start this task with Ada? "${TASK}"`)).toBeInTheDocument();
    m.offline = true;
    await press('Start task with Ada');
    m.offline = false;
    await press('Start task with Ada');
    expect(m.toasts).toEqual(['The task could not be started: offline', 'Task started with Ada']);
    expect(screen.getByText('Task started with Ada')).toBeInTheDocument();
  });

  it('by voice they are the same', async () => {
    m.echo.ambassador.voiceMode = true;
    await openDeck();
    await say({ action: 'answer', text: 'Two are from 1976.' });
    await press('↦ send to chat instead');
    await press('Send to chat');
    expect(screen.getByText('Choose a conversation first: open Text, then Send to chat.')).toBeInTheDocument();
    await say({ action: 'tool', text: '', tool: proposal });
    await press('Start task');
    expect(m.toasts).toEqual(['Task started with Ada']);
  });

  it('beside a chat too, with a conversation and without one', async () => {
    await step(() => { render(<AmbassadorPanel />); });
    await press('Send to chat');
    await write('Which of the two came first?');
    await press('Send your message to the chat');
    expect(screen.getByText('Sent to Moral luck.')).toBeInTheDocument();
    cleanup();

    m.tab.sessionId = null;
    await step(() => { render(<AmbassadorPanel />); });
    expect(screen.getByText(/send a message to the chat/)).toBeInTheDocument();
  });
});
