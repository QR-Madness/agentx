/**
 * What the Deck calls its two actions: "Send to chat" and "Start task". The code calls them
 * relay and dispatch, and a person never reads that. The panel is real, its surroundings are
 * not. After every step of these walks, the whole screen is read.
 */

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { ComponentProps } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ModalContext, ModalEntryContext, type ModalInstance } from '../../contexts/ModalContext';

const m = vi.hoisted(() => {
  const nothing = () => {};
  const tab = { id: 't1', title: 'Moral luck', sessionId: 'c1' as string | null, messages: [], activeRun: null };
  const echo = { id: 'p2', name: 'Echo', agentId: 'echo', kind: 'ambassador', isDefaultAmbassador: true, ambassador: { voiceMode: false } };
  return {
    tab, echo, nothing,
    offline: false,
    writing: false,
    gate: null as Promise<void> | null,
    dispatched: 0,
    mic: [] as string[],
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
  await m.gate;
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
vi.mock('../../hooks/useDictation', async () => {
  const { useRef, useState } = await import('react');
  return {
    useDictation: ({ onTranscript }: { onTranscript: (text: string) => void }) => {
      const [recording, setRecording] = useState(false);
      m.say = onTranscript;
      // New ones each time it is drawn, as in the real one. An old one would have the words answered elsewhere.
      const draws = useRef(0);
      const draw = (draws.current += 1);
      const turn = (to: 'on' | 'off') => () => { m.mic.push(draw === draws.current ? to : `${to}, by an old one`); setRecording(to === 'on'); };
      const mic = { start: turn('on'), stopAndTranscribe: turn('off') };
      return { supported: true, recording, transcribing: m.writing, error: null, cancel: m.nothing, ...mic };
    },
  };
});
vi.mock('../../lib/api', async (original) => ({
  ...(await original<object>()),
  api: {
    getConfig: async () => ({}),
    listConversations: async () => ({ conversations: [{ conversation_id: 'c2', title: 'Garden plan' }] }),
    relayAmbassador: () => answer({ ok: true }),
    dispatchAmbassador: () => { m.dispatched += 1; return answer({ ok: true, conversation_id: 'c3' }); },
    voiceCommand: async () => await m.heard,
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
    Object.assign(m, { offline: false, writing: false, thread: [], gate: null, dispatched: 0 });
    m.toasts.length = 0;
    m.mic.length = 0;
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

  it('by voice, a proposal that fails is not called done, and stays to be confirmed', async () => {
    m.echo.ambassador.voiceMode = true;
    await openDeck();
    await say({ action: 'tool', text: '', tool: proposal });
    m.offline = true;
    await press('Start task');
    expect(m.toasts).toEqual(['The task could not be started: offline']);
    expect(screen.queryByText('Task started')).not.toBeInTheDocument();
    m.offline = false;
    await press('Start task');
    expect(screen.getByText('Task started')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Start task' })).not.toBeInTheDocument();
  });

  describe('a proposal that is being carried out', () => {
    /** Holds the server's answer back until `reply` is called. */
    let reply: () => Promise<void>;
    beforeEach(() => {
      let open = () => {};
      m.gate = new Promise((resolve) => { open = resolve; });
      reply = () => step(open);
      m.echo.ambassador.voiceMode = true;
    });
    const strip = () => screen.queryByRole('button', { name: 'Start task' });

    it('stays in sight and is not carried out twice', async () => {
      await openDeck();
      await say({ action: 'tool', text: '', tool: proposal });
      await press('Start task');
      expect(screen.getByText('One moment…')).toBeInTheDocument();
      for (const button of [strip()!, screen.getByTitle('Discard'), screen.getByTitle('Re-record')]) {
        // It has started: there is nothing left to take back. A disabled button would lose the keyboard focus.
        expect(button).toHaveAttribute('aria-disabled', 'true');
        expect(button).toBeEnabled();
        await step(() => { fireEvent.click(button); });
        expect(strip()).toBeInTheDocument();
        expect(screen.getByText('One moment…')).toBeInTheDocument();
      }
      await reply();
      expect([m.dispatched, strip()]).toEqual([1, null]);
      expect(m.toasts).toEqual(['Task started with Ada']);
    });

    it('can be confirmed again after it failed', async () => {
      await openDeck();
      await say({ action: 'tool', text: '', tool: proposal });
      await press('Start task');
      m.offline = true;
      await reply();
      expect(strip()).toHaveAttribute('aria-disabled', 'false');
      expect(screen.getByText('Review & confirm the proposal')).toBeInTheDocument();
      await press('Start task');
      expect(m.dispatched).toBe(2);
    });

    it('nor twice from the thread', async () => {
      m.echo.ambassador.voiceMode = false;
      m.thread = [{ kind: 'qa', id: 'q1', qa: {
        qa_id: 'q1', question: 'Who could compare them?', answer: 'Ada could.', status: 'done',
        toolCalls: [{ tool: 'dispatch_task', done: true, proposal }],
      } }];
      await openDeck();
      await press('Start task with Ada');
      await press('Start task with Ada');
      await press('Dismiss');
      expect(screen.queryByText('Proposal dismissed')).not.toBeInTheDocument();
      await reply();
      expect(m.dispatched).toBe(1);
      expect(screen.getByText('Task started with Ada')).toBeInTheDocument();
    });

    it('does not come back over what is there by the time it fails', async () => {
      await openDeck();
      await say({ action: 'tool', text: '', tool: proposal });
      await press('Start task');
      await step(() => { fireEvent.keyDown(document.body, { code: 'Space', key: ' ' }); });  // a new question instead
      m.offline = true;
      await reply();
      expect(m.toasts).toEqual(['The task could not be started: offline']);
      expect(strip()).not.toBeInTheDocument();
      expect(m.mic).toEqual(['on']);
      await step(() => { fireEvent.keyUp(document.body, { code: 'Space', key: ' ' }); });
      expect(m.mic).toEqual(['on', 'off']);
    });

    it('nor in another conversation', async () => {
      const { rerender } = render(<AmbassadorPanel deckThreadId="deck:default" />);
      await step(() => {});
      await say({ action: 'tool', text: '', tool: proposal });
      await press('Start task');
      await step(() => { rerender(<AmbassadorPanel deckThreadId="deck:other" />); });
      m.offline = true;
      await reply();
      expect(m.toasts).toHaveLength(1);
      expect(strip()).not.toBeInTheDocument();
    });
  });

  it('an answer stays with the conversation it was asked in', async () => {
    m.echo.ambassador.voiceMode = true;
    const { rerender } = render(<AmbassadorPanel deckThreadId="deck:default" />);
    await step(() => {});
    let answered = (_: object) => {};
    m.heard = new Promise<object>((resolve) => { answered = resolve; });
    await step(() => { m.say('archive this'); });
    await step(() => { rerender(<AmbassadorPanel deckThreadId="deck:other" />); });
    await step(() => { answered({ action: 'tool', text: '', tool: proposal }); });
    expect(screen.queryByRole('button', { name: 'Start task' })).not.toBeInTheDocument();
    expect(screen.getByText('Hold to talk')).toBeInTheDocument();  // and it waits for nothing here
  });

  describe('hold to talk', () => {
    const space = (on: Element) => {
      const left = fireEvent.keyDown(on, { code: 'Space', key: ' ' });
      return fireEvent.keyUp(on, { code: 'Space', key: ' ' }) && left;  // whether the browser may act on it
    };
    beforeEach(() => { m.echo.ambassador.voiceMode = true; });

    it('ends when the pointer lets go, also after an answer took the button’s place', async () => {
      await openDeck();
      await step(() => { fireEvent.pointerDown(screen.getByRole('button', { name: 'Hold to talk' })); });
      await step(() => { fireEvent.pointerUp(document.body, { pointerId: 7 }); });  // another finger
      await say({ action: 'tool', text: '', tool: proposal });
      expect(screen.queryByRole('button', { name: 'Hold to talk' })).not.toBeInTheDocument();
      await step(() => { fireEvent.pointerUp(document.body); });
      await step(() => { fireEvent.pointerUp(document.body); });  // another click ends nothing
      expect(m.mic).toEqual(['on', 'off']);
    });

    it('leaves Space to the button that the keyboard went to', async () => {
      await openDeck();
      await say({ action: 'tool', text: '', tool: proposal });
      const start = screen.getByRole('button', { name: 'Start task' });
      await step(() => { fireEvent.keyDown(document.body, { key: 'Tab', code: 'Tab' }); start.focus(); });
      await step(() => { expect(space(start)).toBe(true); });
      expect([m.mic, screen.queryByRole('button', { name: 'Start task' })]).toEqual([[], start]);
    });

    it('takes Space after a click, though the clicked button has the focus', async () => {
      await openDeck();
      const button = screen.getByRole('button', { name: 'Voice settings' });
      await step(() => { fireEvent.keyDown(document.body, { key: 'Tab', code: 'Tab' }); fireEvent.pointerDown(button); button.focus(); });
      await step(() => { expect(space(button)).toBe(false); });
      expect(m.mic).toEqual(['on', 'off']);
    });

    it('leaves Space to a field and to a question on top', async () => {
      await openDeck();
      for (const [tag, role] of [['textarea', ''], ['div', 'alertdialog'], ['div', 'menu']]) {
        const on = document.createElement(tag);
        if (role) on.setAttribute('role', role);
        on.tabIndex = 0;
        document.body.append(on);
        on.focus();
        await step(() => { expect(space(on)).toBe(true); });
        on.remove();
      }
      expect(m.mic).toEqual([]);
    });

    it('ends when the window is left, when the way to talk changes, and after a minute', async () => {
      await openDeck();
      const talk = () => step(() => { fireEvent.keyDown(document.body, { code: 'Space', key: ' ' }); });
      await talk();
      await step(() => { fireEvent.blur(window); });
      expect(m.mic).toEqual(['on', 'off']);
      await press('Voice settings');
      await press('Toggle');
      await talk();
      await press('Hold');
      expect(m.mic).toEqual(['on', 'off', 'on', 'off']);
      vi.useFakeTimers();
      try {
        act(() => { fireEvent.keyDown(document.body, { code: 'Space', key: ' ' }); });
        for (let seconds = 0; seconds < 60; seconds += 20) {
          act(() => { vi.advanceTimersByTime(20_000); });
          fireEvent.click(screen.getByRole('button', { name: 'Voice settings' }));  // the bar is drawn again
        }
      } finally {
        vi.useRealTimers();
      }
      expect(m.mic).toEqual(['on', 'off', 'on', 'off', 'on', 'off']);
    });

    /** The Ambassador beside the chat, and over it the pages that are open. The Deck has an Ambassador of its own. */
    const app = (modals: ModalInstance[]) => (
      <ModalContext.Provider value={{ modals } as unknown as ComponentProps<typeof ModalContext.Provider>['value']}>
        <AmbassadorPanel />
        {modals.some(({ id }) => id === 'deck') && <ModalEntryContext.Provider value="deck"><AmbassadorPanel deckThreadId="deck:default" /></ModalEntryContext.Provider>}
      </ModalContext.Provider>
    );

    it('ends when a page opens over the bar', async () => {
      const { rerender } = render(app([]));
      for (const mode of ['hold', 'toggle']) {
        if (mode === 'toggle') { await press('Voice settings'); await press('Toggle'); }
        m.mic.length = 0;
        await step(() => { fireEvent.keyDown(document.body, { code: 'Space', key: ' ' }); });
        await step(() => { rerender(app([{ id: 'memory' } as ModalInstance])); });
        expect(m.mic).toEqual(['on', 'off']);
        await step(() => { fireEvent.keyUp(document.body, { code: 'Space', key: ' ' }); });
        await step(() => { rerender(app([])); });
        expect(m.mic).toEqual(['on', 'off']);
      }
    });

    it('leaves Space to the button that the keyboard went to under a page', async () => {
      const { rerender } = render(app([]));
      await step(() => { rerender(app([{ id: 'memory' } as ModalInstance])); });
      const button = screen.getByRole('button', { name: 'Voice settings' });
      await step(() => { fireEvent.keyDown(document.body, { key: 'Tab', code: 'Tab' }); button.focus(); });
      await step(() => { rerender(app([])); });
      await step(() => { expect(space(button)).toBe(true); });
      expect(m.mic).toEqual([]);
    });

    it('is not heard by the bar under an open page', async () => {
      const page = { id: 'deck' } as ModalInstance;
      const { rerender } = render(app([]));
      for (const open of [[], [page], []]) {
        await step(() => { rerender(app(open)); });
        m.mic.length = 0;
        await step(() => { space(document.body); });
        expect(m.mic).toEqual(['on', 'off']);
      }
    });

    it('waits while the last words are written down', async () => {
      await openDeck();
      await say({ action: 'tool', text: '', tool: proposal });
      m.writing = true;
      await press('Voice settings');
      await step(() => { space(document.body); });
      expect(m.mic).toEqual([]);
      expect(screen.getByRole('button', { name: 'Start task' })).toBeInTheDocument();
    });

    it('is not begun by "retake": nothing would hold it', async () => {
      await openDeck();
      await say({ action: 'tool', text: '', tool: proposal });
      await step(() => { fireEvent.click(screen.getByTitle('Re-record')); });
      expect(m.mic).toEqual([]);
      expect(screen.getByRole('button', { name: 'Hold to talk' })).toBeInTheDocument();
    });

    it('says which way is chosen', async () => {
      await openDeck();
      await press('Voice settings');
      await press('Toggle');
      expect(['Hold', 'Toggle'].map((name) => screen.getByRole('button', { name }).getAttribute('aria-pressed'))).toEqual(['false', 'true']);
    });
  });

  it('says which one is on, to a screen reader too', async () => {
    await openDeck();
    const on = () => screen.getAllByRole('button', { pressed: true }).map((button) => button.textContent?.trim());
    expect(on()).toEqual(['Ask']);
    await press('Send to chat');
    expect(on()).toEqual(['Send to chat']);
    await press('Start task');
    expect(on()).toEqual(['Start task']);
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
