import { cleanup, render } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

const state = vi.hoisted(() => ({ tabs: [] as unknown[], saved: [] as unknown[], learning: false }));
vi.mock('../contexts/AgentProfileContext', () => ({ useAgentProfile: () => ({ profiles: [], activeProfile: null, getAgentName: () => 'Ada' }) }));
vi.mock('../contexts/ConversationContext', () => ({
  useConversation: () => ({
    tabs: state.tabs, serverConversations: state.saved, addTab: vi.fn(), switchTab: vi.fn(),
    relayToConversation: vi.fn(), refreshHistory: vi.fn(), restoreConversation: vi.fn(),
  }),
}));
vi.mock('../contexts/ConsolidationContext', () => ({ useConsolidation: () => ({ isActive: state.learning }) }));
vi.mock('../contexts/ModalContext', () => ({ useModal: () => ({ openModal: vi.fn() }) }));
import { StartPage } from './StartPage';

const tab = (title: string, ...said: string[]) => ({
  id: title, title, lastMessageAt: new Date().toISOString(), messages: said.map(content => ({ type: 'user', content })),
});
const saved = (title: string) => ({
  conversation_id: title, title, message_count: 2, preview: '', last_message_at: new Date(Date.now() - 86_400_000).toISOString(),
});

describe('StartPage', () => {
  afterEach(cleanup);

  it('lists the conversations in which something was said', () => {
    const titles = () => [...document.querySelectorAll('.start-recent-title')].map(title => title.textContent);
    state.tabs = [tab('New Conversation')];
    state.saved = [saved('Is moral luck a problem?')];
    render(<StartPage onNavigate={vi.fn()} />);
    expect(titles()).toEqual(['Is moral luck a problem?']);
    cleanup();

    state.tabs = [tab('Two readings of a passage', 'Compare them.')];
    render(<StartPage onNavigate={vi.fn()} />);
    expect(titles()).toEqual(['Two readings of a passage', 'Is moral luck a problem?']);
  });

  it('mentions memory only while it learns', () => {
    state.tabs = [];
    state.saved = [];
    render(<StartPage onNavigate={vi.fn()} />);
    expect(document.querySelector('.start-status')).toBeNull();
    cleanup();
    state.learning = true;
    render(<StartPage onNavigate={vi.fn()} />);
    expect(document.querySelector('.start-status')).toHaveTextContent('memory is learning');
  });
});
