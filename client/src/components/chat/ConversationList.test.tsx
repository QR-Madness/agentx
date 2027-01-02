import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';

const LONG = 'A field study of how people weigh luck when they judge each other';
vi.mock('../../hooks/useConversationList', () => ({
  useConversationList: () => ({
    projects: [{ id: 'ws_1', name: LONG, items: [{}, {}] }], groupsCollapsed: new Set(['ws:ws_1']),
    pinned: [], groups: [], openItems: [], pastByBucket: [], archived: [], filteredLiveRuns: [],
    selected: new Set(), selectionMode: false, searchQuery: '', totalCount: 2, openCount: 0,
  }),
}));
vi.mock('../../contexts/ModalContext', () => ({ useModal: () => ({ openModal: () => {} }) }));
import { ConversationList } from './ConversationList';

afterEach(cleanup);

// jsdom measures nothing: the name is an element of its own, which the stylesheet cuts.
it("heads a project's conversations with its name, in full on hover, and their number", () => {
  render(<ConversationList onActivated={() => {}} autoFocusSearch={false} />);
  const header = screen.getByTitle(LONG);
  expect(header.tagName).toBe('BUTTON');
  expect([...header.querySelectorAll('span')].map(span => [span.className, span.textContent])).toEqual([
    ['history-section-name', LONG], ['history-section-count', '2'],
  ]);
});
