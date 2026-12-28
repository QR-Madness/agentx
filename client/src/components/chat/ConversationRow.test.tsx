import { useState } from 'react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ConversationRow } from './ConversationRow';
import type { ConversationItem, RowHandlers } from '../../hooks/useConversationList';

const item: ConversationItem = {
  key: 'c1', kind: 'tab', title: 'Moral luck', meta: {}, lastMessageAt: null, messageCount: 2, tabId: 't1',
};
const commitRename = vi.fn();

function Row() {
  const [editing, setEditing] = useState(false);
  const handlers = {
    startRename: () => setEditing(true), commitRename, setDraftTitle: vi.fn(), renameKeyDown: vi.fn(),
    existingGroups: [], existingProjects: [], formatDate: () => '',
  } as unknown as RowHandlers;
  return (
    <ConversationRow
      item={item} handlers={handlers} isActive={false} editing={editing} busy={false} checked={false}
      selectionMode={false} draftTitle={item.title} onOpenIconPicker={vi.fn()} onNewGroup={vi.fn()}
    />
  );
}

describe('ConversationRow', () => {
  afterEach(cleanup);

  // The buttons lie over the end of the title: a click there would close the conversation.
  it('has no buttons over the title while it is edited, and the box keeps the focus', async () => {
    render(<Row />);
    fireEvent.keyDown(screen.getByRole('button', { name: 'Conversation actions' }), { key: 'Enter' });
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Rename' }));
    await new Promise((resolve) => setTimeout(resolve, 20));  // the menu gives the focus back late
    expect(screen.getByRole('textbox', { name: 'Rename conversation' })).toHaveFocus();
    expect(commitRename).not.toHaveBeenCalled();
    expect(screen.queryByRole('button')).toBeNull();
  });
});
