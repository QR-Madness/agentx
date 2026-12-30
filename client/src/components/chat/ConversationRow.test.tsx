import { useState } from 'react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ConversationRow } from './ConversationRow';
import type { ConversationItem, RowHandlers } from '../../hooks/useConversationList';

const item: ConversationItem = {
  key: 'c1', kind: 'tab', title: 'Moral luck', meta: {}, lastMessageAt: null, messageCount: 2, tabId: 't1',
};
const commitRename = vi.fn();
const openItem = vi.fn();

function Row() {
  const [editing, setEditing] = useState(false);
  const handlers = {
    openItem, startRename: () => setEditing(true), commitRename, setDraftTitle: vi.fn(), renameKeyDown: vi.fn(),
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

  it('opens by its name too, which is all the keyboard can reach of it', () => {
    render(<Row />);
    const name = screen.getByRole('button', { name: 'Moral luck' });
    fireEvent.click(name); // what Enter and Space do on a button
    expect(openItem.mock.calls).toEqual([[item]]);
    // The mouse opens the row, and leaves the focus where it was: else its actions would stay in view.
    expect(fireEvent.mouseDown(name)).toBe(false);
  });

  it('is renamed by a double click on its name', () => {
    render(<Row />);
    fireEvent.doubleClick(screen.getByText('Moral luck'));
    expect(screen.getByRole('textbox', { name: 'Rename conversation' })).toHaveFocus();
  });

  it('saves the name being edited when another row is pressed', () => {
    render(<><Row /><Row /></>);
    fireEvent.doubleClick(screen.getAllByText('Moral luck')[0]);
    commitRename.mockClear();
    fireEvent.mouseDown(screen.getByRole('button', { name: 'Moral luck' }));
    expect(commitRename).toHaveBeenCalledTimes(1);
  });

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
