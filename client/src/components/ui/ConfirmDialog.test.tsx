import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ConfirmProvider, useConfirm } from './ConfirmDialog';

it('is a question on top, with the focus on its answer until it is given', async () => {
  const told = vi.fn();
  function Ask() {
    const confirm = useConfirm();
    return <button onClick={() => { void confirm({ title: 'Delete it?', confirmLabel: 'Delete', danger: true }).then(told); }}>Ask</button>;
  }
  render(<ConfirmProvider><Ask /></ConfirmProvider>);
  const asked = screen.getByRole('button', { name: 'Ask' });
  asked.focus();
  fireEvent.click(asked);
  const question = await screen.findByRole('alertdialog', { name: 'Delete it?' });
  const answer = screen.getByRole('button', { name: 'Delete' });
  expect(question).toContainElement(answer);
  expect(answer).toHaveFocus();
  fireEvent.click(answer);
  await vi.waitFor(() => expect(told).toHaveBeenCalledWith(true));
  await vi.waitFor(() => expect(asked).toHaveFocus());
});

it('is answered with no when another question takes its place', async () => {
  const told = vi.fn();
  function Ask() {
    const confirm = useConfirm();
    const ask = (title: string) => { void confirm({ title }).then((yes) => told(title, yes)); };
    return <button onClick={() => { ask('Delete it?'); ask('Leave?'); }}>Ask</button>;
  }
  render(<ConfirmProvider><Ask /></ConfirmProvider>);
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }));
  await screen.findByRole('alertdialog', { name: 'Leave?' });
  expect(told.mock.calls).toEqual([['Delete it?', false]]);
  fireEvent.click(screen.getByRole('button', { name: 'Confirm' }));
  await vi.waitFor(() => expect(told).toHaveBeenLastCalledWith('Leave?', true));
});
