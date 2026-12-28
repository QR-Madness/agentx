/** What the page of a fact says and offers, by what became of the fact. */

import { useState } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { MemoryFact } from '../../lib/api';
import { ModalProvider } from '../../contexts/ModalContext';
import { ConfirmProvider } from '../ui/ConfirmDialog';

const [remember, forget] = vi.hoisted(() => [vi.fn(), vi.fn()]);
vi.mock('../../lib/hooks', () => {
  const mutation = () => ({ mutate: vi.fn(), loading: false });
  return {
    useUpdateMemoryFact: mutation, useDeleteMemoryFact: mutation,
    useForgetMemoryFact: () => ({ mutate: forget, loading: false }),
    useLinkFactEntity: mutation, useUnlinkFactEntity: mutation,
    useRememberMemoryFact: () => ({ mutate: remember, loading: false }),
    useFactProvenance: () => ({ fetch: vi.fn(), loading: false }),
    useMemoryEntities: () => ({ entities: [], loading: false }),
  };
});
import { FactDetail } from './FactDetail';

const fact: MemoryFact = {
  id: 'f1', claim: 'The committee meets on Tuesdays', confidence: 0.9, source: 'extraction', channel: '_default',
  created_at: '2026-11-26T12:00:00Z', entity_ids: ['e1'], entities: [{ id: 'e1', name: 'Committee', type: 'Group' }], state: 'in_use',
};
const onUpdated = vi.fn();
const show = (more: Partial<MemoryFact>) => render(
  <ConfirmProvider><ModalProvider>
    <FactDetail fact={{ ...fact, ...more }} onClose={vi.fn()} onDeleted={vi.fn()} onUpdated={onUpdated} onNavigateEntity={vi.fn()} />
  </ModalProvider></ConfirmProvider>,
);
const offered = (name: RegExp) => screen.queryByRole('button', { name }) !== null;

describe('The page of a fact', () => {
  beforeEach(() => vi.clearAllMocks());
  afterEach(cleanup);

  it('names what took the place of a replaced fact, and does not offer to remember that one', () => {
    show({ state: 'replaced', replaced_by: 'The committee meets on Mondays' });
    expect(screen.getByText(/^Replaced/)).toHaveTextContent('Replaced by “The committee meets on Mondays”. Agents no longer use it.');
    expect([offered(/^Remember/), offered(/^Forget/)]).toEqual([false, true]);
  });

  it('brings a forgotten fact back, with the entities it is about', async () => {
    show({ state: 'forgotten' });
    expect(screen.getByText(/^Forgotten\. Agents/)).toHaveTextContent('Choose Remember to bring it back.');
    expect([offered(/^Remember/), offered(/^Forget/)]).toEqual([true, false]);
    const { entities, ...answer } = { ...fact, salience: 0.9 };
    remember.mockResolvedValue(answer);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /^Remember/ })); });
    expect(remember).toHaveBeenCalledWith('f1');
    expect(onUpdated).toHaveBeenCalledWith({ ...answer, entities });
  });

  it('offers to remember a fact again that was remembered and then forgotten', async () => {
    const Page = () => {
      const [shown, setShown] = useState(fact);
      return <FactDetail fact={shown} onClose={vi.fn()} onDeleted={vi.fn()} onUpdated={setShown} onNavigateEntity={vi.fn()} />;
    };
    render(<ConfirmProvider><ModalProvider><Page /></ModalProvider></ConfirmProvider>);
    const press = (name: RegExp) => act(async () => { fireEvent.click(screen.getByRole('button', { name })); });
    remember.mockResolvedValue({ ...fact, salience: 0.9 });
    forget.mockResolvedValue({ success: true, mode: 'soft', fact_id: 'f1', fact: { ...fact, state: 'forgotten' } });

    await press(/^Remember$/);
    expect(offered(/^Remembered$/)).toBe(true);
    await press(/^Forget$/);
    await press(/Confirm/);
    expect(screen.getByText(/^Forgotten\. Agents/)).toBeInTheDocument();
    expect([offered(/^Remember$/), offered(/^Remembered$/)]).toEqual([true, false]);
  });

  it.each([['_default', true], ['_global', false]])('asks before it forgets a fact in %s', (channel, copied) => {
    show({ channel });
    fireEvent.click(screen.getByRole('button', { name: /^Forget$/ }));
    const question = screen.getByText(/^Forget this fact\?/);
    expect(question).toHaveTextContent('It goes out of use, and you find it under “Forgotten”.');
    expect(question.textContent?.includes('If “All chats” has it too, forget it there as well.')).toBe(copied);
  });

  it('says nothing about the state of a fact in use, and keeps it when the server refuses', async () => {
    show({});
    expect(document.querySelector('.fact-state-note')).toBeNull();
    remember.mockResolvedValue(null);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /^Remember/ })); });
    expect(onUpdated).not.toHaveBeenCalled();
  });
});
