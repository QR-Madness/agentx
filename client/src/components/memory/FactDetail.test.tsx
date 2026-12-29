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
    expect([offered(/^Make key fact/), offered(/^Bring back/), offered(/^Forget/)]).toEqual([false, false, true]);
  });

  it('brings a forgotten fact back as it was, with the entities it is about', async () => {
    show({ state: 'forgotten', salience: 0.5 });
    expect(screen.getByText(/^Forgotten\. Agents/)).toHaveTextContent('You can bring it back.');
    expect([offered(/^Make key fact/), offered(/^Bring back/), offered(/^Forget/)]).toEqual([false, true, false]);
    const { entities, ...answer } = { ...fact, salience: 0.5 };
    remember.mockResolvedValue(answer);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /^Bring back/ })); });
    expect(remember).toHaveBeenCalledWith('f1', 0.5);
    expect(onUpdated).toHaveBeenCalledWith({ ...answer, entities });
  });

  it('says that a fact is a key fact, once it is one and as long as it is in use', async () => {
    const Page = () => {
      const [shown, setShown] = useState(fact);
      return <FactDetail fact={shown} onClose={vi.fn()} onDeleted={vi.fn()} onUpdated={setShown} onNavigateEntity={vi.fn()} />;
    };
    render(<ConfirmProvider><ModalProvider><Page /></ModalProvider></ConfirmProvider>);
    const press = (name: RegExp) => act(async () => { fireEvent.click(screen.getByRole('button', { name })); });
    remember.mockResolvedValue({ ...fact, salience: 0.9 });
    forget.mockResolvedValue({ success: true, mode: 'soft', fact_id: 'f1', fact: { ...fact, salience: 0.9, state: 'forgotten' } });

    expect(screen.queryByText(/^Key fact\./)).toBeNull();
    await press(/^Make key fact$/);
    expect(remember).toHaveBeenLastCalledWith('f1');
    expect(screen.getByText(/^Key fact\./)).toHaveTextContent('Agents have it in front of them in every chat that shares it.');
    expect(offered(/^Make key fact$/)).toBe(false);
    await press(/^Forget$/);
    await press(/Confirm/);
    expect(screen.getByText(/^Forgotten\. Agents/)).toBeInTheDocument();
    expect(screen.queryByText(/^Key fact\./)).toBeNull();
    await press(/^Bring back$/);
    expect(remember).toHaveBeenLastCalledWith('f1', 0.9);
    expect(screen.getByText(/^Key fact\./)).toBeInTheDocument();
  });

  it('says what deleting does that forgetting does not', () => {
    show({});
    fireEvent.click(screen.getByRole('button', { name: /^Delete$/ }));
    expect(screen.getByText(/^Delete this fact for good\?/)).toHaveTextContent('keeps no record of it, so an older message can bring it back. “Forget” prevents that.');
    cleanup();
    show({ state: 'forgotten' });  // there is no "Forget" on its page
    fireEvent.click(screen.getByRole('button', { name: /^Delete$/ }));
    expect(screen.getByText(/^Delete this fact for good\?/)).toHaveTextContent('can bring it back. As long as it is only forgotten, that can’t happen.');
  });

  it('asks before it forgets a fact', () => {
    show({ channel: '_default' });
    fireEvent.click(screen.getByRole('button', { name: /^Forget$/ }));
    expect(screen.getByText(/^Forget this fact\?/)).toHaveTextContent('It goes out of use in every chat that shares it, and you find it under “Forgotten”.');
    expect(forget).not.toHaveBeenCalled();
  });

  it('says nothing about the state of a fact in use, and keeps it when the server refuses', async () => {
    show({});
    expect(document.querySelector('.fact-state-note')).toBeNull();
    remember.mockResolvedValue(null);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /^Make key fact/ })); });
    expect(onUpdated).not.toHaveBeenCalled();
  });
});
