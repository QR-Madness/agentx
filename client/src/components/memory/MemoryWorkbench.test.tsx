import { describe, it, expect, vi, beforeEach, onTestFinished } from 'vitest';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { MemoryEntity, MemoryExtractReceipt, MemoryFact, MemoryStrategy } from '../../lib/api';
import { MemoryWorkbench } from './MemoryWorkbench';

// The workbench's data hooks stay real and only the API beneath them is stubbed,
// so each refetch shows up as another call to the matching list endpoint.
const api = vi.hoisted(() => ({
  consolidateNow: vi.fn(),
  exportMemory: vi.fn(),
  extractMemory: vi.fn(),
  importMemory: vi.fn(),
  getMemoryStats: vi.fn(),
  listMemoryChannels: vi.fn(),
  listMemoryEntities: vi.fn(),
  listMemoryFacts: vi.fn(),
  listMemoryStrategies: vi.fn(),
  listMemoryProcedures: vi.fn(),
  rememberMemoryFact: vi.fn(),
  forgetMemoryFact: vi.fn(),
  deleteMemoryFact: vi.fn(),
}));

vi.mock('../../lib/api', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  api,
}));

vi.mock('../../contexts/NotificationContext', () => {
  const value = { notify: vi.fn(), notifyError: vi.fn(), notifySuccess: vi.fn(), dismiss: vi.fn() };
  return { useNotify: () => value };
});

const confirm = vi.hoisted(() => vi.fn());
vi.mock('../ui/ConfirmDialog', () => ({ useConfirm: () => confirm }));

const entity: MemoryEntity = {
  id: 'e1', name: 'Ada Lovelace', type: 'person', channel: '_default',
  salience: 0.8, last_accessed: '2026-11-26T12:00:00Z', access_count: 1,
};

const fact: MemoryFact = {
  id: 'f1', claim: 'Rivers carve canyons over millennia', confidence: 0.9, source: 'conversation',
  channel: '_default', created_at: '2026-11-26T12:00:00Z', entity_ids: ['e1'],
};

const strategy: MemoryStrategy = {
  id: 's1', description: 'Gather sources, then compare their claims', tool_sequence: ['web_search', 'web_extract'],
  success_count: 4, failure_count: 1, success_rate: 0.8, channel: '_default',
};

/** A small model of the server: memory is empty until something writes to it. */
const server = { written: false };

/** The four lists the workbench keeps in state whichever tab is open. */
const LIST_FETCHERS = [
  api.listMemoryEntities, api.listMemoryFacts, api.listMemoryStrategies, api.listMemoryProcedures,
];

function page<K extends string, T>(key: K, items: T[]) {
  return { [key]: items, total: items.length, has_next: false };
}

function areaTab(name: string) {
  return within(screen.getByRole('navigation', { name: 'Memory areas' })).getByRole('button', { name });
}

beforeEach(() => {
  vi.resetAllMocks();
  confirm.mockResolvedValue(false);
  server.written = false;
  window.matchMedia = vi.fn().mockImplementation((query: string) => ({
    matches: false, media: query, onchange: null,
    addEventListener: vi.fn(), removeEventListener: vi.fn(),
    addListener: vi.fn(), removeListener: vi.fn(), dispatchEvent: vi.fn(),
  }));
  api.getMemoryStats.mockResolvedValue({
    totals: { entities: 0, facts: 0, strategies: 0, turns: 4 }, by_channel: {},
  });
  api.listMemoryChannels.mockResolvedValue({ channels: [] });
  api.listMemoryEntities.mockImplementation(async () => page('entities', server.written ? [entity] : []));
  api.listMemoryFacts.mockImplementation(async () => page('facts', server.written ? [fact] : []));
  api.listMemoryStrategies.mockImplementation(async () => page('strategies', server.written ? [strategy] : []));
  api.listMemoryProcedures.mockResolvedValue(page('procedures', []));
  api.consolidateNow.mockImplementation(async () => {
    server.written = true;
    return {
      success: true, duration_ms: 40, errors: [],
      results: { consolidate: { entities: 1, facts: 1, relationships: 0 } },
    };
  });
});

async function openWorkbench() {
  const user = userEvent.setup();
  render(<MemoryWorkbench onClose={vi.fn()} />);
  await waitFor(() => LIST_FETCHERS.forEach(fetch => expect(fetch).toHaveBeenCalledTimes(1)));
  return user;
}

/** Choose one of the rare actions, from the Tools menu. */
async function tool(user: ReturnType<typeof userEvent.setup>, name: string) {
  await user.click(screen.getByRole('button', { name: 'Memory tools' }));
  await user.click(await screen.findByRole('menuitem', { name: new RegExp(`^${name}`) }));
}

describe('MemoryWorkbench — what it shows first', () => {
  it('opens on the facts, and names what memory holds before the ways to look at it', async () => {
    server.written = true;
    await openWorkbench();
    expect(await screen.findByText(fact.claim)).toBeInTheDocument();
    const tabs = within(screen.getByRole('navigation', { name: 'Memory areas' })).getAllByRole('button');
    expect(tabs.map(tab => tab.textContent)).toEqual(['Facts', 'Entities', 'Procedures', 'Strategies', 'Explore', 'History', 'Overview', 'Jobs']);
    expect(tabs.map(tab => tab.getAttribute('aria-current'))).toEqual(['page', ...Array<null>(7).fill(null)]);
  });

  it('says that nothing was learned yet, and not that a search found nothing', async () => {
    const user = await openWorkbench();
    expect(await screen.findByText('Nothing learned yet')).toBeInTheDocument();
    await user.type(screen.getByPlaceholderText('Search facts…'), 'committee');
    expect(await screen.findByText('No facts found')).toBeInTheDocument();
  });

  it('keeps the rare actions behind one button, and says why one of them cannot run', async () => {
    const user = await openWorkbench();
    expect(screen.queryByRole('button', { name: /Consolidate|Export|Import|Extract|Refresh/ })).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Memory tools' }));
    const tools = await screen.findAllByRole('menuitem');
    expect(tools.map(item => item.querySelector('span > span')?.textContent)).toEqual(['Consolidate now', 'Export', 'Import', 'Extract', 'Refresh']);
    const extract = screen.getByRole('menuitem', { name: /^Extract/ });
    expect(extract).toHaveAttribute('aria-disabled', 'true');
    expect(extract).toHaveTextContent('Choose one memory first');
    // The arrow keys reach it, so the reason is told; choosing it does nothing, and the menu stays.
    await user.keyboard('{ArrowDown}{ArrowDown}{ArrowDown}{ArrowDown}');
    expect(extract).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(screen.getByRole('menuitem', { name: /^Extract/ })).toBeInTheDocument();
    expect(api.extractMemory).not.toHaveBeenCalled();
  });

  it('shows that new messages are being read, and then the result in the same place', async () => {
    let finish = (_: unknown) => {};
    api.consolidateNow.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const user = await openWorkbench();
    await tool(user, 'Consolidate now');
    expect(await screen.findByRole('status')).toHaveTextContent('Reading new messages…');
    await user.click(screen.getByRole('button', { name: 'Memory tools' }));
    const running = await screen.findByRole('menuitem', { name: /^Consolidate now/ });
    expect(running).toHaveAttribute('aria-disabled', 'true');  // not twice at once
    expect(running).toHaveTextContent('Running.');
    await user.keyboard('{Escape}');
    finish({ success: true, duration_ms: 1, errors: [], results: { consolidate: { entities: 0, facts: 2, relationships: 0 } } });
    expect(await screen.findByText('Extracted 0 entities, 2 facts, 0 relationships')).toBeInTheDocument();
    expect(screen.queryByText('Reading new messages…')).toBeNull();
  });

  it('shows each result for five seconds, also one that follows another', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'], shouldAdvanceTime: true });
    onTestFinished(() => { vi.useRealTimers(); });
    const later = (ms: number) => act(() => { vi.advanceTimersByTime(ms); });
    const user = await openWorkbench();
    await tool(user, 'Consolidate now');
    await screen.findByText(/^Extracted/);
    later(3500);
    api.consolidateNow.mockRejectedValue(new Error('no answer'));
    await tool(user, 'Consolidate now');
    const second = await screen.findByText(/^Consolidation failed/);
    later(3500);
    expect(second).toBeInTheDocument();
    later(2000);
    expect(second).not.toBeInTheDocument();
  });
});

describe('MemoryWorkbench — files', () => {
  it('says that a file is being written, and does not write two at once', async () => {
    let finish = (_: unknown) => {};
    api.exportMemory.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const user = await openWorkbench();
    await tool(user, 'Export');
    expect(await screen.findByRole('status')).toHaveTextContent('Writing the file…');
    await user.click(screen.getByRole('button', { name: 'Memory tools' }));
    const running = await screen.findByRole('menuitem', { name: /^Export/ });
    expect(running).toHaveAttribute('aria-disabled', 'true');
    expect(running).toHaveTextContent('Running.');
    await user.keyboard('{Escape}');
    finish(null);  // no file is written here
    await waitFor(() => expect(screen.queryByRole('status')).toBeNull());
  });

  it('exports what the picker shows', async () => {
    const user = await openWorkbench();
    api.exportMemory.mockResolvedValue(null);  // no file is written here
    await tool(user, 'Export');
    await waitFor(() => expect(api.exportMemory).toHaveBeenCalledTimes(1));
    expect(JSON.stringify(api.exportMemory.mock.calls[0])).toContain('_all');
  });

  it('asks for a file to import', async () => {
    const picker = vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => {});
    const user = await openWorkbench();
    await tool(user, 'Import');
    expect(picker.mock.contexts.map(input => (input as HTMLInputElement).type)).toEqual(['file']);
    picker.mockRestore();
  });
});

describe('MemoryWorkbench — reloading after memory changes', () => {
  it('refetches facts, entities and the other lists after a successful Consolidate', async () => {
    const user = await openWorkbench();

    await tool(user, 'Consolidate now');
    await screen.findByText('Extracted 1 entity, 1 fact, 0 relationships');

    // One fetch on open and one refetch. Nothing else re-requests a list, because
    // the page, filters and selection are left as they were.
    await waitFor(() => LIST_FETCHERS.forEach(fetch => expect(fetch).toHaveBeenCalledTimes(2)));
    expect(api.getMemoryStats).toHaveBeenCalledTimes(2);
    expect(api.listMemoryChannels).toHaveBeenCalledTimes(2);

    // The reported symptom: the Facts tab said "No facts found" until a manual refresh.
    await user.click(areaTab('Facts'));
    expect(await screen.findByText(fact.claim)).toBeInTheDocument();
    expect(screen.queryByText('No facts found')).not.toBeInTheDocument();

    await user.click(areaTab('Entities'));
    expect(await screen.findByText(entity.name)).toBeInTheDocument();
  });

  it('refetches after a failed Consolidate too, since the other jobs may still have written', async () => {
    // The pipeline runs every job and answers 400 if any one failed, which the
    // client reports with this generic message; the jobs that succeeded have written.
    api.consolidateNow.mockImplementation(async () => {
      server.written = true;
      throw new Error('API request failed: Bad Request');
    });
    const user = await openWorkbench();

    await tool(user, 'Consolidate now');
    await screen.findByText('Consolidation failed: API request failed: Bad Request');

    await waitFor(() => LIST_FETCHERS.forEach(fetch => expect(fetch).toHaveBeenCalledTimes(2)));
    await user.click(areaTab('Facts'));
    expect(await screen.findByText(fact.claim)).toBeInTheDocument();
  });

  it.each([
    ['learning is off', { items_processed: 0, skipped: 'disabled' },
      'Nothing new was learned: learning from chats is off. Turn it on in Settings, under Memory, Consolidation.'],
    ['no model could read', { entities: 0, facts: 0, errors: ['extraction:c1:no model answers'] },
      'Some messages could not be read. They are tried again at the next check. Reason: no model answers'],
  ])('says so when %s', async (_case, consolidate, message) => {
    api.consolidateNow.mockResolvedValue({ success: true, duration_ms: 1, errors: [], results: { consolidate } });
    const user = await openWorkbench();
    await tool(user, 'Consolidate now');
    expect(await screen.findByText(message)).toBeInTheDocument();
  });

  it('reloads strategies and procedures from the header Refresh as well', async () => {
    const user = await openWorkbench();
    await user.click(areaTab('Strategies'));
    expect(screen.queryByText(strategy.description)).not.toBeInTheDocument();

    server.written = true; // a scheduled consolidation wrote while the workbench was open
    await tool(user, 'Refresh');

    expect(await screen.findByText(strategy.description)).toBeInTheDocument();
    LIST_FETCHERS.forEach(fetch => expect(fetch).toHaveBeenCalledTimes(2));
  });

  it('reloads every list after an import', async () => {
    api.importMemory.mockImplementation(async () => {
      server.written = true;
      return {
        imported: {
          mode: 'merge', channel: null, recomputed_embeddings: 0,
          imported: { strategies: { created: 1, total: 1 } },
          pg_conversation_logs: 0,
        },
      };
    });
    const user = await openWorkbench();
    await user.click(areaTab('Strategies'));

    const input = document.querySelector('input[type="file"]');
    if (!(input instanceof HTMLInputElement)) throw new Error('file input not rendered');
    const snapshot = new File([JSON.stringify({ schema_version: 1 })], 'snapshot.json', { type: 'application/json' });
    await user.upload(input, snapshot);
    await user.click(await screen.findByRole('button', { name: 'Merge Import' }));

    expect(await screen.findByText(strategy.description)).toBeInTheDocument();
    LIST_FETCHERS.forEach(fetch => expect(fetch).toHaveBeenCalledTimes(2));
  });

  it('reloads the Explore graph in place after Consolidate', async () => {
    const user = await openWorkbench();
    await user.click(areaTab('Explore'));
    expect(await screen.findByText('Select an entity or procedure to explore')).toBeInTheDocument();
    // The graph runs its own entity query: opening it adds exactly one fetch.
    await waitFor(() => expect(api.listMemoryEntities).toHaveBeenCalledTimes(2));

    await tool(user, 'Consolidate now');

    // Without leaving the tab, the graph's entity list picks up the new entity:
    // one refetch for the workbench's list and one for the graph's.
    expect(await screen.findByText(entity.name)).toBeInTheDocument();
    expect(api.listMemoryEntities).toHaveBeenCalledTimes(4);
  });
});

describe('MemoryWorkbench — what Extract asks before it runs', () => {
  const preview: MemoryExtractReceipt = {
    user_id: 'default', channels: ['ledgers'], file: 'data/vault/memcore_ledgers.json', sha256: null,
    counts: { facts: 2, pg_conversation_logs: 5 }, wiped_counts: {}, transcript_rows_left: 0,
    exported_at: '2026-12-24T12:00:00Z', verified: false, wiped: false, dry_run: true, error: null,
  };

  /** Pick a channel, choose Extract, and show the body of the question it asks. */
  async function ask(left: number) {
    api.listMemoryChannels.mockResolvedValue({
      channels: [{ name: 'ledgers', is_default: false, item_counts: { turns: 5, entities: 0, facts: 2 } }],
    });
    api.extractMemory.mockResolvedValue({ receipt: { ...preview, transcript_rows_left: left } });
    const user = await openWorkbench();
    fireEvent.click(screen.getByRole('combobox', { name: 'Memory channel' }));
    fireEvent.click(await screen.findByRole('option', { name: /ledgers/ }));
    await tool(user, 'Extract');
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1));
    render(<div data-testid="question">{confirm.mock.calls[0][0].body}</div>);
    return screen.getByTestId('question');
  }

  it('says how much leaves live memory, and nothing of what stays when nothing does', async () => {
    const question = await ask(0);
    expect(question).toHaveTextContent('removes it from live memory (7 items; facts: 2, pg conversation logs: 5)');
    expect(question).not.toHaveTextContent('in the history');
    // The answer was no: the preview is all that was asked of the server.
    expect(api.extractMemory).toHaveBeenCalledTimes(1);
  });

  it('says what it is doing, before the question and after it', async () => {
    const asked: Array<(answer: unknown) => void> = [];
    api.listMemoryChannels.mockResolvedValue({ channels: [{ name: 'ledgers', is_default: false, item_counts: { turns: 5, entities: 0, facts: 2 } }] });
    api.extractMemory.mockImplementation(() => new Promise(resolve => { asked.push(resolve); }));
    confirm.mockResolvedValue(true);
    const user = await openWorkbench();
    fireEvent.click(screen.getByRole('combobox', { name: 'Memory channel' }));
    fireEvent.click(await screen.findByRole('option', { name: /ledgers/ }));
    await tool(user, 'Extract');
    expect(await screen.findByRole('status')).toHaveTextContent('Looking at what would be moved…');
    asked[0]({ receipt: preview });
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('Moving this memory into a file on the server…'));
    asked[1]({ receipt: { ...preview, dry_run: false, verified: true, wiped: true } });
    await waitFor(() => expect(screen.queryByRole('status')).toBeNull());
  });

  it.each([[1, '1 message stays in the history'], [3, '3 messages stay in the history']])(
    'says when %i of the channel\'s messages stay', async (left, told) => {
      expect(await ask(left)).toHaveTextContent(told);
    },
  );
});

describe('MemoryWorkbench — the facts by what became of them', () => {
  /** What the server holds. The numbers of the overview and of the picker cover the facts in use. */
  let held: MemoryFact[];
  const inState = (state?: string) => held.filter(f => !state || state === 'all' || f.state === state);
  const counts = () => ({
    in_use: inState('in_use').length, replaced: inState('replaced').length, forgotten: inState('forgotten').length,
  });
  const facts = (n: number, state: MemoryFact['state'] = 'in_use'): MemoryFact[] =>
    Array.from({ length: n }, (_, i) => ({ ...fact, id: `${state}-${i + 1}`, claim: `Claim ${i + 1}, ${state}`, entities: [], state }));

  beforeEach(() => {
    held = facts(3);
    const become = (id: string, state: MemoryFact['state']) => {
      held = held.map(f => (f.id === id ? { ...f, state } : f));
      return held.find(f => f.id === id);
    };
    api.getMemoryStats.mockImplementation(async () => {
      const row = { entities: 0, facts: counts().in_use, strategies: 0, turns: 4 };
      return { totals: row, by_channel: { _default: row } };
    });
    api.listMemoryChannels.mockImplementation(async () => ({ channels: [{
      name: '_default', label: 'Regular chats', is_default: false,
      item_counts: { turns: 4, entities: 0, facts: counts().in_use, strategies: 0, goals: 0 },
    }] }));
    api.listMemoryFacts.mockImplementation(async ({ page: at = 1, state }: { page?: number; state?: string }) => {
      const found = inState(state);
      return { facts: found.slice((at - 1) * 20, at * 20), total: found.length, has_next: at * 20 < found.length, counts: counts() };
    });
    api.rememberMemoryFact.mockImplementation(async (id: string) => ({ fact: become(id, 'in_use') }));
    api.forgetMemoryFact.mockImplementation(async (id: string) => (
      { success: true, mode: 'soft', fact_id: id, fact: become(id, 'forgotten') }));
    api.deleteMemoryFact.mockImplementation(async (id: string) => { held = held.filter(f => f.id !== id); return { deleted: true }; });
  });

  async function openFacts() {
    const user = await openWorkbench();
    await user.click(areaTab('Facts'));
    await screen.findByText('Claim 1, in_use');
    return user;
  }
  /** The filter's options, and the choice of one. */
  async function choose(option: RegExp) {
    fireEvent.click(screen.getByRole('combobox', { name: 'Which facts' }));
    const offered = (await screen.findAllByRole('option')).map(o => o.textContent);
    fireEvent.click(screen.getByRole('option', { name: option }));
    return offered;
  }
  const lastAsked = () => api.listMemoryFacts.mock.lastCall?.[0];

  it('asks for the facts in use first, then for those the filter names, and starts over on another tab', async () => {
    held = [...facts(3), ...facts(2, 'replaced'), ...facts(1, 'forgotten')];
    const user = await openFacts();
    expect(lastAsked()).toMatchObject({ state: 'in_use', page: 1 });

    expect(await choose(/^Replaced/)).toEqual(['In use (3)', 'Replaced (2)', 'Forgotten (1)', 'All facts (6)']);
    expect(await screen.findByText('Claim 2, replaced')).toBeInTheDocument();
    expect(lastAsked()).toMatchObject({ state: 'replaced', page: 1 });

    await user.click(areaTab('Overview'));
    await user.click(areaTab('Facts'));
    expect(await screen.findByText('Claim 1, in_use')).toBeInTheDocument();
    expect(lastAsked()).toMatchObject({ state: 'in_use' });
  });

  it.each([['Forget', 2], ['Delete', 2]])('has the new numbers in the overview and the picker after %s', async (action, left) => {
    const user = await openFacts();
    await user.click(screen.getByText('Claim 1, in_use'));
    await user.click(screen.getByRole('button', { name: action }));
    await user.click(screen.getByRole('button', { name: /Confirm/ }));
    await waitFor(() => expect(screen.queryByText('Claim 1, in_use', { selector: '.fact-claim' })).toBeNull());

    await user.click(areaTab('Overview'));
    const row = (await screen.findByText('Regular chats', { selector: '.mem-channel-name' })).parentElement;
    await waitFor(() => expect(row).toHaveTextContent(`Regular chats0${left}04`));
    fireEvent.click(screen.getByRole('combobox', { name: 'Memory channel' }));
    expect(await screen.findByRole('option', { name: `Regular chats · ${left} facts` })).toBeInTheDocument();
  });

  it('goes back a page when the last fact of a page is forgotten', async () => {
    held = facts(21);
    const user = await openFacts();
    await user.click(screen.getByRole('button', { name: /Next/ }));
    await screen.findByText('Claim 21, in_use');
    expect(screen.getByRole('button', { name: /Previous/ })).toBeEnabled();  // the last page leads back
    await user.click(screen.getByText('Claim 21, in_use'));
    await user.click(screen.getByRole('button', { name: 'Forget' }));
    await user.click(screen.getByRole('button', { name: /Confirm/ }));

    expect(await screen.findByText('Claim 20, in_use')).toBeInTheDocument();
    expect(screen.queryByText(/^Page/)).toBeNull();  // one page, so there is nothing to turn
    // The page of the fact stays open, and brings it back.
    await user.click(screen.getByRole('button', { name: 'Bring back' }));
    await waitFor(() => expect(counts()).toEqual({ in_use: 21, replaced: 0, forgotten: 0 }));
  });

  it('leads from an empty list to all facts, when another state has some', async () => {
    held = facts(2, 'forgotten');
    const user = await openWorkbench();
    await user.click(areaTab('Facts'));
    await user.click(await screen.findByRole('button', { name: 'Show all facts' }));
    expect(await screen.findByText('Claim 2, forgotten')).toBeInTheDocument();
    expect(lastAsked()).toMatchObject({ state: 'all', page: 1 });

    held = [];
    await tool(user, 'Refresh');
    expect(await screen.findByText('Nothing learned yet')).toBeInTheDocument();
    await choose(/^In use/);
    await waitFor(() => expect(lastAsked()).toMatchObject({ state: 'in_use' }));
    expect(await screen.findByText('Nothing learned yet')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Show all facts' })).toBeNull();
  });
});
