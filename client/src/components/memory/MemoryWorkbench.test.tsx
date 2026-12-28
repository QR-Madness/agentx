import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { MemoryEntity, MemoryExtractReceipt, MemoryFact, MemoryStrategy } from '../../lib/api';
import { MemoryWorkbench } from './MemoryWorkbench';

// The workbench's data hooks stay real and only the API beneath them is stubbed,
// so each refetch shows up as another call to the matching list endpoint.
const api = vi.hoisted(() => ({
  consolidateNow: vi.fn(),
  extractMemory: vi.fn(),
  importMemory: vi.fn(),
  getMemoryStats: vi.fn(),
  listMemoryChannels: vi.fn(),
  listMemoryEntities: vi.fn(),
  listMemoryFacts: vi.fn(),
  listMemoryStrategies: vi.fn(),
  listMemoryProcedures: vi.fn(),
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
  // Refresh stays disabled until the stats have loaded.
  await waitFor(() => expect(screen.getByRole('button', { name: 'Refresh' })).toBeEnabled());
  return user;
}

describe('MemoryWorkbench — reloading after memory changes', () => {
  it('refetches facts, entities and the other lists after a successful Consolidate', async () => {
    const user = await openWorkbench();

    await user.click(screen.getByRole('button', { name: 'Consolidate' }));
    await screen.findByText('Extracted 1 entities, 1 facts, 0 relationships');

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

    await user.click(screen.getByRole('button', { name: 'Consolidate' }));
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
    await user.click(screen.getByRole('button', { name: 'Consolidate' }));
    expect(await screen.findByText(message)).toBeInTheDocument();
  });

  it('reloads strategies and procedures from the header Refresh as well', async () => {
    const user = await openWorkbench();
    await user.click(areaTab('Strategies'));
    expect(screen.queryByText(strategy.description)).not.toBeInTheDocument();

    server.written = true; // a scheduled consolidation wrote while the workbench was open
    await user.click(screen.getByRole('button', { name: 'Refresh' }));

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

    await user.click(screen.getByRole('button', { name: 'Consolidate' }));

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
    await user.click(await screen.findByRole('button', { name: 'Extract' }));
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1));
    render(<div data-testid="question">{confirm.mock.calls[0][0].body}</div>);
    return screen.getByTestId('question');
  }

  it('says how much leaves live memory, and nothing of what stays when nothing does', async () => {
    const question = await ask(0);
    expect(question).toHaveTextContent('removes it from live memory (7 items: 2 facts, 5 pg conversation logs)');
    expect(question).not.toHaveTextContent('in the history');
    // The answer was no: the preview is all that was asked of the server.
    expect(api.extractMemory).toHaveBeenCalledTimes(1);
  });

  it.each([[1, '1 message stays in the history'], [3, '3 messages stay in the history']])(
    'says when %i of the channel\'s messages stay', async (left, told) => {
      expect(await ask(left)).toHaveTextContent(told);
    },
  );
});
