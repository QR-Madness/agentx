import { describe, it, expect, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { EntityListView } from './EntityListView';
import { FactListView } from './FactListView';
import { StrategyListView } from './StrategyListView';
import { ProcedureListView } from './ProcedureListView';
import type { MemoryEntity, MemoryFact, MemoryProcedure, MemoryStrategy, ApiError } from '../../lib/api';

const apiError = { message: 'boom', kind: 'server', status: 500 } as ApiError;

const entity: MemoryEntity = {
  id: 'e1', name: 'Ada Lovelace', type: 'person', channel: '_global',
  salience: 0.8, last_accessed: new Date().toISOString(), access_count: 3,
};

const fact: MemoryFact = {
  id: 'f1', claim: 'The sky is blue', confidence: 0.9, source: 'observation',
  channel: '_global', created_at: new Date().toISOString(), entity_ids: [],
};

const strategy: MemoryStrategy = {
  id: 's1', description: 'Search then summarize', tool_sequence: ['search', 'summarize'],
  success_count: 5, failure_count: 1, success_rate: 0.83, channel: '_global',
};

const procedure: MemoryProcedure = {
  id: 'p1', trigger: 'asked for sources', body: 'Name the page', rationale: '', scope: 'agent', strength: 1,
  signal_kinds: [], evidence_refs: [], channel: '_global',
};

describe('EntityListView', () => {
  it('renders rows and footer count', () => {
    render(
      <EntityListView
        entities={[entity]} total={1} loading={false} error={null}
        selectedEntityId={null} onSelectEntity={vi.fn()}
      />
    );
    expect(screen.getByText('Ada Lovelace')).toBeInTheDocument();
    expect(screen.getByText('Showing 1 of 1 entity')).toBeInTheDocument();
  });

  it('shows loading state', () => {
    render(
      <EntityListView
        entities={[]} total={0} loading error={null}
        selectedEntityId={null} onSelectEntity={vi.fn()}
      />
    );
    expect(screen.getByText('Loading entities...')).toBeInTheDocument();
  });

  it('shows the error message', () => {
    render(
      <EntityListView
        entities={[]} total={0} loading={false} error={apiError}
        selectedEntityId={null} onSelectEntity={vi.fn()}
      />
    );
    expect(screen.getByText(/Failed to load entities: boom/)).toBeInTheDocument();
  });

  it('shows the empty state', () => {
    render(
      <EntityListView
        entities={[]} total={0} loading={false} error={null}
        selectedEntityId={null} onSelectEntity={vi.fn()}
      />
    );
    expect(screen.getByText('No entities found')).toBeInTheDocument();
  });
});

describe('FactListView', () => {
  it('marks the key facts, among those in use', () => {
    const facts: MemoryFact[] = [
      { ...fact, id: 'key', claim: 'Asked to keep', salience: 0.9 }, { ...fact, id: 'bar', claim: 'Just enough', salience: 0.6, state: 'in_use' },
      { ...fact, id: 'plain', claim: 'Like any other', salience: 0.5 }, { ...fact, id: 'none', claim: 'Of unknown weight' },
      { ...fact, id: 'gone', claim: 'Kept, then forgotten', salience: 0.9, state: 'forgotten' }, { ...fact, id: 'old', claim: 'Kept, then replaced', salience: 0.9, state: 'replaced' },
    ];
    render(<FactListView facts={facts} total={6} loading={false} error={null} selectedFactId={null} onSelectFact={vi.fn()} showState />);
    const marked = screen.getAllByRole('img', { name: 'Key fact' }).map(star => star.closest('.fact-claim')?.textContent);
    expect(marked).toEqual(['Asked to keep', 'Just enough']);
  });

  it('renders the claim and footer', () => {
    render(
      <FactListView
        facts={[fact]} total={1} loading={false} error={null}
        selectedFactId={null} onSelectFact={vi.fn()}
      />
    );
    expect(screen.getByText('The sky is blue')).toBeInTheDocument();
    expect(screen.getByText('Showing 1 of 1 fact')).toBeInTheDocument();
  });

  it('shows the empty state', () => {
    render(
      <FactListView
        facts={[]} total={0} loading={false} error={null}
        selectedFactId={null} onSelectFact={vi.fn()}
      />
    );
    expect(screen.getByText('No facts found')).toBeInTheDocument();
  });
});

describe('FactListView, what became of a fact', () => {
  const show = (over: Partial<Parameters<typeof FactListView>[0]> = {}) => render(
    <FactListView
      facts={[{ ...fact, state: 'forgotten', source: 'extraction', channel: '_default' }]} total={1} loading={false} error={null}
      selectedFactId={null} onSelectFact={vi.fn()} channelName={name => (name === '_default' ? 'Regular chats' : name)} {...over}
    />
  );

  it('speaks plain words, and names the state only in a mixed list', () => {
    const { unmount } = show();
    expect(screen.getByText('Regular chats')).toBeInTheDocument();
    expect(screen.getByText('Found in a chat')).toBeInTheDocument();
    expect(screen.queryByText('Forgotten')).toBeNull();
    unmount();
    show({ showState: true });
    expect(screen.getByText('Forgotten')).toBeInTheDocument();
  });

  it('leads from an empty list to the facts of the other states', () => {
    const onShowAll = vi.fn();
    show({ facts: [], total: 0, onShowAll });
    screen.getByRole('button', { name: 'Show all facts' }).click();
    expect(onShowAll).toHaveBeenCalledOnce();
  });
});

describe('StrategyListView', () => {
  it('renders description, tool chips, and footer', () => {
    render(
      <StrategyListView
        strategies={[strategy]} total={1} loading={false} error={null}
        selectedStrategyId={null} onSelectStrategy={vi.fn()}
      />
    );
    expect(screen.getByText('Search then summarize')).toBeInTheDocument();
    expect(screen.getByText('search')).toBeInTheDocument();
    expect(screen.getByText('Showing 1 of 1 strategy')).toBeInTheDocument();
  });

  it('shows the empty state with the learning hint', () => {
    render(
      <StrategyListView
        strategies={[]} total={0} loading={false} error={null}
        selectedStrategyId={null} onSelectStrategy={vi.fn()}
      />
    );
    expect(screen.getByText('No strategies yet')).toBeInTheDocument();
    expect(screen.getByText(/learns which tools work for which task/)).toBeInTheDocument();
  });
});

describe('the memory that a row belongs to', () => {
  it('is called by its name, on every list', () => {
    const named = (key: string) => ({ _global: 'All chats' })[key] ?? key;
    const list = { total: 1, loading: false, error: null, channelName: named };
    render(<>
      <EntityListView {...list} entities={[entity]} selectedEntityId={null} onSelectEntity={vi.fn()} />
      <FactListView {...list} facts={[fact]} selectedFactId={null} onSelectFact={vi.fn()} />
      <StrategyListView {...list} strategies={[strategy]} selectedStrategyId={null} onSelectStrategy={vi.fn()} />
    </>);
    expect(screen.getAllByText('All chats')).toHaveLength(3);
    expect(screen.queryByText('_global')).not.toBeInTheDocument();
  });
});

describe('a row of any list', () => {
  const list = { total: 1, loading: false, error: null };

  it('opens and closes by its name, which is all the keyboard can reach of it', () => {
    const select = vi.fn();
    const { rerender } = render(<FactListView {...list} facts={[fact]} selectedFactId={null} onSelectFact={select} />);
    fireEvent.click(screen.getByRole('button', { name: 'The sky is blue', expanded: false }));
    rerender(<FactListView {...list} facts={[fact]} selectedFactId="f1" onSelectFact={select} />);
    fireEvent.click(screen.getByRole('button', { name: 'The sky is blue', expanded: true }));
    expect(select.mock.calls).toEqual([[fact], [null]]);
  });

  it('holds for the other lists', () => {
    const select = vi.fn();
    render(<EntityListView {...list} entities={[entity]} selectedEntityId={null} onSelectEntity={select} />);
    fireEvent.click(screen.getByRole('button', { name: 'Ada Lovelace' }));
    render(<StrategyListView {...list} strategies={[strategy]} selectedStrategyId={null} onSelectStrategy={select} />);
    fireEvent.click(screen.getByRole('button', { name: 'Search then summarize' }));
    render(<ProcedureListView {...list} procedures={[procedure]} selectedProcedureId={null} onSelectProcedure={select} />);
    fireEvent.click(screen.getByRole('button', { name: /when asked for sources/i }));
    expect(select.mock.calls).toEqual([['e1'], [strategy], [procedure]]);
  });
});
