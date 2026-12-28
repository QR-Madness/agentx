import { describe, it, expect, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ConsolidationDrawer } from './ConsolidationDrawer';

const run = vi.hoisted(() => ({ result: null as unknown }));
vi.mock('../../contexts/ConsolidationContext', () => ({
  useConsolidation: () => ({ isStreaming: false, isActive: false, progress: null, stage: null, currentJob: null, error: null, trigger: vi.fn(), result: run.result }),
}));
vi.mock('../../lib/api', () => ({ api: { getJob: vi.fn().mockResolvedValue({ history: [] }) } }));

function after(consolidate: Record<string, unknown>, more: Record<string, unknown> = {}) {
  run.result = { success: true, duration_ms: 1, errors: [], results: { consolidate }, ...more };
  render(<ConsolidationDrawer onClose={() => {}} />);
}

describe('ConsolidationDrawer, after a run that learned nothing', () => {
  it('says that memory is up to date when there was nothing to read', () => {
    after({ items_processed: 0, facts: 0, entities: 0, errors: [] });
    expect(screen.getByText("Memory's up to date")).toBeInTheDocument();
  });

  it('says that learning is off', () => {
    after({ items_processed: 0, skipped: 'disabled' });
    expect(screen.getByText('Learning from chats is off')).toBeInTheDocument();
    expect(screen.queryByText("Memory's up to date")).toBeNull();
  });

  it('shows the failure of another job although learning is off', () => {
    after({ items_processed: 0, skipped: 'disabled' }, { success: false, errors: ['promote: no store'] });
    expect(screen.getByText('Consolidation failed')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /1 issue/ })).toBeInTheDocument();
  });

  it('does not call a failed run up to date', () => {
    after({ error: 'no store' }, { success: false, errors: ['consolidate: no store'] });
    expect(screen.getByText('Consolidation failed')).toBeInTheDocument();
    expect(screen.queryByText("Memory's up to date")).toBeNull();
  });

  it('shows what could not be read', () => {
    after({ items_processed: 1, facts: 0, entities: 0, errors: ['extraction:c1:no model answers'], metrics: { turns_total: 1 } });
    expect(screen.getByRole('button', { name: /1 issue/ })).toBeInTheDocument();
  });
});
