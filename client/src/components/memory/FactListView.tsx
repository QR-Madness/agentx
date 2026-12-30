// ─── Fact list view ──────────────────────────────────────────────────────

import { FileText, RefreshCw, Star } from 'lucide-react';
import { Button } from '../ui';
import type { MemoryFact, ApiError } from '../../lib/api';
import { countOf } from '../../lib/format';
import { formatTimestamp } from './formatTimestamp';
import { FACT_STATE_LABEL, isKeyFact, sourceLabel } from './factWords';
import { RowOpen } from '../ui/RowOpen';

export function FactListView({
  facts, total, loading, error, selectedFactId, onSelectFact, channelName = name => name, showState = false, nothingYet = false, onShowAll,
}: {
  facts: MemoryFact[];
  total: number;
  loading: boolean;
  error: ApiError | null;
  selectedFactId: string | null;
  onSelectFact: (fact: MemoryFact | null) => void;
  channelName?: (channel: string) => string;
  /** Say of each fact what became of it: for a list that holds more than one kind. */
  showState?: boolean;
  /** Memory holds no fact at all, in use or not. */
  nothingYet?: boolean;
  /** Given when facts of another state match: the way to them from an empty list. */
  onShowAll?: () => void;
}) {
  if (loading) return <div className="memory-loading"><RefreshCw size={24} className="spin" /><p>Loading facts...</p></div>;
  if (error) return <div className="memory-error"><p>Failed to load facts: {error.message}</p></div>;
  if (facts.length === 0) {
    return (
      <div className="memory-empty">
        <FileText size={32} /><p>{nothingYet ? 'Nothing learned yet' : 'No facts found'}</p>
        {nothingYet && <p className="hint">While learning is on, your agents read new messages about every 15 minutes. What is worth keeping appears here.</p>}
        {onShowAll && <Button variant="secondary" onClick={onShowAll}>Show all facts</Button>}
      </div>
    );
  }

  return (
    <div className={`memory-list${showState ? ' facts-with-state' : ''}`}>
      <div className="memory-list-header facts-header">
        <span>Fact</span>{showState && <span>State</span>}<span>Used in</span><span>Source</span><span>Confidence</span><span>Added</span>
      </div>
      {facts.map(fact => (
        <div
          key={fact.id}
          className={`memory-row fact-row${selectedFactId === fact.id ? ' selected' : ''}`}
          onClick={() => onSelectFact(selectedFactId === fact.id ? null : fact)}
        >
          <span className="fact-claim">
            <RowOpen aria-expanded={selectedFactId === fact.id}>
              {isKeyFact(fact) && <Star size={13} className="fact-key" role="img" aria-label="Key fact" />}{fact.claim}
            </RowOpen>
          </span>
          {showState && (
            <span className={`fact-state fact-state--${fact.state ?? 'in_use'}`}>{FACT_STATE_LABEL[fact.state ?? 'in_use']}</span>
          )}
          <span className="fact-channel">{channelName(fact.channel)}</span>
          <span className="fact-origin">{sourceLabel(fact.source)}</span>
          <span className="fact-sureness">{((fact.confidence || 0) * 100).toFixed(0)}%</span>
          <span className="fact-created">{formatTimestamp(fact.created_at)}</span>
        </div>
      ))}
      <div className="memory-list-footer">Showing {facts.length} of {countOf(total, 'fact')}</div>
    </div>
  );
}
