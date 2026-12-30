// ─── Entity list view ──────────────────────────────────────────────────────

import { Users, RefreshCw } from 'lucide-react';
import type { MemoryEntity, ApiError } from '../../lib/api';
import { countOf } from '../../lib/format';
import { formatTimestamp } from './formatTimestamp';
import { RowOpen } from '../ui/RowOpen';

export function EntityListView({
  entities, total, loading, error, selectedEntityId, onSelectEntity, channelName = name => name,
}: {
  channelName?: (channel: string) => string;
  entities: MemoryEntity[];
  total: number;
  loading: boolean;
  error: ApiError | null;
  selectedEntityId: string | null;
  onSelectEntity: (id: string | null) => void;
}) {
  if (loading) return <div className="memory-loading"><RefreshCw size={24} className="spin" /><p>Loading entities...</p></div>;
  if (error) return <div className="memory-error"><p>Failed to load entities: {error.message}</p></div>;
  if (entities.length === 0) return <div className="memory-empty"><Users size={32} /><p>No entities found</p></div>;

  return (
    <div className="memory-list">
      <div className="memory-list-header">
        <span>Name</span><span>Type</span><span>Used in</span><span>Salience</span><span>Last Accessed</span>
      </div>
      {entities.map(entity => (
        <div
          key={entity.id}
          className={`memory-row${selectedEntityId === entity.id ? ' selected' : ''}`}
          onClick={() => onSelectEntity(selectedEntityId === entity.id ? null : entity.id)}
        >
          <span className="entity-name"><RowOpen aria-expanded={selectedEntityId === entity.id}>{entity.name}</RowOpen></span>
          <span className="entity-type badge">{entity.type}</span>
          <span className="entity-channel">{channelName(entity.channel)}</span>
          <span className="entity-salience">
            <div className="salience-bar">
              <div className="salience-fill" style={{ width: `${(entity.salience || 0) * 100}%` }} />
            </div>
            <span>{((entity.salience || 0) * 100).toFixed(0)}%</span>
          </span>
          <span className="entity-accessed">{formatTimestamp(entity.last_accessed)}</span>
        </div>
      ))}
      <div className="memory-list-footer">Showing {entities.length} of {countOf(total, 'entity', 'entities')}</div>
    </div>
  );
}
