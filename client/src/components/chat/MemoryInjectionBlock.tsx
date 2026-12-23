/**
 * MemoryInjectionBlock — Renders memory context injection with facts, entities, and relevant turns
 */

import { useState } from 'react';
import { Database, ChevronDown, ChevronRight, Lightbulb, Tag, MessageSquare } from 'lucide-react';
import './MemoryInjectionBlock.css';

interface Fact {
  claim: string;
  confidence: number;
  source?: string;
}

interface Entity {
  name: string;
  type: string;
}

interface Turn {
  timestamp: string;
  role: string;
  content: string;
}

export interface MemoryInjectionBlockProps {
  facts: Fact[];
  entities: Entity[];
  relevantTurns: Turn[];
  queryUsed: string;
}

// Entity type colors for badges — theme tokens so they follow the active theme.
const ENTITY_TYPE_COLORS: Record<string, string> = {
  person: 'var(--feedback-info)',
  organization: 'var(--accent-primary)',
  location: 'var(--feedback-success)',
  event: 'var(--feedback-warning)',
  concept: 'var(--accent-tertiary)',
  default: 'var(--feedback-inactive)',
};

function ConfidenceBar({ confidence }: { confidence: number }) {
  const percentage = Math.round(confidence * 100);
  const getColor = () => {
    if (percentage >= 80) return 'var(--feedback-success)';
    if (percentage >= 60) return 'var(--feedback-warning)';
    return 'var(--feedback-error)';
  };

  return (
    <div className="confidence-bar">
      <div
        className="confidence-fill"
        style={{ width: `${percentage}%`, background: getColor() }}
      />
      <span className="confidence-label">{percentage}%</span>
    </div>
  );
}

function EntityBadge({ entity }: { entity: Entity }) {
  const color = ENTITY_TYPE_COLORS[entity.type.toLowerCase()] || ENTITY_TYPE_COLORS.default;

  return (
    <span
      className="entity-badge"
      style={{ borderColor: color, color }}
    >
      <Tag size={10} />
      <span className="entity-name">{entity.name}</span>
      <span className="entity-type">{entity.type}</span>
    </span>
  );
}

function formatTimestamp(timestamp: string): string {
  try {
    const date = new Date(timestamp);
    return date.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return timestamp;
  }
}

export function MemoryInjectionBlock({ facts, entities, relevantTurns, queryUsed }: MemoryInjectionBlockProps) {
  const [expanded, setExpanded] = useState(false);

  const totalItems = facts.length + entities.length + relevantTurns.length;

  // Build count parts dynamically (·-separated meta, like the tool chips)
  const countParts: string[] = [];
  if (relevantTurns.length > 0) countParts.push(`${relevantTurns.length} turn${relevantTurns.length === 1 ? '' : 's'}`);
  if (facts.length > 0) countParts.push(`${facts.length} fact${facts.length === 1 ? '' : 's'}`);
  if (entities.length > 0) countParts.push(`${entities.length} entit${entities.length === 1 ? 'y' : 'ies'}`);

  return (
    <div className="memory-injection-block">
      <div className="memory-header" onClick={() => setExpanded(!expanded)}>
        <div className="memory-icon">
          <Database size={14} />
        </div>
        {/* The row says what was supplied, not what was asked: the query is
            nearly always the message right above it, so it waits in the details. */}
        <div className="memory-info">
          <span className="memory-title">Memory</span>
          <span className="memory-meta">
            {countParts.length > 0
              ? countParts.map(part => <span key={part}>{part}</span>)
              : <span>nothing relevant</span>}
          </span>
        </div>
        <button
          type="button"
          className="memory-toggle"
          aria-expanded={expanded}
          aria-label={expanded ? 'Hide what memory supplied' : 'Show what memory supplied'}
        >
          {expanded ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
        </button>
      </div>

      {expanded && (
        <div className="memory-content">
          {/* Query Used */}
          <div className="memory-query">
            <span className="section-label">Query:</span>
            <span className="query-text">{queryUsed}</span>
          </div>

          {/* Relevant Turns */}
          {relevantTurns.length > 0 && (
            <div className="memory-turns">
              <div className="section-header">
                <MessageSquare size={12} />
                <span>Past Conversations ({relevantTurns.length})</span>
              </div>
              <ul className="turns-list">
                {relevantTurns.map((turn, idx) => (
                  <li key={idx} className="turn-item">
                    <div className="turn-header">
                      <span className={`turn-role ${turn.role}`}>{turn.role}</span>
                      <span className="turn-timestamp">{formatTimestamp(turn.timestamp)}</span>
                    </div>
                    <div className="turn-content">{turn.content}</div>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Facts */}
          {facts.length > 0 && (
            <div className="memory-facts">
              <div className="section-header">
                <Lightbulb size={12} />
                <span>Facts ({facts.length})</span>
              </div>
              <ul className="facts-list">
                {facts.map((fact, idx) => (
                  <li key={idx} className="fact-item">
                    <div className="fact-claim">{fact.claim}</div>
                    <div className="fact-meta">
                      <ConfidenceBar confidence={fact.confidence} />
                      {fact.source && (
                        <span className="fact-source">Source: {fact.source}</span>
                      )}
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Entities */}
          {entities.length > 0 && (
            <div className="memory-entities">
              <div className="section-header">
                <Tag size={12} />
                <span>Entities ({entities.length})</span>
              </div>
              <div className="entities-list">
                {entities.map((entity, idx) => (
                  <EntityBadge key={idx} entity={entity} />
                ))}
              </div>
            </div>
          )}

          {totalItems === 0 && (
            <div className="memory-empty">
              No relevant memories found for this query.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
