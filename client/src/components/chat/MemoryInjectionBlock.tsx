/**
 * MemoryInjectionBlock — what memory supplied to a turn: messages from past chats, facts, entities.
 */

import { useState, type ReactNode } from 'react';
import { Database, ChevronDown, ChevronRight } from 'lucide-react';
import { countOf } from '../../lib/format';
import './MemoryInjectionBlock.css';

export interface MemoryInjectionBlockProps {
  facts: Array<{ claim: string }>;
  entities: Array<{ name: string; type: string }>;
  relevantTurns: Array<{ timestamp: string; role: string; content: string }>;
  queryUsed: string;
}

const SAID_BY: Record<string, string> = { user: 'You', assistant: 'Agent' };

/** One kind of what was supplied. It reads as text: how sure memory is and where it learned something is told in Memory. */
function Supplied({ title, inline, children }: { title: string; inline?: boolean; children: ReactNode }) {
  return (
    <div>
      <div className="supplied-title" aria-hidden="true">{title}</div>
      {/* The role is written out: Safari tells of no list where the bullets are off. */}
      <ul role="list" className={`supplied-list${inline ? ' inline' : ''}`} aria-label={title}>{children}</ul>
    </div>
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

  const countParts = [
    relevantTurns.length > 0 && countOf(relevantTurns.length, 'turn'),
    facts.length > 0 && countOf(facts.length, 'fact'),
    entities.length > 0 && countOf(entities.length, 'entity', 'entities'),
  ].filter(part => part !== false);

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
          <p className="supplied-query">Looked for: {queryUsed}</p>
          {relevantTurns.length > 0 && (
            <Supplied title="From past chats">
              {relevantTurns.map((turn, idx) => (
                <li key={idx}>
                  <div className="supplied-text">{turn.content}</div>
                  <div className="supplied-note">{SAID_BY[turn.role] ?? turn.role}, {formatTimestamp(turn.timestamp)}</div>
                </li>
              ))}
            </Supplied>
          )}
          {facts.length > 0 && (
            <Supplied title="Facts">
              {facts.map((fact, idx) => <li key={idx}>{fact.claim}</li>)}
            </Supplied>
          )}
          {entities.length > 0 && (
            <Supplied title="Entities" inline>
              {entities.map((entity, idx) => (
                <li key={idx}>
                  {entity.name}
                  {/* "Entity" is what one without a known kind is called. */}
                  {entity.type.toLowerCase() !== 'entity' && <span className="supplied-note"> {entity.type.toLowerCase()}</span>}
                </li>
              ))}
            </Supplied>
          )}
          {countParts.length === 0 && <p>Memory holds nothing that fits.</p>}
        </div>
      )}
    </div>
  );
}
