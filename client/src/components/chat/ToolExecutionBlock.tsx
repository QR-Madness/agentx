/**
 * ToolExecutionBlock — Unified component for tool call + result display
 */

import { useState } from 'react';
import { ChevronDown, ChevronRight, ExternalLink } from 'lucide-react';
import { useModal } from '../../contexts/ModalContext';
import { UserHistoryView } from '../memory/UserHistoryView';
import type { UserHistoryFact, UserHistoryTurn } from '../../lib/api';
import { countOf } from '../../lib/format';
import { toolIconFor, toolLabelFor } from './toolDisplay';
import './ToolExecutionBlock.css';

/** Tools whose `query` arg is the meaningful preview (shown verbatim, quoted). */
const QUERY_TOOLS = new Set(['web_search', 'web_research']);

/** How much of an argument's value the collapsed row shows. */
const PREVIEW_CHARS = 40;

/** The single most informative arg to show on the collapsed row. */
function primaryPreview(toolName: string, args: Record<string, unknown>): string {
  if (QUERY_TOOLS.has(toolName) && typeof args.query === 'string' && args.query.trim()) {
    return `"${args.query}"`;
  }
  const entries = Object.entries(args);
  if (entries.length === 0) return '';
  const [k, v] = entries[0];
  const text = JSON.stringify(v) ?? '';
  // A value that is cut says so.
  return `${k}: ${text.length > PREVIEW_CHARS ? `${text.slice(0, PREVIEW_CHARS)}…` : text}`;
}

/** Result count for a web_search/web_research result, or null when unparseable. */
function resultCount(content: string | undefined): number | null {
  if (!content) return null;
  try {
    const data = JSON.parse(content);
    return Array.isArray(data?.results) ? data.results.length : null;
  } catch {
    return null;
  }
}

/**
 * Parse a `recall_user_history` tool result into turns + facts, or null when
 * the payload isn't the expected success shape (so we fall back to the generic
 * tool display).
 */
function parseUserHistory(content: string): {
  turns: UserHistoryTurn[];
  facts: UserHistoryFact[];
  topic: string | null;
  summary: string | null;
} | null {
  try {
    const data = JSON.parse(content);
    if (!data || data.success === false || !Array.isArray(data.user_turns)) return null;
    return {
      turns: data.user_turns as UserHistoryTurn[],
      facts: Array.isArray(data.facts) ? (data.facts as UserHistoryFact[]) : [],
      topic: data.topic ?? null,
      summary: data.summary ?? null,
    };
  } catch {
    return null;
  }
}

export interface ToolExecutionBlockProps {
  toolName: string;
  toolCallId: string;
  arguments: Record<string, unknown>;
  status: 'pending' | 'running' | 'completed' | 'failed';
  result?: {
    content: string;
    success: boolean;
    durationMs?: number;
  };
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Below this nobody waited, and the row does not say how long it took. */
const A_WAIT_MS = 1000;

function formatDuration(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

const STATUS_CONFIG = {
  pending: { label: 'Pending', className: 'status-pending' },
  running: { label: 'Running', className: 'status-running' },
  completed: { label: 'Done', className: 'status-completed' },
  failed: { label: 'Failed', className: 'status-failed' },
};

export function ToolExecutionBlock({
  toolName,
  toolCallId,
  arguments: args,
  status,
  result,
}: ToolExecutionBlockProps) {
  const [expanded, setExpanded] = useState(false);
  const { openModal } = useModal();
  const statusInfo = STATUS_CONFIG[status];
  // A conversation shows the display name; the function name stays one step
  // away, as the row's tooltip and in its details.
  const label = toolLabelFor(toolName);
  const ToolIcon = toolIconFor(toolName);

  // Render `recall_user_history` results as a readable card rather than a raw
  // JSON blob. Falls through to the generic block on parse failure.
  const userHistory =
    toolName === 'recall_user_history' && status === 'completed' && result?.content
      ? parseUserHistory(result.content)
      : null;

  if (userHistory) {
    return (
      <div className="tool-execution-block status-completed tool-recall-card">
        <div className="tool-execution-header" onClick={() => setExpanded(!expanded)}>
          <div className="tool-execution-icon">
            <ToolIcon size={14} />
          </div>
          <div className="tool-execution-info">
            <span className="tool-execution-name" title={toolName}>{label}</span>
            <span className="tool-execution-meta">
              <span>
                {countOf(userHistory.turns.length, 'message')}
              </span>
              {userHistory.facts.length > 0 && <span>{countOf(userHistory.facts.length, 'fact')}</span>}
            </span>
          </div>
          <button
            type="button"
            className="tool-execution-toggle"
            aria-expanded={expanded}
            aria-label={expanded ? 'Hide the recalled history' : 'Show the recalled history'}
          >
            {expanded ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
          </button>
        </div>
        {expanded && (
          <div className="tool-execution-details">
            <UserHistoryView
              turns={userHistory.turns}
              facts={userHistory.facts}
              topic={userHistory.topic}
              summary={userHistory.summary}
              compact
            />
          </div>
        )}
      </div>
    );
  }

  const preview = primaryPreview(toolName, args);
  const isActive = status === 'pending' || status === 'running';
  const results = QUERY_TOOLS.has(toolName) ? resultCount(result?.content) : null;
  const contentSize = result?.content ? formatBytes(result.content.length) : null;

  const handleViewOutput = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (result?.content) {
      openModal({
        type: 'drawer',
        component: 'toolOutput',
        size: 'lg',
        props: {
          toolName,
          content: result.content,
          success: result.success,
          durationMs: result.durationMs,
        },
      });
    }
  };

  return (
    <div className={`tool-execution-block ${statusInfo.className}`}>
      <div className="tool-execution-header" onClick={() => setExpanded(!expanded)}>
        <div className="tool-execution-icon">
          <ToolIcon size={14} className={isActive ? 'animate-pulse' : undefined} />
        </div>
        <div className="tool-execution-info">
          <span className="tool-execution-name" title={toolName}>{label}</span>
          {preview && <span className="tool-execution-preview">{preview}</span>}
          <span className="tool-execution-meta">
            {isActive && <span>{statusInfo.label}</span>}
            {status === 'failed' && <span className="meta-failed">Failed</span>}
            {results !== null && <span>{countOf(results, 'result')}</span>}
            {result?.durationMs !== undefined && result.durationMs >= A_WAIT_MS && <span>{formatDuration(result.durationMs)}</span>}
          </span>
        </div>
        <button
          type="button"
          className="tool-execution-toggle"
          aria-expanded={expanded}
          aria-label={expanded ? `Hide the details of ${label}` : `Show the details of ${label}`}
        >
          {expanded ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
        </button>
      </div>

      {expanded && (
        <div className="tool-execution-details">
          <div className="tool-execution-id">
            <span className="label">Tool:</span>
            <code>{toolName}</code>
          </div>
          <div className="tool-execution-id">
            <span className="label">Call ID:</span>
            <code>{toolCallId.slice(0, 16)}...</code>
          </div>
          <div className="tool-execution-args">
            <span className="label">Arguments:</span>
            <pre className="args-json">{JSON.stringify(args, null, 2)}</pre>
          </div>
          {(status === 'completed' || status === 'failed') && result && (
            <div className="tool-execution-result">
              <div className="result-summary">
                {result.success ? (
                  <span className="result-success">Success</span>
                ) : (
                  <span className="result-failure">Failed</span>
                )}
                {result.durationMs !== undefined && (
                  <span className="result-duration">{formatDuration(result.durationMs)}</span>
                )}
                {contentSize && <span className="result-size">{contentSize}</span>}
              </div>
              <button className="view-output-btn" onClick={handleViewOutput}>
                <ExternalLink size={12} />
                <span>View Output</span>
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
