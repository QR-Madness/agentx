/**
 * ComposerStatusLine — the line under the composer.
 *
 * It says nothing about a draft until there is one: the draft's size and the
 * key hint arrive with the first character and leave with the last. Context
 * usage and the conversation-state badge, when there are any, stay on the
 * right throughout. The row itself always stands and is one line at every
 * width (the stylesheet cuts the hint short first, then the figures), so
 * nothing above it moves when they arrive. The stylesheet also puts the dot
 * between whichever figures are present, so none of them carries a separator
 * of its own.
 */

import type { ReactNode } from 'react';
import type { ContextChipState } from '../../lib/contextChip';
import { countOf } from '../../lib/format';
import { composerKeyHint } from './composerText';

interface ComposerStatusLineProps {
  /** Characters in the draft. */
  draftLength: number;
  /** The tall drafting box is open (Enter makes a new line there). */
  expanded: boolean;
  isMobile: boolean;
  /** Context usage, when the model's window is known. */
  context?: ContextChipState | null;
  /** Further figures on the right (the conversation-state badge). */
  children?: ReactNode;
}

/** A draft longer than this is worth a warning color. */
const LONG_DRAFT_CHARS = 4000;

export function ComposerStatusLine({
  draftLength, expanded, isMobile, context, children,
}: ComposerStatusLineProps) {
  const hint = composerKeyHint({ draftLength, expanded, isMobile });
  return (
    <div className="input-stats">
      {hint && <span className="input-stats-hint">{hint}</span>}
      <span className="input-stats-figures">
        {/* The size of a draft is a fact about a draft: nothing to count, nothing shown. */}
        {draftLength > 0 && (
          <span className={draftLength > LONG_DRAFT_CHARS ? 'warning' : ''}>
            {countOf(draftLength, 'char')} · ~{countOf(Math.ceil(draftLength / 4), 'token')}
          </span>
        )}
        {/* Context usage sits beside the draft's token estimate. Shown whenever
            the model window is known; warns near the ceiling with a hint that
            older turns are summarized automatically. */}
        {context && (
          <span className={context.warn ? 'warning' : ''} title={context.title}>
            {context.label}
          </span>
        )}
        {children}
      </span>
    </div>
  );
}
