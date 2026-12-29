// ─── Plain words for what the store calls its facts by ───────────────────

import type { FactState, MemoryFact } from '../../lib/api';

export type FactStateFilter = FactState | 'all';

export const FACT_STATE_LABEL: Record<FactState, string> = {
  in_use: 'In use',
  replaced: 'Replaced',
  forgotten: 'Forgotten',
};

/** A key fact is in front of the agents whatever a chat is about. Nothing but "remember this" raises one so high. */
export const isKeyFact = (fact: Pick<MemoryFact, 'state' | 'salience'>): boolean =>
  (fact.state ?? 'in_use') === 'in_use' && (fact.salience ?? 0) >= 0.6;

const SOURCE_LABEL: Record<string, string> = {
  extraction: 'Found in a chat',
  self_extraction: 'Noted by an agent',
  user_correction: 'Your correction',
  user_stated: 'You said so',
  forget_request: 'You asked to forget it',
};

/** Where a fact comes from. A source that somebody typed in stays as it is. */
export const sourceLabel = (source: string): string => SOURCE_LABEL[source] ?? source;
