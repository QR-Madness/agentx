// ─── Plain words for what the store calls its facts by ───────────────────

import type { FactState } from '../../lib/api';

export type FactStateFilter = FactState | 'all';

export const FACT_STATE_LABEL: Record<FactState, string> = {
  in_use: 'In use',
  replaced: 'Replaced',
  forgotten: 'Forgotten',
};

const SOURCE_LABEL: Record<string, string> = {
  extraction: 'Found in a chat',
  self_extraction: 'Noted by an agent',
  user_correction: 'Your correction',
  user_stated: 'You said so',
  forget_request: 'You asked to forget it',
};

/** Where a fact comes from. A source that somebody typed in stays as it is. */
export const sourceLabel = (source: string): string => SOURCE_LABEL[source] ?? source;
