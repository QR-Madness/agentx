/**
 * What a run of the memory jobs did, in words for the person who started it. A run can succeed
 * and still leave something undone: learning is off, or no model could read the messages.
 */

import type { ConsolidateResult } from './api';

const amount = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;

/** "3 facts and 1 entity", without what there was none of. */
function both(facts: unknown, entities: unknown): string {
  const [f, e] = [Number(facts ?? 0), Number(entities ?? 0)];
  return [f > 0 && amount(f, 'fact', 'facts'), e > 0 && amount(e, 'entity', 'entities')].filter(Boolean).join(' and ');
}

/** The jobs report an error as `kind:id:reason`, `kind[id]: reason` or `embedder:reason`. */
const reason = (error: string) => error.replace(/^(?:embedder|\w+\[[^\]]*\]|[^:]*:[^:]*):\s*/, '');
/** The kinds that leave messages unread, for the next run. */
const LEFT_UNREAD = /^(?:extraction|assistant_extraction|conversation|embedder):/;

/** Whether learning is switched off on the server: the jobs that learn then do nothing. */
export const learningIsOff = (job: Record<string, unknown> | null | undefined) => Boolean(job?.skipped);

export function describeRun({ results = {} }: Partial<Pick<ConsolidateResult, 'results'>>): { kind: 'success' | 'warning'; message: string } {
  const { consolidate, patterns, promote } = results;
  const learned = both(consolidate?.facts, consolidate?.entities);
  const strategies = Number(patterns?.items_processed ?? 0);
  const shared = both(promote?.facts_promoted, promote?.entities_promoted);
  const did = [
    learned && `Learned ${learned}.`,
    strategies > 0 && `Found ${amount(strategies, 'strategy', 'strategies')} that worked.`,
    shared && `Shared ${shared} with all chats.`,
  ].filter(Boolean).join(' ');
  const but = (what: string) => ({ kind: 'warning' as const, message: did ? `${did} ${what}` : what });

  if (learningIsOff(consolidate) || learningIsOff(patterns)) {
    return but('Nothing new was learned: learning from chats is off.');
  }
  const errors = Object.values(results).flatMap(job => (Array.isArray(job?.errors) ? job.errors as string[] : []));
  const unread = errors.find(error => LEFT_UNREAD.test(error));
  if (unread) return but(`Some messages could not be read. They are tried again at the next check. Reason: ${reason(unread)}`);
  if (errors.length > 0) return but(`Not all of it worked. Reason: ${reason(errors[0])}`);
  return { kind: 'success', message: did || (consolidate ? 'Nothing new to learn.' : 'Nothing new to share or find.') };
}
