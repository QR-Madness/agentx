import { describe, it, expect } from 'vitest';
import { describeRun } from './learningRun';

const told = (results: Record<string, Record<string, unknown>>) => describeRun({ results });

describe('describeRun', () => {
  it.each([
    [{ facts: 3, entities: 2 }, 'Learned 3 facts and 2 entities.'],
    [{ facts: 1, entities: 1 }, 'Learned 1 fact and 1 entity.'],
    [{ facts: 0, entities: 2 }, 'Learned 2 entities.'],
    [{ items_processed: 4, facts: 0, entities: 0, errors: [] }, 'Nothing new to learn.'],
  ])('says what was learned: %o', (consolidate, message) => {
    expect(told({ consolidate })).toEqual({ kind: 'success', message });
  });

  it('says that messages could not be read, and why', () => {
    const errors = ['extraction:7f3a:Provider for model \'x:y\' not found'];
    expect(told({ consolidate: { items_processed: 2, facts: 0, entities: 0, errors } })).toEqual({
      kind: 'warning',
      message: "Some messages could not be read. They are tried again at the next check. Reason: Provider for model 'x:y' not found",
    });
    expect(told({ consolidate: { facts: 2, entities: 0, errors } }).message).toMatch(/^Learned 2 facts\. Some messages could not be read\./);
  });

  it('promises no second try for what was read but not stored', () => {
    expect(told({ consolidate: { facts: 0, entities: 0, errors: ['fact:7f3a:value too long'] } })).toEqual({
      kind: 'warning', message: 'Not all of it worked. Reason: value too long',
    });
  });

  it('says that learning is off, and what ran all the same', () => {
    const off = { items_processed: 0, skipped: 'disabled' };
    expect(told({ consolidate: off })).toEqual({ kind: 'warning', message: 'Nothing new was learned: learning from chats is off.' });
    expect(told({ patterns: off, promote: { facts_promoted: 1, entities_promoted: 0 } }).message)
      .toBe('Shared 1 fact with all chats. Nothing new was learned: learning from chats is off.');
  });

  it('speaks of learning only when the run was to learn', () => {
    expect(told({ patterns: { items_processed: 1 } })).toEqual({ kind: 'success', message: 'Found 1 strategy that worked.' });
    expect(told({ patterns: { items_processed: 0 }, promote: { items_processed: 0 } })).toEqual({ kind: 'success', message: 'Nothing new to share or find.' });
  });
});
