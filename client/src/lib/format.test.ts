import { describe, expect, it } from 'vitest';
import { countOf } from './format';

describe('countOf', () => {
  it('gives a count its noun', () => {
    expect([0, 1, 2].map(n => countOf(n, 'message'))).toEqual(['0 messages', '1 message', '2 messages']);
    expect([1, 3].map(n => countOf(n, 'entity', 'entities'))).toEqual(['1 entity', '3 entities']);
  });
});
