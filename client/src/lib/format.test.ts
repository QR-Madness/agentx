import { describe, expect, it } from 'vitest';
import { countOf, formatCost } from './format';

describe('formatCost', () => {
  it('writes nothing as nothing, and small amounts with more digits', () => {
    expect([0, 0.00004, 0.0021, 0.15, 5.76].map(n => formatCost(n))).toEqual(['$0', '<$0.0001', '$0.0021', '$0.150', '$5.76']);
    expect([formatCost(0, 'EUR'), formatCost(0, 'CAD'), formatCost(1.5, 'CAD')]).toEqual(['€0', '0 CAD', '1.50 CAD']);
  });
});

describe('countOf', () => {
  it('gives a count its noun', () => {
    expect([0, 1, 2].map(n => countOf(n, 'message'))).toEqual(['0 messages', '1 message', '2 messages']);
    expect([1, 3].map(n => countOf(n, 'entity', 'entities'))).toEqual(['1 entity', '3 entities']);
  });
});
