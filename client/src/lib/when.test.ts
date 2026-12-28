import { describe, expect, it } from 'vitest';
import { daysAgo, whenSaid } from './when';

const now = new Date(2026, 11, 28, 3, 55);  // five to four in the morning

describe('when', () => {
  it('counts calendar days, not times 24 hours', () => {
    expect(daysAgo(new Date(2026, 11, 28, 0, 1), now)).toBe(0);
    expect(daysAgo(new Date(2026, 11, 27, 23, 59), now)).toBe(1);
    expect(daysAgo(new Date(2026, 11, 27, 0, 0), now)).toBe(1);
    expect(daysAgo(new Date(2026, 11, 21, 12, 0), now)).toBe(7);
    expect(daysAgo(new Date(2026, 11, 28, 4, 10), now)).toBe(0);  // a server's clock runs ahead
    expect(daysAgo(new Date(2026, 2, 7, 12), new Date(2026, 2, 9, 1))).toBe(2);  // over a change of the clocks
  });

  it('says the time for today and yesterday, then the date', () => {
    const time = (h: number, m: number) => new Date(2026, 11, 28, h, m).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    expect(whenSaid(new Date(2026, 11, 28, 0, 31), { now })).toBe(time(0, 31));
    expect(whenSaid(new Date(2026, 11, 27, 18, 28).toISOString(), { now })).toBe(`Yesterday, ${time(18, 28)}`);
    expect(whenSaid(new Date(2026, 10, 3, 9), { now })).not.toMatch(/2026|:/);
    expect(whenSaid(new Date(2025, 10, 3, 9), { now })).toContain('2025');
    expect(whenSaid(null)).toBe('');
    expect(whenSaid('not a date')).toBe('');
  });

  it('says the time of any day for a message', () => {
    const said = (then: Date) => whenSaid(then, { withTime: true, now });
    expect(said(new Date(2026, 10, 3, 9, 5))).toBe(
      `${whenSaid(new Date(2026, 10, 3, 9, 5), { now })}, ${whenSaid(new Date(2026, 11, 28, 9, 5), { now })}`);
    expect(said(new Date(2026, 11, 27, 18, 28))).toBe(whenSaid(new Date(2026, 11, 27, 18, 28), { now }));
  });
});
