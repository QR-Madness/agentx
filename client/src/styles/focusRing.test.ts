/**
 * Whoever uses the keyboard sees where they are: base.css draws a ring around the control that has the
 * focus. Until v0.21.389 it took the outline from every button instead, and two thirds of the controls
 * looked the same with the focus and without.
 *
 * `outline: none` is for text fields, which show the focus by their border and glow. Anything else needs
 * a sign of its own and a line in SHOWS_IT_ITSELF.
 */

import { describe, expect, it } from 'vitest';

const sheets = import.meta.glob('/src/**/*.css', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

const FIELD = /(input|textarea|select|field)\b[^ ]*$/;
const SHOWS_IT_ITSELF: Record<string, string> = {
  ".ax-trigger[data-state='open']": 'the look of a field',
  '.ax-trigger:focus-visible': 'the look of a field',
  '.ax-switch:focus-visible': 'a glow around the switch',
  '.ax-segment:focus-visible': 'the ring is on the words inside',
  '.profile-slider': 'a slider is an input: the glow of base.css',
  '.profile-hero__name': 'a text field without a frame: its line lights up',
  '.profile-hero__desc': 'a text field without a frame: its line lights up',
  '.history-item-rename': 'a text field in a row: its border',
  '.row-open:focus-visible': 'the ring is around its row',
  // They hold the focus when they open. A ring around a whole page or menu says nothing.
  '.modal-layer': 'a page',
  ".modal-layer [role='dialog']": 'a dialog',
  '.relay-menu': 'a menu',
  '.model-picker-container': 'a page',
  '.profile-tab-content': 'the page under a tab',
};

const rules = Object.entries(sheets).flatMap(([file, css]) =>
  [...css.replace(/\/\*[^]*?\*\//g, '').matchAll(/([^{}]+)\{([^{}]*)\}/g)].map(([, selectors, body]) => ({
    file, body, selectors: selectors.split(',').map((s) => s.trim().replace(/\s+/g, ' ')),
  })));

describe('the focus ring', () => {
  it('is drawn around whatever the keyboard reaches', () => {
    const rule = rules.find((r) => r.file.endsWith('/base.css') && /^:where\(a\b/.test(r.selectors.join(', ')) && /:focus-visible$/.test(r.selectors.join(', ')));
    expect(rule?.selectors.join(', ')).toBe(":where(a, button, summary, [role='button'], [tabindex='0']):focus-visible");
    expect(rule?.body).toMatch(/outline: 2px solid var\(--focus-ring\)/);
  });

  // Else the ring is as invisible as a button that waits for the pointer. Important, because it has to count over every component.
  it('is around something that can be seen', () => {
    const rule = rules.find((r) => r.file.endsWith('/base.css') && /opacity: 1 !important/.test(r.body));
    expect(rule?.selectors.join(', ')).toBe(":where(a, button, [role='button']):focus-visible");
  });

  // A row that opens by a click has its name as a button (components/ui/RowOpen.tsx). The button draws
  // the ring around the row, so the row has to hold it.
  it('goes around the whole row where the row is what opens', () => {
    const ring = rules.find((r) => r.file.endsWith('/base.css') && r.selectors.includes('.row-open:focus-visible::after'));
    expect(ring?.body).toMatch(/position: absolute/);
    expect(ring?.body).toMatch(/inset: 0/);
    expect(ring?.body).toMatch(/outline: 2px solid var\(--focus-ring\)/);
    for (const row of ['.history-item', '.memory-row', '.job-summary']) {
      const held = rules.some((r) => r.selectors.includes(row) && /position: relative/.test(r.body));
      expect(held, `${row} holds the ring of its button`).toBe(true);
    }
  });

  it('is reachable on every row that opens by a click', () => {
    const sources = import.meta.glob('/src/components/**/*.tsx', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
    const rows = ['chat/ConversationRow', 'chat/ConversationList', 'JobsPanel', 'memory/FactListView', 'memory/EntityListView',
      'memory/ProcedureListView', 'memory/StrategyListView'];
    for (const row of rows) expect(sources[`/src/components/${row}.tsx`], row).toContain('<RowOpen');
  });

  it('is taken only from what shows the focus in another way', () => {
    const without = rules.filter((r) => /outline:\s*(none|0)\b/.test(r.body)).flatMap((r) => r.selectors.map((s) => `${r.file}: ${s}`));
    expect(without.length).toBeGreaterThan(20);
    expect(without.filter((s) => { const selector = s.slice(s.indexOf(': ') + 2); return !FIELD.test(selector) && !(selector in SHOWS_IT_ITSELF); })).toEqual([]);
  });
});
