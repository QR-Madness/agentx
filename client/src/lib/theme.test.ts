/**
 * Theme registry invariants.
 *
 * `applyTheme` writes variables onto `document.documentElement` and never
 * clears them — so every theme MUST define the exact same key set, or switching
 * themes leaves stale values from the previous theme behind. Adding a token to
 * one theme and forgetting the others is the classic drift this locks out.
 */

import { describe, expect, it } from 'vitest';
import { THEMES, isThemePreference, applyTheme, COSMIC_THEME } from './theme';

describe('THEMES registry', () => {
  const names = Object.keys(THEMES);
  const reference = COSMIC_THEME;
  const referenceKeys = Object.keys(reference.variables).sort();

  it('includes the six design-system themes', () => {
    expect(names).toEqual(
      expect.arrayContaining(['cosmic', 'light', 'professional', 'ugentx', 'tango', 'blackhawk'])
    );
  });

  it.each(names)('theme %s defines the exact reference key set', (name) => {
    const keys = Object.keys(THEMES[name as keyof typeof THEMES].variables).sort();
    expect(keys).toEqual(referenceKeys);
  });

  it.each(names)('theme %s has picker metadata', (name) => {
    const t = THEMES[name as keyof typeof THEMES];
    expect(t.name).toBe(name);
    expect(t.displayName.length).toBeGreaterThan(0);
    expect(t.description.length).toBeGreaterThan(0);
    expect(t.icon.length).toBeGreaterThan(0);
  });

  it.each(names)('theme %s never uses bare "none" in shadow-list tokens', (name) => {
    // `none` inside a box-shadow LIST invalidates the whole declaration —
    // focus rings silently vanished in flat themes before this was fixed.
    const vars = THEMES[name as keyof typeof THEMES].variables;
    for (const key of Object.keys(vars)) {
      if (/^--(glow|border-glow)-/.test(key)) {
        expect(vars[key], `${name} ${key}`).not.toBe('none');
      }
    }
  });

  it.each(names)('the text of theme %s can be read on its surfaces, the faint text too', (name) => {
    // WCAG 2's contrast. 4.5 is its minimum for text of this size. Faint text may go down
    // to 4 on the overlay surface, and in Light also on the sunken one.
    const luminance = (hex: string) => {
      const [r, g, b] = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)
        .map(v => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const contrast = (one: string, other: string) => {
      const [dark, bright] = [luminance(one), luminance(other)].sort((a, b) => a - b);
      return (bright + 0.05) / (dark + 0.05);
    };
    const vars = THEMES[name as keyof typeof THEMES].variables;
    for (const text of ['--text-primary', '--text-secondary', '--text-tertiary', '--text-muted']) {
      const faint = text === '--text-tertiary' || text === '--text-muted';
      for (const surface of ['--surface-base', '--surface-raised', '--surface-overlay', '--surface-sunken']) {
        const least = faint && (surface === '--surface-overlay' || (name === 'light' && surface === '--surface-sunken')) ? 4 : 4.5;
        expect(contrast(vars[text], vars[surface]), `${text} on ${surface}`).toBeGreaterThanOrEqual(least);
      }
    }
  });

  it('isThemePreference accepts every registry name + system, rejects junk', () => {
    for (const name of names) expect(isThemePreference(name)).toBe(true);
    expect(isThemePreference('system')).toBe(true);
    expect(isThemePreference('midnight')).toBe(false);
    expect(isThemePreference(undefined)).toBe(false);
  });

  it('applyTheme stamps data-theme on the root element', () => {
    applyTheme(COSMIC_THEME);
    expect(document.documentElement.dataset.theme).toBe('cosmic');
    applyTheme(THEMES.blackhawk);
    expect(document.documentElement.dataset.theme).toBe('blackhawk');
  });
});
