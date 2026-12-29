import { afterEach, describe, expect, it, vi } from 'vitest';

/** `platform.ts` reads where it runs once, when it is loaded. */
async function hintsIn({ agent, desktopApp = false, touch = false }: { agent: string; desktopApp?: boolean; touch?: boolean }) {
  vi.resetModules();
  vi.stubGlobal('navigator', { userAgent: agent });
  vi.stubGlobal('matchMedia', () => ({ matches: touch }));
  if (desktopApp) (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
  const { shortcutHint } = await import('./platform');
  return [',', 'T', 'W'].map(shortcutHint);
}

describe('shortcutHint', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
  });

  it('writes the key of the platform', async () => {
    expect(await hintsIn({ agent: 'X11; Linux x86_64', desktopApp: true })).toEqual(['Ctrl+,', 'Ctrl+T', 'Ctrl+W']);
    expect(await hintsIn({ agent: 'Macintosh; Intel Mac OS X', desktopApp: true })).toEqual(['⌘,', '⌘T', '⌘W']);
  });

  it('is what the composer calls the key that sends', async () => {
    for (const [agent, hint] of [['X11; Linux x86_64', 'Ctrl+Enter to send'], ['Macintosh; Intel Mac OS X', '⌘Enter to send']]) {
      await hintsIn({ agent });
      const { composerKeyHint, composerPlaceholder } = await import('../components/chat/composerText');
      expect(composerKeyHint({ draftLength: 1, expanded: true, isMobile: false })).toBe(hint);
      expect(composerPlaceholder({ running: false, expanded: true, isMobile: false })).toContain(hint);
    }
  });

  it('offers no key that a browser takes for its own tabs', async () => {
    expect(await hintsIn({ agent: 'X11; Linux x86_64' })).toEqual(['Ctrl+,', undefined, undefined]);
  });

  it('offers none on a phone', async () => {
    expect(await hintsIn({ agent: 'Linux; Android 16', touch: true })).toEqual([undefined, undefined, undefined]);
  });
});
