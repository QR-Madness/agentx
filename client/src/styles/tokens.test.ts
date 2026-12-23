/**
 * tokens — every custom property that is read must exist.
 *
 * A declaration that reads an undefined custom property without a fallback is
 * invalid at computed-value time: the browser drops it and says nothing. Before
 * v0.21.327 twelve such names were in use (`--bg-secondary`, `--glass-border`
 * and others, left over from before the semantic tokens). In the transcript
 * alone, code blocks and tables had lost their borders, a Markdown rule was
 * invisible, and a failed tool call had lost its error tint.
 *
 * This test reads every stylesheet and module under src/ as raw text. A name
 * counts as defined when the theme registry carries it, when a stylesheet
 * declares it (`--name: …`, a Tailwind `@theme` entry included), when a module
 * sets it (an object key such as an inline style's, or `setProperty`), or when
 * a library sets it at runtime (RUNTIME_PREFIXES). Every read without a
 * fallback, in a stylesheet or in a module, must name one of those: a
 * `var(--name)`, or Tailwind's shorthand (`bg-(--name)`).
 *
 * What it does not see: where a declaration applies. A name declared on one
 * element counts as defined everywhere, so a read outside that element passes.
 *
 * KNOWN_UNDEFINED is a ratchet: the uses that were already there, counted by
 * file and name. It may only shrink. A new use fails, and so does an entry
 * that a file no longer needs.
 *
 * If this fails: read a token from `lib/theme.ts` instead (the semantic ones:
 * `--surface-*`, `--border-*`, `--text-*`, `--accent-tint-*`, `--feedback-*`),
 * or give the `var()` a fallback. Then look at the result: a declaration that
 * starts to apply changes what is drawn.
 */

import { describe, it, expect } from 'vitest';
import { COSMIC_THEME } from '../lib/theme';

// Raw sources (root-absolute keys like `/src/styles/base.css`).
const sheets = import.meta.glob('/src/**/*.css', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>;
const modules = import.meta.glob('/src/**/*.{ts,tsx}', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>;

/** Custom properties a library sets on its own elements at runtime. */
const RUNTIME_PREFIXES = ['--radix-', '--tw-', '--xy-'];

/**
 * Uses that predate this test, as `file → name → count`. Shrink only: fix a
 * use, look at what it now draws, and lower or remove its entry.
 */
const KNOWN_UNDEFINED: Record<string, Record<string, number>> = {
  'src/components/chat/ConversationList.css': { '--bg-tertiary': 1 },
  'src/components/chat/ConversationStateDrawer.css': { '--border': 2, '--surface': 1 },
  'src/components/chat/MessageBubble.css': { '--bg-tertiary': 1 },
  'src/components/chat/PlanExecutionBlock.css': { '--bg-secondary': 2, '--bg-tertiary': 3 },
  'src/components/chat/StepGroup.css': { '--bg-tertiary': 1 },
  'src/components/chat/ToolResultBlock.css': { '--bg-secondary': 3, '--bg-tertiary': 1 },
  'src/components/chat/bubbles/WorkOrderCard.css': { '--bg-secondary': 4 },
  'src/components/modals/stubs.tsx': { '--bg-primary': 1, '--bg-secondary': 1, '--bg-tertiary': 2 },
  'src/components/plans/PlansPanel.css': { '--bg-primary': 1, '--bg-secondary': 2, '--bg-tertiary': 2 },
  'src/components/prompt-library/PromptLibraryBrowser.css': { '--bg-primary': 1, '--bg-secondary': 2, '--bg-tertiary': 2, '--border-primary': 1, '--border-secondary': 1 },
  'src/components/unified-settings/UnifiedSettings.css': { '--border': 1 },
  'src/layouts/RootLayout.css': { '--accent-purple': 1 },
  'src/pages/AuthPage.css': { '--accent-purple': 5, '--bg-primary': 2, '--bg-secondary': 2, '--glass-border': 2 },
  'src/pages/VersionMismatchPage.css': { '--bg-primary': 1, '--bg-secondary': 1, '--glass-border': 1 },
  'src/styles/MemoryPanel.css': { '--bg-base': 1, '--bg-input': 5 },
};

type Sources = Record<string, string>;
type Reads = Record<string, Record<string, number>>;

const isTest = (path: string) => /\.test\.tsx?$/.test(path) || path.startsWith('/src/test/');
const stripComments = (source: string) => source.replace(/\/\*[\s\S]*?\*\//g, '');
/** Block comments and whole-line `//` comments: a name mentioned there sets nothing. */
const stripModuleComments = (source: string) => stripComments(source).replace(/^\s*\/\/.*$/gm, '');
const relative = (path: string) => path.replace(/^\//, '');

function definedNames(sheetSources: Sources, moduleSources: Sources): Set<string> {
  const names = new Set(Object.keys(COSMIC_THEME.variables));
  for (const source of Object.values(sheetSources)) {
    for (const m of stripComments(source).matchAll(/(?:^|[;{\s])(--[A-Za-z0-9_-]+)\s*:/g)) {
      names.add(m[1]);
    }
  }
  for (const [path, source] of Object.entries(moduleSources)) {
    if (isTest(path)) continue;
    const code = stripModuleComments(source);
    // Only a name that is set counts: `'--name': value` or `setProperty('--name', …)`.
    // One that is merely read (`variables['--name']`) defines nothing.
    for (const m of code.matchAll(/['"`](--[A-Za-z0-9_-]+)['"`]\s*(?:as\s+[A-Za-z.]+\s*)?\]?\s*:/g)) names.add(m[1]);
    for (const m of code.matchAll(/setProperty\(\s*['"`](--[A-Za-z0-9_-]+)['"`]/g)) names.add(m[1]);
  }
  return names;
}

/** Every read without a fallback in a source: `var(--name)`, and Tailwind's `bg-(--name)`. */
function readsIn(source: string): string[] {
  return [
    ...[...source.matchAll(/var\(\s*(--[A-Za-z0-9_-]+)\s*\)/g)].map((m) => m[1]),
    ...[...source.matchAll(/[A-Za-z0-9]-\((--[A-Za-z0-9_-]+)\)/g)].map((m) => m[1]),
  ];
}

/** `file → name → count` of every fallback-less read of an undefined name. */
function undefinedReads(sheetSources: Sources = sheets, moduleSources: Sources = modules): Reads {
  const defined = definedNames(sheetSources, moduleSources);
  const found: Reads = {};
  const sources = [
    ...Object.entries(sheetSources).map(([path, source]) => [path, stripComments(source)] as const),
    ...Object.entries(moduleSources).filter(([path]) => !isTest(path)),
  ];
  for (const [path, source] of sources) {
    for (const name of readsIn(source)) {
      if (defined.has(name) || RUNTIME_PREFIXES.some((prefix) => name.startsWith(prefix))) continue;
      const file = relative(path);
      found[file] ??= {};
      found[file][name] = (found[file][name] ?? 0) + 1;
    }
  }
  return found;
}

/** `file name count` lines, for a readable failure. */
function lines(reads: Record<string, Record<string, number>>): string[] {
  return Object.entries(reads)
    .flatMap(([file, names]) => Object.entries(names).map(([name, count]) => `${file}  ${name}  ×${count}`))
    .sort();
}

describe('custom properties', () => {
  const found = undefinedReads();

  it('reads no undefined custom property beyond the known ones', () => {
    const added: Record<string, Record<string, number>> = {};
    for (const [file, names] of Object.entries(found)) {
      for (const [name, count] of Object.entries(names)) {
        const known = KNOWN_UNDEFINED[file]?.[name] ?? 0;
        if (count > known) {
          added[file] ??= {};
          added[file][name] = count - known;
        }
      }
    }
    expect(
      lines(added),
      'A var() without a fallback reads a custom property that nothing defines, so its declaration\n' +
        'is dropped. Use a token from lib/theme.ts, or give it a fallback:\n' +
        lines(added).join('\n'),
    ).toEqual([]);
  });

  it('keeps the known list no longer than what is left', () => {
    const stale: Record<string, Record<string, number>> = {};
    for (const [file, names] of Object.entries(KNOWN_UNDEFINED)) {
      for (const [name, count] of Object.entries(names)) {
        const now = found[file]?.[name] ?? 0;
        if (now < count) {
          stale[file] ??= {};
          stale[file][name] = now;
        }
      }
    }
    expect(
      lines(stale),
      'These uses are fixed. Lower their count in KNOWN_UNDEFINED to the number shown (remove at 0):\n' +
        lines(stale).join('\n'),
    ).toEqual([]);
  });

  it('finds the uses it is meant to find', () => {
    // The same scan as above, over sources made for the purpose.
    const sampled = undefinedReads(
      {
        '/src/sample.css':
          'a { color: var(--no-such-token); border-color: var(--no-such-token, red); background: var(--declared-here); }\n' +
          'b { --declared-here: blue; } /* var(--read-only-in-a-comment) */',
      },
      {
        '/src/Sample.tsx':
          '// `--named-in-a-comment`: mentioned, never set\n' +
          "const style = { '--set-in-a-module': 1 };\n" +
          "const cls = 'bg-(--shorthand-read) text-[var(--set-in-a-module)] border-[var(--named-in-a-comment)]';",
      },
    );
    expect(sampled).toEqual({
      // A plain read is found; one with a fallback, or of a declared name, is not.
      'src/sample.css': { '--no-such-token': 1 },
      // A name set in a module is defined; one that only a comment mentions is not.
      'src/Sample.tsx': { '--shorthand-read': 1, '--named-in-a-comment': 1 },
    });
    expect(Object.keys(sheets).length).toBeGreaterThan(50);
  });
});
