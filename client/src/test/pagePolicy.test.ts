/**
 * The page's policy: pictures, media, fonts and styles come from the app alone. A message or a
 * diagram can repeat what any page says, so showing one contacts no other site. No text is
 * searched for addresses: the policy holds whatever a text looks like.
 *
 * If this fails: don't open the policy. Something new from another site goes through the API
 * after a click, as `components/chat/MessagePicture.tsx` does.
 */
import { describe, expect, it } from 'vitest';
import page from '../../index.html?raw';
import desktop from '../../src-tauri/tauri.conf.json?raw';

const LOADS = ['img-src', 'media-src', 'font-src', 'style-src', 'frame-src', 'object-src', 'base-uri', 'form-action'];
const OWN = /^('self'|'none'|'unsafe-inline'|data:|blob:|mediastream:)$/;

const html = new DOMParser().parseFromString(page, 'text/html');
const policy = html.querySelector('meta[http-equiv="Content-Security-Policy"]');
const directives = (policy?.getAttribute('content') ?? '').split(';').map((d) => {
  const [name, ...sources] = d.trim().split(/\s+/);
  return [name, sources.join(' ')] as const;
});
const web = Object.fromEntries(directives);
const shells: Record<string, Record<string, string>> = { web, desktop: JSON.parse(desktop).app.security.csp };

describe.each(Object.keys(shells))('the policy of the %s page', (shell) => {
  it.each(LOADS)('%s names no other site', (name) => {
    const sources = (shells[shell][name] ?? '').split(' ').filter(Boolean);
    expect(sources[0]).toMatch(/^'(self|none)'$/);
    expect(sources.filter((s) => !OWN.test(s))).toEqual([]);
  });
});

it.each(['default-src', 'script-src'])('the desktop takes no other site for %s either', (name) => {
  expect(shells.desktop[name]).toMatch(/^'self'( '[a-z-]+')*$/);
});

it('says everything once, for a browser takes the first of two', () => {
  expect(directives.map(([name]) => name)).toEqual([...new Set(directives.map(([name]) => name))]);
});

it('keeps Firefox from looking up the names of links', () => {
  expect(html.querySelector('meta[http-equiv="x-dns-prefetch-control"]')?.getAttribute('content')).toBe('off');
});

it('stands before everything that loads', () => {
  const [first] = html.querySelectorAll('meta[http-equiv="Content-Security-Policy"], script, style, link[rel="stylesheet"], img');
  expect(first).toBe(policy);
});
