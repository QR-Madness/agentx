/**
 * Resolve stored media (a served-blob `…/raw` path) to a displayable object URL.
 *
 * A raw `<img src="/api/…/raw">` can't carry the app's auth header, so we fetch the bytes
 * via the authed API client (`ambassadorApi.fetchMediaBlob`) and hand back an
 * `URL.createObjectURL` blob URL — the same pattern `lib/audio.ts::SpeechPlayer` uses for
 * TTS. Used for generated avatars (`media:` refs) and image exhibits (raw paths). Results
 * are memoized per path (blobs are content-addressed server-side, so a path is stable).
 */

import { agentApi } from './api/agent';
import { ambassadorApi } from './api/ambassador';
import { mediaAvatarPath } from './avatars';

const _cache = new Map<string, Promise<string>>();

// Object URLs pin their Blob in memory until revoked — an unbounded cache slowly
// accumulates every image/clip/video viewed in a session. LRU-cap it: on insert
// beyond the cap, evict + revoke the oldest entry. The cap is generous so eviction
// only fires in long sessions, where the evicted entry's component is almost
// certainly unmounted; a still-mounted consumer of a revoked URL shows its
// load-failure fallback and a re-render re-resolves (the cache re-fetches).
const _CACHE_MAX = 64;

function _touch(rawPath: string, p: Promise<string>): void {
  _cache.delete(rawPath); // re-insert → newest position (Map preserves order)
  _cache.set(rawPath, p);
  if (_cache.size <= _CACHE_MAX) return;
  const [oldestKey, oldestPromise] = _cache.entries().next().value as [string, Promise<string>];
  _cache.delete(oldestKey);
  oldestPromise.then((url) => URL.revokeObjectURL(url)).catch(() => undefined);
}

function _cached(key: string, load: () => Promise<string>): Promise<string> {
  const known = _cache.get(key);
  if (known) {
    _touch(key, known);
    return known;
  }

  const p = load().catch((err) => {
    _cache.delete(key); // allow a retry on transient failure
    throw err;
  });
  _touch(key, p);
  return p;
}

/** Resolve a served-blob raw path (e.g. `/api/workspaces/{ws}/documents/{doc}/raw`) to an
 * object URL (LRU-cached). Type-agnostic — images, audio, and video all resolve the same way. */
export function resolveMediaBlob(rawPath: string): Promise<string> {
  return _cached(rawPath, async () => URL.createObjectURL(await ambassadorApi.fetchMediaBlob(rawPath)));
}

// A browser keeps six connections to one server, and a picture of a slow site holds one for up to
// 20 seconds. Three stay free, or one click could keep the reader's next message waiting.
const AT_ONCE = 3;
let _asking = 0;
const _waiting: (() => void)[] = [];
async function _inTurn<T>(ask: () => Promise<T>): Promise<T> {
  if (_asking >= AT_ONCE) await new Promise<void>((go) => _waiting.push(go));
  else _asking += 1;
  try {
    return await ask();
  } finally {
    const next = _waiting.shift(); // the place goes on to the next one
    if (next) next();
    else _asking -= 1;
  }
}

/** A picture from another site, fetched by the API, for the page itself loads none: a data URL,
 *  or the address of yet another site where the first one sends the request. */
export function resolveOutsidePicture(url: string): Promise<string> {
  return _cached(url, async () => {
    const { picture, leads_to } = await _inTurn(() => agentApi.outsidePicture(url));
    return picture ?? leads_to ?? '';
  });
}

/** Whether that picture has been asked for already: showing it again tells its site nothing new. */
export const isKnownPicture = (url: string): boolean => _cache.has(url);

/** Back-compat alias (predates audio/video support). */
export const resolveMediaImage = resolveMediaBlob;

/** Resolve a `media:{ws}/{doc}` avatar ref to an object URL (cached). Rejects if not a media ref. */
export function resolveAvatarImage(avatar: string): Promise<string> {
  const path = mediaAvatarPath(avatar);
  if (!path) return Promise.reject(new Error('not a media avatar'));
  return resolveMediaImage(path);
}
