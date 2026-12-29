/**
 * modelCatalog — shared model list cache.
 *
 * A single in-memory cache so the many model pickers across the app
 * (ModelPickerModal, ModelPickerField, chat metadata) don't each fire a
 * `/api/providers/models` request. Lives apart from any component so it can be
 * imported without pulling in React UI. Also home to `fetchGlobalDefaultModel`,
 * the model an unpinned conversation ("Default model") runs on.
 */

import { api, type ModelInfo } from '../../lib/api';

let modelList: Promise<ModelInfo[]> | null = null;

export function fetchModelsOnce(): Promise<ModelInfo[]> {
  if (!modelList) {
    const request: Promise<ModelInfo[]> = api
      .listModels()
      .then(({ models }) => models)
      .catch((err) => {
        console.error('Failed to fetch models:', err);
        return [];
      })
      .then((models) => {
        // Nothing to choose from is not kept: the next call asks again. The provider may
        // have been starting, or have been connected since, here or on another device.
        if (!models.length && modelList === request) modelList = null;
        return models;
      });
    modelList = request;
  }
  return modelList;
}

/** Drop the shared list: a provider was connected or removed, or the user asks for a new one. */
export function invalidateModelCache() {
  modelList = null;
}

/**
 * The Global Default Model (`preferences.default_model`): what a conversation
 * on "Default model" runs on when its agent pins no model. Null when unset or
 * unreadable. Deliberately uncached, so a change on Settings → Model Roles
 * applies to the next conversation without an invalidation hook.
 */
export async function fetchGlobalDefaultModel(): Promise<string | null> {
  try {
    const config = await api.getConfig();
    const prefs = (config.preferences ?? {}) as { default_model?: string | null };
    return prefs.default_model || null;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Recently-picked models (ModelPickerModal "Recent" group)
// ---------------------------------------------------------------------------

export const RECENT_MODELS_KEY = 'agentx:models:recent';
export const RECENT_MODELS_MAX = 5;

/** Pure MRU update: put `id` first, de-duped, capped at `max`. Empty ids are ignored. */
export function pushRecentModel(recent: readonly string[], id: string, max = RECENT_MODELS_MAX): string[] {
  if (!id) return recent.slice(0, max);
  return [id, ...recent.filter(r => r !== id)].slice(0, max);
}

/** Read the recent-model ids from localStorage (most-recent-first). Never throws. */
export function readRecentModels(): string[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(RECENT_MODELS_KEY) ?? '[]');
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((x): x is string => typeof x === 'string').slice(0, RECENT_MODELS_MAX);
  } catch {
    return [];
  }
}

/** Record a confirmed pick into the recent-model list. Never throws. */
export function writeRecentModel(id: string): void {
  if (!id) return;
  try {
    localStorage.setItem(RECENT_MODELS_KEY, JSON.stringify(pushRecentModel(readRecentModels(), id)));
  } catch {
    // Storage unavailable (private mode, quota) — recents are a nicety, not a requirement.
  }
}
