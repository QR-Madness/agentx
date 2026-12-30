/**
 * What lies behind an open surface is out of reach: `inert` keeps the Tab key, a click and a screen
 * reader out of it, and the browser does the rest. For the modal stack, the command palette and a dialog
 * inside a surface. The Radix dialogs and menus see to this themselves.
 */

import { useLayoutEffect } from 'react';

/** Something can be behind two things at once (Settings, and the palette over it), so it is counted. */
const covered = new Map<Element, number>();

function cover(elements: Element[]): () => void {
  for (const el of elements) {
    covered.set(el, (covered.get(el) ?? 0) + 1);
    el.toggleAttribute('inert', true);
  }
  return () => {
    for (const el of elements) {
      const left = covered.get(el)! - 1;
      if (left > 0) { covered.set(el, left); continue; }
      covered.delete(el);
      el.toggleAttribute('inert', false);
    }
  };
}

/**
 * The app's page. Not all of `#root`: a gate and the window's resize grips are in it too, above
 * everything. `belowBar`: without the top bar, for a surface that begins under it and leaves it in use.
 */
export function thePage(belowBar = false): Element[] {
  return [...document.querySelectorAll(`${belowBar ? '.page-content' : '.root-layout'}, body > [data-page-menu]`)];
}

/** Everything beside `el` and beside what holds it, up to `end`. */
export function besides(el: Element, end: Element): Element[] {
  const found: Element[] = [];
  for (let at = el; at !== end && at.parentElement; at = at.parentElement) {
    found.push(...[...at.parentElement.children].filter(other => other !== at));
  }
  return found;
}

/**
 * While `on`, what `behind` finds is out of reach; it looks again when `on` changes. A layout effect:
 * when the surface closes, the way back is open before `useFocusReturn` takes the focus there.
 */
export function useCovering(on: unknown, behind: () => Element[]): void {
  useLayoutEffect(() => {
    if (on === false) return undefined;
    return cover(behind());
    // `behind` is a new function in every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [on]);
}
