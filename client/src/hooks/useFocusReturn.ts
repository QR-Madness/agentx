/**
 * Where the keyboard focus goes when something that covered the page closes: back to where it
 * was. For a component that exists only while that thing is open.
 */

import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react';

type Place = RefObject<HTMLElement | null>;

/** The places that the open things return to. */
const open = new Set<Place>();

/** What has the focus. A question that is fading out has it for nobody. */
function focused(): HTMLElement | null {
  const el = document.activeElement;
  if (!(el instanceof HTMLElement) || el === document.body) return null;
  return el.closest('[role="dialog"][data-state="closed"], [role="alertdialog"][data-state="closed"]') ? null : el;
}

/** What the focus goes back to if something covers the page now. A menu is gone by then: its button. */
export function placeNow(): HTMLElement | null {
  let el = focused();
  for (let menu = el?.closest('[role="menu"]'); menu; menu = el?.closest('[role="menu"]')) {
    const button = document.getElementById(menu.getAttribute('aria-labelledby') ?? '');
    if (!button || menu.contains(button)) break;
    el = button;  // of a submenu: a row of the menu that holds it
  }
  return el;
}

/**
 * Give the focus to a dialog, which can't have it by itself, until somebody clicks in it. If the dialog
 * had it after a click too, the keyboard would scroll the dialog, and not the list that was clicked.
 */
export function lendFocus(dialog: HTMLElement): void {
  if (!dialog.hasAttribute('tabindex')) {
    dialog.tabIndex = -1;
    dialog.addEventListener('pointerdown', () => dialog.removeAttribute('tabindex'), { capture: true, once: true });
  }
  dialog.focus({ preventScroll: true });
}

/** Returns the place, which may be changed as long as the thing is open. */
export function useFocusReturn(): Place {
  // In the first render nothing in the thing can have taken the focus yet.
  const [before] = useState(placeNow);
  const place = useRef<HTMLElement | null>(before);

  useLayoutEffect(() => {
    open.add(place);
    return () => { open.delete(place); };
  }, []);

  // A passive effect ends after the thing has left the page, and with it the focus that was in it.
  useEffect(() => () => {
    // What was opened from here goes back to where this would have: a page from the command palette.
    open.forEach(other => { if (!other.current?.isConnected) other.current = place.current; });
    if (!focused()) place.current?.focus({ preventScroll: true });
  }, []);

  return place;
}

/** The same for something that is rendered under a condition: put it inside. */
export function FocusReturn(): null {
  useFocusReturn();
  return null;
}
