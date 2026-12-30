/**
 * Vitest setup — runs before each test file.
 * Adds jest-dom matchers (toBeInTheDocument, toHaveClass, …) and cleans up the
 * React tree between tests.
 */

import '@testing-library/jest-dom/vitest';
import { afterAll, afterEach } from 'vitest';
import { cleanup } from '@testing-library/react';

// jsdom doesn't implement ResizeObserver; Radix components that measure
// (e.g. Slider via @radix-ui/react-use-size) need it present.
if (typeof globalThis.ResizeObserver === 'undefined') {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

// jsdom doesn't implement scrollIntoView; cmdk calls it to keep the active item
// in view as you navigate the command palette.
if (typeof Element !== 'undefined' && !Element.prototype.scrollIntoView) {
  Element.prototype.scrollIntoView = function scrollIntoView() {};
}

afterEach(() => {
  cleanup();
});

// What still waits when a test file ends (a toast's timer, a flash's) goes with it. Fired
// later, it would wake React after jsdom has gone: "window is not defined" in a run whose
// tests all passed, and only on a slow machine.
const waiting = new Set<ReturnType<typeof setTimeout>>();
const setRealTimeout = globalThis.setTimeout;
globalThis.setTimeout = Object.assign(
  (...args: Parameters<typeof setTimeout>) => {
    const timer = setRealTimeout(...args);
    waiting.add(timer);
    return timer;
  },
  setRealTimeout,
);
afterAll(() => waiting.forEach((timer) => clearTimeout(timer)));
