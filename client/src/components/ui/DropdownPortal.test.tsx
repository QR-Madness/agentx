/**
 * DropdownPortal publishes the free height on the side it opened on as
 * `--dropdown-room`, so a tall panel can fill that room instead of guessing a
 * share of the viewport (the Relay menu's last row of tiles was cut through
 * at a fixed 68vh).
 */

import { afterEach, describe, it, expect, vi } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { useRef, useState } from 'react';
import { DropdownPortal, type DropdownSide } from './DropdownPortal';

function rect(top: number, bottom: number): DOMRect {
  return {
    top, bottom, left: 40, right: 76, width: 36, height: bottom - top, x: 40, y: top,
    toJSON: () => ({}),
  } as DOMRect;
}

function Harness({ top, bottom, side }: { top: number; bottom: number; side: DropdownSide }) {
  const anchorRef = useRef<HTMLButtonElement | null>(null);
  return (
    <>
      <button
        ref={(el) => {
          anchorRef.current = el;
          if (el) el.getBoundingClientRect = () => rect(top, bottom);
        }}
      >
        anchor
      </button>
      <DropdownPortal isOpen onClose={() => {}} anchorRef={anchorRef} preferredSide={side}>
        <div data-testid="panel">panel</div>
      </DropdownPortal>
    </>
  );
}

function wrapperOf(testId: string): HTMLElement {
  const wrapper = screen.getByTestId(testId).parentElement;
  if (!wrapper) throw new Error('the panel has no positioned wrapper');
  return wrapper;
}

/** jsdom lays nothing out, so every element is 0 px tall and no panel ever
 *  fails to fit. Give the panel a height, and the flip has something to decide. */
function panelHeight(px: number): void {
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(px);
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('DropdownPortal', () => {
  function Menu({ onPick }: { onPick: () => void }) {
    const [open, setOpen] = useState(false);
    const anchorRef = useRef<HTMLButtonElement>(null);
    return (
      <>
        <button ref={anchorRef} onClick={() => setOpen(true)}>menu</button>
        <input aria-label="message" />
        <DropdownPortal isOpen={open} onClose={() => setOpen(false)} anchorRef={anchorRef}>
          <button onClick={() => { setOpen(false); onPick(); }}>item</button>
        </DropdownPortal>
      </>
    );
  }

  it('gives the keyboard focus back to its button when the item that had it is gone', () => {
    const picked = vi.fn();
    render(<Menu onPick={picked} />);
    const button = screen.getByText('menu');
    for (const close of [() => screen.getByText('item').click(), () => fireEvent.keyDown(document, { key: 'Escape' })]) {
      button.focus();
      act(() => button.click());
      screen.getByText('item').focus();
      act(close);
      expect(screen.queryByText('item')).toBeNull();
      expect(button).toHaveFocus();
    }
    expect(picked).toHaveBeenCalledTimes(1);
  });

  it('leaves the focus where the user writes', () => {
    render(<Menu onPick={() => {}} />);
    act(() => screen.getByText('menu').click());
    screen.getByLabelText('message').focus();
    act(() => { fireEvent.keyDown(document, { key: 'Escape' }); });
    expect(screen.getByLabelText('message')).toHaveFocus();
  });

  it('reports the room above an anchor it opens above', () => {
    // jsdom's viewport is 768px tall; the gap and the edge margin are 8px each.
    render(<Harness top={600} bottom={636} side="top" />);
    const wrapper = wrapperOf('panel');
    expect(wrapper.style.bottom).toBe(`${window.innerHeight - 600 + 8}px`);
    expect(wrapper.style.getPropertyValue('--dropdown-room')).toBe('584px');
  });

  it('reports the room below an anchor it opens below', () => {
    render(<Harness top={64} bottom={100} side="bottom" />);
    const wrapper = wrapperOf('panel');
    expect(wrapper.style.top).toBe('108px');
    expect(wrapper.style.getPropertyValue('--dropdown-room')).toBe(`${window.innerHeight - 100 - 16}px`);
  });

  it('never reports so little room that a panel sized by it disappears', () => {
    render(<Harness top={12} bottom={48} side="top" />);
    expect(wrapperOf('panel').style.getPropertyValue('--dropdown-room')).toBe('160px');
  });

  it('opens above when the panel does not fit below and there is more room above', () => {
    panelHeight(300);
    // 132 px below the anchor, 600 px above it.
    render(<Harness top={600} bottom={636} side="bottom" />);
    const wrapper = wrapperOf('panel');
    expect(wrapper.style.top).toBe('');
    expect(wrapper.style.bottom).toBe(`${window.innerHeight - 600 + 8}px`);
    // The room is that of the side it opened on, not of the side it was asked for.
    expect(wrapper.style.getPropertyValue('--dropdown-room')).toBe('584px');
  });

  it('opens below when the panel does not fit above and there is more room below', () => {
    panelHeight(300);
    render(<Harness top={20} bottom={56} side="top" />);
    const wrapper = wrapperOf('panel');
    expect(wrapper.style.bottom).toBe('');
    expect(wrapper.style.top).toBe('64px');
    expect(wrapper.style.getPropertyValue('--dropdown-room')).toBe(`${window.innerHeight - 56 - 16}px`);
  });

  it('stays on the side asked for when the other side has less room still', () => {
    panelHeight(300);
    // 68 px below, 60 px above: the panel fits on neither side, and below is the larger.
    render(<Harness top={60} bottom={700} side="bottom" />);
    const wrapper = wrapperOf('panel');
    expect(wrapper.style.bottom).toBe('');
    expect(wrapper.style.top).toBe('708px');
    // The floor holds below as it does above.
    expect(wrapper.style.getPropertyValue('--dropdown-room')).toBe('160px');
  });
});
