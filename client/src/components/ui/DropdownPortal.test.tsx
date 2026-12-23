/**
 * DropdownPortal publishes the free height on the side it opened on as
 * `--dropdown-room`, so a tall panel can fill that room instead of guessing a
 * share of the viewport (the Relay menu's last row of tiles was cut through
 * at a fixed 68vh).
 */

import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { useRef } from 'react';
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

describe('DropdownPortal', () => {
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
});
