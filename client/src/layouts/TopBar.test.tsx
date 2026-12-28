import { beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TopBar } from './TopBar';
import { SURFACES } from '../lib/surfaces';

const openModal = vi.fn();
const rest = { mobile: false, learning: false, plan: false, focus: false };
const state = { ...rest };

vi.mock('../contexts/ModalContext', () => ({
  useModal: () => ({ openModal, closeModal: vi.fn(), isOpen: () => false }),
}));
vi.mock('../contexts/PlansContext', () => ({
  usePlans: () => ({ livePlans: new Map(state.plan ? [['p', { status: 'running' }]] : []) }),
}));
vi.mock('../contexts/UIChromeContext', () => ({
  useUIChrome: () => ({ focusMode: state.focus, toggleFocusMode: vi.fn() }),
}));
vi.mock('../contexts/ConsolidationContext', () => ({
  useConsolidation: () => ({ isActive: state.learning }),
}));
vi.mock('../lib/hooks', () => ({ useIsMobile: () => state.mobile }));
vi.mock('../lib/api', () => ({ api: { listChatRuns: () => Promise.resolve({ runs: [] }) } }));

const show = (over: Partial<typeof state> = {}) => {
  cleanup();
  Object.assign(state, rest, over);
  render(<TopBar activePage="start" onPageChange={vi.fn()} />);
};
/** The buttons in order, without the logo, which a phone hides. */
const names = () => [...document.querySelectorAll('.top-bar-nav button, .top-bar-right button')]
  .map(button => button.getAttribute('aria-label') ?? button.getAttribute('title'));

describe('TopBar', () => {
  beforeEach(() => openModal.mockClear());

  it.each([false, true])('has a visible way to Settings (phone: %s)', async mobile => {
    show({ mobile });
    await userEvent.click(screen.getByRole('button', { name: 'Settings' }));
    expect(openModal).toHaveBeenCalledWith(SURFACES.settings);
  });

  it('names every button without its label, which a narrow bar hides', () => {
    show();
    expect(names()).toEqual(['Start', 'Dashboard', 'Agents', 'Deck', 'Memory', 'Projects',
      'Memory consolidation', 'Search commands', 'Settings', 'Focus mode']);
  });

  it("keeps a phone's dock to five buttons, and two more while something runs", () => {
    show({ mobile: true });
    expect(names()).toEqual(['Start', 'Dashboard', 'Agents', 'Search commands', 'Settings']);
    show({ mobile: true, learning: true, plan: true });
    expect(names()).toEqual(['Start', 'Dashboard', 'Agents', 'Memory consolidation',
      '1 plan in progress', 'Search commands', 'Settings']);
    show({ mobile: true, focus: true });
    expect(names()).toContain('Exit focus mode');
  });
});
