/**
 * ModalPortal — the modal stack paints, and takes Escape, in the order it opened.
 *
 * Every entry renders inside its own `.modal-layer`. The layers share one
 * z-index, so the later layer paints on top: a drawer opened over Memory covers
 * it, although the drawer shell's own z-index (1000) is lower than a full-screen
 * surface's (2000). `useEscapeToClose` then lets only the top entry close on
 * Escape, so stacked entries never close together. The z-index values
 * themselves are held by `styles/zLayers.test.ts`.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useState } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { ModalProvider, useModal, useEscapeToClose } from '../../contexts/ModalContext';
import { useFocusReturn } from '../../hooks/useFocusReturn';
import { DropdownPortal } from '../ui/DropdownPortal';
import { SURFACES } from '../../lib/surfaces';
import { COMMAND_PALETTE_OVERLAY_CLASS } from '../../lib/paletteLayer';
import { ModalPortal } from './ModalPortal';

vi.mock('../../contexts/AuthContext', () => ({
  useAuth: () => ({ authRequired: false, isAuthenticated: true }),
}));

// Light stand-ins for the lazy registry entries this test opens. The full-screen
// ones own their Escape the way the real surfaces do; the Logs drawer gets it
// from its DrawerPanel shell.
vi.mock('./stubs', () => {
  const surface = (name: string) =>
    function FakeSurface({ onClose }: { onClose: () => void }) {
      useEscapeToClose(onClose);
      return <div className="fake-surface" data-testid={name} />;
    };
  return {
    MemoryModalContent: surface('memory'),
    UnifiedSettingsModalContent: surface('settings'),
    LogsDrawerContent: () => <div data-testid="logs" />,
    PlansModalContent: () => <div data-testid="plans" />,
    SourcesDrawerContent: () => <div data-testid="sources" />,
    ConversationsDrawerContent: () => <div data-testid="conversations" />,
    WorkspacesDrawerContent: () => <div data-testid="workspaces" />,
    AmbassadorDrawerContent: () => <div data-testid="ambassador" />,
    ToolsModalContent: () => <input data-testid="tools" autoFocus />,
  };
});

let modal: ReturnType<typeof useModal>;
function CaptureModalApi() {
  modal = useModal();
  return null;
}

const layers = () =>
  [...document.querySelectorAll('#modal-root > .modal-layer')].map((el) => (el as HTMLElement).dataset.modal);

const escape = () =>
  act(() => {
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
  });

describe('ModalPortal stacking', () => {
  beforeEach(() => {
    const root = document.createElement('div');
    root.id = 'modal-root';
    document.body.appendChild(root);
    render(
      <ModalProvider>
        <CaptureModalApi />
        <ModalPortal />
      </ModalProvider>,
    );
  });

  afterEach(() => {
    document.getElementById('modal-root')?.remove();
  });

  it('renders each entry in its own layer, in the order it opened', async () => {
    act(() => { modal.openModal(SURFACES.memory); });
    await screen.findByTestId('memory');
    act(() => { modal.openModal(SURFACES.logs); });
    await screen.findByTestId('logs');

    expect(layers()).toEqual(['memory', 'logs']);
    // The drawer's whole shell (backdrop and panel) sits in the later layer.
    const [memoryLayer, logsLayer] = document.querySelectorAll('#modal-root > .modal-layer');
    expect(memoryLayer.querySelector('.fake-surface')).not.toBeNull();
    expect(logsLayer.querySelector('.drawer-backdrop .drawer-panel')).not.toBeNull();
  });

  it('raises an entry that is opened again to the top', async () => {
    act(() => { modal.openModal(SURFACES.memory); });
    await screen.findByTestId('memory');
    act(() => { modal.openModal(SURFACES.settings); });
    await screen.findByTestId('settings');
    act(() => { modal.openModal(SURFACES.memory); });

    expect(layers()).toEqual(['unifiedSettings', 'memory']);
  });

  it('closes only the top entry on Escape: a drawer over a surface, then the surface', async () => {
    act(() => { modal.openModal(SURFACES.memory); });
    await screen.findByTestId('memory');
    act(() => { modal.openModal(SURFACES.logs); });
    await screen.findByTestId('logs');

    escape();
    expect(layers()).toEqual(['memory']);
    escape();
    expect(layers()).toEqual([]);
  });

  it('closes only the top entry on Escape: a surface over a surface', async () => {
    act(() => { modal.openModal(SURFACES.memory); });
    await screen.findByTestId('memory');
    act(() => { modal.openModal(SURFACES.settings); });
    await screen.findByTestId('settings');

    escape();
    expect(layers()).toEqual(['memory']);
  });

  it('leaves an Escape that a layer above the stack already took', async () => {
    act(() => { modal.openModal(SURFACES.memory); });
    await screen.findByTestId('memory');
    // A Radix Select or confirm dismisses itself in the capture phase and
    // prevents the default, as Radix's DismissableLayer does.
    const radixLike = (e: KeyboardEvent) => { if (e.key === 'Escape') e.preventDefault(); };
    document.addEventListener('keydown', radixLike, true);
    try {
      escape();
      expect(layers()).toEqual(['memory']);
    } finally {
      document.removeEventListener('keydown', radixLike, true);
    }
    escape();
    expect(layers()).toEqual([]);
  });
});

describe('ModalPortal keyboard focus', () => {
  /** Stands in for the command palette: a field that is gone once a command ran. */
  function Palette() {
    useFocusReturn();
    return <div className={COMMAND_PALETTE_OVERLAY_CLASS}><input data-testid="palette" autoFocus /></div>;
  }
  let palette: (open: boolean) => void;
  function Page() {
    const [searching, setSearching] = useState(false);
    palette = setSearching;
    return <><button>Memory</button><button>Another</button>{searching && <Palette />}</>;
  }
  const button = (name: string) => screen.getByRole('button', { name });
  const open = async (surface: typeof SURFACES.memory, name: string) => {
    act(() => { modal.openModal(surface); });
    return screen.findByTestId(name);
  };
  const layer = (name: string) => document.querySelector(`.modal-layer[data-modal="${name}"]`);
  const focusIsIn = (name: string) => expect(layer(name)).toContainElement(document.activeElement as HTMLElement);

  beforeEach(() => {
    const root = document.createElement('div');
    root.id = 'modal-root';
    document.body.appendChild(root);
    render(<ModalProvider><CaptureModalApi /><Page /><ModalPortal /></ModalProvider>);
    button('Memory').focus();
  });
  afterEach(() => { document.getElementById('modal-root')?.remove(); });

  it('is in what opened, and where it was once that is closed', async () => {
    await open(SURFACES.memory, 'memory');
    focusIsIn('memory');
    escape();
    expect(button('Memory')).toHaveFocus();
  });

  it('is on the dialog, so that its name is read out', async () => {
    await open(SURFACES.logs, 'logs');
    expect(document.activeElement).toHaveAttribute('role', 'dialog');
    expect(document.activeElement).toHaveAccessibleName('Logs');
  });

  it('is not the dialog\'s after a click in it, so that the keyboard scrolls what was clicked', async () => {
    const logs = await open(SURFACES.logs, 'logs');
    const dialog = document.activeElement as HTMLElement;
    for (let time = 0; time < 2; time++) {  // also when a page on top of it has closed
      expect(dialog).toHaveFocus();
      fireEvent.pointerDown(logs);
      expect(dialog).not.toHaveAttribute('tabindex');
      act(() => { dialog.blur(); });
      await open(SURFACES.memory, 'memory');
      escape();
    }
  });

  it('returns past a question that is fading out', async () => {
    await open(SURFACES.memory, 'memory');
    const question = document.createElement('div');
    question.setAttribute('role', 'alertdialog');
    question.innerHTML = '<button>Discard</button>';
    document.body.append(question);
    act(() => { question.querySelector('button')!.focus(); });
    question.dataset.state = 'closed';
    escape();
    expect(button('Memory')).toHaveFocus();
    question.remove();
  });

  it.each([
    ['plans', () => button('Another').focus(), 'Another'],
    ['sources', () => button('Memory').blur(), 'Memory'],  // nowhere in particular
  ] as const)('goes back to where the user was when the page had loaded (%s)', async (name, meanwhile, back) => {
    // Its first opening in this file, so it is still loading.
    act(() => { modal.openModal(SURFACES[name]); });
    expect(screen.queryByTestId(name)).toBeNull();
    act(meanwhile);
    await screen.findByTestId(name);
    focusIsIn(name);
    escape();
    expect(button(back)).toHaveFocus();
  });

  it('is not taken from the palette by a page that has loaded, until the palette closes', async () => {
    act(() => { modal.openModal(SURFACES.conversations); });
    act(() => { palette(true); });
    await screen.findByTestId('conversations');
    expect(screen.getByTestId('palette')).toHaveFocus();
    fireEvent.keyDown(screen.getByTestId('palette'), { key: 'a' });
    act(() => { palette(false); });
    focusIsIn('conversations');
    escape();
    expect(button('Memory')).toHaveFocus();
  });

  it('goes back one step at a time from two pages that loaded at once', async () => {
    act(() => { modal.openModal(SURFACES.workspaces); });
    act(() => { button('Another').focus(); });
    act(() => { modal.openModal(SURFACES.ambassador); });
    await screen.findByTestId('workspaces');
    await screen.findByTestId('ambassador');
    focusIsIn('ambassador');
    escape();
    focusIsIn('workspaces');
    escape();
    expect(button('Memory')).toHaveFocus();
  });

  it('is left to a field that takes it', async () => {
    expect(await open(SURFACES.tools, 'tools')).toHaveFocus();
    act(() => { void modal.closeModal(SURFACES.tools.id!); });
    expect(button('Memory')).toHaveFocus();
  });

  it('goes back one step at a time', async () => {
    await open(SURFACES.memory, 'memory');
    await open(SURFACES.logs, 'logs');
    focusIsIn('logs');
    escape();
    focusIsIn('memory');
    escape();
    expect(button('Memory')).toHaveFocus();
  });

  it('leaves the page beneath its own way back', async () => {
    await open(SURFACES.memory, 'memory');
    act(() => { (document.activeElement as HTMLElement).blur(); });
    await open(SURFACES.logs, 'logs');
    act(() => { button('Another').focus(); });  // the menu that opened the logs
    escape();
    focusIsIn('memory');
    escape();
    expect(button('Memory')).toHaveFocus();
  });

  it('follows a page that is raised to the top', async () => {
    await open(SURFACES.memory, 'memory');
    await open(SURFACES.settings, 'settings');
    act(() => { modal.openModal(SURFACES.memory); });
    focusIsIn('memory');
  });

  it('stays when the menu that led here gives it to its button, and returns to that button', async () => {
    act(() => { (document.activeElement as HTMLElement).blur(); });
    await open(SURFACES.memory, 'memory');
    act(() => { button('Another').focus(); });
    focusIsIn('memory');
    escape();
    expect(button('Another')).toHaveFocus();
  });

  it('is left to a question on top, which holds it', async () => {
    await open(SURFACES.memory, 'memory');
    const question = document.createElement('div');
    question.setAttribute('role', 'alertdialog');
    const yes = question.appendChild(document.createElement('button'));
    document.body.appendChild(question);
    const hold = vi.fn((event: FocusEvent) => { if (!question.contains(event.target as Node)) yes.focus(); });
    document.addEventListener('focusin', hold);
    try {
      act(() => { yes.focus(); });
      expect(yes).toHaveFocus();
      expect(hold).toHaveBeenCalledTimes(1);
    } finally {
      document.removeEventListener('focusin', hold);
      question.remove();
    }
  });

  it('is claimed once, not again and again', async () => {
    act(() => { (document.activeElement as HTMLElement).blur(); });
    await open(SURFACES.memory, 'memory');
    act(() => { button('Another').focus(); });
    focusIsIn('memory');
    act(() => { button('Memory').focus(); });
    expect(button('Memory')).toHaveFocus();
  });

  it('is not held: the user can leave for the page behind it', async () => {
    await open(SURFACES.memory, 'memory');
    fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'Tab' });
    act(() => { button('Another').focus(); });
    expect(button('Another')).toHaveFocus();
    escape();
    expect(button('Another')).toHaveFocus();
  });

  it('returns past the palette that opened the page', async () => {
    act(() => { palette(true); });
    expect(screen.getByTestId('palette')).toHaveFocus();
    act(() => { palette(false); modal.openModal(SURFACES.memory); });
    await screen.findByTestId('memory');
    focusIsIn('memory');
    escape();
    expect(button('Memory')).toHaveFocus();
  });

  it('returns to the button of the menu that opened the page', async () => {
    const anchorRef = { current: button('Another') };
    const menu = (isOpen: boolean) => (
      <DropdownPortal isOpen={isOpen} onClose={() => {}} anchorRef={anchorRef}><button>Projects</button></DropdownPortal>
    );
    button('Another').focus();
    const { rerender } = render(menu(true));
    button('Projects').focus();
    act(() => { rerender(menu(false)); modal.openModal(SURFACES.memory); });
    await screen.findByTestId('memory');
    focusIsIn('memory');
    escape();
    expect(button('Another')).toHaveFocus();
  });

  it('returns when the palette is closed without a command', () => {
    act(() => { palette(true); });
    act(() => { palette(false); });
    expect(button('Memory')).toHaveFocus();
  });

  it('returns past a page that opened another and closed', async () => {
    await open(SURFACES.memory, 'memory');
    const [entry] = modal.modals;
    act(() => { modal.openModal(SURFACES.settings); modal.closeModal(entry.id); });
    await screen.findByTestId('settings');
    focusIsIn('unifiedSettings');
    escape();
    expect(button('Memory')).toHaveFocus();
  });
});
