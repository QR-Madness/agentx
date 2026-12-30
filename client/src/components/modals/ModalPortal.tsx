/**
 * ModalPortal — Renders the modal stack via React portal into #modal-root
 */

import { lazy, Suspense, useEffect, useRef, type ComponentType, type ReactNode, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { useModal, ModalEntryContext, type ModalInstance } from '../../contexts/ModalContext';
import { lendFocus, placeNow, useFocusReturn } from '../../hooks/useFocusReturn';
import { thePage, useCovering } from '../../hooks/useCovering';
import { useIsMobile } from '../../lib/hooks';
import { useAuth } from '../../contexts/AuthContext';
import { isFromCommandPalette, isInCommandPalette } from '../../lib/paletteLayer';
import { DrawerPanel } from './DrawerPanel';
import { ModalDialog } from './ModalDialog';

type ModalComponentProps = Record<string, unknown> & { onClose: () => void };

/**
 * Lazy-loaded component registry.
 * Keys added here become valid `component` values for openModal().
 */
const MODAL_REGISTRY: Record<string, React.LazyExoticComponent<ComponentType<ModalComponentProps>>> = {
  unifiedSettings: lazy(() => import('./stubs').then(m => ({ default: m.UnifiedSettingsModalContent }))),
  memory: lazy(() => import('./stubs').then(m => ({ default: m.MemoryModalContent }))),
  plans: lazy(() => import('./stubs').then(m => ({ default: m.PlansModalContent }))),
  sources: lazy(() => import('./stubs').then(m => ({ default: m.SourcesDrawerContent }))),
  consolidation: lazy(() => import('../consolidation/ConsolidationDrawer').then(m => ({ default: m.ConsolidationDrawer as unknown as ComponentType<ModalComponentProps> }))),
  ambassador: lazy(() => import('./stubs').then(m => ({ default: m.AmbassadorDrawerContent }))),
  ambassadorDeck: lazy(() => import('./stubs').then(m => ({ default: m.AmbassadorDeckContent }))),
  tools: lazy(() => import('./stubs').then(m => ({ default: m.ToolsModalContent }))),
  unifiedProfileEditor: lazy(() => import('./stubs').then(m => ({ default: m.UnifiedProfileEditorModalContent }))),
  toolOutput: lazy(() => import('./stubs').then(m => ({ default: m.ToolOutputDrawer }))),
  orgManager: lazy(() => import('../org/OrgManager').then(m => ({ default: m.OrgManager as unknown as ComponentType<ModalComponentProps> }))),
  alloyRunTrace: lazy(() => import('../alloy/AlloyRunTraceModal').then(m => ({ default: m.AlloyRunTraceModal as ComponentType<ModalComponentProps> }))),
  changePassword: lazy(() => import('./ChangePasswordModal').then(m => ({ default: m.ChangePasswordModal }))),
  conversations: lazy(() => import('./stubs').then(m => ({ default: m.ConversationsDrawerContent }))),
  conversationState: lazy(() => import('../chat/ConversationStateDrawer').then(m => ({ default: m.ConversationStateDrawer as unknown as ComponentType<ModalComponentProps> }))),
  logs: lazy(() => import('./stubs').then(m => ({ default: m.LogsDrawerContent }))),
  toolOutputBrowser: lazy(() => import('./stubs').then(m => ({ default: m.ToolOutputBrowserContent }))),
  workspaces: lazy(() => import('./stubs').then(m => ({ default: m.WorkspacesDrawerContent }))),
  agentRoster: lazy(() => import('../chat/AgentRoster').then(m => ({ default: m.AgentRoster as unknown as ComponentType<ModalComponentProps> }))),
};

/** What a drawer or a dialog is called when a page is read aloud. A full-screen surface says it itself. */
const NAMES: Record<string, string> = {
  plans: 'Plans in progress',
  sources: 'Sources',
  consolidation: 'Memory consolidation',
  ambassador: 'Ambassador',
  toolOutput: 'Tool output',
  toolOutputBrowser: 'Tool outputs',
  alloyRunTrace: 'Team run trace',
  changePassword: 'Change password',
  conversations: 'Conversations',
  conversationState: 'State of this conversation',
  logs: 'Logs',
  workspaces: 'Projects',
};

/**
 * Components that render their own header close button — they opt OUT of the
 * shell-owned close button so we don't double up. Anything NOT listed here gets
 * the shell close button by default, so a new panel can never ship un-closable.
 */
const SELF_CLOSING = new Set<string>([
  'unifiedSettings',
  'tools',
  'unifiedProfileEditor',
  'memory',
  'ambassadorDeck',
  'changePassword',
  'toolOutput',
  'orgManager',
  'alloyRunTrace',
  'workspaces',
  'agentRoster',
]);

/**
 * Full-screen immersive surfaces that render their OWN backdrop + fixed
 * `inset: 0` container + close/Escape affordances (the UnifiedSettings
 * pattern). They render BARE — never nested inside ModalDialog:
 *
 * The dialog wrapper has no in-flow content when its child is position:fixed,
 * so `.modal-dialog` collapses to an empty ~2px strip. On Chromium (Windows
 * WebView2) the dialog's `transform` entry animation and the backdrop's
 * `backdrop-filter` make those ancestors the CONTAINING BLOCK for fixed
 * descendants — the surface stays trapped in the collapsed strip and shows as
 * a thin "line". WebKit (Linux/macOS webviews) lets fixed elements escape
 * filtered ancestors, which is why the nesting only ever *looked* fine there.
 * Keyed by component so every openModal call site is covered regardless of
 * the `type` it passes.
 */
const FULLSCREEN_SURFACES = new Set<string>([
  'unifiedSettings',
  'tools',
  'unifiedProfileEditor',
  'memory',
  'ambassadorDeck',
  'agentRoster',
  'orgManager',
]);

/** They begin under the top bar, which stays in use, by the keyboard too. On a phone they cover it. */
const UNDER_THE_BAR = new Set<string>(['memory', 'ambassadorDeck']);

/**
 * Puts what lies behind a layer out of reach: the page and the layers beneath. Like `TakeFocus` it stands
 * beside the layer's content, so until that is there, the page is still in use. `at` is the layer's place
 * in the stack, and so among the elements: its own is not to be had yet when the content was loaded before.
 */
function CoverRest({ component, at }: { component: string; at: number }) {
  const belowBar = !useIsMobile() && UNDER_THE_BAR.has(component);
  useCovering(`${at} ${belowBar}`, () => [
    ...thePage(belowBar),
    ...[...document.querySelectorAll('.modal-layer')].slice(0, at),
  ]);
  return null;
}

/**
 * Moves the keyboard focus into a layer. It stands beside the layer's content, so it acts when that is
 * there, not while it loads. It moves the focus once and does not hold it: `CoverRest` sees to it that
 * there is nowhere behind the layer to go.
 */
function TakeFocus({ layer, place, top }: {
  layer: RefObject<HTMLDivElement | null>; place: RefObject<HTMLElement | null>; top: boolean;
}) {
  const loading = useRef(true);
  useEffect(() => {
    const shown = layer.current;
    const loaded = loading.current;
    loading.current = false;
    if (!shown || !top) return;
    const take = () => {
      if (shown.contains(document.activeElement)) return;  // a field in it has it
      lendFocus(shown.querySelector<HTMLElement>('[role="dialog"]') ?? shown);
    };
    // Whoever is searching in the command palette by now goes on with that, and `given` comes after it.
    if (!isInCommandPalette(document.activeElement)) {
      // Whoever typed somewhere while the page loaded goes back there.
      const now = loaded ? placeNow() : null;
      if (now && !shown.contains(now)) place.current = now;
      take();
    }
    // The menu that led here gives the focus to its button when it closes, and that can be later. The
    // button is then the place to return to. Once only, and never against a question on top (a confirm
    // dialog holds the focus): two that insist would pass it to and fro without end.
    const given = (event: FocusEvent) => {
      const to = event.target;
      if (!(to instanceof HTMLElement) || isInCommandPalette(to) || to.closest('.modal-layer, [role="dialog"], [role="alertdialog"]')) return;
      settle();
      place.current = to;
      take();
    };
    const used = (event: Event) => { if (!isFromCommandPalette(event)) settle(); };
    const settle = () => {
      document.removeEventListener('focusin', given);
      document.removeEventListener('keydown', used, true);
      document.removeEventListener('pointerdown', used, true);
    };
    document.addEventListener('focusin', given);
    document.addEventListener('keydown', used, true);
    document.addEventListener('pointerdown', used, true);
    return settle;
  }, [layer, place, top]);
  return null;
}

/** One entry of the stack, with the keyboard focus in it from the time it opens until it closes. */
function ModalLayer({ modal, at, top }: { modal: ModalInstance; at: number; top: boolean }) {
  const layer = useRef<HTMLDivElement>(null);
  const place = useFocusReturn();
  return (
    <div ref={layer} className="modal-layer" data-modal={modal.component}>
      <ModalEntryContext.Provider value={modal.id}>
        <ModalRenderer
          modal={modal}
          onceShown={<>
            <CoverRest component={modal.component} at={at} />
            <TakeFocus layer={layer} place={place} top={top} />
          </>}
        />
      </ModalEntryContext.Provider>
    </div>
  );
}

function ModalRenderer({ modal, onceShown }: { modal: ModalInstance; onceShown: ReactNode }) {
  const { closeModal } = useModal();
  const Component = MODAL_REGISTRY[modal.component];

  if (!Component) {
    console.warn(`Unknown modal component: ${modal.component}`);
    return null;
  }

  const onClose = () => closeModal(modal.id);
  const showClose = !SELF_CLOSING.has(modal.component);

  const content = (
    <Suspense
      fallback={
        <div style={{ padding: 24, color: 'var(--text-secondary)' }}>Loading...</div>
      }
    >
      <Component {...modal.props} onClose={onClose} />
      {onceShown}
    </Suspense>
  );

  // Self-contained full-screen surfaces mount bare — no dialog/drawer shell.
  if (FULLSCREEN_SURFACES.has(modal.component)) {
    return content;
  }

  if (modal.type === 'drawer') {
    return (
      <DrawerPanel
        position={modal.position as 'left' | 'right'}
        size={modal.size}
        showClose={showClose}
        name={NAMES[modal.component]}
        onClose={onClose}
      >
        {content}
      </DrawerPanel>
    );
  }

  return (
    <ModalDialog size={modal.size} showClose={showClose} name={NAMES[modal.component]} onClose={onClose}>
      {content}
    </ModalDialog>
  );
}

export function ModalPortal() {
  const { modals, closeAll } = useModal();
  const { authRequired, isAuthenticated } = useAuth();
  const portalRoot = document.getElementById('modal-root');

  // Clear all open modals when session expires so hooks inside them
  // don't keep firing unauthenticated API requests.
  useEffect(() => {
    if (authRequired && !isAuthenticated) {
      closeAll();
    }
  }, [authRequired, isAuthenticated, closeAll]);

  if (!portalRoot || modals.length === 0) return null;
  if (authRequired && !isAuthenticated) return null;

  // One `.modal-layer` per entry (base.css): every layer shares one z-index, so the
  // stack order decides what paints on top. A drawer or dialog opened over a
  // full-screen surface covers it even though its shell's own z-index (1000) is
  // lower than the surface's (2000). The wrapper is a plain positioned box, never
  // a containing block for the shells' fixed boxes. The entry context lets
  // `useEscapeToClose` close only the top entry.
  return createPortal(
    <>
      {modals.map((modal, at) => (
        <ModalLayer key={modal.id} modal={modal} at={at} top={at === modals.length - 1} />
      ))}
    </>,
    portalRoot
  );
}
