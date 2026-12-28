/**
 * SettingsContent — Content area with section routing
 *
 * Each section renders inside its own error boundary, keyed by section id. A
 * section that throws during render used to escape all the way to the page-level
 * boundary and take the whole app with it — which is exactly what happened when
 * Web Search hit a Radix Select it couldn't render. Now the failure is confined
 * to the pane, the rest of settings stays usable, and switching sections clears
 * the caught error (that's what the key is for).
 *
 * Pending edits are safe across that unmount: useSettingsAutosave flushes on
 * unmount, so a debounced change can't be lost when a boundary swaps a section
 * out.
 */

import { Suspense, useEffect, useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { RefreshCw, TriangleAlert } from 'lucide-react';
import { findSectionById } from './sections';
import { contentVariants } from './animations/transitions';
import { ErrorBoundary } from '../ErrorBoundary';
import { Button } from '../ui';
import { scrollToAnchor } from '../../lib/scrollToAnchor';
import type { SettingFocus } from './hooks/useSettingsNavigation';

interface SettingsContentProps {
  activeSection: string;
  /** Lets a section hand navigation back to the shell (Overview uses it). */
  onNavigate?: (sectionId: string) => void;
  /** Same, but landing on a specific control. */
  onFocusSetting?: (sectionId: string, settingId: string) => void;
  /** Opens Connectors & Tools, which the Overview offers as well. */
  onOpenTools?: () => void;
  /** Setting to scroll to once this section has rendered (see SettingFocus). */
  focus?: SettingFocus;
}

/**
 * Frames to keep looking for a deep-linked setting once its section has
 * mounted, about two seconds at 60 fps. A section renders its controls only
 * after its lazy chunk and its own settings fetch arrive: Web Search took about
 * 480 ms after mounting on a local server, so the old budget of 12 frames
 * (about 200 ms) gave up first.
 */
const FOCUS_RETRY_FRAMES = 120;

function LoadingSpinner() {
  return (
    <div className="settings-loading">
      <RefreshCw size={32} className="spin" />
      <p>Loading section...</p>
    </div>
  );
}

function SectionError({ label, error, reset }: {
  label: string;
  error: Error;
  reset: () => void;
}) {
  return (
    <div className="settings-error" role="alert">
      <span className="settings-error__icon"><TriangleAlert size={28} /></span>
      <h3>{label} couldn't be displayed</h3>
      <p>{error.message || 'This section failed to render.'}</p>
      <p className="settings-error__note">
        Your other settings are unaffected — pick another section from the list,
        or try again.
      </p>
      <Button variant="secondary" onClick={reset}>Try again</Button>
    </div>
  );
}

export function SettingsContent({
  activeSection, onNavigate, onFocusSetting, onOpenTools, focus,
}: SettingsContentProps) {
  const section = useMemo(() => findSectionById(activeSection), [activeSection]);
  // The content area that is mounted *now*, held in state through a callback
  // ref. A ref object went stale here: with AnimatePresence in "wait" mode, a
  // section change first renders while the previous section's area is still
  // exiting, so the effect searched the outgoing section and never found a
  // setting that lives in another one. Every jump into a different section (an
  // Overview row, a search hit, the Model Providers nudge) landed without its
  // flash. The state changes when the incoming area mounts, which re-runs the
  // effect against it.
  const [area, setArea] = useState<HTMLDivElement | null>(null);

  // Deliver a deep-linked focus once the section has rendered the control.
  // scrollToAnchor retries frame by frame, which covers the Suspense gap and
  // the section's first settings fetch without needing to observe either.
  //
  // `focus.seq` is in the deps so re-selecting the same setting flashes again;
  // nothing clears the focus here, because a state change during delivery would
  // re-run this effect and its cleanup would cancel the scroll mid-flight.
  const focusKey = focus?.key;
  const focusSeq = focus?.seq;
  useEffect(() => {
    if (!focusKey || !area) return;
    return scrollToAnchor('setting', focusKey, {
      within: area,
      flashClass: 'setting-flash',
      retries: FOCUS_RETRY_FRAMES,
    });
  }, [focusKey, focusSeq, area]);

  if (!section) {
    return (
      <div className="settings-content-area">
        <div className="settings-error">
          <p>Section not found: {activeSection}</p>
        </div>
      </div>
    );
  }

  const Component = section.component;

  return (
    <AnimatePresence mode="wait">
      <motion.div
        className="settings-content-area"
        key={activeSection}
        ref={setArea}
        variants={contentVariants}
        initial="initial"
        animate="animate"
        exit="exit"
      >
        <ErrorBoundary
          key={activeSection}
          fallback={(error, reset) => (
            <SectionError label={section.label} error={error} reset={reset} />
          )}
        >
          <Suspense fallback={<LoadingSpinner />}>
            <Component onNavigate={onNavigate} onFocusSetting={onFocusSetting} onOpenTools={onOpenTools} />
          </Suspense>
        </ErrorBoundary>
      </motion.div>
    </AnimatePresence>
  );
}
