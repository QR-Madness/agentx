/**
 * UnifiedSettings — Full-screen immersive settings interface
 *
 * Replaces fragmented drawer-based settings with a cohesive experience:
 * - Vertical sidebar navigation, grouped by category
 * - Enhanced glassmorphism with depth layers
 * - Smooth Framer Motion animations
 * - Parallax background effects
 *
 * Opens on Overview, which answers "where do I start" — what still needs setting
 * up, and what you've changed from the defaults. It used to open on Model
 * Providers, so the first thing anyone saw was an API-key admin page.
 */

import { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { X, Menu } from 'lucide-react';
import { useSettingsNavigation } from './hooks/useSettingsNavigation';
import { SettingsNav } from './SettingsNav';
import { SettingsContent } from './SettingsContent';
import { SettingsManifestProvider } from './SettingsManifestContext';
import { SettingsSearchProvider } from './SettingsSearchContext';
import { ParallaxBackground } from './animations/ParallaxBackground';
import { backdropVariants, containerVariants } from './animations/transitions';
import { useEscapeToClose, useModal } from '../../contexts/ModalContext';
import { SURFACES } from '../../lib/surfaces';
import './UnifiedSettings.css';

interface UnifiedSettingsProps {
  isOpen: boolean;
  onClose: () => void;
  /** Open straight to a section (palette commands, deep links). */
  initialSection?: string;
  /** `store:key` of a setting to scroll to and flash once it renders. */
  focusSetting?: string;
}

export function UnifiedSettings({
  isOpen, onClose, initialSection, focusSetting,
}: UnifiedSettingsProps) {
  const { activeSection, navigateTo, focusSettingIn, focus } =
    useSettingsNavigation(initialSection, focusSetting);
  const [isNavOpen, setIsNavOpen] = useState(false);
  const { openModal } = useModal();

  // Opens over Settings; closing it comes back here.
  const openTools = () => {
    openModal(SURFACES.tools);
    setIsNavOpen(false);
  };

  // ESC closes Settings while it is the top of the modal stack.
  useEscapeToClose(onClose, isOpen);

  // Prevent body scroll when open
  useEffect(() => {
    if (isOpen) {
      document.body.style.overflow = 'hidden';
    } else {
      document.body.style.overflow = '';
    }

    return () => {
      document.body.style.overflow = '';
    };
  }, [isOpen]);

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop with progressive blur */}
          <motion.div
            className="unified-settings-backdrop"
            variants={backdropVariants}
            initial="initial"
            animate="animate"
            exit="exit"
            transition={{ duration: 0.3 }}
            onClick={onClose}
          />

          {/* Main container - spring physics */}
          <motion.div
            className="unified-settings-container"
            role="dialog"
            aria-modal="true"
            aria-label="Settings"
            variants={containerVariants}
            initial="initial"
            animate="animate"
            exit="exit"
          >
            <ParallaxBackground />

            {/* Header with close button */}
            <div className="unified-settings-header">
              <div className="header-left">
                <button
                  className="nav-toggle-btn"
                  onClick={() => setIsNavOpen(true)}
                  title="Open navigation"
                >
                  <Menu size={20} />
                </button>
                <h1>Settings</h1>
              </div>
              <button onClick={onClose} className="close-button" title="Close settings">
                <X size={20} />
              </button>
            </div>

            {/* Mobile scrim — closes nav when tapped */}
            {isNavOpen && (
              <div
                className="nav-mobile-scrim"
                onClick={() => setIsNavOpen(false)}
              />
            )}

            {/* Two-column layout. One manifest fetch for the whole surface —
                the nav searches it, the sections render from it, and both work
                fine if it never arrives. */}
            <SettingsManifestProvider>
              <SettingsSearchProvider>
                <div className="unified-settings-layout">
                  <SettingsNav
                    activeSection={activeSection}
                    isOpen={isNavOpen}
                    onSectionChange={(id) => {
                      navigateTo(id);
                      setIsNavOpen(false);
                    }}
                    onSettingSelect={(sectionId, settingId) => {
                      focusSettingIn(sectionId, settingId);
                      setIsNavOpen(false);
                    }}
                    onOpenTools={openTools}
                    onClose={() => setIsNavOpen(false)}
                  />
                  <SettingsContent
                    activeSection={activeSection}
                    onNavigate={navigateTo}
                    onFocusSetting={focusSettingIn}
                    onOpenTools={openTools}
                    focus={focus}
                  />
                </div>
              </SettingsSearchProvider>
            </SettingsManifestProvider>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
