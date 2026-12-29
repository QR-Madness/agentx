/**
 * DrawerPanel — Slide-out panel from left or right edge
 */

import { useRef, type ReactNode } from 'react';
import { X } from 'lucide-react';
import { useEscapeToClose, type ModalSize } from '../../contexts/ModalContext';
import './DrawerPanel.css';

interface DrawerPanelProps {
  position?: 'left' | 'right';
  size?: ModalSize;
  /** Render the shell-owned close button. Default true; pass false for content
   *  that renders its own close affordance (see SELF_CLOSING in ModalPortal). */
  showClose?: boolean;
  /** What it is called when the page is read aloud. */
  name?: string;
  onClose: () => void;
  children: ReactNode;
}

export function DrawerPanel({ position = 'right', size = 'md', showClose = true, name, onClose, children }: DrawerPanelProps) {
  const panelRef = useRef<HTMLDivElement>(null);

  useEscapeToClose(onClose);

  const isLeft = position === 'left';

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div
        ref={panelRef}
        className={`drawer-panel drawer-${position} drawer-size-${size}`}
        onClick={e => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label={name}
      >
        {showClose && (
          <button
            type="button"
            className="shell-close-btn"
            data-position={position}
            onClick={onClose}
            aria-label="Close"
            title="Close"
          >
            <X size={20} />
          </button>
        )}
        <div className="drawer-content" style={{ [isLeft ? 'left' : 'right']: 0 }}>
          {children}
        </div>
      </div>
    </div>
  );
}
