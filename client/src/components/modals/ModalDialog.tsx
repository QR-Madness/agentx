/**
 * ModalDialog — Centered overlay modal
 */

import { useRef, type ReactNode } from 'react';
import { X } from 'lucide-react';
import { useEscapeToClose, type ModalSize } from '../../contexts/ModalContext';
import { besides, useCovering } from '../../hooks/useCovering';

interface ModalDialogProps {
  size?: ModalSize;
  /** Render the shell-owned close button. Default true; pass false for content
   *  that renders its own close affordance (see SELF_CLOSING in ModalPortal). */
  showClose?: boolean;
  /** What it is called when the page is read aloud. */
  name?: string;
  onClose: () => void;
  children: ReactNode;
}

const SIZE_MAX_WIDTHS: Record<ModalSize, string> = {
  sm: '440px',
  md: '600px',
  lg: '800px',
  xl: '1000px',
  xxl: '1200px',
  full: '95vw',
};

export function ModalDialog({ size = 'md', showClose = true, name, onClose, children }: ModalDialogProps) {
  useEscapeToClose(onClose);

  // Opened inside a surface (the preview in the Projects drawer), it covers the rest of that surface.
  const backdrop = useRef<HTMLDivElement>(null);
  useCovering(true, () => {
    const layer = backdrop.current?.closest('.modal-layer');
    return layer ? besides(backdrop.current!, layer) : [];
  });

  return (
    <div ref={backdrop} className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-dialog"
        style={{ maxWidth: SIZE_MAX_WIDTHS[size] }}
        onClick={e => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label={name}
      >
        {showClose && (
          <button
            type="button"
            className="shell-close-btn"
            onClick={onClose}
            aria-label="Close"
            title="Close"
          >
            <X size={20} />
          </button>
        )}
        <div className="modal-dialog-body">{children}</div>
      </div>
    </div>
  );
}
