import React, { useLayoutEffect, useRef } from "react";
import { X } from "lucide-react";
import { useEscapeKey } from "../../hooks/useEscapeKey";
import { useExitPresence } from "../../hooks/useExitPresence";

interface Props {
  open: boolean;
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: React.ReactNode;
}

export const ExportDialog: React.FC<Props> = ({
  open,
  title,
  subtitle,
  onClose,
  children,
}) => {
  useEscapeKey(open, onClose);

  const closeButton = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    if (!open) return;
    const previous = document.activeElement;
    closeButton.current?.focus();
    return () => {
      if (previous instanceof HTMLElement && previous.isConnected) previous.focus();
    };
  }, [open]);

  const { present, exitClass, exitProps } = useExitPresence(open);
  return (
    <div
      className={`modal-backdrop${exitClass}`}
      {...exitProps}
      hidden={!present}
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="om-dialog"
        role="dialog"
        aria-modal={open || undefined}
        aria-labelledby="export-dialog-title"
        onKeyDown={(event) => {
          if (event.key !== "Tab") return;
          const controls = event.currentTarget.querySelectorAll<HTMLElement>(
            "button:not(:disabled), a[href], select:not(:disabled)",
          );
          const first = controls[0];
          const last = controls[controls.length - 1];
          if (document.activeElement !== (event.shiftKey ? first : last)) return;
          event.preventDefault();
          (event.shiftKey ? last : first)?.focus();
        }}
      >
        <header className="om-dialog-head">
          <div>
            <h2 id="export-dialog-title" className="om-dialog-title">{title}</h2>
            {subtitle && <p className="om-dialog-subtitle">{subtitle}</p>}
          </div>
          <button
            ref={closeButton}
            type="button"
            className="om-icon-btn"
            onClick={onClose}
            aria-label="Close Export dialog"
            title="Close (Esc)"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </header>
        <div className="om-dialog-body">{children}</div>
      </div>
    </div>
  );
};
