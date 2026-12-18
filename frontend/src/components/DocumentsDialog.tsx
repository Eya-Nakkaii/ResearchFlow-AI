import { Dialog } from "./Dialog";

interface DocumentsDialogProps {
  open: boolean;
  sources: string[];
  onClose: () => void;
  onSelect: (source: string) => void;
}

export function DocumentsDialog({ open, sources, onClose, onSelect }: DocumentsDialogProps) {
  return (
    <Dialog open={open} title="Mes documents" onClose={onClose}>
      {sources.length === 0 ? (
        <p className="dialog-empty">Aucun document indexé.</p>
      ) : (
        <ul className="dialog-list">
          {sources.map((source) => (
            <li key={source}>
              <button
                type="button"
                onClick={() => {
                  onSelect(source);
                  onClose();
                }}
              >
                {source}
              </button>
            </li>
          ))}
        </ul>
      )}
    </Dialog>
  );
}
