import { useRef } from "react";
import attachIcon from "../assets/attach.svg";

export type UploadStatus = "idle" | "uploading" | "success" | "error";

interface AttachButtonProps {
  status: UploadStatus;
  message: string | null;
  onFileSelected: (file: File) => void;
  onRetry: () => void;
}

export function AttachButton({ status, message, onFileSelected, onRetry }: AttachButtonProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <>
      <button type="button" disabled={status === "uploading"} onClick={() => inputRef.current?.click()}>
        <img src={attachIcon} alt="" />
        Ajouter un fichier
      </button>
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,.txt"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) onFileSelected(file);
        }}
      />
      {status === "idle" && <small>PDF, TXT</small>}
      {status === "uploading" && <small aria-live="polite">Indexation…</small>}
      {status === "success" && message && <small aria-live="polite">{message}</small>}
      {status === "error" && message && (
        <small aria-live="polite">
          {message}{" "}
          <button type="button" onClick={onRetry} style={{ display: "inline-flex", color: "var(--error)" }}>
            Réessayer
          </button>
        </small>
      )}
    </>
  );
}
