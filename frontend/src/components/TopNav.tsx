import libraryIcon from "../assets/library.svg";
import historyIcon from "../assets/history.svg";
import { Brand } from "./Brand";

interface TopNavProps {
  initials: string;
  onHome: () => void;
  onOpenDocuments: () => void;
  onOpenHistory: () => void;
}

export function TopNav({ initials, onHome, onOpenDocuments, onOpenHistory }: TopNavProps) {
  return (
    <header>
      <Brand onClick={onHome} />
      <button type="button" onClick={onOpenDocuments}>
        <img src={libraryIcon} alt="" />
        <span>Mes documents</span>
      </button>
      <button type="button" onClick={onOpenHistory}>
        <img src={historyIcon} alt="" />
        <span>Historique</span>
      </button>
      <b className="avatar" aria-hidden="true">
        {initials}
      </b>
    </header>
  );
}
