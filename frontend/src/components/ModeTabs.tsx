import autoIcon from "../assets/auto.svg";
import documentsIcon from "../assets/documents.svg";
import webIcon from "../assets/web.svg";

export type TabKey = "auto" | "document" | "web";

const TABS: { key: TabKey; label: string; icon: string }[] = [
  { key: "auto", label: "Auto", icon: autoIcon },
  { key: "document", label: "Documents", icon: documentsIcon },
  { key: "web", label: "Web", icon: webIcon },
];

interface ModeTabsProps {
  active: TabKey;
  onChange: (tab: TabKey) => void;
}

export function ModeTabs({ active, onChange }: ModeTabsProps) {
  return (
    <div className="tabs" role="group" aria-label="Mode de recherche">
      {TABS.map((tab) => (
        <button
          key={tab.key}
          type="button"
          data-tab={tab.key}
          aria-pressed={active === tab.key}
          onClick={() => onChange(tab.key)}
        >
          <img src={tab.icon} alt="" />
          {tab.label}
        </button>
      ))}
    </div>
  );
}
