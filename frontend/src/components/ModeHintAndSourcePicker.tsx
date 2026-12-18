import type { TabKey } from "./ModeTabs";

export const ALL_DOCUMENTS = "__all__";

interface ModeHintAndSourcePickerProps {
  tab: TabKey;
  sources: string[];
  selectedSource: string;
  onSelectedSourceChange: (value: string) => void;
  includeWeb: boolean;
  onIncludeWebChange: (value: boolean) => void;
}

function hintFor(tab: TabKey, includeWeb: boolean): string {
  if (tab === "auto") return "En mode auto, ResearchFlow choisit entre tes documents et le web.";
  if (tab === "web") return "La recherche utilise uniquement le Web.";
  return includeWeb
    ? "La recherche combine tes documents et le Web."
    : "La recherche utilise uniquement tes documents.";
}

export function ModeHintAndSourcePicker({
  tab,
  sources,
  selectedSource,
  onSelectedSourceChange,
  includeWeb,
  onIncludeWebChange,
}: ModeHintAndSourcePickerProps) {
  return (
    <>
      {tab === "document" && (
        <div className="search-options" id="options">
          {sources.length === 0 ? (
            <small>Ajoute un document pour continuer.</small>
          ) : (
            <select
              aria-label="Document à interroger"
              className="source-select"
              value={selectedSource}
              onChange={(event) => onSelectedSourceChange(event.target.value)}
            >
              <option value={ALL_DOCUMENTS}>Tous les documents</option>
              {sources.map((source) => (
                <option key={source} value={source}>
                  {source}
                </option>
              ))}
            </select>
          )}
          <label className="hybrid-toggle">
            <input
              type="checkbox"
              checked={includeWeb}
              onChange={(event) => onIncludeWebChange(event.target.checked)}
            />
            Inclure le Web
          </label>
        </div>
      )}
      <p className="mode-hint" aria-live="polite">
        {hintFor(tab, includeWeb)}
      </p>
    </>
  );
}
