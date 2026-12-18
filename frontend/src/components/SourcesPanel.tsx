import type { Citation } from "../lib/citations";
import { isHttpUrl } from "../lib/citations";

interface SourcesPanelProps {
  citations: Citation[];
}

export function SourcesPanel({ citations }: SourcesPanelProps) {
  const documents = citations.filter((c) => c.kind === "document");
  const web = citations.filter((c) => c.kind === "web");

  if (documents.length === 0 && web.length === 0) {
    return null;
  }

  return (
    <div className="sources-panel">
      {documents.length > 0 && (
        <details open>
          <summary>Documents ({documents.length})</summary>
          {documents.map((citation) => (
            <div className="source-item" id={`source-${citation.label}`} key={citation.label}>
              <span className="source-item__label">[{citation.label}]</span>
              <span className="source-item__meta">
                {citation.source}
                {citation.page !== undefined ? ` · page ${citation.page}` : ""}
                {citation.rerank_score !== undefined
                  ? ` · pertinence ${citation.rerank_score.toFixed(2)}`
                  : ""}
              </span>
              <div className="source-item__content">{citation.content}</div>
            </div>
          ))}
        </details>
      )}
      {web.length > 0 && (
        <details open>
          <summary>Web ({web.length})</summary>
          {web.map((citation) => (
            <div className="source-item" id={`source-${citation.label}`} key={citation.label}>
              <span className="source-item__label">[{citation.label}]</span>
              <span className="source-item__meta">
                {citation.title}
                {" · "}
                {citation.url && isHttpUrl(citation.url) ? (
                  <a href={citation.url} target="_blank" rel="noreferrer noopener">
                    {citation.url}
                  </a>
                ) : (
                  citation.url
                )}
              </span>
              <div className="source-item__content">{citation.content}</div>
            </div>
          ))}
        </details>
      )}
    </div>
  );
}
