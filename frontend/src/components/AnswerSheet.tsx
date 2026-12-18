import { useMemo, useState } from "react";
import copyIcon from "../assets/copy.svg";
import downloadIcon from "../assets/download.svg";
import type { AskResult } from "../lib/types";
import { buildCitations } from "../lib/citations";
import { renderSafeMarkdown } from "../lib/markdown";
import { buildMarkdownReport, downloadMarkdown, findInvalidCitations } from "../lib/report";
import { SourcesPanel } from "./SourcesPanel";

interface AnswerSheetProps {
  result: AskResult;
  onNewSearch: () => void;
}

export function AnswerSheet({ result, onNewSearch }: AnswerSheetProps) {
  const [copied, setCopied] = useState(false);
  const [showDetails, setShowDetails] = useState(false);

  const citations = useMemo(() => buildCitations(result), [result]);
  const sourceCount = result.document_matches.length + result.web_sources.length;
  const invalidCitations = useMemo(
    () => findInvalidCitations(result.draft_answer, sourceCount),
    [result.draft_answer, sourceCount]
  );
  const displayAnswer = useMemo(
    // final_answer appends a plain-text "=== SOURCES FOURNIES ===" reference
    // dump (see graph_hybrid.py's writer_node) meant for the exported
    // Markdown report; on screen the Sources panel below already covers
    // the same references with real formatting, so showing both is just
    // noise. buildMarkdownReport() still uses the untrimmed final_answer.
    () => result.final_answer.split("=== SOURCES FOURNIES ===")[0].trim(),
    [result.final_answer]
  );
  const html = useMemo(() => renderSafeMarkdown(displayAnswer), [displayAnswer]);

  function handleCopy() {
    navigator.clipboard.writeText(result.final_answer).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }

  function handleExport() {
    downloadMarkdown("researchflow_result.md", buildMarkdownReport(result, invalidCitations));
  }

  return (
    <section className="answer-sheet" aria-label="Réponse">
      <div className="stat-row">
        <span className="stat-badge">Mode : {result.mode}</span>
        <span className="stat-badge">Passages documentaires : {result.document_matches.length}</span>
        <span className="stat-badge">Sources Web : {result.web_sources.length}</span>
        <span className="stat-badge">Corrections : {result.revision_count}</span>
      </div>

      <div className="answer-body" dangerouslySetInnerHTML={{ __html: html }} />

      {invalidCitations.length > 0 && (
        <p className="critic-banner critic-banner--warn">
          Citations non reconnues : {invalidCitations.join(", ")}
        </p>
      )}

      <CriticStatus result={result} invalidCitations={invalidCitations} />

      <div className="answer-actions">
        <button type="button" className="action-btn" onClick={handleCopy}>
          <img src={copyIcon} alt="" />
          {copied ? "Copié !" : "Copier"}
        </button>
        <button type="button" className="action-btn" onClick={handleExport}>
          <img src={downloadIcon} alt="" />
          Exporter en Markdown
        </button>
        <button type="button" className="action-btn action-btn--primary" onClick={onNewSearch}>
          Nouvelle recherche
        </button>
        <button
          type="button"
          className="action-btn"
          onClick={() => setShowDetails((v) => !v)}
          aria-expanded={showDetails}
        >
          {showDetails ? "Masquer les détails" : "Détails techniques"}
        </button>
      </div>

      {showDetails && <TechnicalDetails result={result} />}

      <SourcesPanel citations={citations} />
    </section>
  );
}

function CriticStatus({
  result,
  invalidCitations,
}: {
  result: AskResult;
  invalidCitations: string[];
}) {
  const { evaluation_status, evaluation_valid, evaluation_score, evaluation_issues, critic_llm_issues } =
    result;

  let message: string;
  let tone: "ok" | "warn" | "bad" = "ok";
  if (evaluation_status === "not_run") {
    message = "Critic non exécuté : pas de réponse documentaire à évaluer.";
    tone = "warn";
  } else if (evaluation_status !== "completed") {
    message = "L'évaluation n'a pas pu être terminée.";
    tone = "warn";
  } else if (evaluation_valid === false) {
    message = "La réponse n'a pas été validée par le Critic.";
    tone = "bad";
  } else if (invalidCitations.length > 0) {
    message = "Le Critic a accepté la réponse, mais certaines citations sont invalides.";
    tone = "warn";
  } else {
    message = "Réponse acceptée par le Critic. Cette validation reste indicative.";
  }

  return (
    <div className={`critic-banner critic-banner--${tone}`}>
      <p>{message}</p>
      <div className="stat-row">
        {evaluation_score !== null && (
          <span className="stat-badge">Score Critic : {evaluation_score.toFixed(2)} / 1</span>
        )}
        <span className="stat-badge">
          Affirmations numériques contrôlées : {result.numeric_checked_claims}
          {result.numeric_checked_claims === 0 ? " (aucune vérifiée)" : ""}
        </span>
      </div>
      {evaluation_issues.length > 0 && (
        <ul>
          {evaluation_issues.map((issue, i) => (
            <li key={i}>{issue}</li>
          ))}
        </ul>
      )}
      {critic_llm_issues.length > 0 && (
        <details>
          <summary>Observations du Critic</summary>
          <ul>
            {critic_llm_issues.map((issue, i) => (
              <li key={i}>{issue}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

function TechnicalDetails({ result }: { result: AskResult }) {
  return (
    <div className="stat-row">
      {result.routing_note && <span className="stat-badge">Routage : {result.routing_note}</span>}
      <span className="stat-badge">Planificateur : {result.planner_status}</span>
      {result.plan_sub_questions.length > 0 && (
        <span className="stat-badge">Sous-questions : {result.plan_sub_questions.join(" · ")}</span>
      )}
      {result.numeric_issues.length > 0 && (
        <span className="stat-badge">Contrôle numérique : {result.numeric_issues.join(" ; ")}</span>
      )}
    </div>
  );
}
