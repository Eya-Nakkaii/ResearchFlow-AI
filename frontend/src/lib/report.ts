import type { AskResult } from "./types";

const ALL_DOCUMENTS_LABEL = "Tous les documents";

export function findInvalidCitations(answer: string, sourceCount: number): string[] {
  const allowed = new Set(Array.from({ length: sourceCount }, (_, i) => `S${i + 1}`));
  const invalid = new Set<string>();
  for (const match of answer.matchAll(/\[([A-Za-z]\d+)\]/g)) {
    if (!allowed.has(match[1])) invalid.add(match[1]);
  }
  return Array.from(invalid).sort();
}

export function buildMarkdownReport(result: AskResult, invalidCitations: string[]): string {
  return [
    "# ResearchFlow AI",
    "",
    `Question : ${result.question}`,
    "",
    `Mode : ${result.mode}`,
    "",
    `Document : ${result.selected_source ?? ALL_DOCUMENTS_LABEL}`,
    "",
    "## Réponse",
    "",
    result.final_answer,
    "",
    "## Évaluation",
    "",
    `Statut : ${result.evaluation_status}`,
    "",
    `Valide : ${result.evaluation_valid}`,
    "",
    `Score LLM : ${result.evaluation_score ?? "—"}`,
    "",
    `Corrections : ${result.revision_count}`,
    "",
    `Citations invalides : ${invalidCitations.length ? invalidCitations.join(", ") : "aucune"}`,
    "",
    `Problèmes : ${result.evaluation_issues.length ? result.evaluation_issues.join(" ; ") : "aucun"}`,
    "",
  ].join("\n");
}

export function downloadMarkdown(filename: string, content: string): void {
  const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
