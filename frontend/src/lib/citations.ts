import type { AskResult } from "./types";

export interface Citation {
  label: string;
  kind: "document" | "web";
  source: string;
  page?: number;
  content?: string;
  title?: string;
  url?: string;
  rerank_score?: number;
}

// Same ordering/numbering convention as build_sources() in graph_hybrid.py:
// document matches first, then web sources, continuously numbered.
export function buildCitations(result: AskResult): Citation[] {
  const citations: Citation[] = [];
  let index = 1;

  for (const match of result.document_matches) {
    citations.push({
      label: `S${index}`,
      kind: "document",
      source: match.source,
      page: match.page,
      content: match.content,
      rerank_score: match.rerank_score,
    });
    index += 1;
  }

  for (const web of result.web_sources) {
    citations.push({
      label: `S${index}`,
      kind: "web",
      source: web.url,
      title: web.title,
      url: web.url,
      content: web.snippet,
    });
    index += 1;
  }

  return citations;
}

export function isHttpUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:";
  } catch {
    return false;
  }
}
