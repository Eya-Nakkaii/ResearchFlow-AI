export type SearchMode = "auto" | "document" | "web" | "hybride";

export interface DocumentMatch {
  source: string;
  page: number;
  chunk_number: number;
  content: string;
  distance: number;
  rerank_score?: number;
}

export interface WebSource {
  title: string;
  url: string;
  snippet: string;
}

export interface AskResult {
  question: string;
  requested_mode: string;
  selected_source: string | null;
  session_id: string;
  mode: string;
  routing_note: string;
  planner_status: string;
  plan_sub_questions: string[];
  plan_priority: number | null;
  document_matches: DocumentMatch[];
  web_sources: WebSource[];
  draft_answer: string;
  final_answer: string;
  evaluation_status: string;
  evaluation_valid: boolean | null;
  evaluation_score: number | null;
  evaluation_issues: string[];
  critic_llm_valid: boolean | null;
  critic_llm_issues: string[];
  numeric_checked_claims: number;
  numeric_issues: string[];
  revision_count: number;
}

export interface IndexResponse {
  source: string;
  chunks: number;
}

export interface SourcesResponse {
  sources: string[];
}

export interface HistoryEntry {
  id: string;
  question: string;
  mode: SearchMode;
  selectedSource: string | null;
  result: AskResult;
  askedAt: number;
}

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}
