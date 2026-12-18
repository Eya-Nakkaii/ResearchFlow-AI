import { getSessionId } from "./session";
import type { AskResult, IndexResponse, SearchMode, SourcesResponse } from "./types";
import { ApiError } from "./types";

// In dev, Vite proxies /api -> http://localhost:8000 and strips the prefix
// (see vite.config.ts), so the browser never needs to know the backend's
// real origin. In production, point VITE_API_BASE_URL at the deployed API
// (e.g. https://researchflow-api.onrender.com) - never embed provider API
// keys here, only this base URL.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "/api";

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") {
      return body.detail;
    }
  } catch {
    // Response wasn't JSON (e.g. a proxy/server error page) - fall through
    // to the generic message below rather than surfacing raw HTML/text.
  }
  if (response.status === 422) {
    return "La requête a été refusée par le serveur.";
  }
  return "Une erreur est survenue.";
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        ...init.headers,
        "X-Session-Id": getSessionId(),
      },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new ApiError(0, "Impossible de contacter le serveur. Vérifie ta connexion et réessaie.");
  }

  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorMessage(response));
  }

  return (await response.json()) as T;
}

export function fetchSources(signal?: AbortSignal): Promise<SourcesResponse> {
  return request<SourcesResponse>("/sources", { method: "GET", signal });
}

export function uploadDocument(file: File, signal?: AbortSignal): Promise<IndexResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return request<IndexResponse>("/documents", { method: "POST", body: formData, signal });
}

export interface AskPayload {
  question: string;
  mode: SearchMode;
  selected_source: string | null;
}

export function askQuestion(payload: AskPayload, signal?: AbortSignal): Promise<AskResult> {
  return request<AskResult>("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}
