const STORAGE_KEY = "researchflow.sessionId";

// One id per browser tab/session, kept in sessionStorage (not localStorage):
// it must survive a reload but never be shared across visitors or persist
// forever - the backend scopes every uploaded document and search to this
// value (see api.py's X-Session-Id dependency).
export function getSessionId(): string {
  let id = sessionStorage.getItem(STORAGE_KEY);
  if (!id) {
    id = crypto.randomUUID();
    sessionStorage.setItem(STORAGE_KEY, id);
  }
  return id;
}
