import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { TopNav } from "./components/TopNav";
import { ModeTabs, type TabKey } from "./components/ModeTabs";
import { FetchMascot } from "./components/FetchMascot";
import { QuestionField } from "./components/QuestionField";
import { AttachButton, type UploadStatus } from "./components/AttachButton";
import { SearchButton } from "./components/SearchButton";
import { ModeHintAndSourcePicker, ALL_DOCUMENTS } from "./components/ModeHintAndSourcePicker";
import { DocumentsDialog } from "./components/DocumentsDialog";
import { HistoryDialog } from "./components/HistoryDialog";
import { AnswerSheet } from "./components/AnswerSheet";
import { Feedback } from "./components/Feedback";
import { ApiError, type AskResult, type HistoryEntry, type SearchMode } from "./lib/types";
import { askQuestion, fetchSources, uploadDocument } from "./lib/api";

interface Banner {
  message: string;
  onRetry: () => void;
}

function buildAskPayload(
  tab: TabKey,
  includeWeb: boolean,
  selectedSource: string
): { mode: SearchMode; selected_source: string | null } {
  if (tab === "auto") return { mode: "auto", selected_source: null };
  if (tab === "web") return { mode: "web", selected_source: null };
  const mode: SearchMode = includeWeb ? "hybride" : "document";
  const selected_source = selectedSource === ALL_DOCUMENTS ? null : selectedSource;
  return { mode, selected_source };
}

export default function App() {
  const [tab, setTab] = useState<TabKey>("auto");
  const [question, setQuestion] = useState("");
  const [sources, setSources] = useState<string[]>([]);
  const [selectedSource, setSelectedSource] = useState(ALL_DOCUMENTS);
  const [includeWeb, setIncludeWeb] = useState(false);

  const [uploadStatus, setUploadStatus] = useState<UploadStatus>("idle");
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const lastFileRef = useRef<File | null>(null);

  const [askLoading, setAskLoading] = useState(false);
  const [result, setResult] = useState<AskResult | null>(null);
  const [banner, setBanner] = useState<Banner | null>(null);
  const [bounce, setBounce] = useState(false);

  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [documentsOpen, setDocumentsOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);

  const questionRef = useRef<HTMLTextAreaElement>(null);
  const requestIdRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const loadSources = useCallback(() => {
    fetchSources()
      .then((data) => setSources(data.sources))
      .catch((error: unknown) => {
        const message = error instanceof ApiError ? error.message : "Impossible de charger tes documents.";
        setBanner({ message, onRetry: loadSources });
      });
  }, []);

  useEffect(() => {
    loadSources();
  }, [loadSources]);

  function handleFileSelected(file: File) {
    lastFileRef.current = file;
    setUploadStatus("uploading");
    setUploadMessage(null);
    uploadDocument(file)
      .then((response) => {
        setUploadStatus("success");
        setUploadMessage(`${response.source} indexé (${response.chunks} extraits).`);
        setTab("document");
        setSelectedSource(response.source);
        loadSources();
      })
      .catch((error: unknown) => {
        setUploadStatus("error");
        setUploadMessage(error instanceof ApiError ? error.message : "L'indexation a échoué.");
      });
  }

  function handleRetryUpload() {
    if (lastFileRef.current) handleFileSelected(lastFileRef.current);
  }

  function runSearch(q: string, mode: SearchMode, selectedSrc: string | null) {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const requestId = ++requestIdRef.current;

    setAskLoading(true);
    setBanner(null);

    askQuestion({ question: q, mode, selected_source: selectedSrc }, controller.signal)
      .then((response) => {
        if (requestIdRef.current !== requestId) return; // a newer search superseded this one
        setResult(response);
        setHistory((prev) => [
          {
            id: crypto.randomUUID(),
            question: q,
            mode: tab,
            selectedSource: selectedSrc,
            result: response,
            askedAt: Date.now(),
          },
          ...prev,
        ]);
        setBounce(true);
        setTimeout(() => setBounce(false), 260);
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        if (requestIdRef.current !== requestId) return;
        const message = error instanceof ApiError ? error.message : "Une erreur est survenue.";
        setBanner({ message, onRetry: () => runSearch(q, mode, selectedSrc) });
      })
      .finally(() => {
        if (requestIdRef.current === requestId) setAskLoading(false);
      });
  }

  function handleSubmit(event?: FormEvent) {
    event?.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      questionRef.current?.focus();
      return;
    }
    if (tab === "document" && sources.length === 0) {
      setBanner({ message: "Ajoute un document pour continuer.", onRetry: () => setBanner(null) });
      return;
    }
    const { mode, selected_source } = buildAskPayload(tab, includeWeb, selectedSource);
    runSearch(trimmed, mode, selected_source);
  }

  function handleNewSearch() {
    setQuestion("");
    setResult(null);
    setBanner(null);
    setTab("auto");
    setIncludeWeb(false);
    setSelectedSource(ALL_DOCUMENTS);
    questionRef.current?.focus();
  }

  function handleHome() {
    abortRef.current?.abort();
    handleNewSearch();
  }

  function handleHistorySelect(entry: HistoryEntry) {
    setQuestion(entry.question);
    setTab(entry.mode === "hybride" ? "document" : (entry.mode as TabKey));
    setIncludeWeb(entry.mode === "hybride");
    setSelectedSource(entry.selectedSource ?? ALL_DOCUMENTS);
    setResult(entry.result);
    setBanner(null);
  }

  function handleDocumentsSelect(source: string) {
    setTab("document");
    setSelectedSource(source);
  }

  return (
    <div className="app-shell">
      <TopNav
        initials="—"
        onHome={handleHome}
        onOpenDocuments={() => setDocumentsOpen(true)}
        onOpenHistory={() => setHistoryOpen(true)}
      />
      <main>
        <div className={`notebook${result ? " notebook--condensed" : ""}`}>
          <div className="top">
            <ModeTabs active={tab} onChange={setTab} />
            <FetchMascot bounce={bounce} />
          </div>
          <form className="sheet" onSubmit={handleSubmit}>
            <QuestionField
              ref={questionRef}
              value={question}
              onChange={setQuestion}
              onSubmitShortcut={() => handleSubmit()}
            />
            <div className="tools">
              <AttachButton
                status={uploadStatus}
                message={uploadMessage}
                onFileSelected={handleFileSelected}
                onRetry={handleRetryUpload}
              />
              <SearchButton loading={askLoading} />
            </div>
          </form>
          <ModeHintAndSourcePicker
            tab={tab}
            sources={sources}
            selectedSource={selectedSource}
            onSelectedSourceChange={setSelectedSource}
            includeWeb={includeWeb}
            onIncludeWebChange={setIncludeWeb}
          />
        </div>

        {banner && <Feedback message={banner.message} onRetry={banner.onRetry} />}

        {result && <AnswerSheet result={result} onNewSearch={handleNewSearch} />}
      </main>

      <DocumentsDialog
        open={documentsOpen}
        sources={sources}
        onClose={() => setDocumentsOpen(false)}
        onSelect={handleDocumentsSelect}
      />
      <HistoryDialog
        open={historyOpen}
        entries={history}
        onClose={() => setHistoryOpen(false)}
        onSelect={handleHistorySelect}
      />
    </div>
  );
}
