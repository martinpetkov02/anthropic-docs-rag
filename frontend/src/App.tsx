import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import {
  ApiAuthError,
  fetchBenchmarkSummary,
  fetchReady,
  getSavedToken,
  saveToken,
  streamQuery,
} from "./api";
import { BenchmarkDrawer } from "./components/BenchmarkDrawer";
import { EvidenceInspector } from "./components/EvidenceInspector";
import { StageStepper } from "./components/StageStepper";
import type {
  BenchmarkSummary,
  ConversationTurn,
  QueryResponse,
  ReadyStatus,
  RetrievalMode,
  StageEvent,
} from "./types";

interface ChatEntry {
  id: string;
  question: string;
  mode: RetrievalMode;
  response?: QueryResponse;
  error?: string;
  failedStages?: StageEvent[];
}

const MAX_QUESTION_CHARS = 4096;
const MAX_PAYLOAD_BYTES = 12000;

function safeUrlTransform(url: string): string {
  try {
    const parsed = new URL(url);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return url;
    }
  } catch {
    // reject relative or malformed URLs
  }
  return "";
}

const STARTER_PROMPTS: Array<{ label: string; question: string }> = [
  {
    label: "Thinking contrast",
    question: "What's the difference between extended thinking and adaptive thinking?",
  },
  {
    label: "Tool caller field",
    question:
      "Which optional client-tool definition field controls who may call the tool directly or from code execution?",
  },
  {
    label: "Define tools (JSON)",
    question: "How to define tools for Claude?",
  },
  {
    label: "7-day TTL trap",
    question:
      "How do I enable a seven-day TTL for an ephemeral Anthropic prompt cache? Give the supported configuration.",
  },
];

export function App() {
  const [view, setView] = useState<"ask" | "benchmarks">("ask");
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("vector");
  const [entries, setEntries] = useState<ChatEntry[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [liveEvents, setLiveEvents] = useState<StageEvent[]>([]);

  const [readyInfo, setReadyInfo] = useState<ReadyStatus | null>(null);
  const [benchData, setBenchData] = useState<BenchmarkSummary | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);

  const [needsAuth, setNeedsAuth] = useState(false);
  const [tokenInput, setTokenInput] = useState(() => getSavedToken());
  const [hasToken, setHasToken] = useState(() => Boolean(getSavedToken()));
  const abortRef = useRef<AbortController | null>(null);
  const metadataSeqRef = useRef(0);

  const loadMetadata = () => {
    const seq = ++metadataSeqRef.current;

    void fetchReady()
      .then((r) => {
        if (seq !== metadataSeqRef.current) return;
        setReadyInfo(r);
        setNeedsAuth(false);
      })
      .catch((err) => {
        if (seq !== metadataSeqRef.current) return;
        if (err instanceof ApiAuthError) {
          setNeedsAuth(true);
        }
      });

    void fetchBenchmarkSummary()
      .then((b) => {
        if (seq !== metadataSeqRef.current) return;
        setBenchData(b);
        setBenchError(null);
        setNeedsAuth(false);
      })
      .catch((err) => {
        if (seq !== metadataSeqRef.current) return;
        if (err instanceof ApiAuthError) {
          setNeedsAuth(true);
        } else if (err instanceof Error) {
          setBenchError(err.message);
        }
      });
  };

  useEffect(() => {
    void loadMetadata();
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const completedEntries = entries.filter((item) => Boolean(item.response?.answer));

  const buildConversation = (nextQuestion: string, nextMode: RetrievalMode): ConversationTurn[] => {
    const encoder = new TextEncoder();
    const pairs: Array<[ConversationTurn, ConversationTurn]> = completedEntries
      .slice(-3)
      .map((item) => [
        { role: "user", content: item.question.slice(0, 4000) },
        { role: "assistant", content: (item.response?.answer ?? "").slice(0, 4000) },
      ]);

    while (pairs.length > 0) {
      const turns = pairs.flat();
      const bytes = encoder.encode(
        JSON.stringify({ question: nextQuestion, retrieval_mode: nextMode, conversation: turns })
      ).length;
      if (bytes <= MAX_PAYLOAD_BYTES) {
        return turns;
      }
      if (pairs.length > 1) {
        pairs.shift();
      } else {
        const [u, a] = pairs[0];
        const overhead = encoder.encode(
          JSON.stringify({ question: nextQuestion, retrieval_mode: nextMode, conversation: [u, { role: "assistant", content: "" }] })
        ).length;
        const budget = Math.max(0, MAX_PAYLOAD_BYTES - overhead - 64);
        if (budget < 120) {
          return [];
        }
        return [u, { role: "assistant", content: a.content.slice(0, budget) }];
      }
    }
    return [];
  };

  const submitQuestion = async (textOverride?: string) => {
    const q = (textOverride ?? question).trim();
    if (!q || isRunning) return;

    const id = `${Date.now()}`;
    const conversation = buildConversation(q, mode);
    if (!textOverride) setQuestion("");
    const capturedEvents: StageEvent[] = [];
    setLiveEvents([]);
    setIsRunning(true);
    setEntries((prev) => [...prev, { id, question: q, mode }]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const response = await streamQuery({
        question: q,
        retrievalMode: mode,
        conversation,
        signal: controller.signal,
        onStage: (ev) => {
          capturedEvents.push(ev);
          setLiveEvents((prev) => [...prev, ev]);
        },
      });
      setEntries((prev) =>
        prev.map((item) => (item.id === id ? { ...item, response } : item))
      );
      setNeedsAuth(false);
    } catch (err) {
      if (err instanceof ApiAuthError) {
        setNeedsAuth(true);
      }
      const message =
        err instanceof DOMException && err.name === "AbortError"
          ? "Query cancelled."
          : err instanceof Error
          ? err.message
          : "Unexpected query failure.";
      setEntries((prev) =>
        prev.map((item) =>
          item.id === id ? { ...item, error: message, failedStages: capturedEvents } : item
        )
      );
    } finally {
      setIsRunning(false);
      abortRef.current = null;
    }
  };

  const handleTokenSave = (e: React.FormEvent) => {
    e.preventDefault();
    saveToken(tokenInput);
    setHasToken(Boolean(tokenInput.trim()));
    void loadMetadata();
  };

  const handleTokenClear = () => {
    setTokenInput("");
    saveToken("");
    setHasToken(false);
    void loadMetadata();
  };

  const priorCount = Math.min(completedEntries.length, 3);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-title">Anthropic Docs RAG</div>
          {readyInfo?.answer_quality_version && (
            <span className="mono-badge accent">{readyInfo.answer_quality_version}</span>
          )}
          {readyInfo?.bundle_id && (
            <span className="mono-badge subtle" title={`Bundle ${readyInfo.bundle_id}`}>
              bundle:{readyInfo.bundle_id.slice(0, 8)}
            </span>
          )}
        </div>

        <nav className="nav-tabs" role="tablist" aria-label="Application views">
          <button
            type="button"
            role="tab"
            aria-selected={view === "ask"}
            className={`nav-btn ${view === "ask" ? "active" : ""}`}
            onClick={() => setView("ask")}
          >
            Verified Q&amp;A
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={view === "benchmarks"}
            className={`nav-btn ${view === "benchmarks" ? "active" : ""}`}
            onClick={() => setView("benchmarks")}
          >
            Benchmarks &amp; Ablation
          </button>
          {(needsAuth || hasToken) && (
            <button
              type="button"
              className="ghost-btn"
              onClick={() => setNeedsAuth((v) => !v)}
              title="Configure Bearer token for service mode"
            >
              {hasToken ? "Token Set" : "Auth"}
            </button>
          )}
        </nav>
      </header>

      {needsAuth && (
        <form className="auth-bar" onSubmit={handleTokenSave}>
          <label htmlFor="api-token">
            Service API Token (<code>RAG_API_TOKEN</code>):
          </label>
          <input
            id="api-token"
            type="password"
            autoComplete="off"
            spellCheck={false}
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder="Paste Bearer token (stored in sessionStorage only)"
          />
          <button type="submit" className="primary-btn small">
            Save
          </button>
          {hasToken && (
            <button type="button" className="ghost-btn" onClick={handleTokenClear}>
              Clear
            </button>
          )}
        </form>
      )}

      <main className="main-container">
        {view === "benchmarks" ? (
          <BenchmarkDrawer
            data={benchData}
            error={benchError}
            needsAuth={needsAuth}
            activeVersion={readyInfo?.answer_quality_version}
          />
        ) : (
          <>
            {entries.length === 0 && (
              <section className="hero-panel">
                <h1>Source-Verified Attributed Documentation Search</h1>
                <p>
                  Every claim is composed from a sealed 76,778-chunk Anthropic documentation corpus,
                  checked for exact verbatim character-slice &amp; SHA-1 integrity in Python, and
                  audited for entailment and scope breadth before rendering.
                </p>
                <div className="starter-grid">
                  {STARTER_PROMPTS.map((item) => (
                    <button
                      key={item.label}
                      type="button"
                      className="starter-chip"
                      disabled={isRunning}
                      onClick={() => void submitQuestion(item.question)}
                    >
                      <span className="starter-tag">{item.label}</span>
                      <span className="starter-text">{item.question}</span>
                    </button>
                  ))}
                </div>
              </section>
            )}

            <div className="thread-list">
              {entries.map((entry, idx) => {
                const isCurrent = isRunning && idx === entries.length - 1;
                const res = entry.response;
                const showStepper = Boolean(
                  isCurrent || res?.stages?.length || (entry.failedStages && entry.failedStages.length > 0)
                );

                return (
                  <article key={entry.id} className="turn-card">
                    <div className="turn-question">
                      <span className="mono-badge">{entry.mode}</span>
                      <span>{entry.question}</span>
                    </div>

                    {showStepper && (
                      <StageStepper
                        isRunning={isCurrent}
                        liveEvents={isCurrent ? liveEvents : entry.failedStages ?? []}
                        finalStages={res?.stages}
                        repairUsed={res?.repair_used}
                      />
                    )}

                    {entry.error && (
                      <div className="error-banner" role="alert">
                        {entry.error}
                      </div>
                    )}

                    {res && (
                      <>
                        <div className="answer-body">
                          {res.answer ? (
                            <Markdown
                              urlTransform={safeUrlTransform}
                              disallowedElements={["img"]}
                              components={{
                                a: ({ href, children }) =>
                                  href ? (
                                    <a href={href} target="_blank" rel="noopener noreferrer">
                                      {children}
                                    </a>
                                  ) : (
                                    <span>{children}</span>
                                  ),
                              }}
                            >
                              {res.answer}
                            </Markdown>
                          ) : (
                            <p className="muted-note">
                              Incomplete run ({res.termination_reason ?? res.status}).
                            </p>
                          )}
                        </div>

                        <div className="turn-footer">
                          <span
                            className={`mono-badge ${
                              res.answer_outcome === "abstained"
                                ? "warn"
                                : res.coverage_complete
                                ? "ok"
                                : "warn"
                            }`}
                          >
                            {res.answer_outcome === "abstained"
                              ? "Abstained"
                              : res.coverage_complete
                              ? "Full Coverage"
                              : "Partial / Unverified"}
                          </span>
                          <span className="mono-badge">steps: {res.step_count}</span>
                          {res.elapsed_s != null && (
                            <span className="mono-badge">{res.elapsed_s.toFixed(2)}s</span>
                          )}
                          {res.neurons != null && (
                            <span className="mono-badge">{res.neurons.toFixed(0)} neurons</span>
                          )}
                          {res.public_rate_usd != null && (
                            <span className="mono-badge">
                              ${res.public_rate_usd.toFixed(4)}
                            </span>
                          )}
                          {res.trace_id && (
                            <span className="mono-badge" title={`Langfuse Trace ID: ${res.trace_id}`}>
                              trace:{res.trace_id.slice(0, 10)}
                            </span>
                          )}
                        </div>

                        <EvidenceInspector
                          verifiedCitations={res.verified_citations}
                          sources={res.sources}
                        />
                      </>
                    )}
                  </article>
                );
              })}
            </div>

            <form
              className="composer-bar"
              onSubmit={(e) => {
                e.preventDefault();
                void submitQuestion();
              }}
            >
              <div className="composer-controls">
                <div className="mode-group" role="radiogroup" aria-label="Retrieval mode">
                  {(["vector", "hybrid", "graph"] as RetrievalMode[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      role="radio"
                      aria-checked={mode === m}
                      className={`mode-btn ${mode === m ? "selected" : ""}`}
                      onClick={() => setMode(m)}
                      disabled={isRunning}
                    >
                      {m}
                    </button>
                  ))}
                </div>

                {entries.length > 0 && (
                  <div className="thread-status">
                    {priorCount > 0 && (
                      <span className="muted-note">
                        Follow-up disambiguation active ({priorCount}{" "}
                        {priorCount === 1 ? "prior turn" : "prior turns"})
                      </span>
                    )}
                    <button
                      type="button"
                      className="ghost-btn"
                      disabled={isRunning}
                      onClick={() => setEntries([])}
                    >
                      New thread
                    </button>
                  </div>
                )}
              </div>

              <div className="composer-input-row">
                <textarea
                  rows={2}
                  maxLength={MAX_QUESTION_CHARS}
                  aria-label="Ask a technical question about the Anthropic API documentation"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      void submitQuestion();
                    }
                  }}
                  placeholder="Ask a technical question about the Anthropic API documentation…"
                  disabled={isRunning}
                />
                {isRunning ? (
                  <button
                    type="button"
                    className="danger-btn"
                    onClick={() => abortRef.current?.abort()}
                  >
                    Stop
                  </button>
                ) : (
                  <button type="submit" className="primary-btn" disabled={!question.trim()}>
                    Ask
                  </button>
                )}
              </div>
              {question.length > 3000 && (
                <div className="muted-note char-counter">
                  {question.length} / {MAX_QUESTION_CHARS} characters
                </div>
              )}
            </form>
          </>
        )}
      </main>
    </div>
  );
}
