import type {
  BenchmarkSummary,
  ConversationTurn,
  QueryResponse,
  ReadyStatus,
  RetrievalMode,
  StageEvent,
} from "./types";

const TOKEN_STORAGE_KEY = "rag_api_token";

export function getSavedToken(): string {
  try {
    return sessionStorage.getItem(TOKEN_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function saveToken(token: string): void {
  try {
    const trimmed = token.trim();
    if (trimmed) {
      sessionStorage.setItem(TOKEN_STORAGE_KEY, trimmed);
    } else {
      sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // storage unavailable in restricted browsing context
  }
}

export class ApiAuthError extends Error {
  constructor() {
    super("Authentication required (401). Enter your RAG_API_TOKEN.");
    this.name = "ApiAuthError";
  }
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...extra };
  const token = getSavedToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

export async function fetchReady(): Promise<ReadyStatus> {
  const res = await fetch("/api/ready", { headers: authHeaders() });
  if (res.status === 401) throw new ApiAuthError();
  if (!res.ok) {
    throw new Error(`Readiness check failed (${res.status})`);
  }
  return res.json();
}

export async function fetchBenchmarkSummary(): Promise<BenchmarkSummary> {
  const res = await fetch("/api/benchmark-summary", { headers: authHeaders() });
  if (res.status === 401) throw new ApiAuthError();
  if (!res.ok) throw new Error(`Failed to load benchmark summary (${res.status})`);
  return res.json();
}

/**
 * Browser EventSource only supports GET without custom headers or JSON bodies.
 * Streaming POST SSE over fetch() supports JSON payloads, Bearer auth, and AbortSignal cancellation.
 */
export async function streamQuery(params: {
  question: string;
  retrievalMode: RetrievalMode;
  conversation: ConversationTurn[];
  signal: AbortSignal;
  onStage: (ev: StageEvent) => void;
}): Promise<QueryResponse> {
  const res = await fetch("/api/query/stream", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      question: params.question,
      retrieval_mode: params.retrievalMode,
      conversation: params.conversation,
    }),
    signal: params.signal,
  });

  if (res.status === 401) throw new ApiAuthError();
  if (!res.ok) {
    let code = `http_${res.status}`;
    let message: string | null = null;
    try {
      const body = await res.json();
      if (body?.code) code = body.code;
      if (typeof body?.message === "string" && body.message.trim()) {
        message = body.message.trim();
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(message ? `${message} (${code})` : `Request rejected (${code})`);
  }

  if (!res.body) {
    throw new Error("Streaming response body unavailable");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResponse: QueryResponse | null = null;

  const processFrame = (frame: string) => {
    let eventType = "message";
    const dataLines: string[] = [];
    for (const line of frame.split("\n")) {
      if (line.startsWith("event:")) {
        eventType = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const rest = line.slice(5);
        dataLines.push(rest.startsWith(" ") ? rest.slice(1) : rest);
      }
    }
    if (!dataLines.length) return;
    let payload: unknown;
    try {
      payload = JSON.parse(dataLines.join("\n"));
    } catch {
      throw new Error("Malformed streaming payload received from server");
    }

    if (eventType === "stage") {
      params.onStage(payload as StageEvent);
    } else if (eventType === "done") {
      finalResponse = payload as QueryResponse;
    } else if (eventType === "error") {
      const errCode = (payload as { code?: string })?.code ?? "unknown_error";
      throw new Error(`Query stopped: ${errCode}`);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode().replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      } else {
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      }

      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        boundary = buffer.indexOf("\n\n");
        if (frame.trim()) {
          processFrame(frame);
        }
      }

      if (done) {
        if (buffer.trim()) {
          processFrame(buffer);
        }
        break;
      }
    }
  } finally {
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }

  if (!finalResponse) {
    throw new Error("Stream ended before completion payload arrived");
  }
  return finalResponse;
}
