import { useState } from "react";
import type { SourceChunk, VerifiedCitation } from "../types";

interface Props {
  verifiedCitations: VerifiedCitation[];
  sources: SourceChunk[];
}

function isSafeHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

export function EvidenceInspector({ verifiedCitations, sources }: Props) {
  const [tab, setTab] = useState<"verified" | "pool">(
    verifiedCitations.length > 0 ? "verified" : "pool"
  );
  const [open, setOpen] = useState(true);

  if (!verifiedCitations.length && !sources.length) return null;

  return (
    <div className="evidence-panel">
      <div className="evidence-header">
        <div className="evidence-tabs" role="tablist" aria-label="Evidence views">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "verified"}
            className={`tab-btn ${tab === "verified" ? "selected" : ""}`}
            onClick={() => {
              setTab("verified");
              setOpen(true);
            }}
          >
            Verified Cited Spans ({verifiedCitations.length})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "pool"}
            className={`tab-btn ${tab === "pool" ? "selected" : ""}`}
            onClick={() => {
              setTab("pool");
              setOpen(true);
            }}
          >
            Retrieved Pool ({sources.length})
          </button>
        </div>
        <button
          type="button"
          className="ghost-btn"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? "Hide" : "Show"}
        </button>
      </div>

      {open && tab === "verified" && (
        <div className="evidence-list">
          {verifiedCitations.length === 0 ? (
            <p className="muted-note">No verified citations attached to this response.</p>
          ) : (
            verifiedCitations.map((cit, idx) => {
              const label = `${cit.title ?? "Documentation"}${
                cit.heading_path.length > 0 ? ` › ${cit.heading_path.join(" › ")}` : ""
              }`;
              return (
                <div key={`${cit.topic_id}-${cit.source_id}-${idx}`} className="evidence-card">
                  <div className="evidence-meta">
                    <span className="mono-badge accent">{cit.topic_id}</span>
                    <span className="mono-badge">{cit.source_id}</span>
                    {cit.span_start != null && cit.span_end != null && (
                      <span className="mono-badge">
                        chars [{cit.span_start}..{cit.span_end}]
                      </span>
                    )}
                    {cit.content_hash && (
                      <span className="mono-badge" title={`SHA1: ${cit.content_hash}`}>
                        sha1:{cit.content_hash.slice(0, 8)}
                      </span>
                    )}
                    {isSafeHttpUrl(cit.url) ? (
                      <a
                        href={cit.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="source-link"
                      >
                        {label} ↗
                      </a>
                    ) : (
                      <span className="source-link">{label}</span>
                    )}
                  </div>
                  <blockquote className="cited-quote">{cit.quote}</blockquote>
                </div>
              );
            })
          )}
        </div>
      )}

      {open && tab === "pool" && (
        <div className="evidence-list">
          {sources.map((src, idx) => {
            const label = `${src.title ?? "Source"}${
              src.heading_path.length > 0 ? ` › ${src.heading_path.join(" › ")}` : ""
            }`;
            return (
              <div key={`${src.url}-${src.chunk_index}-${idx}`} className="evidence-card compact">
                <div className="evidence-meta">
                  {src.citation_id && <span className="mono-badge">{src.citation_id}</span>}
                  <span className="mono-badge">chunk #{src.chunk_index}</span>
                  {src.retrieval_paths.map((p, pIdx) => (
                    <span key={pIdx} className="mono-badge subtle" title={p}>
                      {p.length > 36 ? "graph_edge" : p}
                    </span>
                  ))}
                  {isSafeHttpUrl(src.url) ? (
                    <a
                      href={src.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="source-link"
                    >
                      {label} ↗
                    </a>
                  ) : (
                    <span className="source-link">{label}</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
