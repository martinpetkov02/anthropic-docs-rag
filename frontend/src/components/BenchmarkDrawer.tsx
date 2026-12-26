import type { BenchmarkSummary } from "../types";

interface Props {
  data: BenchmarkSummary | null;
  error: string | null;
  needsAuth?: boolean;
  activeVersion?: string;
}

function pct(val: number | null | undefined): string {
  if (val == null) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

export function BenchmarkDrawer({ data, error, needsAuth, activeVersion }: Props) {
  if (error) {
    return (
      <div className="error-banner" role="alert">
        {error}
      </div>
    );
  }
  if (needsAuth && !data) {
    return (
      <div className="muted-note">
        Authentication required. Enter your <code>RAG_API_TOKEN</code> above to load evaluation receipts.
      </div>
    );
  }
  if (!data) {
    return <div className="muted-note">Loading verified evaluation receipts…</div>;
  }

  return (
    <section className="benchmark-view">
      <div className="bench-card">
        <div className="bench-card-header">
          <h2>End-to-End Controller Progression</h2>
          <span className="mono-badge">{data.dataset}</span>
        </div>
        <p className="bench-subtitle">
          Sealed corpus <code>{data.corpus.corpus_id.slice(0, 8)}…</code> ({data.corpus.chunks.toLocaleString()} chunks) ·{" "}
          {data.corpus.embedding_model} · {data.corpus.reranker}
        </p>

        <div className="table-wrap">
          <table className="bench-table">
            <thead>
              <tr>
                <th>Controller</th>
                <th>Coverage</th>
                <th>Defects</th>
                <th>Faithfulness</th>
                <th>Relevancy</th>
                <th>Factual</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>Span Align</th>
                <th>Latency</th>
                <th>Cost</th>
              </tr>
            </thead>
            <tbody>
              {data.controllers.map((c, idx) => {
                const isActive = activeVersion ? c.version === activeVersion : idx === 0;
                const covPct = c.total_cases > 0 ? ((c.complete_coverage / c.total_cases) * 100).toFixed(1) : "0.0";
                return (
                  <tr key={c.version} className={isActive ? "highlight-row" : ""}>
                    <td>
                      <div className="controller-name">{c.label}</div>
                      <div className="controller-ver">
                        {c.version} · {c.date}
                      </div>
                    </td>
                    <td>
                      <strong>
                        {c.complete_coverage}/{c.total_cases}
                      </strong>{" "}
                      ({covPct}%)
                    </td>
                    <td>
                      <span className="mono-badge ok">{c.critical_defects}</span>
                    </td>
                    <td>{pct(c.metrics.faithfulness)}</td>
                    <td>
                      <strong>{pct(c.metrics.answer_relevancy)}</strong>
                    </td>
                    <td>{pct(c.metrics.factual_correctness)}</td>
                    <td>{pct(c.metrics.context_precision)}</td>
                    <td>{pct(c.metrics.context_recall)}</td>
                    <td>{pct(c.metrics.citation_span_alignment)}</td>
                    <td>{c.median_latency_s.toFixed(1)}s</td>
                    <td>${c.mean_cost_usd.toFixed(3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {data.engineering_wins && data.engineering_wins.length > 0 && (
        <div className="bench-card">
          <div className="bench-card-header">
            <h2>Key Evaluation Wins &amp; Architectural Decisions</h2>
            <span className="mono-badge">Receipt-Verified Progression</span>
          </div>
          <p className="bench-subtitle">
            Every optimization below was gated on frozen benchmarks before shipping (full log in{" "}
            <code>docs/engineering-progression.md</code>).
          </p>
          <div className="wins-grid">
            {data.engineering_wins.map((w) => (
              <div key={w.title} className="win-item">
                <div className="win-header">
                  <span className="win-title">{w.title}</span>
                  <span className="mono-badge ok">{w.delta}</span>
                </div>
                <p className="win-detail">{w.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {data.embedding_shootout && data.embedding_shootout.rows.length > 0 && (
        <div className="bench-card">
          <div className="bench-card-header">
            <h2>7-Model Open-Weight Embedding Shootout</h2>
            <span className="mono-badge">91 Gold Chunks · Dense Recall@30</span>
          </div>
          <p className="bench-subtitle">{data.embedding_shootout.summary}</p>

          <div className="table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Dims</th>
                  <th>Scoped Recall@30</th>
                  <th>Raw Recall@30</th>
                  <th>eval19 Hit@5</th>
                  <th>CPU Query</th>
                </tr>
              </thead>
              <tbody>
                {data.embedding_shootout.rows.map((r) => (
                  <tr key={`${r.model}-${r.dims}`} className={r.selected ? "highlight-row" : ""}>
                    <td>
                      <span className={r.selected ? "controller-name" : ""}>{r.model}</span>
                      {r.selected && (
                        <>
                          {" "}
                          <span className="mono-badge accent">Selected</span>
                        </>
                      )}
                    </td>
                    <td>{r.dims}d</td>
                    <td>
                      <strong>{pct(r.scoped_recall_at_30)}</strong>
                    </td>
                    <td>{pct(r.raw_recall_at_30)}</td>
                    <td>{pct(r.eval19_hit_at_5)}</td>
                    <td>{r.cpu_query_ms != null ? `${r.cpu_query_ms.toFixed(1)} ms` : "Network API"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="bench-card">
        <div className="bench-card-header">
          <h2>Controlled GraphRAG Retrieval Ablation</h2>
          <span className="mono-badge">Matched Budget + Null Control</span>
        </div>
        <p className="bench-subtitle">{data.graph_ablation.conclusion}</p>

        <div className="table-wrap">
          <table className="bench-table">
            <thead>
              <tr>
                <th>Retrieval Strategy</th>
                <th>Page Hit@5 (19 broad queries)</th>
                <th>Required Witness@5 (8 relation queries)</th>
                <th>Required Witness@10</th>
              </tr>
            </thead>
            <tbody>
              {data.graph_ablation.rows.map((r) => (
                <tr key={r.method}>
                  <td>{r.method}</td>
                  <td>{pct(r.page_hit_at_5)}</td>
                  <td>{pct(r.witness_at_5)}</td>
                  <td>{pct(r.witness_at_10)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
