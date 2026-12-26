export type RetrievalMode = "vector" | "hybrid" | "graph";

export interface ConversationTurn {
  role: "user" | "assistant";
  content: string;
}

export interface SourceChunk {
  url: string;
  title: string | null;
  heading_path: string[];
  chunk_index: number;
  corpus_id?: string | null;
  graph_id?: string | null;
  chunk_key?: string | null;
  content_hash?: string | null;
  retrieval_paths: string[];
  citation_id?: string | null;
}

export interface VerifiedCitation {
  topic_id: string;
  source_id: string;
  url: string;
  title: string | null;
  heading_path: string[];
  quote: string;
  chunk_key?: string | null;
  content_hash?: string | null;
  span_start?: number | null;
  span_end?: number | null;
}

export interface StageTiming {
  stage: string;
  elapsed_s: number;
  success: boolean;
}

export interface StageEvent {
  stage: string;
  phase: "started" | "completed";
  elapsed_s?: number;
  success?: boolean;
}

export interface QueryResponse {
  status: "completed" | "incomplete";
  answer: string | null;
  sources: SourceChunk[];
  trace_id: string | null;
  step_count: number;
  retrieval_mode: RetrievalMode;
  termination_reason?: string | null;
  bundle_id?: string | null;
  elapsed_s?: number | null;
  public_rate_usd?: number | null;
  neurons?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  answer_outcome?: "answered" | "abstained" | "incomplete" | null;
  answer_quality_version?: string | null;
  coverage_complete?: boolean | null;
  repair_used?: boolean;
  verified_citations: VerifiedCitation[];
  stages: StageTiming[];
}

export interface ReadyStatus {
  status: string;
  answer_quality_version?: string;
  prompt_version?: string;
  bundle_id?: string | null;
  corpus_id?: string | null;
  graph_id?: string | null;
  request_budget_usd?: number;
}

export interface ControllerBenchmark {
  version: string;
  label: string;
  date: string;
  mode: string;
  architecture: string;
  complete_coverage: number;
  total_cases: number;
  safe_partial_or_abstention: number;
  critical_defects: number;
  median_latency_s: number;
  mean_cost_usd: number;
  metrics: {
    faithfulness: number;
    answer_relevancy: number;
    context_precision: number;
    context_recall: number;
    factual_correctness: number | null;
    citation_span_alignment: number;
  };
}

export interface EmbeddingShootoutRow {
  model: string;
  dims: number;
  scoped_recall_at_30: number;
  raw_recall_at_30: number;
  eval19_hit_at_5: number;
  cpu_query_ms: number | null;
  selected: boolean;
}

export interface EngineeringWin {
  title: string;
  delta: string;
  detail: string;
}

export interface BenchmarkSummary {
  dataset: string;
  corpus: {
    bundle_id: string;
    corpus_id: string;
    chunks: number;
    embedding_model: string;
    reranker: string;
  };
  controllers: ControllerBenchmark[];
  graph_ablation: {
    conclusion: string;
    rows: Array<{
      method: string;
      page_hit_at_5: number;
      witness_at_5: number;
      witness_at_10: number;
    }>;
  };
  embedding_shootout?: {
    summary: string;
    rows: EmbeddingShootoutRow[];
  };
  engineering_wins?: EngineeringWin[];
}
