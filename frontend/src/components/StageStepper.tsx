import type { StageEvent, StageTiming } from "../types";

const PIPELINE_STEPS: Array<{ id: string; label: string; matchStages: string[] }> = [
  { id: "inventory", label: "1. Freeze Requirements", matchStages: ["request_inventory"] },
  {
    id: "retrieve",
    label: "2. Scoped Retrieval & Rerank",
    matchStages: [
      "query_plan",
      "embedding",
      "database_search",
      "graph_traversal",
      "reranking",
      "document_neighbors",
      "document_scoped_search",
    ],
  },
  { id: "compose", label: "3. Attributed Compose", matchStages: ["attributed_compose", "grounded_draft"] },
  { id: "verify", label: "4. Entailment & Scope Audit", matchStages: ["attributed_verification", "semantic_verification"] },
];

interface Props {
  isRunning: boolean;
  liveEvents: StageEvent[];
  finalStages?: StageTiming[];
  repairUsed?: boolean;
}

export function StageStepper({ isRunning, liveEvents, finalStages, repairUsed }: Props) {
  const latestPhase = new Map<string, "started" | "completed">();
  for (const ev of liveEvents) {
    latestPhase.set(ev.stage, ev.phase);
  }

  const completedTotals = new Map<string, number>();
  const failedStages = new Set<string>();
  const sourceList = finalStages?.length
    ? finalStages
    : liveEvents.filter((e) => e.phase === "completed" && typeof e.elapsed_s === "number");

  for (const item of sourceList) {
    completedTotals.set(item.stage, (completedTotals.get(item.stage) ?? 0) + (item.elapsed_s ?? 0));
    if (item.success === false) {
      failedStages.add(item.stage);
    }
  }

  return (
    <div className="stepper-bar" aria-label="Pipeline execution stages">
      {PIPELINE_STEPS.map((step) => {
        const isActive = isRunning && step.matchStages.some((s) => latestPhase.get(s) === "started");
        const totalSec = step.matchStages.reduce((acc, s) => acc + (completedTotals.get(s) ?? 0), 0);
        const isFailed = !isActive && step.matchStages.some((s) => failedStages.has(s));
        const isDone = totalSec > 0 && !isActive && !isFailed;

        return (
          <div
            key={step.id}
            className={`step-pill ${isActive ? "active" : ""} ${isFailed ? "failed" : ""} ${isDone ? "done" : ""}`}
          >
            <span className="step-dot" />
            <span className="step-label">{step.label}</span>
            {totalSec > 0 && <span className="step-time">{totalSec.toFixed(1)}s</span>}
          </div>
        );
      })}
      {repairUsed && (
        <div className="step-pill repair">
          <span className="step-label">Shared Repair Used</span>
        </div>
      )}
    </div>
  );
}
