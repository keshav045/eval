import type { DecisionAction } from "../types/guardai";

export function DecisionBadge({ decision }: { decision: DecisionAction | string }) {
  return <span className={`badge badge-${decision}`}>{decision}</span>;
}
