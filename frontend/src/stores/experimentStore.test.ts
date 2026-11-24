import { beforeEach, describe, expect, it } from "vitest";

import type { ExperimentSnapshotInput } from "../experiments/types";
import { useExperimentStore } from "./experimentStore";

function input(runId: string, startedAt: number, status: ExperimentSnapshotInput["status"] = "succeeded"): ExperimentSnapshotInput {
  return {
    caseName: "案例",
    runId,
    algorithm: "测试算法",
    algorithmVersion: "1",
    executionSource: "frontend",
    inputSource: "synthetic",
    parameters: {},
    metrics: { value: 1 },
    steps: [],
    status,
    groundTruth: { available: false, label: "无真值" },
    startedAt,
    finishedAt: status === "succeeded" ? startedAt + 1 : undefined,
  };
}

describe("experiment snapshot store", () => {
  beforeEach(() => useExperimentStore.getState().clear());

  it("拒绝开始时间更早的迟到运行", () => {
    const store = useExperimentStore.getState();
    store.publish("case", input("new", 200));
    store.publish("case", input("old", 100));
    expect(useExperimentStore.getState().snapshots.case.runId).toBe("new");
  });

  it("同一运行递增修订，失败结果也保留用于报告", () => {
    const store = useExperimentStore.getState();
    store.publish("case", input("run", 100, "running"));
    store.publish("case", input("run", 100, "failed"));
    const current = useExperimentStore.getState().snapshots.case;
    expect(current.revision).toBe(2);
    expect(current.status).toBe("failed");
  });
});
