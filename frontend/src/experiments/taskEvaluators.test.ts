import { describe, expect, it } from "vitest";

import { getLevelTasks } from "../chapters/learningTasks";
import { evaluateExperiment, evaluateExplanation, evaluatePrediction } from "./taskEvaluators";
import type { ExperimentSnapshot } from "./types";

const taskSet = getLevelTasks("base-4")!;
const [prediction, experiment, explanation] = taskSet.tasks;

function snapshot(patch: Partial<ExperimentSnapshot> = {}): ExperimentSnapshot {
  return {
    caseId: "ransac_filter",
    caseName: "RANSAC",
    runId: "run-2",
    revision: 1,
    sequence: 2,
    algorithm: "Harris + RANSAC",
    algorithmVersion: "1",
    executionSource: "frontend",
    inputSource: "synthetic",
    parameters: {},
    metrics: { inlierCount: 8 },
    steps: [],
    status: "succeeded",
    groundTruth: { available: true, label: "合成场景真值" },
    startedAt: 200,
    finishedAt: 210,
    publishedAt: 210,
    ...patch,
  };
}

describe("generic learning task evaluators", () => {
  it("预测必须先记录且正确", () => {
    expect(evaluatePrediction(prediction, "robust-model").passed).toBe(true);
    expect(evaluatePrediction(prediction, "blend").passed).toBe(false);
    expect(evaluateExperiment(experiment, snapshot(), undefined).passed).toBe(false);
  });

  it("预测之前的旧运行不能通过任务", () => {
    expect(evaluateExperiment(experiment, snapshot({ startedAt: 99 }), 100).passed).toBe(false);
    expect(evaluateExperiment(experiment, snapshot(), 100).passed).toBe(true);
  });

  it("失败、取消、运行中与指标不足均不能通过", () => {
    for (const status of ["failed", "cancelled", "running"] as const) {
      expect(evaluateExperiment(experiment, snapshot({ status }), 100).passed).toBe(false);
    }
    expect(evaluateExperiment(experiment, snapshot({ metrics: { inlierCount: 3 } }), 100).passed).toBe(false);
  });

  it("解释只提交文本，不生成掌握度评分", () => {
    expect(evaluateExplanation(explanation, "太短").passed).toBe(false);
    const result = evaluateExplanation(explanation, "外点会导致单应估计偏移，而光照差异和融合权重会形成可见接缝。");
    expect(result.passed).toBe(true);
    expect(result.message).toContain("不代表 AI");
  });
});
