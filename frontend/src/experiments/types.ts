import type { CaseOutput } from "../api/types";

export type ExperimentStatus = "running" | "succeeded" | "failed" | "cancelled";
export type ExecutionSource = "frontend" | "backend" | "precomputed";
export type InputSource = "synthetic" | "upload" | "video" | "example" | "dataset";
export type ExperimentMetric = string | number | boolean | null;

export interface GroundTruthDeclaration {
  available: boolean;
  label: string;
}

export interface ExperimentSnapshot {
  caseId: string;
  caseName: string;
  runId: string;
  revision: number;
  sequence: number;
  algorithm: string;
  algorithmVersion: string;
  executionSource: ExecutionSource;
  inputSource: InputSource;
  parameters: Record<string, unknown>;
  metrics: Record<string, ExperimentMetric>;
  steps: Record<string, unknown>[];
  status: ExperimentStatus;
  groundTruth: GroundTruthDeclaration;
  seed?: number;
  startedAt: number;
  finishedAt?: number;
  publishedAt: number;
  message?: string;
  /** 仅保存在内存供当前报告使用，不写入学习进度。 */
  output?: CaseOutput;
}

export type ExperimentSnapshotInput = Omit<
  ExperimentSnapshot,
  "caseId" | "revision" | "sequence" | "publishedAt"
>;

export function compactParameters(parameters: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(parameters).map(([key, value]) => [
      key,
      typeof value === "string" && value.length > 512
        ? `[已省略 ${value.length} 个字符的大型文本]`
        : value,
    ]),
  );
}

let runCounter = 0;

export function createRunId(caseId: string): string {
  runCounter += 1;
  return `${caseId}:${Date.now()}:${runCounter}`;
}
