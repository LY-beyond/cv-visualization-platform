/** 学习证据 v2：浏览、成功运行、任务通过与解释提交分别记录。 */

import { create } from "zustand";

import { learningLevels, type LearningLevel } from "../chapters/learningPath";
import {
  getLearningTask,
  getLevelTasks,
  taskEvidenceKey,
} from "../chapters/learningTasks";
import {
  evaluateExperiment,
  evaluateExplanation,
  evaluatePrediction,
} from "../experiments/taskEvaluators";
import type {
  ExperimentSnapshot,
  ExecutionSource,
  InputSource,
} from "../experiments/types";

export const PROGRESS_V1_KEY = "cvp:progress:v1";
export const PROGRESS_V2_KEY = "cvp:progress:v2";

export interface LegacyProgressState {
  visitedCases: string[];
  completedLevels: string[];
  visitedLabs: string[];
  visitedChapters: string[];
  lastCase?: { chapterId: string; caseId: string; at: number };
}

export interface SuccessfulRunEvidence {
  runId: string;
  caseId: string;
  finishedAt: number;
  executionSource: ExecutionSource;
  inputSource: InputSource;
}

export interface LearningTaskEvidence {
  levelId: string;
  taskId: string;
  kind: "prediction" | "experiment" | "explanation";
  status: "passed" | "submitted" | "failed";
  updatedAt: number;
  answer?: string;
  runId?: string;
  text?: string;
  message: string;
}

export interface ProgressState {
  version: 2;
  visitedCases: string[];
  /** 仅由 v2 任务/探索证据派生，绝不从 v1 completedLevels 继承。 */
  completedLevels: string[];
  legacyCompletedLevels: string[];
  visitedLabs: string[];
  visitedChapters: string[];
  successfulRuns: SuccessfulRunEvidence[];
  taskEvidence: Record<string, LearningTaskEvidence>;
  lastCase?: { chapterId: string; caseId: string; at: number };
}

interface ProgressActions {
  visitCase: (chapterId: string, caseId: string) => void;
  visitLab: (labId: string) => void;
  visitChapter: (chapterId: string) => void;
  recordRun: (snapshot: Pick<ExperimentSnapshot, "runId" | "caseId" | "finishedAt" | "executionSource" | "inputSource">) => void;
  recordPrediction: (levelId: string, taskId: string, answer: string) => void;
  recordExperiment: (levelId: string, taskId: string, snapshot: ExperimentSnapshot | undefined) => void;
  submitExplanation: (levelId: string, taskId: string, text: string) => void;
  reset: () => void;
}

function emptyState(): ProgressState {
  return {
    version: 2,
    visitedCases: [],
    completedLevels: [],
    legacyCompletedLevels: [],
    visitedLabs: [],
    visitedChapters: [],
    successfulRuns: [],
    taskEvidence: {},
  };
}

function stringArray(value: unknown): string[] {
  return Array.isArray(value) ? Array.from(new Set(value.map(String))) : [];
}

function sanitizeLastCase(value: unknown): ProgressState["lastCase"] {
  if (!value || typeof value !== "object") return undefined;
  const candidate = value as Partial<NonNullable<ProgressState["lastCase"]>>;
  if (!candidate.caseId) return undefined;
  return {
    chapterId: String(candidate.chapterId ?? ""),
    caseId: String(candidate.caseId),
    at: Number(candidate.at ?? Date.now()),
  };
}

function isTaskTerminal(evidence: LearningTaskEvidence | undefined): boolean {
  return evidence?.status === "passed" || evidence?.status === "submitted";
}

export function computeCompletedLevels(state: ProgressState): string[] {
  return learningLevels
    .filter((level) => {
      if (level.cases.length === 0) return false;
      const tasks = getLevelTasks(level.id);
      if (tasks) {
        return tasks.tasks.every((task) =>
          isTaskTerminal(state.taskEvidence[taskEvidenceKey(level.id, task.id)]),
        );
      }
      const caseIds = new Set(level.cases.map((item) => item.caseId));
      const allBrowsed = level.cases.every((item) => state.visitedCases.includes(item.caseId));
      const hasSuccessfulRun = state.successfulRuns.some((run) => caseIds.has(run.caseId));
      return allBrowsed && hasSuccessfulRun;
    })
    .map((level) => level.id);
}

function withDerived(state: ProgressState): ProgressState {
  return { ...state, completedLevels: computeCompletedLevels(state) };
}

function sanitizeTaskEvidence(value: unknown): Record<string, LearningTaskEvidence> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const result: Record<string, LearningTaskEvidence> = {};
  for (const [key, candidate] of Object.entries(value as Record<string, Partial<LearningTaskEvidence>>)) {
    if (!candidate || typeof candidate !== "object") continue;
    if (!["passed", "submitted", "failed"].includes(candidate.status ?? "")) continue;
    const task = getLearningTask(String(candidate.levelId), String(candidate.taskId));
    if (!task) continue;
    result[key] = {
      levelId: taskEvidenceKey(String(candidate.levelId), String(candidate.taskId)).split(":")[0],
      taskId: String(candidate.taskId),
      kind: task.kind,
      status: candidate.status as LearningTaskEvidence["status"],
      updatedAt: Number(candidate.updatedAt ?? 0),
      answer: candidate.answer == null ? undefined : String(candidate.answer),
      runId: candidate.runId == null ? undefined : String(candidate.runId),
      text: candidate.text == null ? undefined : String(candidate.text),
      message: String(candidate.message ?? ""),
    };
  }
  return result;
}

function sanitizeRuns(value: unknown): SuccessfulRunEvidence[] {
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  const runs: SuccessfulRunEvidence[] = [];
  for (const candidate of value) {
    if (!candidate || typeof candidate !== "object") continue;
    const run = candidate as Partial<SuccessfulRunEvidence>;
    if (!run.runId || !run.caseId || seen.has(String(run.runId))) continue;
    seen.add(String(run.runId));
    runs.push({
      runId: String(run.runId),
      caseId: String(run.caseId),
      finishedAt: Number(run.finishedAt ?? 0),
      executionSource: ["frontend", "backend", "precomputed"].includes(run.executionSource ?? "")
        ? (run.executionSource as ExecutionSource)
        : "frontend",
      inputSource: ["synthetic", "upload", "video", "example", "dataset"].includes(run.inputSource ?? "")
        ? (run.inputSource as InputSource)
        : "example",
    });
  }
  return runs.slice(-200);
}

export function migrateV1Progress(legacy: Partial<LegacyProgressState> | null): ProgressState {
  if (!legacy) return emptyState();
  return withDerived({
    ...emptyState(),
    visitedCases: stringArray(legacy.visitedCases),
    legacyCompletedLevels: stringArray(legacy.completedLevels),
    visitedLabs: stringArray(legacy.visitedLabs),
    visitedChapters: stringArray(legacy.visitedChapters),
    lastCase: sanitizeLastCase(legacy.lastCase),
  });
}

function parseObject(raw: string | null): Record<string, unknown> | null {
  if (!raw) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

/** 有效 v2 优先，保证迁移幂等；损坏数据只回退到内存，不改写 v1。 */
export function migrateStoredProgress(v1Raw: string | null, v2Raw: string | null): ProgressState {
  const v2 = parseObject(v2Raw);
  if (v2?.version === 2) {
    return withDerived({
      ...emptyState(),
      visitedCases: stringArray(v2.visitedCases),
      legacyCompletedLevels: stringArray(v2.legacyCompletedLevels),
      visitedLabs: stringArray(v2.visitedLabs),
      visitedChapters: stringArray(v2.visitedChapters),
      successfulRuns: sanitizeRuns(v2.successfulRuns),
      taskEvidence: sanitizeTaskEvidence(v2.taskEvidence),
      lastCase: sanitizeLastCase(v2.lastCase),
    });
  }
  return migrateV1Progress(parseObject(v1Raw) as Partial<LegacyProgressState> | null);
}

function loadState(): ProgressState {
  if (typeof window === "undefined") return emptyState();
  try {
    return migrateStoredProgress(
      window.localStorage.getItem(PROGRESS_V1_KEY),
      window.localStorage.getItem(PROGRESS_V2_KEY),
    );
  } catch {
    return emptyState();
  }
}

function saveState(state: ProgressState): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(PROGRESS_V2_KEY, JSON.stringify(state));
  } catch {
    // 隐私模式或存储已满时仅保留内存状态，v1 始终不变。
  }
}

function updateTaskEvidence(
  previous: ProgressState,
  evidence: LearningTaskEvidence,
): ProgressState {
  return withDerived({
    ...previous,
    taskEvidence: {
      ...previous.taskEvidence,
      [taskEvidenceKey(evidence.levelId, evidence.taskId)]: evidence,
    },
  });
}

export const useProgressStore = create<ProgressState & ProgressActions>((set, get) => ({
  ...loadState(),
  visitCase: (chapterId, caseId) => {
    const previous = get();
    const next = withDerived({
      ...previous,
      visitedCases: previous.visitedCases.includes(caseId)
        ? previous.visitedCases
        : [...previous.visitedCases, caseId],
      lastCase: { chapterId, caseId, at: Date.now() },
    });
    saveState(next);
    set(next);
  },
  visitLab: (labId) => {
    const previous = get();
    if (previous.visitedLabs.includes(labId)) return;
    const next = { ...previous, visitedLabs: [...previous.visitedLabs, labId] };
    saveState(next);
    set(next);
  },
  visitChapter: (chapterId) => {
    const previous = get();
    if (previous.visitedChapters.includes(chapterId)) return;
    const next = { ...previous, visitedChapters: [...previous.visitedChapters, chapterId] };
    saveState(next);
    set(next);
  },
  recordRun: (snapshot) => {
    const previous = get();
    if (previous.successfulRuns.some((run) => run.runId === snapshot.runId)) return;
    const next = withDerived({
      ...previous,
      successfulRuns: [
        ...previous.successfulRuns,
        {
          runId: snapshot.runId,
          caseId: snapshot.caseId,
          finishedAt: snapshot.finishedAt ?? Date.now(),
          executionSource: snapshot.executionSource,
          inputSource: snapshot.inputSource,
        },
      ].slice(-200),
    });
    saveState(next);
    set(next);
  },
  recordPrediction: (levelId, taskId, answer) => {
    const task = getLearningTask(levelId, taskId);
    if (!task || task.kind !== "prediction") return;
    const result = evaluatePrediction(task, answer);
    const next = updateTaskEvidence(get(), {
      levelId,
      taskId,
      kind: task.kind,
      status: result.passed ? "passed" : "failed",
      updatedAt: Date.now(),
      answer,
      message: result.message,
    });
    saveState(next);
    set(next);
  },
  recordExperiment: (levelId, taskId, snapshot) => {
    const task = getLearningTask(levelId, taskId);
    if (!task || task.kind !== "experiment") return;
    const previous = get();
    const prediction = previous.taskEvidence[taskEvidenceKey(levelId, task.predictionTaskId)];
    const result = evaluateExperiment(
      task,
      snapshot,
      prediction?.status === "passed" ? prediction.updatedAt : undefined,
    );
    const next = updateTaskEvidence(previous, {
      levelId,
      taskId,
      kind: task.kind,
      status: result.passed ? "passed" : "failed",
      updatedAt: Date.now(),
      runId: snapshot?.runId,
      message: result.message,
    });
    saveState(next);
    set(next);
  },
  submitExplanation: (levelId, taskId, text) => {
    const task = getLearningTask(levelId, taskId);
    if (!task || task.kind !== "explanation") return;
    const previous = get();
    const experiment = previous.taskEvidence[taskEvidenceKey(levelId, task.experimentTaskId)];
    const result =
      experiment?.status === "passed"
        ? evaluateExplanation(task, text)
        : { passed: false, message: "请先完成本关卡的预测与实验任务。" };
    const next = updateTaskEvidence(previous, {
      levelId,
      taskId,
      kind: task.kind,
      status: result.passed ? "submitted" : "failed",
      updatedAt: Date.now(),
      text: text.trim(),
      message: result.message,
    });
    saveState(next);
    set(next);
  },
  reset: () => {
    const next = emptyState();
    saveState(next);
    set(next);
  },
}));

export interface LevelProgress {
  browsed: number;
  totalCases: number;
  browsePercent: number;
  successfulRuns: number;
  terminalTasks: number;
  totalTasks: number;
  taskComplete: boolean;
  explorationComplete: boolean;
  complete: boolean;
}

export function deriveLevelProgress(level: LearningLevel, state: ProgressState): LevelProgress {
  const caseIds = new Set(level.cases.map((item) => item.caseId));
  const browsed = level.cases.filter((item) => state.visitedCases.includes(item.caseId)).length;
  const successfulRuns = state.successfulRuns.filter((run) => caseIds.has(run.caseId)).length;
  const tasks = getLevelTasks(level.id)?.tasks ?? [];
  const terminalTasks = tasks.filter((task) =>
    isTaskTerminal(state.taskEvidence[taskEvidenceKey(level.id, task.id)]),
  ).length;
  const taskComplete = tasks.length > 0 && terminalTasks === tasks.length;
  const explorationComplete = level.cases.length > 0 && browsed === level.cases.length && successfulRuns > 0;
  return {
    browsed,
    totalCases: level.cases.length,
    browsePercent: progressPercent(browsed, level.cases.length),
    successfulRuns,
    terminalTasks,
    totalTasks: tasks.length,
    taskComplete,
    explorationComplete,
    complete: tasks.length > 0 ? taskComplete : explorationComplete,
  };
}

export function progressPercent(visited: number, total: number): number {
  if (total <= 0) return 0;
  return Math.round((Math.min(visited, total) / total) * 100);
}
