import type { ExplanationTask, ExperimentTask, PredictionTask } from "../chapters/learningTasks";
import type { ExperimentSnapshot } from "./types";

export interface EvaluationResult {
  passed: boolean;
  message: string;
}

export function evaluatePrediction(task: PredictionTask, answer: string): EvaluationResult {
  if (answer === task.correctOptionId) {
    return { passed: true, message: `预测正确。${task.explanation}` };
  }
  return { passed: false, message: "这次预测不符合预期，可以重新选择后再运行实验验证。" };
}

export function evaluateExperiment(
  task: ExperimentTask,
  snapshot: ExperimentSnapshot | undefined,
  predictionAt: number | undefined,
): EvaluationResult {
  if (!predictionAt) return { passed: false, message: "请先记录并通过预测，再开始新的实验运行。" };
  if (!snapshot) return { passed: false, message: "当前案例还没有实验快照。" };
  if (snapshot.caseId !== task.caseId) {
    return { passed: false, message: `请进入 ${task.caseId} 案例完成本任务。` };
  }
  if (snapshot.status !== "succeeded") {
    return { passed: false, message: "只有成功运行可以完成实验任务；失败、取消或运行中的结果不计入。" };
  }
  if (snapshot.startedAt < predictionAt) {
    return { passed: false, message: "该结果产生于预测之前。请调整参数或重新运行，生成预测之后的新结果。" };
  }
  const value = snapshot.metrics[task.metric];
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return { passed: false, message: `本次快照没有有效的“${task.metricLabel}”数值。` };
  }
  const passed =
    task.comparison === "atLeast"
      ? value >= task.threshold
      : task.comparison === "atMost"
        ? value <= task.threshold
        : value >= task.threshold && value <= (task.upperThreshold ?? task.threshold);
  return {
    passed,
    message: passed
      ? `实验条件已满足：${task.metricLabel} = ${value}。`
      : `当前${task.metricLabel}为 ${value}，尚未满足任务条件，请调整参数后重试。`,
  };
}

export function evaluateExplanation(task: ExplanationTask, text: string): EvaluationResult {
  const trimmed = text.trim();
  if (trimmed.length < task.minLength) {
    return { passed: false, message: `请至少填写 ${task.minLength} 个字符，再提交你的解释。` };
  }
  return { passed: true, message: "解释已提交并保存在本地；这表示完成表达，不代表 AI 已认证掌握。" };
}
