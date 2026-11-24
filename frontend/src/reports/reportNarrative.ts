import type { ExperimentSnapshot } from "../experiments/types";

const executionLabels = {
  frontend: "浏览器本地运行",
  backend: "后端运行",
  precomputed: "预计算结果回放",
} as const;

const inputLabels = {
  synthetic: "离线合成输入",
  upload: "用户本地上传",
  video: "本地视频采样",
  example: "内置示例",
  dataset: "数据集样本",
} as const;

const statusLabels = {
  running: "运行中",
  succeeded: "成功",
  failed: "失败",
  cancelled: "已取消",
} as const;

function formatValue(value: unknown): string {
  if (value === null) return "null";
  if (value === undefined) return "未提供";
  if (typeof value === "object") {
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  }
  return String(value);
}

/** 完全离线的事实模板，只重述快照，不推断算法质量或掌握程度。 */
export function buildOfflineNarrative(snapshot: ExperimentSnapshot, notes = ""): string {
  const parameters = Object.entries(snapshot.parameters);
  const metrics = Object.entries(snapshot.metrics);
  const sections = [
    `实验概述\n本次实验为“${snapshot.caseName}”（${snapshot.caseId}），算法为 ${snapshot.algorithm}，版本 ${snapshot.algorithmVersion}。运行编号为 ${snapshot.runId}，当前状态为${statusLabels[snapshot.status]}。`,
    `输入与方法\n输入来源：${inputLabels[snapshot.inputSource]}；执行来源：${executionLabels[snapshot.executionSource]}。${snapshot.seed === undefined ? "本次快照未记录随机种子。" : `可复现随机种子：${snapshot.seed}。`}\n参数：${parameters.length > 0 ? parameters.map(([key, value]) => `${key}=${formatValue(value)}`).join("；") : "未记录可调参数"}。`,
    `结果记录\n${metrics.length > 0 ? metrics.map(([key, value]) => `${key}：${formatValue(value)}`).join("\n") : "本次运行未返回指标。"}${snapshot.message ? `\n运行消息：${snapshot.message}` : ""}`,
    snapshot.groundTruth.available
      ? `真值与解释边界\n真值声明：${snapshot.groundTruth.label}。指标按快照原始名称记录，仍需结合输入与实验设置解释。`
      : `真值与解释边界\n${snapshot.groundTruth.label || "当前快照未声明可用真值"}。因此不据此生成或推断 EPE、准确率、深度真值误差等需要真值的指标。`,
  ];
  if (notes.trim()) sections.push(`我的实验结论\n${notes.trim()}`);
  return sections.join("\n\n");
}
