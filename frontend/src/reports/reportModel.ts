import type { ExperimentMetric, ExperimentSnapshot } from "../experiments/types";
import { detectionFromOverlay, type DetectionSummary } from "../cases/shared/detectionStats";
import { buildOfflineNarrative } from "./reportNarrative";

export const REPORT_SCHEMA_VERSION = "cvp.experiment-report.v1" as const;

export interface ReportNarrative {
  text: string;
  source: "offline" | "llm";
  model?: string;
}

export interface ReportImage {
  title: string;
  caption?: string;
  src?: string;
  note?: string;
}

export interface ReportChartTable {
  title: string;
  columns: string[];
  rows: ExperimentMetric[][];
}

export interface ReportChart {
  title: string;
  tables: ReportChartTable[];
  option: unknown;
}

export interface ReportStep {
  title: string;
  description?: string;
  formula?: string;
  latex?: string;
}

export interface ExperimentReport {
  schemaVersion: typeof REPORT_SCHEMA_VERSION;
  title: string;
  generatedAt: string;
  chapterTitle: string;
  case: {
    id: string;
    name: string;
    algorithm: string;
    algorithmVersion: string;
  };
  run: {
    id: string;
    revision: number;
    status: ExperimentSnapshot["status"];
    executionSource: ExperimentSnapshot["executionSource"];
    inputSource: ExperimentSnapshot["inputSource"];
    startedAt: number;
    finishedAt?: number;
    seed?: number;
    message?: string;
  };
  groundTruth: ExperimentSnapshot["groundTruth"];
  parameters: Record<string, unknown>;
  metrics: { name: string; value: ExperimentMetric }[];
  /** 检测类案例的二次统计（总量 + 分组 + 尺寸分档 + TopN + 均值），无检测框时为 null。 */
  detection: DetectionSummary | null;
  steps: ReportStep[];
  charts: ReportChart[];
  images: ReportImage[];
  imagePolicy: "metadata-only" | "embedded";
  notes: string;
  narrative: ReportNarrative;
}

interface CreateReportOptions {
  includeImages?: boolean;
  notes?: string;
  chapterTitle?: string;
  generatedAt?: string;
}

function text(value: unknown, fallback = ""): string {
  return typeof value === "string" && value.trim() ? value : fallback;
}

function metric(value: unknown): ExperimentMetric {
  if (value === null || ["string", "number", "boolean"].includes(typeof value)) {
    return value as ExperimentMetric;
  }
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

/** 去掉函数、循环引用和意外的大型图像文本，保证结构化报告可 JSON 序列化。 */
export function toSerializable(value: unknown): unknown {
  const seen = new WeakSet<object>();
  const serialized = JSON.stringify(value, (_key, item: unknown) => {
    if (typeof item === "function") return "[函数]";
    if (typeof item === "bigint") return String(item);
    if (typeof item === "string" && (item.length > 100_000 || item.startsWith("data:image/"))) {
      return `[已省略 ${item.length} 个字符的大型文本]`;
    }
    if (typeof item === "object" && item !== null) {
      if (seen.has(item)) return "[循环引用]";
      seen.add(item);
    }
    return item;
  });
  return serialized === undefined ? null : JSON.parse(serialized) as unknown;
}

/** 从 ECharts option 提取数据表；实验报告与学习助手数据摘要共用。 */
export function chartTables(option: Record<string, unknown>): ReportChartTable[] {
  const series = Array.isArray(option.series) ? option.series as Record<string, unknown>[] : [];
  const xAxis = Array.isArray(option.xAxis) ? option.xAxis[0] : option.xAxis;
  const categories = xAxis && typeof xAxis === "object" && Array.isArray((xAxis as Record<string, unknown>).data)
    ? (xAxis as Record<string, unknown>).data as unknown[]
    : [];
  const usable = series.filter((item) => Array.isArray(item.data));
  if (usable.length === 0) return [];

  const pieLike = usable.every((item) => (item.data as unknown[]).every((entry) => entry && typeof entry === "object" && !Array.isArray(entry) && "name" in entry));
  if (pieLike) {
    return usable.map((item, seriesIndex) => ({
      title: text(item.name, `系列 ${seriesIndex + 1}`),
      columns: ["名称", "值"],
      rows: (item.data as Record<string, unknown>[]).map((entry) => [metric(entry.name), metric(entry.value)]),
    }));
  }

  const rowCount = Math.max(categories.length, ...usable.map((item) => (item.data as unknown[]).length));
  const rows = Array.from({ length: rowCount }, (_, index) => [
    metric(categories[index] ?? index + 1),
    ...usable.map((item) => {
      const entry = (item.data as unknown[])[index];
      if (entry && typeof entry === "object" && !Array.isArray(entry) && "value" in entry) {
        return metric((entry as Record<string, unknown>).value);
      }
      return metric(entry ?? null);
    }),
  ]);
  return [{
    title: "图表数据",
    columns: ["类别", ...usable.map((item, index) => text(item.name, `系列 ${index + 1}`))],
    rows,
  }];
}

export function createExperimentReport(snapshot: ExperimentSnapshot, options: CreateReportOptions = {}): ExperimentReport {
  const output = snapshot.output;
  const includeImages = options.includeImages ?? false;
  const sourceSteps = snapshot.steps.length > 0 ? snapshot.steps : output?.steps ?? [];
  const images = (output?.images ?? []).map((item, index) => {
    const src = typeof item.src === "string" ? item.src : undefined;
    return {
      title: text(item.title, `结果图像 ${index + 1}`),
      caption: typeof item.caption === "string" ? item.caption : undefined,
      src: includeImages ? src : undefined,
      note: includeImages ? undefined : "默认仅导出图像元数据；勾选嵌入图像后才包含图像内容。",
    };
  });
  const charts = (output?.charts ?? []).map((item, index) => {
    const option = item.option && typeof item.option === "object" ? item.option as Record<string, unknown> : {};
    return {
      title: text(item.title, `结果图表 ${index + 1}`),
      tables: chartTables(option),
      option: toSerializable(option),
    };
  });
  const notes = options.notes ?? "";

  return {
    schemaVersion: REPORT_SCHEMA_VERSION,
    title: `${snapshot.caseName} · 实验报告`,
    generatedAt: options.generatedAt ?? new Date().toISOString(),
    chapterTitle: options.chapterTitle ?? "",
    case: {
      id: snapshot.caseId,
      name: snapshot.caseName,
      algorithm: snapshot.algorithm,
      algorithmVersion: snapshot.algorithmVersion,
    },
    run: {
      id: snapshot.runId,
      revision: snapshot.revision,
      status: snapshot.status,
      executionSource: snapshot.executionSource,
      inputSource: snapshot.inputSource,
      startedAt: snapshot.startedAt,
      finishedAt: snapshot.finishedAt,
      seed: snapshot.seed,
      message: snapshot.message,
    },
    groundTruth: { ...snapshot.groundTruth },
    parameters: toSerializable(snapshot.parameters) as Record<string, unknown>,
    metrics: Object.entries(snapshot.metrics).map(([name, value]) => ({ name, value })),
    detection: detectionFromOverlay(output?.overlay),
    steps: sourceSteps.map((step, index) => ({
      title: text(step.title, `步骤 ${index + 1}`),
      description: typeof step.description === "string" ? step.description : undefined,
      formula: typeof step.formula === "string" ? step.formula : undefined,
      latex: typeof step.latex === "string" ? step.latex : undefined,
    })),
    charts,
    images,
    imagePolicy: includeImages ? "embedded" : "metadata-only",
    notes,
    narrative: { text: buildOfflineNarrative(snapshot, notes), source: "offline" },
  };
}
