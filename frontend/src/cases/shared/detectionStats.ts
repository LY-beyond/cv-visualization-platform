/**
 * 检测结果二次统计：总量 + 类别分组 + 尺寸分档 + TopN + 均值。
 *
 * 口径说明：
 * - 尺寸分档沿用 gradio-yolov8-det 的 bbox **像素面积**阈值 32² / 96²，不是 COCO 的 area 字段，
 *   也不是相对图像面积的比例；同尺寸图像之间可直接比较，跨分辨率比较需自行归一化。
 * - 只统计本次运行真实返回的框（`overlay.boxes`），不推断任何真值指标。
 */

export interface DetectionBoxInput {
  box?: number[] | null;
  label?: string | null;
  score?: number | null;
}

export interface DetectionGroup {
  label: string;
  count: number;
  share: number;
  meanScore: number | null;
  meanArea: number;
}

export interface DetectionSizeBucket {
  key: "small" | "medium" | "large";
  label: string;
  rule: string;
  count: number;
  share: number;
}

export interface DetectionTopItem {
  label: string;
  score: number | null;
  area: number;
}

export interface DetectionSummary {
  total: number;
  groups: DetectionGroup[];
  buckets: DetectionSizeBucket[];
  top: DetectionTopItem[];
  meanScore: number | null;
  medianScore: number | null;
  meanArea: number;
  sizeRule: string;
}

export const SIZE_THRESHOLDS = {
  small: 32 * 32,
  medium: 96 * 96,
} as const;

export const SIZE_RULE = "bbox 像素面积 < 32² = 小目标；32² ~ 96² = 中目标；≥ 96² = 大目标（沿用参考项目口径，非 COCO area）";

interface ParsedBox {
  label: string;
  score: number | null;
  area: number;
  width: number;
  height: number;
}

function parseBoxes(boxes: readonly DetectionBoxInput[]): ParsedBox[] {
  const parsed: ParsedBox[] = [];
  boxes.forEach((item) => {
    const box = item?.box;
    if (!Array.isArray(box) || box.length < 4) return;
    const [x1, y1, x2, y2] = box.slice(0, 4).map(Number);
    if (![x1, y1, x2, y2].every((value) => Number.isFinite(value))) return;
    const width = x2 - x1;
    const height = y2 - y1;
    const area = width * height;
    if (!(area > 0)) return;
    const score = typeof item.score === "number" && Number.isFinite(item.score) ? item.score : null;
    parsed.push({
      label: typeof item.label === "string" && item.label.trim() ? item.label : "未标注",
      score,
      area,
      width,
      height,
    });
  });
  return parsed;
}

function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function round(value: number, digits = 3): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function bucketOf(area: number): DetectionSizeBucket["key"] {
  if (area < SIZE_THRESHOLDS.small) return "small";
  if (area < SIZE_THRESHOLDS.medium) return "medium";
  return "large";
}

/** 以「总量 + 分组 + TopN + 均值」的形状汇总一组检测框。 */
export function summarizeDetections(
  boxes: readonly DetectionBoxInput[] | null | undefined,
  options: { topN?: number } = {},
): DetectionSummary {
  const parsed = parseBoxes(boxes ?? []);
  const total = parsed.length;
  const topN = Math.max(1, Math.min(10, options.topN ?? 3));

  const grouped = new Map<string, ParsedBox[]>();
  parsed.forEach((item) => {
    const list = grouped.get(item.label) ?? [];
    list.push(item);
    grouped.set(item.label, list);
  });

  const groups: DetectionGroup[] = [...grouped.entries()]
    .map(([label, items]) => {
      const scores = items.map((item) => item.score).filter((score): score is number => score !== null);
      return {
        label,
        count: items.length,
        share: total > 0 ? round(items.length / total, 4) : 0,
        meanScore: mean(scores) === null ? null : round(mean(scores) as number, 3),
        meanArea: round((mean(items.map((item) => item.area)) ?? 0), 1),
      };
    })
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  const bucketCounts: Record<DetectionSizeBucket["key"], number> = { small: 0, medium: 0, large: 0 };
  parsed.forEach((item) => {
    bucketCounts[bucketOf(item.area)] += 1;
  });
  const buckets: DetectionSizeBucket[] = [
    { key: "small", label: "小目标", rule: "< 32² px", count: bucketCounts.small, share: 0 },
    { key: "medium", label: "中目标", rule: "32² ~ 96² px", count: bucketCounts.medium, share: 0 },
    { key: "large", label: "大目标", rule: "≥ 96² px", count: bucketCounts.large, share: 0 },
  ].map((bucket) => ({
    ...bucket,
    share: total > 0 ? round(bucket.count / total, 4) : 0,
  })) as DetectionSizeBucket[];

  const scores = parsed.map((item) => item.score).filter((score): score is number => score !== null);
  const top: DetectionTopItem[] = [...parsed]
    .sort((a, b) => (b.score ?? -1) - (a.score ?? -1) || b.area - a.area)
    .slice(0, topN)
    .map((item) => ({
      label: item.label,
      score: item.score === null ? null : round(item.score, 3),
      area: round(item.area, 1),
    }));

  const meanScore = mean(scores);
  const medianScore = median(scores);

  return {
    total,
    groups,
    buckets,
    top,
    meanScore: meanScore === null ? null : round(meanScore, 3),
    medianScore: medianScore === null ? null : round(medianScore, 3),
    meanArea: round(mean(parsed.map((item) => item.area)) ?? 0, 1),
    sizeRule: SIZE_RULE,
  };
}

/** 从 `CaseOutput.overlay` 读取检测框，格式不符时返回 null。 */
export function detectionFromOverlay(overlay: unknown): DetectionSummary | null {
  if (!overlay || typeof overlay !== "object") return null;
  const boxes = (overlay as { boxes?: unknown }).boxes;
  if (!Array.isArray(boxes) || boxes.length === 0) return null;
  return summarizeDetections(boxes as DetectionBoxInput[]);
}

/** 单行摘要，供报告首页与卡片副标题复用。 */
export function detectionSummaryLine(summary: DetectionSummary): string {
  const top = summary.top[0];
  const topText = top ? `最高分 ${top.label} ${top.score ?? "—"}` : "无框";
  const meanText = summary.meanScore === null ? "—" : summary.meanScore.toFixed(3);
  return `共 ${summary.total} 个框 · ${summary.groups.length} 类 · 平均分 ${meanText} · ${topText}`;
}
