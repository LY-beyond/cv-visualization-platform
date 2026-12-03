// @vitest-environment node

import { describe, expect, it } from "vitest";

import {
  SIZE_THRESHOLDS,
  detectionFromOverlay,
  detectionSummaryLine,
  summarizeDetections,
} from "./detectionStats";

const BOXES = [
  { box: [38, 48, 182, 192], score: 0.92, label: "circle" },
  { box: [45, 52, 180, 190], score: 0.58, label: "circle" },
  { box: [236, 56, 400, 210], score: 0.9, label: "rectangle" },
  { box: [316, 226, 388, 298], score: 0.79, label: "circle" },
  { box: [24, 252, 40, 268], score: 0.4, label: "background" },
];

describe("summarizeDetections", () => {
  it("统计总量、分组与占比", () => {
    const summary = summarizeDetections(BOXES);
    expect(summary.total).toBe(5);
    expect(summary.groups.map((item) => item.label)).toEqual(["circle", "background", "rectangle"]);
    expect(summary.groups[0].count).toBe(3);
    expect(summary.groups[0].share).toBeCloseTo(0.6, 4);
  });

  it("按 32² / 96² 像素面积分档", () => {
    const summary = summarizeDetections(BOXES);
    const small = summary.buckets.find((item) => item.key === "small");
    const medium = summary.buckets.find((item) => item.key === "medium");
    const large = summary.buckets.find((item) => item.key === "large");
    // 16×16 = 256 与 72×72 = 5184 → 小 / 中；其余两个大框面积 33124、14400 → 大
    expect(small?.count).toBe(1);
    expect(medium?.count).toBe(1);
    expect(large?.count).toBe(3);
    expect(small?.share).toBeCloseTo(0.2, 4);
  });

  it("分档边界按左闭右开处理", () => {
    const summary = summarizeDetections([
      { box: [0, 0, 32, 32], score: 0.5, label: "edge-small" },
      { box: [0, 0, 96, 96], score: 0.5, label: "edge-medium" },
    ]);
    expect(summary.buckets.find((item) => item.key === "small")?.count).toBe(0);
    expect(summary.buckets.find((item) => item.key === "medium")?.count).toBe(1);
    expect(summary.buckets.find((item) => item.key === "large")?.count).toBe(1);
    expect(SIZE_THRESHOLDS.small).toBe(1024);
    expect(SIZE_THRESHOLDS.medium).toBe(9216);
  });

  it("给出均值、中位数与 TopN", () => {
    const summary = summarizeDetections(BOXES, { topN: 2 });
    expect(summary.top).toHaveLength(2);
    expect(summary.top[0].label).toBe("circle");
    expect(summary.top[0].score).toBeCloseTo(0.92, 3);
    expect(summary.meanScore).toBeCloseTo(0.718, 3);
    expect(summary.medianScore).toBeCloseTo(0.79, 3);
    expect(summary.meanArea).toBeGreaterThan(0);
  });

  it("忽略非法框且允许空输入", () => {
    const summary = summarizeDetections([
      { box: [0, 0, 0, 10], score: 0.5, label: "zero-width" },
      { box: [1, 2, 3], score: 0.5, label: "too-short" },
      { box: [Number.NaN, 0, 10, 10], score: 0.5, label: "nan" },
    ]);
    expect(summary.total).toBe(0);
    expect(summary.groups).toEqual([]);
    expect(summary.meanScore).toBeNull();
    expect(summarizeDetections(null).total).toBe(0);
  });

  it("缺少得分时均值返回 null 而不是 0", () => {
    const summary = summarizeDetections([{ box: [0, 0, 10, 10] }]);
    expect(summary.meanScore).toBeNull();
    expect(summary.groups[0].label).toBe("未标注");
  });
});

describe("detectionFromOverlay", () => {
  it("读取 overlay.boxes", () => {
    const summary = detectionFromOverlay({ boxes: BOXES });
    expect(summary?.total).toBe(5);
  });

  it("格式不符时返回 null", () => {
    expect(detectionFromOverlay(null)).toBeNull();
    expect(detectionFromOverlay({ boxes: [] })).toBeNull();
    expect(detectionFromOverlay({ other: 1 })).toBeNull();
  });

  it("生成单行摘要", () => {
    const summary = summarizeDetections(BOXES);
    expect(detectionSummaryLine(summary)).toContain("共 5 个框");
    expect(detectionSummaryLine(summary)).toContain("3 类");
  });
});
