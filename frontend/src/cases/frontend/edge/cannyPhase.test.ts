import { describe, expect, it } from "vitest";

import { clamp01, easeInOut, mixRgb, revealCount, stageProgress } from "./cannyPhase";

describe("stageProgress", () => {
  it("前 hold 比例线性播放，之后停在终态", () => {
    expect(stageProgress(0)).toBe(0);
    expect(stageProgress(0.41)).toBeCloseTo(0.5, 5);
    expect(stageProgress(0.82)).toBe(1);
    expect(stageProgress(0.95)).toBe(1);
  });

  it("相位 1 视为终态，负数相位按循环处理", () => {
    expect(stageProgress(1)).toBe(1);
    expect(stageProgress(2)).toBe(1);
    expect(stageProgress(-0.1)).toBe(1);
    expect(stageProgress(-0.41)).toBeCloseTo(0.7195, 4);
  });

  it("hold 可调，且被限制在合法区间", () => {
    expect(stageProgress(0.25, 0.5)).toBeCloseTo(0.5, 5);
    expect(stageProgress(0.5, 0)).toBe(1);
    const tiny = stageProgress(0.02, 1);
    expect(tiny).toBeGreaterThan(0);
    expect(tiny).toBeLessThanOrEqual(1);
  });
});

describe("revealCount", () => {
  it("按进度返回前缀数量并夹在 0..total", () => {
    expect(revealCount(0, 10)).toBe(0);
    expect(revealCount(0.5, 10)).toBe(5);
    expect(revealCount(1, 10)).toBe(10);
    expect(revealCount(2, 10)).toBe(10);
    expect(revealCount(-1, 10)).toBe(0);
    expect(revealCount(0.5, 0)).toBe(0);
  });
});

describe("clamp01 / easeInOut / mixRgb", () => {
  it("clamp01 与 easeInOut 端点正确且单调", () => {
    expect(clamp01(-2)).toBe(0);
    expect(clamp01(3)).toBe(1);
    expect(clamp01(Number.NaN)).toBe(0);
    expect(easeInOut(0)).toBe(0);
    expect(easeInOut(1)).toBe(1);
    expect(easeInOut(0.5)).toBeCloseTo(0.5, 5);
    expect(easeInOut(0.25)).toBeLessThan(easeInOut(0.75));
  });

  it("mixRgb 端点为两色，中间按比例插值", () => {
    expect(mixRgb([0, 0, 0], [255, 255, 255], 0)).toEqual([0, 0, 0]);
    expect(mixRgb([0, 0, 0], [255, 255, 255], 1)).toEqual([255, 255, 255]);
    expect(mixRgb([0, 0, 0], [255, 100, 50], 0.5)).toEqual([128, 50, 25]);
  });
});
