import { describe, expect, it } from "vitest";

import { rangeProgressPercent } from "./rangeProgress";

describe("rangeProgressPercent", () => {
  it("按 (value-min)/(max-min) 换算百分比", () => {
    expect(rangeProgressPercent(1.4, 0.5, 3)).toBeCloseTo(36, 6);
    expect(rangeProgressPercent(2, 0.5, 3)).toBeCloseTo(60, 6);
    expect(rangeProgressPercent(0.04, 0.02, 0.06)).toBeCloseTo(50, 6);
  });

  it("端点分别落在 0 与 100", () => {
    expect(rangeProgressPercent(0.5, 0.5, 3)).toBe(0);
    expect(rangeProgressPercent(3, 0.5, 3)).toBe(100);
  });

  it("越界取值被夹到 0~100", () => {
    expect(rangeProgressPercent(-1, 0, 10)).toBe(0);
    expect(rangeProgressPercent(12, 0, 10)).toBe(100);
  });

  it("退化区间或非法数值返回 0，不产生 NaN", () => {
    expect(rangeProgressPercent(5, 5, 5)).toBe(0);
    expect(rangeProgressPercent(5, 10, 0)).toBe(0);
    expect(rangeProgressPercent(Number.NaN, 0, 10)).toBe(0);
  });
});
