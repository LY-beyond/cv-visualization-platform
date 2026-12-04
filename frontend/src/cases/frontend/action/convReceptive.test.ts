import { describe, expect, it } from "vitest";

import {
  C3D_INPUT_SHAPE,
  coveredGrid,
  evaluateReceptive,
  framePoolingNote,
} from "./convReceptive";

const base = { spatialKernel: 3, temporalKernel: 3, layers: 2 };

describe("时空感受野计算", () => {
  it("2D 帧级核时间感受野恒为 1，3D 核随层数线性增长", () => {
    expect(evaluateReceptive({ ...base, mode: "2d" }).temporal).toBe(1);
    expect(evaluateReceptive({ ...base, mode: "3d" }).temporal).toBe(1 + 2 * (3 - 1));
    expect(evaluateReceptive({ ...base, mode: "3d", layers: 5 }).temporal).toBe(11);
  });

  it("空间感受野按 1 + L·(k−1) 增长", () => {
    expect(evaluateReceptive({ ...base, mode: "2d" }).spatial).toBe(5);
    expect(evaluateReceptive({ ...base, mode: "3d" }).spatial).toBe(5);
    expect(evaluateReceptive({ spatialKernel: 5, temporalKernel: 3, layers: 1, mode: "3d" }).spatial).toBe(5);
    expect(evaluateReceptive({ spatialKernel: 3, temporalKernel: 3, layers: 5, mode: "3d" }).spatial).toBe(11);
  });

  it("参数量：3D 核是 2D 核的 kT 倍", () => {
    const result2d = evaluateReceptive({ ...base, mode: "2d" });
    const result3d = evaluateReceptive({ ...base, mode: "3d" });
    expect(result2d.paramsPerLayer).toBe(3 * 3 * 3 * 64);
    expect(result3d.paramsPerLayer).toBe(3 * 3 * 3 * 3 * 64);
    expect(result3d.paramRatio).toBe(3);
    expect(result3d.paramsTotal).toBe(result3d.paramsPerLayer * 2);
  });
});

describe("覆盖网格", () => {
  it("中心帧与中心行/列恒被覆盖", () => {
    const grid = coveredGrid({ ...base, mode: "3d" });
    expect(grid.covered[3]![3]![3]).toBe(true);
  });

  it("2D 模式只覆盖中心帧（空间半径 2），其他帧不覆盖", () => {
    const grid = coveredGrid({ ...base, mode: "2d" });
    expect(grid.covered[3]![3]![3]).toBe(true);
    expect(grid.covered[2]![3]![3]).toBe(false);
    expect(grid.covered[4]![3]![3]).toBe(false);
    // 空间感受野 5 → 中心帧 ±2 行列覆盖
    expect(grid.covered[3]![1]![1]).toBe(true);
    expect(grid.covered[3]![0]![0]).toBe(false);
  });

  it("3D 两层时覆盖中心帧 ±2 的时间范围", () => {
    const grid = coveredGrid({ ...base, mode: "3d", layers: 2 });
    expect(grid.covered[1]![3]![3]).toBe(true);
    expect(grid.covered[5]![3]![3]).toBe(true);
    expect(grid.covered[0]![3]![3]).toBe(false);
  });
});

describe("课件常数与文案", () => {
  it("C3D 输入张量 16×112×112×3", () => {
    expect(C3D_INPUT_SHAPE).toEqual({ frames: 16, height: 112, width: 112, channels: 3 });
  });

  it("2D 路线说明强调 Pooling", () => {
    expect(framePoolingNote()).toContain("Pooling");
  });
});
