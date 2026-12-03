// @vitest-environment node

import { describe, expect, it } from "vitest";

import {
  alignToStride,
  gemmPrototypes,
  maskPostprocessTrace,
  maskStridePlan,
  maskToInput,
  sigmoidMask,
  thresholdRoi,
  type PrototypeTensor,
} from "./segAlgorithms";

function prototype(values: number[], height: number, width: number, layout: "chw" | "hwc"): PrototypeTensor {
  return { data: new Float32Array(values), channels: values.length / (height * width), height, width, layout };
}

describe("alignToStride", () => {
  it("已对齐时原样返回", () => {
    expect(alignToStride(640, 32)).toBe(640);
    expect(alignToStride(96, 32)).toBe(96);
  });

  it("余数 ≥ stride/2 向上取整，否则向下取整", () => {
    expect(alignToStride(720, 32)).toBe(736); // 720 % 32 = 16 → 向上
    expect(alignToStride(700, 32)).toBe(704); // 700 % 32 = 28 → 向上
    expect(alignToStride(650, 32)).toBe(640); // 650 % 32 = 10 → 向下
  });

  it("非法输入返回 0", () => {
    expect(alignToStride(0, 32)).toBe(0);
    expect(alignToStride(100, 0)).toBe(0);
  });
});

describe("maskStridePlan", () => {
  it("原型掩码分辨率是对齐边长的 1/4", () => {
    expect(maskStridePlan(640)).toEqual({ stride: 32, paddedSize: 640, maskSize: 160 });
    expect(maskStridePlan(720)).toEqual({ stride: 32, paddedSize: 736, maskSize: 184 });
  });

  it("掩码坐标换算回输入坐标", () => {
    const plan = maskStridePlan(640);
    // 640 输入对应 160×160 掩码，一个掩码像素等于 4 个输入像素
    expect(maskToInput(1, 1, plan)).toEqual([4, 4]);
    expect(maskToInput(160, 160, plan)).toEqual([640, 640]);
  });
});

describe("gemmPrototypes", () => {
  it("通道优先布局：系数与每个通道逐像素相乘后求和", () => {
    const proto = prototype([1, 2, 3, 4, 10, 20, 30, 40], 2, 2, "chw");
    expect(Array.from(gemmPrototypes(new Float32Array([2, 3]), proto))).toEqual([32, 64, 96, 128]);
  });

  it("像素优先布局同样正确", () => {
    const proto = prototype([1, 10, 2, 20, 3, 30, 4, 40], 2, 2, "hwc");
    expect(Array.from(gemmPrototypes(new Float32Array([2, 3]), proto))).toEqual([32, 64, 96, 128]);
  });
});

describe("sigmoidMask / thresholdRoi", () => {
  it("sigmoid 把 0 映射到 0.5", () => {
    const output = sigmoidMask(new Float32Array([0, 10, -10]));
    expect(output[0]).toBeCloseTo(0.5, 6);
    expect(output[1]).toBeGreaterThan(0.9999);
    expect(output[2]).toBeLessThan(0.0001);
  });

  it("只在 ROI 内统计并二值化", () => {
    const probabilities = new Float32Array([0.9, 0.2, 0.6, 0.4]);
    const full = thresholdRoi(probabilities, 2, 2, 0.5, { x1: 0, y1: 0, x2: 2, y2: 2 });
    expect(full.roiPixels).toBe(4);
    expect(full.keptPixels).toBe(2);

    const rightTop = thresholdRoi(probabilities, 2, 2, 0.5, { x1: 1, y1: 0, x2: 2, y2: 1 });
    expect(rightTop.roiPixels).toBe(1);
    expect(rightTop.keptPixels).toBe(0);
    expect(rightTop.binary[1]).toBe(0);
  });

  it("ROI 越界会被夹取", () => {
    const probabilities = new Float32Array([0.9, 0.9, 0.9, 0.9]);
    const result = thresholdRoi(probabilities, 2, 2, 0.5, { x1: -5, y1: -5, x2: 99, y2: 99 });
    expect(result.roiPixels).toBe(4);
    expect(result.keptPixels).toBe(4);
  });
});

describe("maskPostprocessTrace", () => {
  it("串起 gemm → sigmoid → 阈值，并记录步长方案", () => {
    const proto = prototype([1, 2, 3, 4, 4, 3, 2, 1], 2, 2, "chw");
    const trace = maskPostprocessTrace(new Float32Array([2, 1]), proto, {
      threshold: 0.5,
      roi: { x1: 0, y1: 0, x2: 2, y2: 2 },
      inputSize: 720,
    });
    expect(trace.logits[0]).toBe(6);
    expect(trace.logitsRange[0]).toBeLessThan(trace.logitsRange[1]);
    expect(trace.probabilities[0]).toBeGreaterThan(0.99);
    expect(trace.keptPixels).toBeGreaterThan(0);
    expect(trace.stride).toEqual({ stride: 32, paddedSize: 736, maskSize: 184 });
  });
});
