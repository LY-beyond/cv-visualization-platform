import { describe, expect, it } from "vitest";

import {
  centerError,
  evaluateTracking,
  groundTruthBoxes,
  iouBoxes,
  predictedBoxes,
} from "./sotMetric";

const baseParams = { noise: 0, drift: 0, occlusionStart: 40, occlusionLength: 0 };

describe("几何量计算", () => {
  it("IoU：相同框为 1、不相交为 0、部分重叠按面积", () => {
    const box = { x: 10, y: 10, w: 20, h: 20 };
    expect(iouBoxes(box, box)).toBe(1);
    expect(iouBoxes(box, { x: 100, y: 100, w: 20, h: 20 })).toBe(0);
    expect(iouBoxes(box, { x: 20, y: 10, w: 20, h: 20 })).toBeCloseTo(1 / 3, 10);
  });

  it("CLE 是中心点欧氏距离", () => {
    expect(centerError({ x: 0, y: 0, w: 10, h: 10 }, { x: 3, y: 4, w: 10, h: 10 })).toBe(5);
  });
});

describe("轨迹仿真", () => {
  it("真值轨迹是确定性的，同一参数两次生成完全一致", () => {
    const params = { noise: 6, drift: 1.2, occlusionStart: 30, occlusionLength: 8 };
    const first = predictedBoxes(groundTruthBoxes(100), params);
    const second = predictedBoxes(groundTruthBoxes(100), params);
    expect(first).toEqual(second);
  });

  it("漂移使预测中心随帧线性偏离真值", () => {
    const gt = groundTruthBoxes(100);
    const pred = predictedBoxes(gt, { ...baseParams, drift: 1 });
    expect(pred[50]!.x - gt[50]!.x).toBeCloseTo(50, 6);
  });

  it("遮挡期间误差逐帧累积，结束后重新捕获", () => {
    const gt = groundTruthBoxes(100);
    const pred = predictedBoxes(gt, { ...baseParams, occlusionStart: 40, occlusionLength: 10 });
    const centerOffset = (index: number) => Math.abs(pred[index]!.x - gt[index]!.x);
    const during1 = centerOffset(41);
    const during2 = centerOffset(49);
    expect(during2).toBeGreaterThan(during1);
    expect(centerOffset(55)).toBeLessThan(during2);
  });
});

describe("指标计算", () => {
  it("零噪声零漂移无遮挡时指标接近满分", () => {
    const result = evaluateTracking(baseParams);
    expect(result.auc).toBeGreaterThan(0.99);
    expect(result.srAt05).toBe(1);
    expect(result.precisionAt20).toBe(1);
    expect(result.meanIou).toBeGreaterThan(0.99);
  });

  it("遮挡与漂移会降低 AUC，但 Precision@20px 仍高于 SR@0.5 的读数关系保持", () => {
    const clean = evaluateTracking(baseParams);
    const degraded = evaluateTracking({ noise: 3, drift: 1.5, occlusionStart: 40, occlusionLength: 15 });
    expect(degraded.auc).toBeLessThan(clean.auc);
    expect(degraded.srAt05).toBeLessThan(clean.srAt05);
    expect(degraded.precisionAt20).toBeGreaterThanOrEqual(degraded.srAt05);
  });

  it("Success 曲线单调不增且首点为 1", () => {
    const result = evaluateTracking({ noise: 5, drift: 0.5, occlusionStart: 20, occlusionLength: 10 });
    expect(result.successCurve[0]).toEqual({ threshold: 0, sr: 1 });
    for (let index = 1; index < result.successCurve.length; index += 1) {
      expect(result.successCurve[index]!.sr).toBeLessThanOrEqual(result.successCurve[index - 1]!.sr);
    }
  });

  it("IoU 与 CLE 序列长度等于帧数", () => {
    const result = evaluateTracking({ ...baseParams, frames: 60 });
    expect(result.iouSeries).toHaveLength(60);
    expect(result.cleSeries).toHaveLength(60);
  });
});
