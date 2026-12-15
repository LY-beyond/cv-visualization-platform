import { describe, expect, it } from "vitest";

import {
  SCENE_SIZE,
  buildConfidenceMap,
  meanShiftTrack,
  targetCenter,
} from "./meanShift";
import {
  PATCH_SIZE,
  TEMPLATE_SIZE,
  buildSiamFrame,
  extractTemplate,
  fft2,
  ifft2,
  kcfResponse,
  refinePeak,
  siamResponse,
  toField,
  updateDrift,
} from "./siamKcf";
import {
  associate,
  costMatrix,
  hungarian,
  iouMatrix,
  syntheticFrame,
} from "./motAssoc";

/* ------------------------------------------------------------------ */
/* MeanShift                                                           */
/* ------------------------------------------------------------------ */

describe("MeanShift 颜色权重图", () => {
  it("权重图是目标颜色的高斯似然：取值 [0,1]、核心为 1、确定性可复现", () => {
    const first = buildConfidenceMap({ sigmaColor: 40 });
    const second = buildConfidenceMap({ sigmaColor: 40 });
    expect(first.weights).toHaveLength(SCENE_SIZE * SCENE_SIZE);
    expect(first.maxWeight).toBeCloseTo(1, 6);
    expect(first.weights.every((value) => value >= 0 && value <= 1)).toBe(true);
    expect(first.weights).toEqual(second.weights);
    // 目标核心权重远高于左上角背景
    const center = targetCenter(0);
    const core = first.weights[Math.round(center.y) * SCENE_SIZE + Math.round(center.x)]!;
    expect(core).toBeCloseTo(1, 6);
    expect(core).toBeGreaterThan(first.weights[0]! * 1000);
  });

  it("σ 越大颜色模型越宽松，背景权重随之升高", () => {
    const strict = buildConfidenceMap({ sigmaColor: 10 });
    const loose = buildConfidenceMap({ sigmaColor: 80 });
    expect(strict.weights[0]!).toBeLessThan(1e-20);
    expect(loose.weights[0]!).toBeGreaterThan(strict.weights[0]!);
    expect(loose.weights[0]!).toBeGreaterThan(0.01);
  });
});

describe("MeanShift 加权质心迭代", () => {
  it("默认参数收敛：迭代 3~8 步、误差远小于带宽", () => {
    const result = meanShiftTrack({ bandwidth: 18, sigmaColor: 40, targetShift: 0 });
    expect(result.converged).toBe(true);
    expect(result.steps).toBeGreaterThanOrEqual(3);
    expect(result.steps).toBeLessThanOrEqual(8);
    expect(result.error).toBeLessThan(2);
    expect(result.error).toBeLessThan(result.bandwidth);
    expect(result.trajectory).toHaveLength(result.steps + 1);
    expect(result.weightSum).toBeGreaterThan(0);
  });

  it("目标快速移动跳出窗口后，窗口落入背景局部极大，误差随位移增大", () => {
    const still = meanShiftTrack({ bandwidth: 18, sigmaColor: 40, targetShift: 0 });
    const fast = meanShiftTrack({ bandwidth: 18, sigmaColor: 40, targetShift: 40 });
    expect(fast.error).toBeGreaterThan(20);
    expect(fast.error).toBeGreaterThan(still.error * 10);
    expect(fast.converged).toBe(true);
  });
});

/* ------------------------------------------------------------------ */
/* FFT 与两种响应                                                       */
/* ------------------------------------------------------------------ */

describe("radix-2 二维 FFT", () => {
  it("正变换再逆变换回到原信号，且直流分量等于元素和", () => {
    const n = 64;
    const values = Array.from({ length: n * n }, (_, i) => Math.sin(i * 0.13) + 0.4 * Math.cos(i * 0.031));
    const field = toField(values, n);
    const spectrum = fft2(field);
    expect(spectrum.re[0]!).toBeCloseTo(values.reduce((sum, value) => sum + value, 0), 6);
    expect(spectrum.im[0]!).toBeCloseTo(0, 6);
    const restored = ifft2(spectrum);
    let maxError = 0;
    for (let i = 0; i < values.length; i += 1) {
      maxError = Math.max(maxError, Math.abs(restored.re[i]! - values[i]!));
    }
    expect(maxError).toBeLessThan(1e-9);
  });

  it("抛物线插值给出的亚像素峰值落在整数峰值邻域内", () => {
    const grid = [
      [0, 0, 0, 0, 0],
      [0, 1, 2, 1, 0],
      [0, 2, 5, 2, 0],
      [0, 1, 2, 1, 0],
      [0, 0, 0, 0, 0],
    ];
    const peak = refinePeak(grid, 2, 2);
    expect(peak.x).toBeCloseTo(2, 6);
    expect(peak.y).toBeCloseTo(2, 6);
  });
});

describe("SiamFC 与 KCF 响应", () => {
  const scene = buildSiamFrame(0, 0);
  const template = extractTemplate(scene.patch, scene.target);

  it("SiamFC 归一化互相关的峰值落在目标中心附近且响应图尺寸正确", () => {
    const result = siamResponse(scene.patch, template);
    expect(result.response).toHaveLength(PATCH_SIZE - TEMPLATE_SIZE + 1);
    expect(result.response[0]).toHaveLength(PATCH_SIZE - TEMPLATE_SIZE + 1);
    expect(Math.hypot(result.peak.x - scene.target.x, result.peak.y - scene.target.y)).toBeLessThan(1.5);
    expect(result.peakValue).toBeGreaterThan(0.99);
  });

  it("KCF 核相关响应取值落在 (0,1]，峰值也落在目标中心附近", () => {
    const result = kcfResponse(scene.patch, template, { gaussianSigma: 0.18 });
    expect(result.response).toHaveLength(PATCH_SIZE);
    expect(result.response[0]).toHaveLength(PATCH_SIZE);
    const flat = result.response.flat();
    expect(flat.every((value) => value > 0 && value <= 1)).toBe(true);
    expect(Math.hypot(result.peak.x - scene.target.x, result.peak.y - scene.target.y)).toBeLessThan(1.5);
    expect(result.peakValue).toBeGreaterThan(0.9);
  });

  it("目标移动后两种响应仍跟随目标（误差 ≤ 3px）", () => {
    const moved = buildSiamFrame(2, 0);
    const siam = siamResponse(moved.patch, template);
    const kcf = kcfResponse(moved.patch, template, { gaussianSigma: 0.18 });
    expect(Math.hypot(siam.peak.x - moved.target.x, siam.peak.y - moved.target.y)).toBeLessThan(3);
    expect(Math.hypot(kcf.peak.x - moved.target.x, kcf.peak.y - moved.target.y)).toBeLessThan(3);
  });

  it("遮挡加重：SiamFC 峰值响应单调下降，KCF 因逐帧更新而峰值偏离变大", () => {
    const clean = updateDrift({ occlusion: 0 });
    const mild = updateDrift({ occlusion: 0.1 });
    const heavy = updateDrift({ occlusion: 0.7 });

    expect(clean.siam.error).toBeLessThan(1);
    expect(clean.siam.peakValue).toBeGreaterThan(0.9);
    expect(heavy.siam.peakValue).toBeLessThan(clean.siam.peakValue);
    expect(heavy.kcf.error).toBeGreaterThan(mild.kcf.error);
    expect(heavy.kcf.error).toBeGreaterThan(clean.kcf.error * 2);
    expect(heavy.kcf.error).toBeGreaterThan(heavy.siam.error);
    expect(clean.kcfCurve).toHaveLength(5);
    expect(clean.siamCurve).toHaveLength(5);
    expect(updateDrift({ occlusion: 0.7 })).toEqual(heavy);
  });
});

/* ------------------------------------------------------------------ */
/* 多目标数据关联                                                       */
/* ------------------------------------------------------------------ */

function bruteForceMinCost(cost: number[][]): number {
  const rows = cost.length;
  const cols = cost[0]!.length;
  const used = new Array<boolean>(cols).fill(false);
  let best = Number.POSITIVE_INFINITY;
  const walk = (row: number, total: number) => {
    if (row === rows) {
      best = Math.min(best, total);
      return;
    }
    for (let col = 0; col < cols; col += 1) {
      if (used[col]) continue;
      used[col] = true;
      walk(row + 1, total + cost[row]![col]!);
      used[col] = false;
    }
  };
  walk(0, 0);
  return best;
}

describe("匈牙利最优分配", () => {
  it("正方形代价矩阵：一对一且总代价等于暴力枚举的最小值", () => {
    const cost = [
      [4, 1, 3, 2],
      [2, 0, 5, 3],
      [3, 2, 2, 1],
      [1, 3, 2, 4],
    ];
    const assignment = hungarian(cost);
    expect(new Set(assignment).size).toBe(4);
    const total = assignment.reduce((sum, col, row) => sum + cost[row]![col]!, 0);
    expect(total).toBeCloseTo(bruteForceMinCost(cost), 6);
  });

  it("长方形代价矩阵（行少于列）同样取最优且不重复占用列", () => {
    const cost = [
      [5, 9, 1, 4, 6],
      [2, 3, 8, 1, 5],
      [7, 4, 3, 6, 2],
    ];
    const assignment = hungarian(cost);
    expect(assignment).toHaveLength(3);
    const used = assignment.filter((col) => col >= 0);
    expect(new Set(used).size).toBe(used.length);
    const total = assignment.reduce((sum, col, row) => sum + cost[row]![col]!, 0);
    expect(total).toBeCloseTo(bruteForceMinCost(cost), 6);
  });
});

describe("SORT / ByteTrack 关联", () => {
  it("合成的 5 条轨迹与 8 个检测框包含 3 个 0.1~0.5 的低分框", () => {
    const frame = syntheticFrame({});
    expect(frame.tracks).toHaveLength(5);
    expect(frame.dets).toHaveLength(8);
    const low = frame.dets.filter((det) => det.score >= 0.1 && det.score <= 0.5);
    expect(low).toHaveLength(3);
    const matrix = iouMatrix(frame.tracks, frame.dets);
    expect(matrix).toHaveLength(5);
    expect(matrix[0]).toHaveLength(8);
    const { cost } = costMatrix(frame.tracks, frame.dets);
    expect(cost[0]![0]!).toBeCloseTo(1 - matrix[0]![0]!, 10);
  });

  it("SORT 只用高分框：未匹配轨迹被直接丢弃", () => {
    const result = associate({ highThreshold: 0.5, iouGate: 0.3, mode: "sort" });
    expect(result.matchedCount).toBe(3);
    expect(result.rescued).toBe(0);
    expect(result.unmatchedTrackCount).toBe(2);
    expect(result.unmatchedTracks).toEqual([3, 5]);
    expect(result.pairs.every((pair) => pair.stage === 1 && pair.iou >= 0.3)).toBe(true);
    expect(new Set(result.pairs.map((pair) => pair.detId)).size).toBe(result.pairs.length);
  });

  it("ByteTrack 用低分框二次匹配救回更多目标，且低分框不新建 ID", () => {
    const sort = associate({ highThreshold: 0.5, iouGate: 0.3, mode: "sort" });
    const byte = associate({ highThreshold: 0.5, iouGate: 0.3, mode: "bytetrack" });
    expect(byte.rescued).toBe(2);
    expect(byte.rescued).toBeGreaterThan(sort.rescued);
    expect(byte.matchedCount).toBe(5);
    expect(byte.unmatchedTrackCount).toBe(0);
    const secondStage = byte.pairs.filter((pair) => pair.stage === 2);
    expect(secondStage.map((pair) => pair.trackId).sort()).toEqual([3, 5]);
    expect(secondStage.every((pair) => pair.score <= 0.5)).toBe(true);
    expect(new Set(byte.pairs.map((pair) => pair.trackId)).size).toBe(5);
  });

  it("目标被完全遮挡（检测消失）时 ByteTrack 也救不回，形成 ID 风险", () => {
    const hidden = associate({ highThreshold: 0.5, iouGate: 0.3, mode: "bytetrack", hideTrack: 3 });
    const normal = associate({ highThreshold: 0.5, iouGate: 0.3, mode: "bytetrack" });
    expect(hidden.rescued).toBe(1);
    expect(hidden.rescued).toBeLessThan(normal.rescued);
    expect(hidden.unmatchedTracks).toEqual([3]);
    expect(hidden.unmatchedTrackCount).toBe(1);
  });

  it("提高高分阈值会减少第一轮匹配：SORT 的未匹配轨迹随之增加", () => {
    const loose = associate({ highThreshold: 0.5, iouGate: 0.3, mode: "sort" });
    const strict = associate({ highThreshold: 0.9, iouGate: 0.3, mode: "sort" });
    expect(strict.highCount).toBeLessThan(loose.highCount);
    expect(strict.matchedCount).toBeLessThan(loose.matchedCount);
    expect(strict.unmatchedTrackCount).toBeGreaterThan(loose.unmatchedTrackCount);
  });

  it("IoU 门限提高时匹配对策变少，配对 IoU 始终不低于门限", () => {
    const loose = associate({ highThreshold: 0.5, iouGate: 0.3, mode: "bytetrack" });
    const strict = associate({ highThreshold: 0.5, iouGate: 0.8, mode: "bytetrack" });
    expect(strict.matchedCount).toBeLessThan(loose.matchedCount);
    expect(strict.pairs.every((pair) => pair.iou >= 0.8)).toBe(true);
  });
});
