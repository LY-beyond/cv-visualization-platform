import { describe, expect, it } from "vitest";

import {
  COCO_SKELETON,
  IMAGE_SIZE,
  PCK_THRESHOLD,
  cocoKeypoints17,
  decodeCentroid,
  decodePeak,
  evaluateDecoding,
  gaussianHeatmap,
  sweepSigma,
} from "./heatmap";

const points = cocoKeypoints17();

describe("17 点站姿与热图生成", () => {
  it("17 个关键点全部落在 96×96 画布内，且顺序与骨架索引一致", () => {
    expect(points).toHaveLength(17);
    expect(new Set(points.map((point) => point.name)).size).toBe(17);
    points.forEach((point) => {
      expect(point.x).toBeGreaterThan(0);
      expect(point.x).toBeLessThan(IMAGE_SIZE);
      expect(point.y).toBeGreaterThan(0);
      expect(point.y).toBeLessThan(IMAGE_SIZE);
    });
    COCO_SKELETON.forEach(([a, b]) => {
      expect(points[a]).toBeDefined();
      expect(points[b]).toBeDefined();
    });
    expect(cocoKeypoints17()).toEqual(points);
  });

  it("热图尺寸、取值范围与确定性与参数一致", () => {
    const heatmaps = gaussianHeatmap(points, { size: 32, sigma: 3 });
    expect(heatmaps).toHaveLength(17);
    heatmaps.forEach((heatmap) => {
      expect(heatmap.size).toBe(32);
      expect(heatmap.data).toHaveLength(32);
      expect(heatmap.data[0]).toHaveLength(32);
      const flat = heatmap.data.flat();
      expect(Math.max(...flat)).toBeGreaterThan(0.5);
      expect(Math.max(...flat)).toBeLessThanOrEqual(1);
      expect(Math.min(...flat)).toBeGreaterThanOrEqual(0);
    });
    expect(gaussianHeatmap(points, { size: 32, sigma: 3 })).toEqual(heatmaps);
  });

  it("argmax 解码落回真值点所在格子（误差不超过半个格子）", () => {
    const size = 64;
    const scale = IMAGE_SIZE / size;
    const heatmaps = gaussianHeatmap(points, { size, sigma: 3 });
    points.forEach((point, index) => {
      const peak = decodePeak(heatmaps[index]);
      expect(Math.abs(peak.x - point.x)).toBeLessThanOrEqual(scale / 2 + 1e-9);
      expect(Math.abs(peak.y - point.y)).toBeLessThanOrEqual(scale / 2 + 1e-9);
    });
  });
});

describe("解码精度与 PCK@0.2", () => {
  it("质心解码不劣于 argmax（32×32 网格、σ=3）", () => {
    const result = evaluateDecoding({ size: 32, sigma: 3 });
    expect(result.centroid.meanError).toBeLessThanOrEqual(result.peak.meanError);
    result.items.forEach((item) => {
      expect(item.centroidError).toBeLessThanOrEqual(item.peakError + 1e-9);
    });
    // 单独调用解码器与 evaluateDecoding 内部结果一致
    const heatmap = gaussianHeatmap(points.slice(0, 1), { size: 32, sigma: 3 })[0];
    const centroid = decodeCentroid(heatmap, { radius: 1 });
    expect(centroid.x).toBeCloseTo(result.items[0].centroid.x, 10);
    expect(centroid.y).toBeCloseTo(result.items[0].centroid.y, 10);
  });

  it("PCK 在 0..1 之间，且正常 σ 下接近 1", () => {
    const result = evaluateDecoding({ size: 32, sigma: 3 });
    expect(result.threshold).toBeCloseTo(PCK_THRESHOLD, 10);
    expect(result.centroid.pck).toBeGreaterThanOrEqual(0);
    expect(result.centroid.pck).toBeLessThanOrEqual(1);
    expect(result.peak.pck).toBeLessThanOrEqual(1);
    expect(result.centroid.pck).toBe(1);
    expect(result.centroid.maxError).toBeLessThan(PCK_THRESHOLD);
  });

  it("σ 相对格子过小时真值热图被量化成 0，PCK 与平均误差同时恶化", () => {
    // 16×16 网格格子边长 6 px：σ=0.5 时高斯在格子中心采样后全部量化到 0，
    // 峰值解码退化到全零图的 argmax，误差跳增。
    const tiny = evaluateDecoding({ size: 16, sigma: 0.5 });
    const normal = evaluateDecoding({ size: 16, sigma: 3 });
    expect(tiny.centroid.pck).toBeLessThan(normal.centroid.pck);
    expect(tiny.centroid.meanError).toBeGreaterThan(normal.centroid.meanError * 10);
  });

  it("σ 过大同样让质心解码变差（平均误差呈 U 形），但 PCK@0.2 仍然饱和", () => {
    const small = evaluateDecoding({ size: 16, sigma: 3 });
    const large = evaluateDecoding({ size: 16, sigma: 6 });
    expect(large.centroid.meanError).toBeGreaterThan(small.centroid.meanError);
    // PCK@0.2（19.2 px）对 16×16 热图过于宽松，两种 σ 都是满分——这正是指标的局限
    expect(small.centroid.pck).toBe(1);
    expect(large.centroid.pck).toBe(1);
  });

  it("σ 扫描返回单调的 σ 轴与合法 PCK，低分辨率下存在下降段", () => {
    const curve = sweepSigma({ size: 16 });
    expect(curve.length).toBeGreaterThan(6);
    for (let index = 1; index < curve.length; index += 1) {
      expect(curve[index].sigma).toBeGreaterThan(curve[index - 1].sigma);
    }
    curve.forEach((point) => {
      expect(point.pckPeak).toBeGreaterThanOrEqual(0);
      expect(point.pckPeak).toBeLessThanOrEqual(1);
      expect(point.pckCentroid).toBeGreaterThanOrEqual(0);
      expect(point.pckCentroid).toBeLessThanOrEqual(1);
    });
    expect(curve[0].pckCentroid).toBeLessThan(curve[curve.length - 1].pckCentroid);
  });
});
