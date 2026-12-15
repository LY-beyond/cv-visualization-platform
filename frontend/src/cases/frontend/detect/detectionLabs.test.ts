import { describe, expect, it } from "vitest";

import {
  SCENE_SIZE,
  SCALE_FACTORS,
  TEMPLATE_SIZE,
  buildTemplate,
  compareSumCost,
  detectCandidates,
  integralImage,
  iouOfBoxes,
  nccTemplateMatch,
  rectSum,
  syntheticScene,
  type RectRegion,
} from "./traditionalDetect";
import {
  compare,
  greedyNms,
  hungarian,
  iouTuple,
  setPredictionMatch,
  syntheticDetections,
} from "./detrMatch";
import {
  DEFAULT_PATCH,
  DEFAULT_SAMPLE_RATIO,
  DEFAULT_THRESHOLD,
  buildMemoryBank,
  patchFeatures,
  scoreImage,
  syntheticSurface,
} from "./anomalyDetect";

const directSum = (scene: number[][], region: RectRegion) => {
  let sum = 0;
  for (let y = region.y0; y < region.y1; y += 1) {
    for (let x = region.x0; x < region.x1; x += 1) sum += scene[y][x];
  }
  return sum;
};

describe("传统检测：合成场景与滑窗 NCC", () => {
  it("场景是确定性的 96×96 灰度图，两次生成完全一致", () => {
    const first = syntheticScene({ shape: "ring", scale: 1 });
    const second = syntheticScene({ shape: "ring", scale: 1 });
    expect(first.image).toHaveLength(SCENE_SIZE);
    expect(first.image[0]).toHaveLength(SCENE_SIZE);
    expect(first.image).toEqual(second.image);
    expect(first.target).toEqual(second.target);
  });

  it("NCC 峰值落在目标框内，且明显高于次峰", () => {
    const scene = syntheticScene({ shape: "ring", scale: 1 });
    const template = buildTemplate({ shape: "ring" });
    const result = nccTemplateMatch(scene.image, template, { stride: 4 });
    const peak = result.peaks[0];
    const center = { x: peak.x + peak.w / 2, y: peak.y + peak.h / 2 };
    expect(center.x).toBeGreaterThan(scene.target.x);
    expect(center.x).toBeLessThan(scene.target.x + scene.target.w);
    expect(center.y).toBeGreaterThan(scene.target.y);
    expect(center.y).toBeLessThan(scene.target.y + scene.target.h);
    expect(peak.score).toBeGreaterThan(0.7);
    expect(peak.score).toBeLessThan(1);
    expect(result.peaks[1].score).toBeLessThan(peak.score / 2);
  });

  it("滑窗次数严格等于 ((N − M)/stride + 1)²", () => {
    const scene = syntheticScene({ shape: "ring", scale: 1 });
    const template = buildTemplate({ shape: "ring" });
    const size = template.length;
    expect(size).toBe(TEMPLATE_SIZE);
    for (const stride of [2, 4, 6, 8]) {
      const expected = (Math.floor((SCENE_SIZE - size) / stride) + 1) ** 2;
      expect(nccTemplateMatch(scene.image, template, { stride }).windows).toBe(expected);
    }
  });

  it("响应图取值在 [−1, 1] 内", () => {
    const scene = syntheticScene({ shape: "square", scale: 1 });
    const result = nccTemplateMatch(scene.image, buildTemplate({ shape: "square" }), { stride: 6 });
    for (const row of result.response) {
      for (const value of row) {
        expect(value).toBeGreaterThanOrEqual(-1);
        expect(value).toBeLessThanOrEqual(1);
      }
    }
  });
});

describe("传统检测：积分图与计算代价", () => {
  it("rectSum 与逐像素求和完全一致", () => {
    const scene = syntheticScene({ shape: "ring", scale: 1 });
    const ii = integralImage(scene.image);
    const regions: RectRegion[] = [
      { x0: 0, y0: 0, x1: 16, y1: 16 },
      { x0: 40, y0: 40, x1: 56, y1: 56 },
      { x0: 13, y0: 27, x1: 61, y1: 44 },
      { x0: 80, y0: 4, x1: 96, y1: 96 },
    ];
    for (const region of regions) {
      expect(rectSum(ii, region.x0, region.y0, region.x1, region.y1)).toBeCloseTo(
        directSum(scene.image, region),
        10,
      );
    }
  });

  it("积分图 O(1) 求和比逐像素求和少一个数量级以上的操作", () => {
    const scene = syntheticScene({ shape: "ring", scale: 1 });
    const regions: RectRegion[] = Array.from({ length: 45 }, (_, index) => {
      const col = index % 9;
      const row = Math.floor(index / 9);
      return { x0: col * 9, y0: row * 17, x1: col * 9 + 16, y1: row * 17 + 16 };
    });
    const cost = compareSumCost(scene.image, regions);
    expect(cost.directOps).toBe(45 * 16 * 16);
    expect(cost.integralOps).toBe(45 * 4);
    expect(cost.directOps / cost.integralOps).toBeGreaterThan(10);
    expect(cost.buildOps).toBe(SCENE_SIZE * SCENE_SIZE);
  });
});

describe("传统检测：多尺度候选与 NMS", () => {
  it("默认参数能检出目标，最佳框与真值 IoU 大于 0.8", () => {
    const result = detectCandidates({ stride: 4, threshold: 0.75, scales: 1 });
    expect(result.candidates.length).toBe(1);
    expect(result.bestIou).toBeGreaterThan(0.8);
    expect(result.cost).toBe(result.windowsPerScale * result.scales);
  });

  it("阈值高于峰值时目标被漏检，候选数归零", () => {
    const found = detectCandidates({ stride: 4, threshold: 0.75, scales: 1 });
    const miss = detectCandidates({ stride: 4, threshold: 0.95, scales: 1 });
    expect(found.scalePeaks[0].peak).toBeGreaterThan(0.75);
    expect(found.candidates.length).toBeGreaterThan(0);
    expect(miss.candidates.length).toBe(0);
    expect(miss.best).toBeNull();
  });

  it("尺度数增加会抬高计算代价，并给出每个尺度的峰值", () => {
    const one = detectCandidates({ stride: 4, threshold: 0.75, scales: 1 });
    const three = detectCandidates({ stride: 4, threshold: 0.75, scales: 3 });
    expect(three.cost).toBeGreaterThan(one.cost);
    expect(three.scalePeaks).toHaveLength(SCALE_FACTORS.length);
    expect(three.scalePeaks[0].peak).toBeGreaterThan(three.scalePeaks[1].peak);
  });

  it("IoU 相同的框为 1、不相交为 0", () => {
    expect(iouOfBoxes({ x: 4, y: 4, w: 8, h: 8 }, { x: 4, y: 4, w: 8, h: 8 })).toBe(1);
    expect(iouOfBoxes({ x: 4, y: 4, w: 8, h: 8 }, { x: 40, y: 40, w: 8, h: 8 })).toBe(0);
  });
});

describe("第三代检测器：NMS 与集合预测", () => {
  it("NMS 抑制同类别重复框，阈值越低抑制越多", () => {
    const { predictions } = syntheticDetections();
    const loose = greedyNms(predictions, { iouThreshold: 0.3 });
    const strict = greedyNms(predictions, { iouThreshold: 0.8 });
    expect(loose.suppressedCount).toBeGreaterThan(0);
    expect(loose.kept.length).toBeLessThan(predictions.length);
    expect(loose.kept.length).toBeLessThan(strict.kept.length);
    expect(loose.duplicateCount).toBeLessThan(strict.duplicateCount);
    expect(loose.coveredGt).toBe(3);
  });

  it("匈牙利算法给出最优一对一分配", () => {
    const cost = [
      [0.1, 0.9, 0.6],
      [0.8, 0.2, 0.7],
      [0.5, 0.6, 0.3],
    ];
    const assignment = hungarian(cost);
    expect(assignment).toEqual([0, 1, 2]);
    const swapped = hungarian([
      [0.9, 0.1],
      [0.2, 0.8],
    ]);
    expect(swapped).toEqual([1, 0]);
  });

  it("集合预测一对一覆盖全部真值，且没有重复框", () => {
    const result = setPredictionMatch({ iouThreshold: 0.5 });
    expect(result.matches).toHaveLength(3);
    expect(new Set(result.matches.map((match) => match.gt)).size).toBe(3);
    expect(new Set(result.matches.map((match) => match.prediction)).size).toBe(3);
    expect(result.unmatchedGt).toBe(0);
    expect(result.meanIou).toBeGreaterThan(0.7);
    const duplicateHits = result.matches.filter((match) => match.iou > 0.5).length;
    expect(duplicateHits).toBe(3);
  });

  it("no-object 数 = 查询数 − 匹配数", () => {
    const result = setPredictionMatch({ iouThreshold: 0.5 });
    const { predictions } = syntheticDetections();
    expect(result.noObject).toBe(predictions.length - result.matches.length);
    expect(result.noObject).toBe(5);
    const strict = setPredictionMatch({ iouThreshold: 0.8 });
    expect(strict.noObject).toBe(6);
    expect(strict.unmatchedGt).toBe(1);
  });

  it("同一候选集上：NMS 保留更多框且存在重复，集合预测保留框数与真值数一致", () => {
    const result = compare(0.5);
    expect(result.gtCount).toBe(3);
    expect(result.candidateCount).toBe(8);
    expect(result.nms.kept.length).toBeGreaterThan(result.set.matches.length);
    expect(result.nms.duplicateCount).toBeGreaterThanOrEqual(1);
    expect(result.set.matches.length).toBe(result.gtCount);
  });

  it("IoU 计算与真值同类判定一致", () => {
    const { groundTruth, predictions } = syntheticDetections();
    expect(iouTuple(predictions[0].box, groundTruth[0].box)).toBeGreaterThan(0.8);
    expect(iouTuple(predictions[5].box, groundTruth[0].box)).toBe(0);
    expect(predictions[6].sameClass).toBe(false);
    expect(predictions[0].sameClass).toBe(true);
  });
});

describe("工业异常检测：PatchCore 记忆库", () => {
  it("表面图是确定性的，缺陷位置固定", () => {
    const first = syntheticSurface({ defect: "scratch", seed: 3 });
    const second = syntheticSurface({ defect: "scratch", seed: 3 });
    expect(first.image).toEqual(second.image);
    expect(first.defectBox).not.toBeNull();
    expect(syntheticSurface({ defect: "none" }).defectBox).toBeNull();
    expect(syntheticSurface({ defect: "none", seed: 7 }).image).not.toEqual(
      syntheticSurface({ defect: "none", seed: 0 }).image,
    );
  });

  it("patch=8 时切成 12×12 块，每块是 [均值, 标准差, 梯度能量]", () => {
    const features = patchFeatures(syntheticSurface({ defect: "none" }).image, { patch: 8 });
    expect(features.gridX).toBe(12);
    expect(features.gridY).toBe(12);
    expect(features.tiles).toHaveLength(12);
    expect(features.tiles[0][0]).toHaveLength(3);
    expect(features.tiles[0][0][0]).toBeGreaterThan(0.3);
    expect(features.tiles[0][0][2]).toBeGreaterThan(0);
  });

  it("记忆库按采样比例取子集，且构建是确定性的", () => {
    const normal = syntheticSurface({ defect: "none", seed: 0 }).image;
    const half = buildMemoryBank(normal, { patch: 8, sampleRatio: 0.5 });
    const again = buildMemoryBank(normal, { patch: 8, sampleRatio: 0.5 });
    const full = buildMemoryBank(normal, { patch: 8, sampleRatio: 1 });
    expect(half.totalTiles).toBe(144);
    expect(half.features).toHaveLength(Math.round(144 * 0.5));
    expect(full.features).toHaveLength(full.totalTiles);
    expect(half.features).toEqual(again.features);
    expect(half.mean).toHaveLength(3);
  });

  it("默认参数下正常图判为正常、缺陷图判为异常", () => {
    const bank = buildMemoryBank(syntheticSurface({ defect: "none", seed: 0 }).image, {
      patch: DEFAULT_PATCH,
      sampleRatio: DEFAULT_SAMPLE_RATIO,
    });
    const normal = scoreImage(syntheticSurface({ defect: "none", seed: 7 }).image, bank, {
      patch: DEFAULT_PATCH,
      threshold: DEFAULT_THRESHOLD,
    });
    const scratch = scoreImage(syntheticSurface({ defect: "scratch", seed: 7 }).image, bank, {
      patch: DEFAULT_PATCH,
      threshold: DEFAULT_THRESHOLD,
    });
    const stain = scoreImage(syntheticSurface({ defect: "stain", seed: 7 }).image, bank, {
      patch: DEFAULT_PATCH,
      threshold: DEFAULT_THRESHOLD,
    });
    expect(normal.decision).toBe("normal");
    expect(scratch.decision).toBe("anomaly");
    expect(stain.decision).toBe("anomaly");
    expect(scratch.score).toBeGreaterThan(normal.score);
    expect(stain.score).toBeGreaterThan(normal.score);
    expect(normal.anomalyRatio).toBeLessThan(0.05);
    expect(scratch.anomalyRatio).toBeGreaterThan(0);
  });

  it("热图取值落在 0~1，峰值归一化为 1，尺寸与分块一致", () => {
    const bank = buildMemoryBank(syntheticSurface({ defect: "none", seed: 0 }).image, {
      patch: DEFAULT_PATCH,
      sampleRatio: DEFAULT_SAMPLE_RATIO,
    });
    const result = scoreImage(syntheticSurface({ defect: "scratch", seed: 7 }).image, bank, {
      patch: DEFAULT_PATCH,
      threshold: DEFAULT_THRESHOLD,
    });
    expect(result.heatmap).toHaveLength(result.gridY);
    expect(result.heatmap[0]).toHaveLength(result.gridX);
    let max = 0;
    for (const row of result.heatmap) {
      for (const value of row) {
        expect(value).toBeGreaterThanOrEqual(0);
        expect(value).toBeLessThanOrEqual(1);
        max = Math.max(max, value);
      }
    }
    expect(max).toBeCloseTo(1, 10);
    expect(result.peak.row).toBeGreaterThanOrEqual(0);
    expect(result.peak.row).toBeLessThan(result.gridY);
  });

  it("图像级分数就是最大最近邻距离，阈值越低异常块占比越高", () => {
    const bank = buildMemoryBank(syntheticSurface({ defect: "none", seed: 0 }).image, {
      patch: DEFAULT_PATCH,
      sampleRatio: DEFAULT_SAMPLE_RATIO,
    });
    const image = syntheticSurface({ defect: "stain", seed: 7 }).image;
    const low = scoreImage(image, bank, { patch: DEFAULT_PATCH, threshold: 3 });
    const high = scoreImage(image, bank, { patch: DEFAULT_PATCH, threshold: 8 });
    const maxDistance = Math.max(...low.distances.flat());
    expect(low.score).toBeCloseTo(maxDistance, 10);
    expect(low.anomalyRatio).toBeGreaterThan(high.anomalyRatio);
    expect(low.decision).toBe("anomaly");
  });
});
