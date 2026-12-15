import { describe, expect, it } from "vitest";

import {
  FRAME_COUNT,
  FRAME_SIZE,
  bagOfWords,
  comparePhaseOrders,
  cosineSimilarity,
  detectStip,
  kmeans,
  pointDescriptor,
  synthesizeClip,
} from "./stipBow";

describe("STIP 时空兴趣点", () => {
  it("两种播放顺序包含完全相同的帧集合（只是顺序不同）", () => {
    const forward = synthesizeClip(2, false);
    const reversedOrder = synthesizeClip(2, true);
    expect(forward).toHaveLength(FRAME_COUNT);
    expect(forward[0]).toHaveLength(FRAME_SIZE);
    expect(forward[0][0]).toHaveLength(FRAME_SIZE);
    expect(forward[0][0].every((value) => value >= 0 && value <= 1)).toBe(true);
    expect(forward.map((frame) => JSON.stringify(frame)).sort()).toEqual(
      reversedOrder.map((frame) => JSON.stringify(frame)).sort(),
    );
    expect(forward).not.toEqual(reversedOrder);
  });

  it("兴趣点只出现在中间帧，且阈值升高点数不增", () => {
    const low = detectStip(synthesizeClip(2, false), 0.12);
    const high = detectStip(synthesizeClip(2, false), 0.5);
    expect(low.points.length).toBeGreaterThan(0);
    expect(high.points.length).toBeLessThanOrEqual(low.points.length);
    expect(low.points.every((point) => point.t >= 1 && point.t <= FRAME_COUNT - 2)).toBe(true);
    expect(low.points.every((point) => point.r >= 1 && point.r <= FRAME_SIZE - 2)).toBe(true);
    expect(low.points.every((point) => Number.isFinite(point.response) && point.response >= 0.12)).toBe(true);
    expect(pointDescriptor(low.points[0])).toHaveLength(16);
    expect(low.perFrame.reduce((sum, value) => sum + value, 0)).toBe(low.points.length);
  });
});

describe("K-Means 与词袋", () => {
  const clip = detectStip(synthesizeClip(2, false), 0.22);
  const vectors = clip.points.map(pointDescriptor);

  it("同一输入与种子得到相同聚类结果", () => {
    const a = kmeans(vectors, 4, 42);
    const b = kmeans(vectors, 4, 42);
    expect(a.centers).toEqual(b.centers);
    expect(a.assignments).toEqual(b.assignments);
    expect(a.centers).toHaveLength(4);
    expect(a.inertia).toBeGreaterThanOrEqual(0);
  });

  it("词袋直方图归一化为占比之和 1", () => {
    const { centers } = kmeans(vectors, 4, 42);
    const histogram = bagOfWords(clip.points, centers);
    expect(histogram).toHaveLength(4);
    expect(histogram.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);
  });

  it("词袋对兴趣点的统计与顺序无关：打乱点序后直方图不变", () => {
    const { centers } = kmeans(vectors, 4, 42);
    const original = bagOfWords(clip.points, centers);
    const shuffled = bagOfWords([...clip.points].reverse(), centers);
    expect(shuffled).toEqual(original);
  });

  it("两段顺序相反的动作得到几乎相同的词袋直方图", () => {
    const { forward, reversed, similarity } = comparePhaseOrders(2, 0.22, 4);
    console.log("phase-order similarity:", similarity.toFixed(4), forward.points.length, reversed.points.length);
    expect(similarity).toBeGreaterThan(0.9);
    expect(forward.histogram).toHaveLength(4);
    expect(reversed.histogram).toHaveLength(4);
  });

  it("余弦相似度自洽：相同向量为 1，零向量为 0", () => {
    expect(cosineSimilarity([0.2, 0.8], [0.2, 0.8])).toBeCloseTo(1, 6);
    expect(cosineSimilarity([0, 0], [0.2, 0.8])).toBe(0);
  });
});
