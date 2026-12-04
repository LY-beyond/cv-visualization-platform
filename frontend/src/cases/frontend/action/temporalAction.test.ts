import { describe, expect, it } from "vitest";

import {
  DEFAULT_WINDOW_SCALES,
  GROUND_TRUTH,
  TIMELINE_SECONDS,
  bottomUpProposals,
  buildMotionCurve,
  evaluateProposals,
  iouSegments,
  mergeProposals,
  refineBoundaries,
  slidingWindowProposals,
  twoStageProposals,
} from "./temporalAction";

describe("运动能量信号", () => {
  it("长度 60 秒且动作段内能量显著高于段外", () => {
    const curve = buildMotionCurve();
    expect(curve).toHaveLength(TIMELINE_SECONDS);
    const inside = curve.filter((_, index) => GROUND_TRUTH.some((seg) => index + 1 >= seg.start && index + 1 <= seg.end));
    const outside = curve.filter((_, index) => !GROUND_TRUTH.some((seg) => index + 1 >= seg.start && index + 1 <= seg.end));
    const insideAvg = inside.reduce((a, b) => a + b, 0) / inside.length;
    const outsideAvg = outside.reduce((a, b) => a + b, 0) / outside.length;
    expect(insideAvg).toBeGreaterThan(outsideAvg + 0.2);
    for (const value of curve) expect(value).toBeGreaterThanOrEqual(0);
  });
});

describe("区间 IoU", () => {
  it("完全重合为 1，不相交为 0，部分重叠按比例", () => {
    expect(iouSegments({ start: 0, end: 10 }, { start: 0, end: 10 })).toBe(1);
    expect(iouSegments({ start: 0, end: 5 }, { start: 6, end: 10 })).toBe(0);
    expect(iouSegments({ start: 0, end: 10 }, { start: 5, end: 15 })).toBeCloseTo(1 / 3, 10);
  });
});

describe("滑动窗口范式", () => {
  it("默认阈值下生成多尺度正候选，且窗口长度只取预设尺度", () => {
    const curve = buildMotionCurve();
    const proposals = slidingWindowProposals(curve, { threshold: 0.3 });
    expect(proposals.length).toBeGreaterThan(0);
    for (const proposal of proposals) {
      expect(DEFAULT_WINDOW_SCALES).toContain(proposal.end - proposal.start);
    }
  });

  it("阈值越高候选越少，极低阈值产生候选爆炸", () => {
    const curve = buildMotionCurve();
    const strict = slidingWindowProposals(curve, { threshold: 0.55 });
    const loose = slidingWindowProposals(curve, { threshold: 0.18 });
    expect(strict.length).toBeLessThan(loose.length);
    expect(loose.length).toBeGreaterThan(20);
  });

  it("按分数降序排列", () => {
    const proposals = slidingWindowProposals(buildMotionCurve(), { threshold: 0.25 });
    for (let index = 1; index < proposals.length; index += 1) {
      expect(proposals[index - 1]!.score).toBeGreaterThanOrEqual(proposals[index]!.score);
    }
  });
});

describe("两阶段范式", () => {
  it("合并后候选数少于滑窗候选数，且边界按能量向外细化", () => {
    const curve = buildMotionCurve();
    const windows = slidingWindowProposals(curve, { threshold: 0.3 });
    const merged = mergeProposals(windows);
    expect(merged.length).toBeLessThan(windows.length);
    const refined = twoStageProposals(curve, { threshold: 0.3 });
    expect(refined.length).toBeLessThanOrEqual(merged.length);
    // 细化边界不会越过能量阈值区域之外太远
    for (const proposal of refined) {
      expect(proposal.start).toBeGreaterThanOrEqual(0);
      expect(proposal.end).toBeLessThanOrEqual(TIMELINE_SECONDS);
      expect(proposal.end).toBeGreaterThan(proposal.start);
    }
  });

  it("边界修正到能量等值线：修剪低于阈值的两端并延伸达标区域", () => {
    const curve = buildMotionCurve();
    const refined = refineBoundaries({ start: 0, end: 30, score: 1 }, curve, 0.3);
    // 修剪到第一段动作的能量平台（约 7~22，受纹波影响起点在 7~10 之间），不再覆盖整段低能量区
    expect(refined.start).toBeGreaterThanOrEqual(7);
    expect(refined.start).toBeLessThanOrEqual(10);
    expect(refined.end).toBeGreaterThanOrEqual(21);
    expect(refined.end).toBeLessThanOrEqual(23);
    // 能量处处低于阈值时区间收缩到最后一格
    const collapsed = refineBoundaries({ start: 10, end: 20, score: 1 }, curve, 0.95);
    expect(collapsed.end).toBeGreaterThan(collapsed.start);
    expect(collapsed.end - collapsed.start).toBeLessThanOrEqual(1);
  });
});

describe("自底向上范式（BSN）", () => {
  it("从运动曲线的起止峰配对出候选，命中两个真值段", () => {
    const curve = buildMotionCurve();
    const proposals = bottomUpProposals(curve, { peakThreshold: 0.08 });
    expect(proposals.length).toBeGreaterThan(0);
    const result = evaluateProposals(proposals, GROUND_TRUTH);
    expect(result.recallAt05).toBe(1);
  });

  it("峰阈值过高时无候选，配对时长受 min/maxDuration 约束", () => {
    const curve = buildMotionCurve();
    expect(bottomUpProposals(curve, { peakThreshold: 0.9 })).toHaveLength(0);
    const proposals = bottomUpProposals(curve, { peakThreshold: 0.08, minDuration: 3, maxDuration: 20 });
    for (const proposal of proposals) {
      expect(proposal.end - proposal.start).toBeGreaterThanOrEqual(3);
      expect(proposal.end - proposal.start).toBeLessThanOrEqual(20);
    }
  });
});

describe("范式评估", () => {
  it("两阶段候选数大幅少于滑窗，且仍然召回全部真值段", () => {
    const curve = buildMotionCurve();
    const sliding = evaluateProposals(slidingWindowProposals(curve, { threshold: 0.3 }), GROUND_TRUTH);
    const twoStage = evaluateProposals(twoStageProposals(curve, { threshold: 0.3 }), GROUND_TRUTH);
    expect(twoStage.proposals.length).toBeLessThan(sliding.proposals.length);
    expect(twoStage.recallAt05).toBe(1);
    expect(twoStage.meanBestIou).toBeGreaterThan(0.3);
  });

  it("空提案列表返回零指标", () => {
    const result = evaluateProposals([], GROUND_TRUTH);
    expect(result.proposals).toHaveLength(0);
    expect(result.meanBestIou).toBe(0);
    expect(result.recallAt05).toBe(0);
    expect(result.bestIouPerGt).toEqual([0, 0]);
  });
});
