/**
 * 时序动作定位沙盘（第6章 人体动作识别 · 视频动作定位小节）。
 *
 * 三种定位范式共用同一条「逐秒运动强度」信号，全部判定都可复算：
 * - 滑动窗口：多尺度窗口滑过时间轴，窗口平均运动能量超过阈值即判为动作（理想运动能量分类器）；
 * - 两阶段：先把相邻的正窗口合并成候选区间，再按运动能量细化边界（类比两阶段目标检测）；
 * - 自底向上（BSN 思想）：先给每一秒打「开始 / 结束」分（运动强度的一阶差分），再配对成候选区间。
 *
 * 评估全部用区间 IoU 对真值段真实计算，不伪造任何准确率数字。
 */

export const TIMELINE_SECONDS = 60;

export interface ActionSegment {
  start: number;
  end: number;
  label: string;
}

/** 教学时间轴上的两个真值动作段（秒）。 */
export const GROUND_TRUTH: ActionSegment[] = [
  { start: 8, end: 22, label: "投篮" },
  { start: 40, end: 52, label: "射箭" },
];

/** 合成逐秒运动强度：动作段内隆起、段外低噪声，确定性无随机。 */
export function buildMotionCurve(): number[] {
  return Array.from({ length: TIMELINE_SECONDS }, (_, index) => {
    const second = index + 1;
    let value = 0.12 + 0.06 * Math.sin(second * 1.7) + 0.04 * Math.sin(second * 0.7);
    for (const segment of GROUND_TRUTH) {
      const center = (segment.start + segment.end) / 2;
      value += 0.62 * Math.exp(-((second - center) ** 2) / (2 * 4.2 ** 2));
    }
    return Math.max(0, Math.min(1, value));
  });
}

export interface Proposal {
  start: number;
  end: number;
  score: number;
}

export interface StrategyResult {
  proposals: Proposal[];
  /** 每个真值段能找到的最佳提案 IoU。 */
  bestIouPerGt: number[];
  meanBestIou: number;
  /** 真值段中存在 IoU ≥ 0.5 提案的比例（提案召回）。 */
  recallAt05: number;
}

/** 区间 IoU（秒）。 */
export function iouSegments(a: { start: number; end: number }, b: { start: number; end: number }): number {
  const inter = Math.max(0, Math.min(a.end, b.end) - Math.max(a.start, b.start));
  if (inter <= 0) return 0;
  const union = (a.end - a.start) + (b.end - b.start) - inter;
  return union > 0 ? inter / union : 0;
}

/** 对所有提案做真实评估：每个真值段取最佳 IoU。 */
export function evaluateProposals(proposals: Proposal[], groundTruth: ActionSegment[]): StrategyResult {
  const bestIouPerGt = groundTruth.map((gt) =>
    proposals.reduce((best, proposal) => Math.max(best, iouSegments(proposal, gt)), 0),
  );
  const recallAt05 = groundTruth.filter((_, index) => bestIouPerGt[index]! >= 0.5).length / Math.max(1, groundTruth.length);
  const meanBestIou = bestIouPerGt.reduce((sum, value) => sum + value, 0) / Math.max(1, bestIouPerGt.length);
  return { proposals, bestIouPerGt, meanBestIou, recallAt05 };
}

export interface SlidingWindowOptions {
  /** 运动能量分类阈值。 */
  threshold: number;
  /** 窗口时长列表（秒）。 */
  scales?: number[];
  stride?: number;
}

export const DEFAULT_WINDOW_SCALES = [4, 8, 12];
const DEFAULT_STRIDE = 2;

/** 范式一：多尺度滑动窗口，窗口平均运动能量 ≥ 阈值即为正候选。 */
export function slidingWindowProposals(curve: number[], options: SlidingWindowOptions): Proposal[] {
  const scales = options.scales ?? DEFAULT_WINDOW_SCALES;
  const stride = options.stride ?? DEFAULT_STRIDE;
  const proposals: Proposal[] = [];
  for (const scale of scales) {
    for (let start = 0; start + scale <= TIMELINE_SECONDS; start += stride) {
      let sum = 0;
      for (let t = start; t < start + scale; t += 1) sum += curve[t]!;
      const score = sum / scale;
      if (score >= options.threshold) {
        proposals.push({ start, end: start + scale, score });
      }
    }
  }
  return proposals.sort((a, b) => b.score - a.score);
}

/** 把按分数排序的窗口合并成不相交的粗区间：先取最高分窗口，吞掉与其重叠的其余窗口。 */
export function mergeProposals(proposals: Proposal[]): Proposal[] {
  const merged: Proposal[] = [];
  for (const proposal of [...proposals].sort((a, b) => a.start - b.start || b.end - a.end)) {
    const last = merged[merged.length - 1];
    if (last && proposal.start <= last.end) {
      last.end = Math.max(last.end, proposal.end);
      last.score = Math.max(last.score, proposal.score);
    } else {
      merged.push({ ...proposal });
    }
  }
  return merged.sort((a, b) => b.score - a.score);
}

/**
 * 阶段二：把区间边界修正到「运动能量 ≥ 阈值」的等值线——先向内修剪低于阈值的
 * 两端，再向外延伸仍然达标的相邻秒，对应两阶段定位的「分类 + 边界回归」。
 */
export function refineBoundaries(proposal: Proposal, curve: number[], threshold: number): Proposal {
  let start = proposal.start;
  let end = proposal.end;
  while (start < end - 1 && curve[start]! < threshold) start += 1;
  while (end > start + 1 && curve[end - 1]! < threshold) end -= 1;
  while (start > 0 && curve[start - 1]! >= threshold) start -= 1;
  while (end < TIMELINE_SECONDS && curve[end]! >= threshold) end += 1;
  return { ...proposal, start, end };
}

/** 范式二：两阶段 —— 正窗口合并成候选区间 + 边界细化。 */
export function twoStageProposals(curve: number[], options: SlidingWindowOptions): Proposal[] {
  const windows = slidingWindowProposals(curve, options);
  const merged = mergeProposals(windows);
  return merged.map((proposal) => refineBoundaries(proposal, curve, options.threshold));
}

export interface BottomUpOptions {
  /** 开始/结束分的峰值阈值（0..1）。 */
  peakThreshold: number;
  /** 候选区间允许的最短/最长时长（秒）。 */
  minDuration?: number;
  maxDuration?: number;
}

function localMaxima(scores: number[], threshold: number): { index: number; value: number }[] {
  const peaks: { index: number; value: number }[] = [];
  for (let index = 1; index < scores.length - 1; index += 1) {
    const value = scores[index]!;
    if (value >= threshold && value >= scores[index - 1]! && value >= scores[index + 1]!) {
      const previous = peaks[peaks.length - 1];
      // 相邻峰值只保留更高者，避免同一段反复触发
      if (previous && index - previous.index <= 2) {
        if (value > previous.value) peaks[peaks.length - 1] = { index, value };
      } else {
        peaks.push({ index, value });
      }
    }
  }
  return peaks;
}

/** 范式三：自底向上 —— 一阶差分打开始/结束分，峰内配对生成候选区间（BSN 思想）。 */
export function bottomUpProposals(curve: number[], options: BottomUpOptions): Proposal[] {
  const minDuration = options.minDuration ?? 3;
  const maxDuration = options.maxDuration ?? 20;
  const startScore = curve.map((value, index) => (index === 0 ? 0 : value - curve[index - 1]!));
  const endScore = curve.map((value, index) => (index === 0 ? 0 : curve[index - 1]! - value));
  const starts = localMaxima(startScore, options.peakThreshold);
  const ends = localMaxima(endScore, options.peakThreshold);
  const proposals: Proposal[] = [];
  for (const startPeak of starts) {
    // 与最近邻的结束峰配对：结束必须在本段动作内（能量先升后降）
    const endPeak = ends
      .map((item) => ({ ...item, distance: item.index - startPeak.index }))
      .filter((item) => item.distance >= minDuration && item.distance <= maxDuration)
      .sort((a, b) => a.distance - b.distance)[0];
    if (!endPeak) continue;
    proposals.push({
      start: startPeak.index,
      end: endPeak.index,
      score: Math.min(startPeak.value, endPeak.value),
    });
  }
  return proposals.sort((a, b) => b.score - a.score);
}
