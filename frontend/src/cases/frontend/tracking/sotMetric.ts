/**
 * 单目标跟踪（SOT）评价指标实验台（第7章 目标跟踪 · 评价指标小节）。
 *
 * 仿真一条真值轨迹与一条预测轨迹（确定性随机种子），再对两条轨迹真实计算：
 * - 逐帧 IoU 与中心位置误差 CLE；
 * - Success 曲线（IoU 阈值 0→1 的成功率）与 AUC（曲线下面积，梯形积分）；
 * - SR@0.5 与 Precision@20px（CLE 小于 20px 的帧占比；SOT 语境的 Precision ≠ 分类精确率）。
 *
 * 轨迹是仿真教学数据，但指标公式全部真实可复算，页面已明确标注「仿真」。
 */

/** 确定性伪随机（mulberry32），保证每次运行结果一致可测。 */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function iouBoxes(a: Box, b: Box): number {
  const interW = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const interH = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = interW * interH;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

export function centerError(a: Box, b: Box): number {
  return Math.hypot(a.x + a.w / 2 - (b.x + b.w / 2), a.y + a.h / 2 - (b.y + b.h / 2));
}

export interface SotParams {
  /** 观测噪声 σ（像素）。 */
  noise: number;
  /** 每帧漂移（像素）。 */
  drift: number;
  /** 遮挡起始帧（0 基）。 */
  occlusionStart: number;
  /** 遮挡持续帧数。 */
  occlusionLength: number;
  frames?: number;
}

export interface SuccessPoint {
  threshold: number;
  sr: number;
}

export interface SotResult {
  iouSeries: number[];
  cleSeries: number[];
  successCurve: SuccessPoint[];
  /** Success 曲线下面积（0..1）。 */
  auc: number;
  srAt05: number;
  precisionAt20: number;
  meanIou: number;
}

const DEFAULT_FRAMES = 100;
const CANVAS_W = 320;
const CANVAS_H = 240;
const BOX_SIZE = 56;
const SUCCESS_THRESHOLDS = 21;

/** 真值轨迹：平滑正弦路径（确定性）。 */
export function groundTruthBoxes(frames: number): Box[] {
  return Array.from({ length: frames }, (_, t) => ({
    x: CANVAS_W / 2 - BOX_SIZE / 2 + 90 * Math.sin((2 * Math.PI * t) / frames),
    y: CANVAS_H / 2 - BOX_SIZE / 2 + 55 * Math.sin((4 * Math.PI * t) / frames + 1.1),
    w: BOX_SIZE,
    h: BOX_SIZE,
  }));
}

/** 预测轨迹：真值 + 恒定漂移 + 噪声；遮挡期间误差按帧累积，结束后重新捕获。 */
export function predictedBoxes(gt: Box[], params: SotParams): Box[] {
  const random = mulberry32(20260203);
  let occlusionError = 0;
  return gt.map((truth, t) => {
    const occluding = params.occlusionLength > 0 && t >= params.occlusionStart && t < params.occlusionStart + params.occlusionLength;
    if (occluding) {
      occlusionError = Math.min(160, occlusionError + 5);
    } else if (occlusionError > 0) {
      // 重新捕获：误差一次性回落，但保留一次较大的抖动
      occlusionError = 0;
    }
    const drift = params.drift * t;
    const gaussian = () => (random() + random() + random() + random() - 2) * 1.2;
    return {
      x: truth.x + drift + gaussian() * params.noise + occlusionError * 0.8,
      y: truth.y + drift * 0.6 + gaussian() * params.noise + occlusionError * 0.5,
      w: BOX_SIZE,
      h: BOX_SIZE,
    };
  });
}

function trapezoidAuc(points: SuccessPoint[]): number {
  let area = 0;
  for (let index = 1; index < points.length; index += 1) {
    const x0 = points[index - 1]!.threshold;
    const x1 = points[index]!.threshold;
    area += ((points[index - 1]!.sr + points[index]!.sr) / 2) * (x1 - x0);
  }
  return area;
}

/** 完整指标计算：仿真两条轨迹并统计全部 SOT 指标。 */
export function evaluateTracking(params: SotParams): SotResult {
  const frames = params.frames ?? DEFAULT_FRAMES;
  const gt = groundTruthBoxes(frames);
  const pred = predictedBoxes(gt, params);
  const iouSeries = gt.map((truth, t) => iouBoxes(truth, pred[t]!));
  const cleSeries = gt.map((truth, t) => centerError(truth, pred[t]!));
  const successCurve: SuccessPoint[] = Array.from({ length: SUCCESS_THRESHOLDS }, (_, index) => {
    const threshold = index / (SUCCESS_THRESHOLDS - 1);
    const sr = iouSeries.filter((value) => value >= threshold).length / frames;
    return { threshold, sr };
  });
  return {
    iouSeries,
    cleSeries,
    successCurve,
    auc: trapezoidAuc(successCurve),
    srAt05: iouSeries.filter((value) => value >= 0.5).length / frames,
    precisionAt20: cleSeries.filter((value) => value <= 20).length / frames,
    meanIou: iouSeries.reduce((sum, value) => sum + value, 0) / frames,
  };
}
