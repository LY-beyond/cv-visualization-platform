/**
 * MeanShift 单目标跟踪教学引擎（第7章 目标跟踪 · 经典无参数跟踪）。
 *
 * 场景是 96×96 的确定性合成图：
 * - 目标色块：中心 (cx, cy)、半径 13，颜色 = targetColor（核心区颜色精确等于目标色，便于验证权重图）；
 * - 背景：底色 bgColor + 3 个颜色互不相同的背景色块（其中第一个最接近目标颜色，是「背景局部极大」陷阱）；
 * - 低频纹理：正弦叠加，确定性，不需要随机数。
 *
 * 权重图 w 由「像素颜色与目标颜色的高斯似然」真实计算：
 *   w(p) = exp(-||I(p) - targetColor||² / (2σ²))
 * 跟踪阶段在矩形窗口内用 w 做加权质心迭代（MeanShift 的加权质心近似），
 * 每步质心即新的窗口中心，直到位移小于容差或达到迭代上限。
 *
 * 目标真实位置由 targetShift 控制：位移越大，目标越容易跳出初始窗口；
 * 此时窗口只能看到背景（或背景中颜色接近目标的局部极大），质心被拉到错误位置，跟踪失败。
 */

export const SCENE_SIZE = 96;
export const TARGET_RADIUS = 13;
export const TARGET_HOME = { x: 40, y: 42 };
export const WINDOW_START = { x: 34.5, y: 36 };

export type ColorTriplet = readonly [number, number, number];

export const TARGET_COLOR: ColorTriplet = [236, 92, 56];
export const BACKGROUND_COLOR: ColorTriplet = [48, 60, 92];

interface BackgroundBlob {
  x: number;
  y: number;
  radius: number;
  /** 向目标颜色混合的比例：越大越像目标，越容易成为颜色模型的陷阱 */
  mix: number;
}

/** 背景色块：第一个最像目标颜色，是「窗口落入背景局部极大」的失败机制。 */
const BACKGROUND_BLOBS: BackgroundBlob[] = [
  { x: 30, y: 52, radius: 13, mix: 0.55 },
  { x: 68, y: 16, radius: 14, mix: 0.5 },
  { x: 80, y: 80, radius: 12, mix: 0.62 },
];

export interface Point {
  x: number;
  y: number;
}

/** 目标真实中心：档位 0 时就在 TARGET_HOME，随 targetShift 沿右下方向移动。 */
export function targetCenter(targetShift: number): Point {
  return { x: TARGET_HOME.x + 0.82 * targetShift, y: TARGET_HOME.y + 0.58 * targetShift };
}

/** 颜色模型的陷阱位置（最接近目标颜色的背景色块中心）。 */
export const COLOR_DISTRACTOR: Point = { x: BACKGROUND_BLOBS[0]!.x, y: BACKGROUND_BLOBS[0]!.y };

function softMask(distance: number, radius: number, feather = 4): number {
  if (distance <= radius - feather) return 1;
  if (distance >= radius) return 0;
  const t = (radius - distance) / feather;
  return t * t * (3 - 2 * t);
}

function mixColor(from: ColorTriplet, to: ColorTriplet, weight: number): ColorTriplet {
  return [
    from[0] + (to[0] - from[0]) * weight,
    from[1] + (to[1] - from[1]) * weight,
    from[2] + (to[2] - from[2]) * weight,
  ];
}

function clampChannel(value: number): number {
  return Math.max(0, Math.min(255, value));
}

/** 确定性像素颜色：背景色块 → 低频纹理 → 目标色块（核心区精确等于目标色）。 */
function sceneColor(x: number, y: number, target: Point, targetColor: ColorTriplet, bgColor: ColorTriplet): ColorTriplet {
  let color: ColorTriplet = bgColor;
  for (const blob of BACKGROUND_BLOBS) {
    const mask = softMask(Math.hypot(x - blob.x, y - blob.y), blob.radius);
    if (mask <= 0) continue;
    color = mixColor(color, mixColor(bgColor, targetColor, blob.mix), mask);
  }
  const texture = 9 * Math.sin(x * 0.37 + y * 0.21) + 6 * Math.cos(x * 0.11 - y * 0.29);
  const textured: ColorTriplet = [
    clampChannel(color[0] + texture),
    clampChannel(color[1] + texture * 0.8),
    clampChannel(color[2] + texture * 0.6),
  ];
  const targetMask = softMask(Math.hypot(x - target.x, y - target.y), TARGET_RADIUS);
  return mixColor(textured, targetColor, targetMask);
}

export interface ConfidenceMapOptions {
  /** 颜色似然的高斯 σ（RGB 欧氏距离尺度）。 */
  sigmaColor: number;
  targetColor?: ColorTriplet;
  bgColor?: ColorTriplet;
  /** 目标真实位置偏移（px），只影响场景里的目标色块位置。 */
  targetShift?: number;
}

export interface ConfidenceMap {
  size: number;
  /** 长度 size×size 的权重图，按行展开，取值 [0, 1]。 */
  weights: number[];
  sigmaColor: number;
  targetCenter: Point;
  /** 权重图中的最大值（目标核心处为 1）。 */
  maxWeight: number;
}

/** 由「像素颜色与目标颜色的高斯似然」构建 MeanShift 的权重图。 */
export function buildConfidenceMap({
  sigmaColor,
  targetColor = TARGET_COLOR,
  bgColor = BACKGROUND_COLOR,
  targetShift = 0,
}: ConfidenceMapOptions): ConfidenceMap {
  const center = targetCenter(targetShift);
  const sigma = Math.max(1, sigmaColor);
  const denom = 2 * sigma * sigma;
  const weights = new Array<number>(SCENE_SIZE * SCENE_SIZE);
  let maxWeight = 0;
  for (let y = 0; y < SCENE_SIZE; y += 1) {
    for (let x = 0; x < SCENE_SIZE; x += 1) {
      const color = sceneColor(x, y, center, targetColor, bgColor);
      const dr = color[0] - targetColor[0];
      const dg = color[1] - targetColor[1];
      const db = color[2] - targetColor[2];
      const weight = Math.exp(-(dr * dr + dg * dg + db * db) / denom);
      weights[y * SCENE_SIZE + x] = weight;
      if (weight > maxWeight) maxWeight = weight;
    }
  }
  return { size: SCENE_SIZE, weights, sigmaColor: sigma, targetCenter: center, maxWeight };
}

export interface MeanShiftOptions {
  startX?: number;
  startY?: number;
  /** 窗口边长（px）。 */
  bandwidth: number;
  sigmaColor: number;
  targetShift: number;
  maxIterations?: number;
  /** 相邻两步质心位移小于该值即认为收敛（px）。 */
  tolerance?: number;
}

export interface MeanShiftResult {
  /** 窗口中心轨迹：首项为初始中心，之后每步一个质心。 */
  trajectory: Point[];
  /** 每次迭代产生的位移。 */
  displacements: number[];
  steps: number;
  converged: boolean;
  final: Point;
  trueCenter: Point;
  /** 最终位置与真实中心的欧氏距离（px）。 */
  error: number;
  /** 最终窗口内的权重和（越小说明窗口里几乎没有目标颜色的像素）。 */
  weightSum: number;
  bandwidth: number;
}

/** 窗口加权质心迭代（MeanShift 的矩形窗口近似）。 */
export function meanShiftTrack(options: MeanShiftOptions): MeanShiftResult {
  const bandwidth = Math.max(2, options.bandwidth);
  const trueCenter = targetCenter(options.targetShift);
  const { weights } = buildConfidenceMap({ sigmaColor: options.sigmaColor, targetShift: options.targetShift });
  const half = bandwidth / 2;
  const maxIterations = options.maxIterations ?? 24;
  const tolerance = options.tolerance ?? 0.08;

  let current: Point = { x: options.startX ?? WINDOW_START.x, y: options.startY ?? WINDOW_START.y };
  const trajectory: Point[] = [current];
  const displacements: number[] = [];
  let steps = 0;
  let converged = false;
  let weightSum = 0;

  for (let iter = 0; iter < maxIterations; iter += 1) {
    const x0 = Math.max(0, Math.round(current.x - half));
    const x1 = Math.min(SCENE_SIZE - 1, Math.round(current.x + half));
    const y0 = Math.max(0, Math.round(current.y - half));
    const y1 = Math.min(SCENE_SIZE - 1, Math.round(current.y + half));
    let total = 0;
    let sumX = 0;
    let sumY = 0;
    for (let y = y0; y <= y1; y += 1) {
      for (let x = x0; x <= x1; x += 1) {
        const weight = weights[y * SCENE_SIZE + x]!;
        if (weight <= 0) continue;
        total += weight;
        sumX += weight * x;
        sumY += weight * y;
      }
    }
    steps += 1;
    weightSum = total;
    if (total < 1e-9) break;
    const next: Point = { x: sumX / total, y: sumY / total };
    const shift = Math.hypot(next.x - current.x, next.y - current.y);
    displacements.push(shift);
    trajectory.push(next);
    current = next;
    if (shift < tolerance) {
      converged = true;
      break;
    }
  }

  const final = { x: current.x, y: current.y };
  return {
    trajectory,
    displacements,
    steps,
    converged,
    final,
    trueCenter,
    error: Math.hypot(final.x - trueCenter.x, final.y - trueCenter.y),
    weightSum,
    bandwidth,
  };
}
