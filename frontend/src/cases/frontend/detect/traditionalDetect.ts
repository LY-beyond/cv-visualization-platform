/**
 * 传统目标检测实验台引擎（第5章 传统检测 · 滑窗 / 模板匹配）。
 *
 * 全部数值由确定性合成场景真实计算，不使用随机数：
 * - syntheticScene 生成 96×96 灰度场景（低频纹理 + 细噪声 + 一个环形或方块目标）；
 * - nccTemplateMatch 做滑窗零均值归一化互相关（NCC），返回响应图、真实滑窗次数与峰值；
 * - integralImage / rectSum 提供 O(1) 矩形求和，用于对比逐像素求和的运算量；
 * - detectCandidates 组合多尺度滑窗 + 阈值 + 简单 NMS，输出候选框、最佳候选的 IoU 与计算代价。
 *
 * 场景是教学仿真数据，但每一步计算都可在页面复算。
 */

export const SCENE_SIZE = 96;
export const TEMPLATE_SIZE = 16;
/** NMS 去重使用的固定 IoU 阈值。 */
export const DETECT_NMS_IOU = 0.3;
/**
 * 多尺度滑窗使用的模板尺寸因子：16 / 20 / 24 像素三种窗口，
 * 对应「刚好裹住目标」「偏大」「更大」的三个尺度。
 */
export const SCALE_FACTORS = [1, 1.25, 1.5];

export type SceneShape = "ring" | "square";

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Scene {
  image: number[][];
  target: Box;
  shape: SceneShape;
  scale: number;
}

/** 确定性伪随机（mulberry32），仅用于生成固定纹理，不用于交互逻辑。 */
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

function smoothstep(edge0: number, edge1: number, value: number): number {
  if (edge1 <= edge0) return value >= edge1 ? 1 : 0;
  const t = Math.max(0, Math.min(1, (value - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

const clamp01 = (value: number) => Math.max(0, Math.min(1, value));

const TARGET_CX = 48;
const TARGET_CY = 48;

/** 把低频噪声网格按双线性插值采样到 [0,1]。 */
function sampleCoarse(coarse: number[][], gridX: number, gridY: number): number {
  const height = coarse.length;
  const width = coarse[0].length;
  const x = Math.max(0, Math.min(width - 1.001, gridX));
  const y = Math.max(0, Math.min(height - 1.001, gridY));
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = x - x0;
  const fy = y - y0;
  const top = coarse[y0][x0] * (1 - fx) + coarse[y0][x1] * fx;
  const bottom = coarse[y1][x0] * (1 - fx) + coarse[y1][x1] * fx;
  return top * (1 - fy) + bottom * fy;
}

/** 目标几何：环形用中心半径 + 环厚，方块用边长（均为像素）。 */
function targetGeometry(shape: SceneShape, scale: number) {
  if (shape === "ring") {
    const radius = 6.2 * scale;
    const thickness = 3.2 * scale;
    const outer = radius + thickness / 2;
    return {
      radius,
      thickness,
      side: 0,
      box: { x: TARGET_CX - outer, y: TARGET_CY - outer, w: outer * 2, h: outer * 2 },
    };
  }
  const side = 15 * scale;
  return {
    radius: 0,
    thickness: 0,
    side,
    box: { x: TARGET_CX - side / 2, y: TARGET_CY - side / 2, w: side, h: side },
  };
}

/** 目标像素权重（0~1，带 1px 软边），供场景与理想模板共用。 */
function targetWeight(shape: SceneShape, scale: number, x: number, y: number): number {
  const geometry = targetGeometry(shape, scale);
  const dx = x + 0.5 - TARGET_CX;
  const dy = y + 0.5 - TARGET_CY;
  if (shape === "ring") {
    const distance = Math.hypot(dx, dy);
    const inner = smoothstep(
      geometry.radius - geometry.thickness / 2 - 0.7,
      geometry.radius - geometry.thickness / 2 + 0.7,
      distance,
    );
    const outer = 1 - smoothstep(
      geometry.radius + geometry.thickness / 2 - 0.7,
      geometry.radius + geometry.thickness / 2 + 0.7,
      distance,
    );
    return inner * outer;
  }
  const chebyshev = Math.max(Math.abs(dx), Math.abs(dy));
  return 1 - smoothstep(geometry.side / 2 - 0.9, geometry.side / 2 + 0.9, chebyshev);
}

/**
 * 生成确定性灰度场景：低频纹理 + 竖向亮度起伏 + 细噪声，再叠加一个环形或方块目标。
 * 目标固定在 (44, 52)，便于把 NCC 峰值与真值框对齐比较。
 */
function sceneWithSeed(shape: SceneShape, scale: number, seed: number): Scene {
  const random = mulberry32(seed);
  const cell = 8;
  const coarseSize = SCENE_SIZE / cell;
  const coarse: number[][] = Array.from({ length: coarseSize }, () =>
    Array.from({ length: coarseSize }, () => random()),
  );
  const image: number[][] = [];
  for (let y = 0; y < SCENE_SIZE; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < SCENE_SIZE; x += 1) {
      const blob = (sampleCoarse(coarse, x / cell, y / cell) - 0.5) * 0.12;
      const stripes = 0.03 * Math.sin(x / 6.5) * Math.cos(y / 19);
      const grain = (random() - 0.5) * 0.04;
      const base = 0.44 + blob + stripes + grain;
      const weight = targetWeight(shape, scale, x, y);
      row.push(clamp01(base * (1 - weight) + 0.93 * weight));
    }
    image.push(row);
  }
  return { image, target: targetGeometry(shape, scale).box, shape, scale };
}

export function syntheticScene({ shape, scale }: { shape: SceneShape; scale: number }): Scene {
  return sceneWithSeed(shape, scale, shape === "ring" ? 20260501 : 20260502);
}

/**
 * 构造理想模板：与目标同构（环形 / 方块），但几何略有差异（环半径 5.7 而目标是 6.2，
 * 方块边长也略小），因此真实场景上的 NCC 峰值约 0.84 而不是 1，阈值滑块才有区分度。
 * 模板按 size/16 等比缩放，供多尺度滑窗使用。
 */
export function buildTemplate({
  shape,
  size = TEMPLATE_SIZE,
}: {
  shape: SceneShape;
  size?: number;
}): number[][] {
  const side = Math.max(6, Math.round(size));
  const k = side / TEMPLATE_SIZE;
  const center = (side - 1) / 2;
  const radius = 5.7 * k;
  const thickness = 3.0 * k;
  const half = 7.0 * k;
  const template: number[][] = [];
  for (let y = 0; y < side; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < side; x += 1) {
      const dx = x - center;
      const dy = y - center;
      let weight: number;
      if (shape === "ring") {
        const distance = Math.hypot(dx, dy);
        const inner = smoothstep(radius - thickness / 2 - 0.7, radius - thickness / 2 + 0.7, distance);
        const outer = 1 - smoothstep(radius + thickness / 2 - 0.7, radius + thickness / 2 + 0.7, distance);
        weight = inner * outer;
      } else {
        const chebyshev = Math.max(Math.abs(dx), Math.abs(dy));
        weight = 1 - smoothstep(half - 0.8, half + 0.8, chebyshev);
      }
      row.push(0.45 * (1 - weight) + 0.93 * weight);
    }
    template.push(row);
  }
  return template;
}

export interface NccPeak {
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
}

export interface NccResult {
  /** 响应图：行 = y 方向的滑窗序号，列 = x 方向。 */
  response: number[][];
  /** 真实滑窗次数（每个位置只算一次）。 */
  windows: number;
  /** 单轴滑窗位置数。 */
  positions: number;
  stride: number;
  templateSize: number;
  /** 非极大抑制后的局部峰值，按分数降序。 */
  peaks: NccPeak[];
}

/**
 * 滑窗归一化互相关（零均值、单位方差归一化）。
 * NCC = Σ(T−μT)(W−μW) / sqrt(Σ(T−μT)² · Σ(W−μW)²)，取值范围 [−1, 1]。
 */
export function nccTemplateMatch(
  scene: number[][],
  template: number[][],
  { stride }: { stride: number },
): NccResult {
  const sceneH = scene.length;
  const sceneW = scene[0].length;
  const tplH = template.length;
  const tplW = template[0].length;
  const step = Math.max(1, Math.round(stride));
  const positionsY = Math.max(0, Math.floor((sceneH - tplH) / step) + 1);
  const positionsX = Math.max(0, Math.floor((sceneW - tplW) / step) + 1);

  const pixels = tplH * tplW;
  let sumT = 0;
  let sumTSq = 0;
  for (const row of template) {
    for (const value of row) {
      sumT += value;
      sumTSq += value * value;
    }
  }
  const templateVar = sumTSq - (sumT * sumT) / pixels;

  const response: number[][] = [];
  for (let rowIndex = 0; rowIndex < positionsY; rowIndex += 1) {
    const row: number[] = [];
    const y0 = rowIndex * step;
    for (let columnIndex = 0; columnIndex < positionsX; columnIndex += 1) {
      const x0 = columnIndex * step;
      let sumW = 0;
      let sumWSq = 0;
      let cross = 0;
      for (let ty = 0; ty < tplH; ty += 1) {
        const sceneRow = scene[y0 + ty];
        const tplRow = template[ty];
        for (let tx = 0; tx < tplW; tx += 1) {
          const windowValue = sceneRow[x0 + tx];
          const tplValue = tplRow[tx];
          sumW += windowValue;
          sumWSq += windowValue * windowValue;
          cross += windowValue * tplValue;
        }
      }
      const windowVar = sumWSq - (sumW * sumW) / pixels;
      const denominator = Math.sqrt(Math.max(0, templateVar) * Math.max(0, windowVar));
      row.push(denominator > 1e-9 ? (cross - (sumT * sumW) / pixels) / denominator : 0);
    }
    response.push(row);
  }

  return {
    response,
    windows: positionsX * positionsY,
    positions: positionsX,
    stride: step,
    templateSize: tplW,
    peaks: extractPeaks(response, step, tplW, tplH),
  };
}

/** 响应图上的局部极大值：3×3 邻域内最大，再按模板尺寸做间距抑制。 */
function extractPeaks(
  response: number[][],
  stride: number,
  tplW: number,
  tplH: number,
): NccPeak[] {
  const rows = response.length;
  const columns = rows > 0 ? response[0].length : 0;
  const candidates: NccPeak[] = [];
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      const value = response[r][c];
      if (value <= 0) continue;
      let isMax = true;
      for (let dr = -1; dr <= 1 && isMax; dr += 1) {
        for (let dc = -1; dc <= 1; dc += 1) {
          if (dr === 0 && dc === 0) continue;
          const rr = r + dr;
          const cc = c + dc;
          if (rr < 0 || rr >= rows || cc < 0 || cc >= columns) continue;
          if (response[rr][cc] > value) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) {
        candidates.push({ x: c * stride, y: r * stride, w: tplW, h: tplH, score: value });
      }
    }
  }
  candidates.sort((a, b) => b.score - a.score || a.y - b.y || a.x - b.x);
  const separation = Math.max(4, Math.round(tplW / 2));
  const peaks: NccPeak[] = [];
  for (const candidate of candidates) {
    const crowded = peaks.some(
      (peak) =>
        Math.abs(peak.x - candidate.x) < separation && Math.abs(peak.y - candidate.y) < separation,
    );
    if (!crowded) peaks.push(candidate);
    if (peaks.length >= 6) break;
  }
  return peaks;
}

/** 积分图：ii[y][x] = 左上角 (0,0) 到 (x−1,y−1) 的像素和，尺寸 (H+1)×(W+1)。 */
export function integralImage(scene: number[][]): number[][] {
  const height = scene.length;
  const width = scene[0].length;
  const ii: number[][] = Array.from({ length: height + 1 }, () => new Array<number>(width + 1).fill(0));
  for (let y = 1; y <= height; y += 1) {
    for (let x = 1; x <= width; x += 1) {
      ii[y][x] = scene[y - 1][x - 1] + ii[y - 1][x] + ii[y][x - 1] - ii[y - 1][x - 1];
    }
  }
  return ii;
}

/** 用积分图求矩形和，区域为 [x0,x1) × [y0,y1)，只需 4 次查表与 3 次加减。 */
export function rectSum(ii: number[][], x0: number, y0: number, x1: number, y1: number): number {
  const maxY = ii.length - 1;
  const maxX = ii[0].length - 1;
  const xa = Math.max(0, Math.min(maxX, Math.round(x0)));
  const xb = Math.max(0, Math.min(maxX, Math.round(x1)));
  const ya = Math.max(0, Math.min(maxY, Math.round(y0)));
  const yb = Math.max(0, Math.min(maxY, Math.round(y1)));
  return ii[yb][xb] - ii[ya][xb] - ii[yb][xa] + ii[ya][xa];
}

export interface RectRegion {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/**
 * 对比「逐像素求和」与「积分图 4 次查表」的运算次数：
 * 直接求和需要 Σ 面积 次加法；积分图每个矩形固定 4 次访存 + 3 次加减（按 4 计），
 * 另需一次性支付 H×W 的积分图构建成本。
 */
export function compareSumCost(
  scene: number[][],
  regions: RectRegion[],
): { directOps: number; integralOps: number; buildOps: number; speedup: number } {
  const directOps = regions.reduce(
    (sum, region) => sum + Math.abs(region.x1 - region.x0) * Math.abs(region.y1 - region.y0),
    0,
  );
  const integralOps = regions.length * 4;
  const buildOps = scene.length * scene[0].length;
  return {
    directOps,
    integralOps,
    buildOps,
    speedup: integralOps > 0 ? directOps / integralOps : 0,
  };
}

export interface Candidate {
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
  /** 第几个尺度（1 起），对应 SCALE_FACTORS[scale−1]。 */
  scale: number;
}

export interface ScalePeak {
  scale: number;
  size: number;
  /** 该尺度上的最高 NCC 响应。 */
  peak: number;
  windows: number;
}

export interface DetectResult {
  /** 经 NMS 去重后的候选框。 */
  candidates: Candidate[];
  /** 阈值筛选后、NMS 之前的高分窗口数。 */
  rawCount: number;
  /** 单尺度滑窗次数（第一个尺度）。 */
  windowsPerScale: number;
  scales: number;
  /**
   * 计算代价 = 各尺度真实滑窗次数之和；
   * 模板尺寸相同时即「单尺度窗口数 × 尺度数」。
   */
  cost: number;
  /** 每个尺度的最高响应，用于说明「只有与目标尺寸匹配的尺度才强响应」。 */
  scalePeaks: ScalePeak[];
  best: Candidate | null;
  /** 最佳候选与真值框的 IoU。 */
  bestIou: number;
  target: Box;
  stride: number;
  threshold: number;
}

function iou(a: Box, b: Box): number {
  const ix1 = Math.max(a.x, b.x);
  const iy1 = Math.max(a.y, b.y);
  const ix2 = Math.min(a.x + a.w, b.x + b.w);
  const iy2 = Math.min(a.y + a.h, b.y + b.h);
  const intersection = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const union = a.w * a.h + b.w * b.h - intersection;
  return union > 0 ? intersection / union : 0;
}

export { iou as iouOfBoxes };

const sceneCache = new Map<string, Scene>();

function cachedScene(shape: SceneShape): Scene {
  const key = `${shape}`;
  const cached = sceneCache.get(key);
  if (cached) return cached;
  const scene = syntheticScene({ shape, scale: 1 });
  sceneCache.set(key, scene);
  return scene;
}

/** 简单 NMS：按分数降序保留，与已保留框 IoU 超过阈值的框被抑制。 */
function simpleNms(candidates: Candidate[], threshold: number): Candidate[] {
  const ordered = [...candidates].sort((a, b) => b.score - a.score || a.y - b.y || a.x - b.x);
  const kept: Candidate[] = [];
  for (const candidate of ordered) {
    const overlapped = kept.some((other) => iou(candidate, other) > threshold);
    if (!overlapped) kept.push(candidate);
  }
  return kept;
}

/**
 * 多尺度滑窗检测：模板按 SCALE_FACTORS 等比缩放，逐尺度做 NCC，
 * 分数超过阈值即成为候选，最后用固定 IoU 的 NMS 去重。
 */
export function detectCandidates({
  stride,
  threshold,
  scales,
  shape = "ring",
}: {
  stride: number;
  threshold: number;
  scales: number;
  shape?: SceneShape;
}): DetectResult {
  const scene = cachedScene(shape);
  const scaleCount = Math.max(1, Math.min(SCALE_FACTORS.length, Math.round(scales)));
  const step = Math.max(1, Math.round(stride));
  const candidates: Candidate[] = [];
  const scalePeaks: ScalePeak[] = [];
  let windowsPerScale = 0;
  let cost = 0;
  for (let index = 0; index < scaleCount; index += 1) {
    const factor = SCALE_FACTORS[index];
    const size = Math.max(8, Math.round(TEMPLATE_SIZE * factor));
    const template = buildTemplate({ shape, size });
    const result = nccTemplateMatch(scene.image, template, { stride: step });
    if (index === 0) windowsPerScale = result.windows;
    cost += result.windows;
    let peak = 0;
    for (let r = 0; r < result.response.length; r += 1) {
      for (let c = 0; c < result.response[r].length; c += 1) {
        const score = result.response[r][c];
        if (score > peak) peak = score;
        if (score >= threshold) {
          candidates.push({
            x: c * result.stride,
            y: r * result.stride,
            w: size,
            h: size,
            score,
            scale: index + 1,
          });
        }
      }
    }
    scalePeaks.push({ scale: index + 1, size, peak, windows: result.windows });
  }
  const kept = simpleNms(candidates, DETECT_NMS_IOU);
  const best = kept[0] ?? null;
  return {
    candidates: kept,
    rawCount: candidates.length,
    windowsPerScale,
    scales: scaleCount,
    cost,
    scalePeaks,
    best,
    bestIou: best ? iou(best, scene.target) : 0,
    target: scene.target,
    stride: step,
    threshold,
  };
}
