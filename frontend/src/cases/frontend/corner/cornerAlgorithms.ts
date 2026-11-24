/**
 * 角点检测算法（浏览器端）：Harris 结构张量响应、FAST 圆周连续判定、SIFT 简化版
 * （关键点 + 主方向 + 128 维描述子示意）。
 */

import { gaussianBlur, sobelGradients, type GradientField } from "../shared/imageUtil";

export interface Corner {
  x: number;
  y: number;
  score: number;
}

export interface SiftKey extends Corner {
  angle: number; // 弧度
  mag: number;
  descriptor: number[]; // 128
}

/** Harris 响应 R = det(M) − k·trace(M)²，结构张量 M 用高斯窗口聚合。 */
export function harrisResponse(gray: Float32Array, w: number, h: number, sigma: number, k = 0.04): {
  R: Float32Array;
  field: GradientField;
} {
  const blur = gaussianBlur(gray, w, h, sigma);
  const field = sobelGradients(blur, w, h);
  const n = w * h;
  const sxx = new Float32Array(n);
  const sxy = new Float32Array(n);
  const syy = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    sxx[i] = field.gx[i] * field.gx[i];
    sxy[i] = field.gx[i] * field.gy[i];
    syy[i] = field.gy[i] * field.gy[i];
  }
  const ws = Math.max(0.8, sigma * 1.6);
  const Sxx = gaussianBlur(sxx, w, h, ws);
  const Sxy = gaussianBlur(sxy, w, h, ws);
  const Syy = gaussianBlur(syy, w, h, ws);
  const R = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const det = Sxx[i] * Syy[i] - Sxy[i] * Sxy[i];
    const trace = Sxx[i] + Syy[i];
    R[i] = det - k * trace * trace;
  }
  return { R, field };
}

/** 局部极大值非极大值抑制，返回高于阈值的角点。 */
export function nonMaxCorners(response: Float32Array, w: number, h: number, threshold: number, radius: number): Corner[] {
  const r = Math.max(1, Math.round(radius));
  const corners: Corner[] = [];
  for (let y = r; y < h - r; y += 1) {
    for (let x = r; x < w - r; x += 1) {
      const i = y * w + x;
      const v = response[i];
      if (v <= threshold) continue;
      let localMax = true;
      for (let dy = -r; dy <= r && localMax; dy += 1) {
        for (let dx = -r; dx <= r; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          if (response[(y + dy) * w + (x + dx)] > v) {
            localMax = false;
            break;
          }
        }
      }
      if (localMax) corners.push({ x, y, score: v });
    }
  }
  corners.sort((a, b) => b.score - a.score);
  return corners;
}

const CIRCLE: [number, number][] = [
  [0, -3], [1, -3], [2, -2], [3, -1], [3, 0], [3, 1], [2, 2], [1, 3],
  [0, 3], [-1, 3], [-2, 2], [-3, 1], [-3, 0], [-3, -1], [-2, -2], [-1, -3],
];

/** FAST：圆周上 N 个连续点比中心亮/暗超过 threshold 即为角点。 */
export function fastCorners(gray: Float32Array, w: number, h: number, threshold: number, N: number, radius: number): Corner[] {
  const raw: Corner[] = [];
  for (let y = 3; y < h - 3; y += 1) {
    for (let x = 3; x < w - 3; x += 1) {
      const c = gray[y * w + x];
      let brighter = 0;
      let darker = 0;
      let maxContBright = 0;
      let maxContDark = 0;
      // 检查 32 个（含环绕）以支持跨越 0/15 的连续性
      const seq: number[] = [];
      for (let k = 0; k < 16; k += 1) {
        const [dx, dy] = CIRCLE[k];
        seq.push(gray[(y + dy) * w + (x + dx)]);
      }
      const doubled = [...seq, ...seq];
      let runB = 0;
      let runD = 0;
      for (let k = 0; k < 31; k += 1) {
        const v = doubled[k];
        if (v > c + threshold) {
          runB += 1;
          runD = 0;
        } else if (v < c - threshold) {
          runD += 1;
          runB = 0;
        } else {
          runB = 0;
          runD = 0;
        }
        maxContBright = Math.max(maxContBright, runB);
        maxContDark = Math.max(maxContDark, runD);
      }
      brighter = maxContBright;
      darker = maxContDark;
      if (brighter >= N || darker >= N) {
        const score = Math.max(brighter, darker);
        raw.push({ x, y, score });
      }
    }
  }
  // NMS：以 score 抑制邻近
  raw.sort((a, b) => b.score - a.score);
  const kept: Corner[] = [];
  const r2 = radius * radius;
  for (const c of raw) {
    let suppress = false;
    for (const k of kept) {
      const dx = c.x - k.x;
      const dy = c.y - k.y;
      if (dx * dx + dy * dy < r2) {
        suppress = true;
        break;
      }
    }
    if (!suppress) kept.push(c);
  }
  return kept;
}

/** SIFT 简化：Harris 关键点 + 主方向 + 4×4×8 描述子（方向归一，具备旋转不变的示意）。 */
export function siftKeypoints(gray: Float32Array, w: number, h: number, sigma: number, maxKeys = 40): SiftKey[] {
  const { R, field } = harrisResponse(gray, w, h, sigma);
  let max = 0;
  for (let i = 0; i < R.length; i += 1) max = Math.max(max, R[i]);
  const seeds = nonMaxCorners(R, w, h, max * 0.01, 5).slice(0, maxKeys);
  const keys: SiftKey[] = [];
  for (const seed of seeds) {
    const { angle, mag } = mainOrientation(field, w, h, seed.x, seed.y);
    const descriptor = buildDescriptor(field, w, h, seed.x, seed.y, angle);
    keys.push({ x: seed.x, y: seed.y, score: seed.score, angle, mag, descriptor });
  }
  return keys;
}

function mainOrientation(field: GradientField, w: number, h: number, cx: number, cy: number): { angle: number; mag: number } {
  const bins = 36;
  const hist = new Float32Array(bins);
  let totalMag = 0;
  const win = 8;
  for (let dy = -win; dy <= win; dy += 1) {
    for (let dx = -win; dx <= win; dx += 1) {
      const x = cx + dx;
      const y = cy + dy;
      if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) continue;
      const i = y * w + x;
      const m = field.mag[i];
      const a = field.angle[i] < 0 ? field.angle[i] + Math.PI * 2 : field.angle[i];
      const weight = Math.exp(-(dx * dx + dy * dy) / (2 * 3 * 3));
      const bin = Math.floor((a / (Math.PI * 2)) * bins) % bins;
      hist[bin] += m * weight;
      totalMag += m * weight;
    }
  }
  let best = 0;
  let bestVal = 0;
  for (let b = 0; b < bins; b += 1) {
    if (hist[b] > bestVal) {
      bestVal = hist[b];
      best = b;
    }
  }
  return { angle: ((best + 0.5) / bins) * Math.PI * 2, mag: totalMag };
}

function buildDescriptor(field: GradientField, w: number, h: number, cx: number, cy: number, angle: number): number[] {
  const desc = new Array(128).fill(0);
  const half = 8;
  const cos = Math.cos(-angle);
  const sin = Math.sin(-angle);
  for (let dy = -half; dy < half; dy += 1) {
    for (let dx = -half; dx < half; dx += 1) {
      const x = cx + dx;
      const y = cy + dy;
      if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) continue;
      // 旋转到主方向坐标系
      const rx = dx * cos - dy * sin;
      const ry = dx * sin + dy * cos;
      const cellX = Math.floor((rx + half) / 4);
      const cellY = Math.floor((ry + half) / 4);
      if (cellX < 0 || cellX >= 4 || cellY < 0 || cellY >= 4) continue;
      const i = y * w + x;
      let a = field.angle[i] - angle;
      while (a < 0) a += Math.PI * 2;
      while (a >= Math.PI * 2) a -= Math.PI * 2;
      const oriBin = Math.floor((a / (Math.PI * 2)) * 8) % 8;
      const weight = Math.exp(-(dx * dx + dy * dy) / (2 * 4 * 4));
      desc[(cellY * 4 + cellX) * 8 + oriBin] += field.mag[i] * weight;
    }
  }
  // 归一化 + 裁剪 + 再归一化
  let norm = 0;
  for (let i = 0; i < 128; i += 1) norm += desc[i] * desc[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < 128; i += 1) {
    desc[i] = Math.min(0.2, desc[i] / norm);
  }
  let norm2 = 0;
  for (let i = 0; i < 128; i += 1) norm2 += desc[i] * desc[i];
  norm2 = Math.sqrt(norm2) || 1;
  for (let i = 0; i < 128; i += 1) desc[i] /= norm2;
  return desc;
}

/** 把响应数组渲染成灰度热力。 */
export function responseMax(arr: Float32Array): number {
  let max = 0;
  for (let i = 0; i < arr.length; i += 1) max = Math.max(max, Math.abs(arr[i]));
  return max || 1;
}
