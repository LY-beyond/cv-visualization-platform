/**
 * 特征匹配 / RANSAC 单应 / 图像拼接：Harris 关键点 + 8×8 归一化描述子、
 * 最近邻比值匹配、归一化 DLT + 可复现 RANSAC、带有效掩膜的透视拼接。
 */

import { harrisResponse, nonMaxCorners } from "../corner/cornerAlgorithms";

export interface KeyPoint {
  x: number;
  y: number;
  desc: Float32Array; // 64
}
export interface Match {
  a: number;
  b: number;
  dist: number;
}

export type Point2 = [number, number];
export type Matrix3 = number[][];

/** 检测 Harris 角点并提取零均值、单位范数的 8×8 描述子。 */
export function detectAndDescribe(gray: Float32Array, w: number, h: number, maxKeys = 200): KeyPoint[] {
  if (w < 9 || h < 9 || gray.length !== w * h || maxKeys <= 0) return [];
  const { R } = harrisResponse(gray, w, h, 1.4, 0.04);
  let max = 0;
  for (let i = 0; i < R.length; i += 1) {
    if (Number.isFinite(R[i])) max = Math.max(max, R[i]);
  }
  const corners = nonMaxCorners(R, w, h, max * 0.01, 3).slice(0, Math.floor(maxKeys));
  const keys: KeyPoint[] = [];
  const half = 4;
  for (const c of corners) {
    if (c.x < half || c.y < half || c.x >= w - half || c.y >= h - half) continue;
    const desc = new Float32Array(64);
    let mean = 0;
    for (let dy = -half; dy < half; dy += 1) {
      for (let dx = -half; dx < half; dx += 1) {
        const v = gray[(c.y + dy) * w + (c.x + dx)];
        desc[(dy + half) * 8 + (dx + half)] = v;
        mean += v;
      }
    }
    mean /= 64;
    let norm = 0;
    for (let i = 0; i < 64; i += 1) {
      desc[i] -= mean;
      norm += desc[i] * desc[i];
    }
    if (!Number.isFinite(norm) || norm < 1e-12) continue;
    norm = Math.sqrt(norm);
    for (let i = 0; i < 64; i += 1) desc[i] /= norm;
    keys.push({ x: c.x, y: c.y, desc });
  }
  return keys;
}

function descDist(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) return Infinity;
  let s = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Number.isFinite(s) ? s : Infinity;
}

/** Lowe 最近邻 / 次近邻比值匹配。 */
export function matchFeatures(keysA: KeyPoint[], keysB: KeyPoint[], ratio = 0.75): Match[] {
  const matches: Match[] = [];
  if (!Number.isFinite(ratio) || ratio <= 0) return matches;
  for (let a = 0; a < keysA.length; a += 1) {
    let best = Infinity;
    let second = Infinity;
    let bestB = -1;
    for (let b = 0; b < keysB.length; b += 1) {
      const d = descDist(keysA[a].desc, keysB[b].desc);
      if (d < best) {
        second = best;
        best = d;
        bestB = b;
      } else if (d < second) {
        second = d;
      }
    }
    if (bestB >= 0 && Number.isFinite(second) && best < ratio * ratio * second) {
      matches.push({ a, b: bestB, dist: best });
    }
  }
  return matches;
}

/* ---------- 线性方程与单应求解 ---------- */
function solveLinear(A: number[][], b: number[]): number[] | null {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col += 1) {
    let piv = col;
    for (let r = col + 1; r < n; r += 1) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (!Number.isFinite(M[piv][col]) || Math.abs(M[piv][col]) < 1e-10) return null;
    if (piv !== col) {
      const tmp = M[col];
      M[col] = M[piv];
      M[piv] = tmp;
    }
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const f = M[r][col] / M[col][col];
      for (let k = col; k <= n; k += 1) M[r][k] -= f * M[col][k];
    }
  }
  const x = new Array<number>(n);
  for (let i = 0; i < n; i += 1) {
    x[i] = M[i][n] / M[i][i];
    if (!Number.isFinite(x[i])) return null;
  }
  return x;
}

function isFinitePoint(p: Point2 | undefined): p is Point2 {
  return Boolean(p && Number.isFinite(p[0]) && Number.isFinite(p[1]));
}

function isFiniteH(H: Matrix3): boolean {
  return H.length === 3 && H.every((row) => row.length === 3 && row.every(Number.isFinite));
}

function pointsAreCollinear(points: Point2[]): boolean {
  let p0 = points[0];
  let p1 = points[1];
  let maxDist2 = -1;
  for (let i = 0; i < points.length; i += 1) {
    for (let j = i + 1; j < points.length; j += 1) {
      const dx = points[j][0] - points[i][0];
      const dy = points[j][1] - points[i][1];
      const d2 = dx * dx + dy * dy;
      if (d2 > maxDist2) {
        maxDist2 = d2;
        p0 = points[i];
        p1 = points[j];
      }
    }
  }
  if (!(maxDist2 > 1e-16)) return true;
  const dx = p1[0] - p0[0];
  const dy = p1[1] - p0[1];
  const base = Math.hypot(dx, dy);
  for (const p of points) {
    const distance = Math.abs(dx * (p[1] - p0[1]) - dy * (p[0] - p0[0])) / base;
    if (distance > 1e-7 * Math.max(1, base)) return false;
  }
  return true;
}

function normalizeH(H: Matrix3): Matrix3 | null {
  if (!isFiniteH(H)) return null;
  const scale = Math.abs(H[2][2]) > 1e-12
    ? H[2][2]
    : Math.sqrt(H.flat().reduce((sum, value) => sum + value * value, 0));
  if (!Number.isFinite(scale) || scale < 1e-15) return null;
  const normalized = H.map((row) => row.map((value) => value / scale));
  return isFiniteH(normalized) && inv3(normalized) ? normalized : null;
}

/** 最小 4 点线性求解器，返回将 ptsA 映射到 ptsB 的 H（h33=1）。 */
export function homographyFrom4(ptsA: Point2[], ptsB: Point2[]): Matrix3 | null {
  if (ptsA.length !== 4 || ptsB.length !== 4 || !ptsA.every(isFinitePoint) || !ptsB.every(isFinitePoint)) return null;
  if (pointsAreCollinear(ptsA) || pointsAreCollinear(ptsB)) return null;
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i += 1) {
    const [x, y] = ptsA[i];
    const [xp, yp] = ptsB[i];
    A.push([x, y, 1, 0, 0, 0, -xp * x, -xp * y]);
    b.push(xp);
    A.push([0, 0, 0, x, y, 1, -yp * x, -yp * y]);
    b.push(yp);
  }
  const sol = solveLinear(A, b);
  if (!sol) return null;
  return normalizeH([
    [sol[0], sol[1], sol[2]],
    [sol[3], sol[4], sol[5]],
    [sol[6], sol[7], 1],
  ]);
}

export function applyH(H: Matrix3, x: number, y: number): Point2 {
  if (!Number.isFinite(x) || !Number.isFinite(y) || !isFiniteH(H)) return [NaN, NaN];
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-12) return [NaN, NaN];
  const px = (H[0][0] * x + H[0][1] * y + H[0][2]) / w;
  const py = (H[1][0] * x + H[1][1] * y + H[1][2]) / w;
  return Number.isFinite(px) && Number.isFinite(py) ? [px, py] : [NaN, NaN];
}

function inv3(M: Matrix3): Matrix3 | null {
  if (!isFiniteH(M)) return null;
  const a = M;
  const det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
    - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
    + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const f = 1 / det;
  const inverse = [
    [f * (a[1][1] * a[2][2] - a[1][2] * a[2][1]), f * (a[0][2] * a[2][1] - a[0][1] * a[2][2]), f * (a[0][1] * a[1][2] - a[0][2] * a[1][1])],
    [f * (a[1][2] * a[2][0] - a[1][0] * a[2][2]), f * (a[0][0] * a[2][2] - a[0][2] * a[2][0]), f * (a[0][2] * a[1][0] - a[0][0] * a[1][2])],
    [f * (a[1][0] * a[2][1] - a[1][1] * a[2][0]), f * (a[0][1] * a[2][0] - a[0][0] * a[2][1]), f * (a[0][0] * a[1][1] - a[0][1] * a[1][0])],
  ];
  return isFiniteH(inverse) ? inverse : null;
}

function multiply3(a: Matrix3, b: Matrix3): Matrix3 {
  return a.map((row) => row.map((_, col) => row[0] * b[0][col] + row[1] * b[1][col] + row[2] * b[2][col]));
}

function normalizePoints(points: Point2[]): { points: Point2[]; T: Matrix3 } | null {
  if (!points.every(isFinitePoint)) return null;
  const n = points.length;
  const cx = points.reduce((sum, p) => sum + p[0], 0) / n;
  const cy = points.reduce((sum, p) => sum + p[1], 0) / n;
  const meanDistance = points.reduce((sum, p) => sum + Math.hypot(p[0] - cx, p[1] - cy), 0) / n;
  if (!Number.isFinite(meanDistance) || meanDistance < 1e-12) return null;
  const scale = Math.SQRT2 / meanDistance;
  const T = [[scale, 0, -scale * cx], [0, scale, -scale * cy], [0, 0, 1]];
  return { points: points.map(([x, y]) => [scale * (x - cx), scale * (y - cy)]), T };
}

/** Jacobi 对称特征分解，取最小特征值对应的 DLT 零空间向量。 */
function smallestEigenVector(input: number[][]): number[] | null {
  const n = input.length;
  const a = input.map((row) => [...row]);
  const vectors: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let iteration = 0; iteration < 600; iteration += 1) {
    let p = 0;
    let q = 1;
    let largest = 0;
    let diagonalScale = 1;
    for (let i = 0; i < n; i += 1) {
      diagonalScale = Math.max(diagonalScale, Math.abs(a[i][i]));
      for (let j = i + 1; j < n; j += 1) {
        if (Math.abs(a[i][j]) > largest) {
          largest = Math.abs(a[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (largest <= 1e-13 * diagonalScale) break;
    const apq = a[p][q];
    const tau = (a[q][q] - a[p][p]) / (2 * apq);
    const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;
    const app = a[p][p];
    const aqq = a[q][q];
    for (let k = 0; k < n; k += 1) {
      if (k !== p && k !== q) {
        const akp = a[k][p];
        const akq = a[k][q];
        a[k][p] = a[p][k] = c * akp - s * akq;
        a[k][q] = a[q][k] = s * akp + c * akq;
      }
      const vkp = vectors[k][p];
      const vkq = vectors[k][q];
      vectors[k][p] = c * vkp - s * vkq;
      vectors[k][q] = s * vkp + c * vkq;
    }
    a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    a[p][q] = a[q][p] = 0;
  }
  let minIndex = 0;
  for (let i = 1; i < n; i += 1) if (a[i][i] < a[minIndex][minIndex]) minIndex = i;
  const vector = vectors.map((row) => row[minIndex]);
  return vector.every(Number.isFinite) && vector.some((value) => Math.abs(value) > 1e-12) ? vector : null;
}

/** Hartley 坐标归一化 + 多点 DLT；ptsA 与 ptsB 至少包含 4 对对应点。 */
export function homographyFromPoints(ptsA: Point2[], ptsB: Point2[]): Matrix3 | null {
  if (ptsA.length !== ptsB.length || ptsA.length < 4 || !ptsA.every(isFinitePoint) || !ptsB.every(isFinitePoint)) return null;
  if (pointsAreCollinear(ptsA) || pointsAreCollinear(ptsB)) return null;
  const source = normalizePoints(ptsA);
  const target = normalizePoints(ptsB);
  if (!source || !target) return null;
  const ata = Array.from({ length: 9 }, () => new Array<number>(9).fill(0));
  for (let i = 0; i < ptsA.length; i += 1) {
    const [x, y] = source.points[i];
    const [u, v] = target.points[i];
    const rows = [
      [-x, -y, -1, 0, 0, 0, u * x, u * y, u],
      [0, 0, 0, -x, -y, -1, v * x, v * y, v],
    ];
    for (const row of rows) {
      for (let col = 0; col < 9; col += 1) {
        for (let k = 0; k <= col; k += 1) ata[k][col] += row[k] * row[col];
      }
    }
  }
  for (let row = 0; row < 9; row += 1) {
    for (let col = row + 1; col < 9; col += 1) ata[col][row] = ata[row][col];
  }
  const h = smallestEigenVector(ata);
  if (!h) return null;
  const normalizedH = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
  const targetInverse = inv3(target.T);
  if (!targetInverse) return null;
  return normalizeH(multiply3(multiply3(targetInverse, normalizedH), source.T));
}

export interface RansacResult {
  /** B → A 单应。 */
  H: Matrix3 | null;
  inliers: boolean[];
  errors: number[];
  inlierCount: number;
  total: number;
  failureReason: string | null;
}

function createRandom(seed: number): () => number {
  let state = Number.isFinite(seed) ? seed >>> 0 : 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function reprojectionErrors(keysA: KeyPoint[], keysB: KeyPoint[], matches: Match[], H: Matrix3): number[] {
  return matches.map((match) => {
    const a = keysA[match.a];
    const b = keysB[match.b];
    if (!a || !b || !Number.isFinite(a.x) || !Number.isFinite(a.y) || !Number.isFinite(b.x) || !Number.isFinite(b.y)) return Infinity;
    const [px, py] = applyH(H, b.x, b.y);
    const error = Math.hypot(px - a.x, py - a.y);
    return Number.isFinite(error) ? error : Infinity;
  });
}

/** 可复现 RANSAC；最终使用最佳模型的全部内点执行归一化多点 DLT 重拟合。 */
export function ransacHomography(
  keysA: KeyPoint[],
  keysB: KeyPoint[],
  matches: Match[],
  threshold: number,
  iterations = 600,
  seed = 0,
): RansacResult {
  const total = matches.length;
  const empty = (failureReason: string): RansacResult => ({
    H: null,
    inliers: new Array<boolean>(total).fill(false),
    errors: new Array<number>(total).fill(Infinity),
    inlierCount: 0,
    total,
    failureReason,
  });
  if (total < 4) return empty("有效匹配不足 4 对，至少需要 4 对对应点。 ");
  if (!Number.isFinite(threshold) || threshold <= 0) return empty("RANSAC 重投影阈值必须是有限正数。 ");
  const validIndices = matches.flatMap((match, index) => {
    const a = keysA[match.a];
    const b = keysB[match.b];
    return a && b && isFinitePoint([a.x, a.y]) && isFinitePoint([b.x, b.y]) ? [index] : [];
  });
  if (validIndices.length < 4) return empty("含有限坐标的有效匹配不足 4 对。 ");
  const random = createRandom(seed);
  const maxIterations = Number.isFinite(iterations) ? Math.max(1, Math.floor(iterations)) : 600;
  let bestCount = 0;
  let bestError = Infinity;
  let bestMask = new Array<boolean>(total).fill(false);
  for (let iteration = 0; iteration < maxIterations; iteration += 1) {
    const selected = new Set<number>();
    while (selected.size < 4) selected.add(validIndices[Math.min(validIndices.length - 1, Math.floor(random() * validIndices.length))]);
    const sample = Array.from(selected);
    const ptsA = sample.map((index) => {
      const key = keysA[matches[index].a];
      return [key.x, key.y] as Point2;
    });
    const ptsB = sample.map((index) => {
      const key = keysB[matches[index].b];
      return [key.x, key.y] as Point2;
    });
    // homographyFrom4(source, target) 的源为 B，目标为 A。
    const H = homographyFrom4(ptsB, ptsA);
    if (!H) continue;
    const errors = reprojectionErrors(keysA, keysB, matches, H);
    const mask = errors.map((error) => error <= threshold);
    const count = mask.reduce<number>((sum, inlier) => sum + (inlier ? 1 : 0), 0);
    const squaredError = errors.reduce((sum, error, index) => sum + (mask[index] ? error * error : 0), 0);
    if (count >= 4 && (count > bestCount || (count === bestCount && squaredError < bestError))) {
      bestCount = count;
      bestError = squaredError;
      bestMask = mask;
    }
  }
  if (bestCount < 4) return empty("未找到至少 4 对一致内点；请检查点分布、匹配质量与重投影阈值。 ");
  const inlierIndices = bestMask.flatMap((inlier, index) => (inlier ? [index] : []));
  const ptsA = inlierIndices.map((index) => {
    const key = keysA[matches[index].a];
    return [key.x, key.y] as Point2;
  });
  const ptsB = inlierIndices.map((index) => {
    const key = keysB[matches[index].b];
    return [key.x, key.y] as Point2;
  });
  const H = homographyFromPoints(ptsB, ptsA);
  if (!H) return empty("全部内点重拟合失败：点集退化或单应包含非有限值。 ");
  const errors = reprojectionErrors(keysA, keysB, matches, H);
  const inliers = errors.map((error) => error <= threshold);
  const inlierCount = inliers.reduce<number>((sum, inlier) => sum + (inlier ? 1 : 0), 0);
  if (inlierCount < 4) return empty("多点重拟合后的一致内点不足 4 对。 ");
  return { H, inliers, errors, inlierCount, total, failureReason: null };
}

/* ---------- 联合全景边界、独立图像 / mask warp 与融合 ---------- */
export interface PanoramaBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
  offsetX: number;
  offsetY: number;
}

export interface WarpedImage {
  rgba: Uint8ClampedArray;
  mask: Float32Array;
  weights: Float32Array;
  width: number;
  height: number;
}

export interface StitchResult extends PanoramaBounds {
  rgba: Uint8ClampedArray;
}

function validImage(rgba: Uint8ClampedArray, width: number, height: number): boolean {
  return Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0 && rgba.length === width * height * 4;
}

/** 同时包含 A 矩形和 H(B) 四角的 A 坐标系联合边界，再通过 offset 平移负坐标。 */
export function computePanoramaBounds(aW: number, aH: number, bW: number, bH: number, H: Matrix3): PanoramaBounds | null {
  if (![aW, aH, bW, bH].every((value) => Number.isFinite(value) && value > 0) || !isFiniteH(H)) return null;
  const corners: Point2[] = [[0, 0], [aW, 0], [aW, aH], [0, aH]];
  for (const [x, y] of [[0, 0], [bW, 0], [bW, bH], [0, bH]] as Point2[]) {
    const projected = applyH(H, x, y);
    if (!isFinitePoint(projected)) return null;
    corners.push(projected);
  }
  const xs = corners.map((point) => point[0]);
  const ys = corners.map((point) => point[1]);
  const minX = Math.floor(Math.min(...xs));
  const minY = Math.floor(Math.min(...ys));
  const maxX = Math.ceil(Math.max(...xs));
  const maxY = Math.ceil(Math.max(...ys));
  const width = maxX - minX;
  const height = maxY - minY;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width <= 0 || height <= 0) return null;
  return { minX, minY, maxX, maxY, width, height, offsetX: -minX, offsetY: -minY };
}

/** 独立 warp RGBA 与有效 mask；双线性采样只累加非透明源像素，避免透明黑色混入颜色。 */
export function warpImageAndMask(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  H: Matrix3,
  bounds: PanoramaBounds,
  feather = 24,
): WarpedImage | null {
  const Hinv = inv3(H);
  if (!validImage(rgba, srcW, srcH) || !Hinv) return null;
  const { width, height, minX, minY } = bounds;
  const out = new Uint8ClampedArray(width * height * 4);
  const mask = new Float32Array(width * height);
  const weights = new Float32Array(width * height);
  const featherWidth = Math.max(1, feather);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [sx, sy] = applyH(Hinv, minX + x, minY + y);
      if (!Number.isFinite(sx) || !Number.isFinite(sy) || sx < 0 || sy < 0 || sx > srcW - 1 || sy > srcH - 1) continue;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const y1 = Math.min(srcH - 1, y0 + 1);
      const fx = sx - x0;
      const fy = sy - y0;
      const samples = [
        { index: (y0 * srcW + x0) * 4, weight: (1 - fx) * (1 - fy) },
        { index: (y0 * srcW + x1) * 4, weight: fx * (1 - fy) },
        { index: (y1 * srcW + x0) * 4, weight: (1 - fx) * fy },
        { index: (y1 * srcW + x1) * 4, weight: fx * fy },
      ];
      let coverage = 0;
      let red = 0;
      let green = 0;
      let blue = 0;
      for (const sample of samples) {
        const alpha = rgba[sample.index + 3] / 255;
        const weight = sample.weight * alpha;
        if (!(weight > 0)) continue;
        coverage += weight;
        red += rgba[sample.index] * weight;
        green += rgba[sample.index + 1] * weight;
        blue += rgba[sample.index + 2] * weight;
      }
      if (!(coverage > 1e-7) || !Number.isFinite(coverage)) continue;
      const pixel = y * width + x;
      const index = pixel * 4;
      out[index] = red / coverage;
      out[index + 1] = green / coverage;
      out[index + 2] = blue / coverage;
      out[index + 3] = Math.min(255, coverage * 255);
      mask[pixel] = Math.min(1, coverage);
      const edgeDistance = Math.min(sx, sy, srcW - 1 - sx, srcH - 1 - sy);
      const edgeWeight = Math.max(0.05, Math.min(1, edgeDistance / featherWidth));
      weights[pixel] = mask[pixel] * edgeWeight;
    }
  }
  return { rgba: out, mask, weights, width, height };
}

/** 拼接 A 与 H(B)；非重叠区保留有效图，重叠区按双向边缘羽化权重融合。 */
export function stitchPanorama(
  aRgba: Uint8ClampedArray,
  aW: number,
  aH: number,
  bRgba: Uint8ClampedArray,
  bW: number,
  bH: number,
  H: Matrix3,
  maxPixels = 4_000_000,
): StitchResult | null {
  if (!validImage(aRgba, aW, aH) || !validImage(bRgba, bW, bH) || !Number.isFinite(maxPixels) || maxPixels <= 0) return null;
  const bounds = computePanoramaBounds(aW, aH, bW, bH, H);
  if (!bounds || bounds.width > 8192 || bounds.height > 8192 || bounds.width * bounds.height > maxPixels) return null;
  const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const warpedA = warpImageAndMask(aRgba, aW, aH, identity, bounds);
  const warpedB = warpImageAndMask(bRgba, bW, bH, H, bounds);
  if (!warpedA || !warpedB) return null;
  const output = new Uint8ClampedArray(bounds.width * bounds.height * 4);
  for (let pixel = 0; pixel < bounds.width * bounds.height; pixel += 1) {
    const aValid = warpedA.mask[pixel] > 1e-7;
    const bValid = warpedB.mask[pixel] > 1e-7;
    if (!aValid && !bValid) continue;
    const index = pixel * 4;
    let weightA = aValid ? warpedA.weights[pixel] : 0;
    let weightB = bValid ? warpedB.weights[pixel] : 0;
    if (aValid && bValid && weightA + weightB < 1e-12) {
      weightA = warpedA.mask[pixel];
      weightB = warpedB.mask[pixel];
    }
    if (!aValid) weightA = 0;
    if (!bValid) weightB = 0;
    const weightSum = weightA + weightB;
    if (!(weightSum > 0)) continue;
    for (let channel = 0; channel < 3; channel += 1) {
      output[index + channel] = (warpedA.rgba[index + channel] * weightA + warpedB.rgba[index + channel] * weightB) / weightSum;
    }
    output[index + 3] = Math.min(255, Math.max(aValid ? warpedA.mask[pixel] : 0, bValid ? warpedB.mask[pixel] : 0) * 255);
  }
  return { ...bounds, rgba: output };
}
