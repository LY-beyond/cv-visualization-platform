/**
 * Lucas-Kanade 稀疏光流：迭代窗口最小二乘、粗到细金字塔与正反向一致性。
 * 所有数组均使用原始灰度强度；残差是窗口内实际亮度差的 RMS。
 */

import { gaussianBlur, sobelGradients } from "../shared/imageUtil";
import type { FlowLevelSample } from "./flowTimeline";

export type FlowStatus =
  | "converged"
  | "max-iterations"
  | "weak-texture"
  | "out-of-bounds"
  | "inconsistent";

export interface FlowLevelTrace {
  level: number;
  scale: number;
  /** 该层估计换算到原图坐标后的位移。 */
  u: number;
  v: number;
  residual: number;
  iterations: number;
  residuals: number[];
  /** 双时间轴采样：iteration 0 为继承猜测，其后每次迭代一条（与 residuals 一一对应）。 */
  samples: FlowLevelSample[];
  status: FlowStatus;
}

export interface BackwardFlow {
  u: number;
  v: number;
  residual: number;
  status: FlowStatus;
}

export interface FlowVec {
  x: number;
  y: number;
  u: number;
  v: number;
  valid: boolean;
  residual: number;
  ata: [number, number, number, number]; // Ixx,Ixy,Ixy,Iyy
  minEigen: number;
  status: FlowStatus;
  iterations: number;
  /** 最后一次执行的金字塔层中，每次迭代后的光度残差。 */
  residuals: number[];
  trajectory: FlowLevelTrace[];
  backward: BackwardFlow | null;
  fbError: number | null;
  occluded: boolean;
}

export interface LKOptions {
  maxIterations?: number;
  convergenceEpsilon?: number;
  minEigenThreshold?: number;
}

interface LKLevelResult {
  u: number;
  v: number;
  residual: number;
  ata: [number, number, number, number];
  minEigen: number;
  status: FlowStatus;
  iterations: number;
  residuals: number[];
  samples: FlowLevelSample[];
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 生成确定性合成图案（彩色点 + 形状），返回 rgba。 */
export function makePattern(w: number, h: number, seed = 7): Uint8ClampedArray {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return new Uint8ClampedArray(w * h * 4);
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, w, h);
  const rnd = mulberry32(seed);
  const palette = ["#f87171", "#60a5fa", "#34d399", "#fbbf24", "#a78bfa", "#f472b6", "#22d3ee"];
  for (let i = 0; i < 90; i += 1) {
    ctx.fillStyle = palette[Math.floor(rnd() * palette.length)];
    const r = 2 + rnd() * 7;
    ctx.beginPath();
    ctx.arc(rnd() * w, rnd() * h, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = "#fde68a";
  ctx.fillRect(w * 0.3, h * 0.6, w * 0.18, h * 0.22);
  ctx.fillStyle = "#bfdbfe";
  ctx.beginPath();
  ctx.arc(w * 0.72, h * 0.35, w * 0.12, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, h * 0.5);
  ctx.lineTo(w, h * 0.5);
  ctx.stroke();
  return ctx.getImageData(0, 0, w, h).data;
}

/** 用 2×2 平均下采样。 */
function downsampleGray(src: Float32Array, w: number, h: number): { data: Float32Array; width: number; height: number } {
  const nw = Math.floor(w / 2);
  const nh = Math.floor(h / 2);
  const out = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y += 1) {
    for (let x = 0; x < nw; x += 1) {
      const a = src[y * 2 * w + x * 2];
      const b = src[y * 2 * w + x * 2 + 1];
      const c = src[(y * 2 + 1) * w + x * 2];
      const d = src[(y * 2 + 1) * w + x * 2 + 1];
      out[y * nw + x] = (a + b + c + d) / 4;
    }
  }
  return { data: out, width: nw, height: nh };
}

/** 双线性采样；图像外返回 null，避免把边界复制当成真实对应。 */
function sampleBilinear(g: Float32Array, w: number, h: number, x: number, y: number): number | null {
  if (w < 2 || h < 2 || x < 0 || y < 0 || x > w - 1 || y > h - 1) return null;
  const x0 = Math.min(Math.floor(x), w - 2);
  const y0 = Math.min(Math.floor(y), h - 2);
  const fx = x - x0;
  const fy = y - y0;
  const i00 = y0 * w + x0;
  const i01 = i00 + 1;
  const i10 = i00 + w;
  const i11 = i10 + 1;
  return (
    g[i00] * (1 - fx) * (1 - fy) +
    g[i01] * fx * (1 - fy) +
    g[i10] * (1 - fx) * fy +
    g[i11] * fx * fy
  );
}

function minimumWindowSamples(win: number): number {
  return Math.max(6, (win * 2 + 1) * 2);
}

function photometricResidual(
  A: Float32Array,
  B: Float32Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  u: number,
  v: number,
  win: number,
): number | null {
  let squaredError = 0;
  let count = 0;
  for (let dy = -win; dy <= win; dy += 1) {
    for (let dx = -win; dx <= win; dx += 1) {
      const aVal = sampleBilinear(A, w, h, cx + dx, cy + dy);
      if (aVal === null) continue;
      const bVal = sampleBilinear(B, w, h, cx + dx + u, cy + dy + v);
      if (bVal === null) continue;
      squaredError += (bVal - aVal) ** 2;
      count += 1;
    }
  }
  return count >= minimumWindowSamples(win) ? Math.sqrt(squaredError / count) : null;
}

/** 在单层中迭代求绝对位移，输入 guess 为该层初始猜测。 */
function lkIterative(
  A: Float32Array,
  B: Float32Array,
  gx: Float32Array,
  gy: Float32Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  guess: { u: number; v: number },
  win: number,
  options: Required<LKOptions>,
): LKLevelResult {
  let u = guess.u;
  let v = guess.v;
  let ata: [number, number, number, number] = [0, 0, 0, 0];
  let minEigen = 0;
  let residual = 0;
  const residuals: number[] = [];
  const samples: FlowLevelSample[] = [{ iteration: 0, u: guess.u, v: guess.v, residual: null }];

  for (let iteration = 1; iteration <= options.maxIterations; iteration += 1) {
    if (cx + u < 0 || cy + v < 0 || cx + u > w - 1 || cy + v > h - 1) {
      return { u, v, residual, ata, minEigen, status: "out-of-bounds", iterations: iteration - 1, residuals, samples };
    }

    let Ixx = 0;
    let Ixy = 0;
    let Iyy = 0;
    let Ixt = 0;
    let Iyt = 0;
    let count = 0;
    for (let dy = -win; dy <= win; dy += 1) {
      for (let dx = -win; dx <= win; dx += 1) {
        const x = cx + dx;
        const y = cy + dy;
        const aVal = sampleBilinear(A, w, h, x, y);
        if (aVal === null) continue;
        const bVal = sampleBilinear(B, w, h, x + u, y + v);
        if (bVal === null) continue;
        const ix = sampleBilinear(gx, w, h, x, y) ?? 0;
        const iy = sampleBilinear(gy, w, h, x, y) ?? 0;
        const it = bVal - aVal;
        Ixx += ix * ix;
        Ixy += ix * iy;
        Iyy += iy * iy;
        Ixt += ix * it;
        Iyt += iy * it;
        count += 1;
      }
    }
    ata = [Ixx, Ixy, Ixy, Iyy];
    if (count < minimumWindowSamples(win)) {
      return { u, v, residual, ata, minEigen, status: "out-of-bounds", iterations: iteration - 1, residuals, samples };
    }

    const det = Ixx * Iyy - Ixy * Ixy;
    const trace = Ixx + Iyy;
    minEigen = (trace - Math.sqrt(Math.max(0, trace * trace - 4 * det))) / 2;
    if (!Number.isFinite(det) || det < 1e-3 || minEigen < options.minEigenThreshold) {
      return { u, v, residual, ata, minEigen, status: "weak-texture", iterations: iteration - 1, residuals, samples };
    }

    const du = (Iyy * -Ixt - Ixy * -Iyt) / det;
    const dv = (Ixx * -Iyt - Ixy * -Ixt) / det;
    if (!Number.isFinite(du) || !Number.isFinite(dv)) {
      return { u, v, residual, ata, minEigen, status: "max-iterations", iterations: iteration, residuals, samples };
    }
    u += du;
    v += dv;

    const nextResidual = photometricResidual(A, B, w, h, cx, cy, u, v, win);
    if (nextResidual === null) {
      return { u, v, residual, ata, minEigen, status: "out-of-bounds", iterations: iteration, residuals, samples };
    }
    residual = nextResidual;
    residuals.push(residual);
    samples.push({ iteration, u, v, residual });
    if (Math.hypot(du, dv) <= options.convergenceEpsilon) {
      return { u, v, residual, ata, minEigen, status: "converged", iterations: iteration, residuals, samples };
    }
  }

  return { u, v, residual, ata, minEigen, status: "max-iterations", iterations: options.maxIterations, residuals, samples };
}

function normalizeOptions(options: LKOptions): Required<LKOptions> {
  return {
    maxIterations: Math.max(1, Math.min(50, Math.round(options.maxIterations ?? 15))),
    convergenceEpsilon: Math.max(1e-4, options.convergenceEpsilon ?? 0.03),
    minEigenThreshold: Math.max(0, options.minEigenThreshold ?? 1e-2),
  };
}

function emptyFlow(x: number, y: number): FlowVec {
  return {
    x,
    y,
    u: 0,
    v: 0,
    valid: false,
    residual: 0,
    ata: [0, 0, 0, 0],
    minEigen: 0,
    status: "out-of-bounds",
    iterations: 0,
    residuals: [],
    trajectory: [],
    backward: null,
    fbError: null,
    occluded: false,
  };
}

/** 粗到细、逐层多次迭代的 LK。points 为原图坐标。 */
export function pyramidLK(
  A: Float32Array,
  B: Float32Array,
  w: number,
  h: number,
  points: Array<{ x: number; y: number }>,
  win = 5,
  levels = 3,
  options: LKOptions = {},
): FlowVec[] {
  const opts = normalizeOptions(options);
  const Apyr: Float32Array[] = [A];
  const Bpyr: Float32Array[] = [B];
  const ws = [w];
  const hs = [h];
  let cw = w;
  let ch = h;
  const requestedLevels = Math.max(1, Math.min(6, Math.round(levels)));
  for (let level = 1; level < requestedLevels && cw >= 4 && ch >= 4; level += 1) {
    const da = downsampleGray(Apyr[level - 1], cw, ch);
    const db = downsampleGray(Bpyr[level - 1], cw, ch);
    Apyr.push(da.data);
    Bpyr.push(db.data);
    cw = da.width;
    ch = da.height;
    ws.push(cw);
    hs.push(ch);
  }

  const gradients = Apyr.map((a, level) => {
    const blurred = gaussianBlur(a, ws[level], hs[level], 1.0);
    return sobelGradients(blurred, ws[level], hs[level]);
  });

  return points.map((point) => {
    const out = emptyFlow(point.x, point.y);
    let guess = { u: 0, v: 0 };
    for (let level = Apyr.length - 1; level >= 0; level -= 1) {
      const scale = 2 ** level;
      if (level < Apyr.length - 1) guess = { u: guess.u * 2, v: guess.v * 2 };
      const result = lkIterative(
        Apyr[level],
        Bpyr[level],
        gradients[level].gx,
        gradients[level].gy,
        ws[level],
        hs[level],
        point.x / scale,
        point.y / scale,
        guess,
        win,
        opts,
      );
      guess = { u: result.u, v: result.v };
      out.u = result.u * scale;
      out.v = result.v * scale;
      out.residual = result.residual;
      out.ata = result.ata;
      out.minEigen = result.minEigen;
      out.status = result.status;
      out.iterations += result.iterations;
      out.residuals = result.residuals;
      out.trajectory.push({
        level,
        scale,
        u: out.u,
        v: out.v,
        residual: result.residual,
        iterations: result.iterations,
        residuals: result.residuals,
        samples: result.samples,
        status: result.status,
      });
      if (result.status !== "converged") break;
    }
    out.valid = out.status === "converged";
    out.occluded = out.status === "out-of-bounds";
    return out;
  });
}

/**
 * 正向跟踪后，从预测目标点反向跟踪到 A；一致性失败的点标为遮挡/不可靠。
 * consistencyThreshold 使用原图像素，fbError = |p - (q + backward(q))|。
 */
export function bidirectionalLK(
  A: Float32Array,
  B: Float32Array,
  w: number,
  h: number,
  points: Array<{ x: number; y: number }>,
  win = 5,
  levels = 3,
  consistencyThreshold = 1.5,
  options: LKOptions = {},
): FlowVec[] {
  const forward = pyramidLK(A, B, w, h, points, win, levels, options);
  const targets = forward.map((flow) => ({ x: flow.x + flow.u, y: flow.y + flow.v }));
  const backward = pyramidLK(B, A, w, h, targets, win, levels, options);
  const threshold = Math.max(0, consistencyThreshold);

  return forward.map((flow, index) => {
    if (!flow.valid) return flow;
    const reverse = backward[index];
    const backwardInfo = { u: reverse.u, v: reverse.v, residual: reverse.residual, status: reverse.status };
    if (!reverse.valid) {
      return { ...flow, valid: false, status: "inconsistent", backward: backwardInfo, fbError: null, occluded: true };
    }
    const fbError = Math.hypot(flow.u + reverse.u, flow.v + reverse.v);
    const consistent = fbError <= threshold;
    return {
      ...flow,
      valid: consistent,
      status: consistent ? "converged" : "inconsistent",
      backward: backwardInfo,
      fbError,
      occluded: !consistent,
    };
  });
}

/** 合成场景 q = c + (dx,dy) + R(p-c) 的逐点真值流。 */
export function syntheticGroundTruth(
  points: Array<{ x: number; y: number }>,
  w: number,
  h: number,
  dx: number,
  dy: number,
  rotationDegrees: number,
): Array<{ x: number; y: number; u: number; v: number }> {
  const angle = (rotationDegrees * Math.PI) / 180;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const cx = w / 2;
  const cy = h / 2;
  return points.map(({ x, y }) => {
    const px = x - cx;
    const py = y - cy;
    const qx = cx + dx + cos * px - sin * py;
    const qy = cy + dy + sin * px + cos * py;
    return { x, y, u: qx - x, v: qy - y };
  });
}

/** 生成网格点。 */
export function makeGrid(w: number, h: number, step: number): Array<{ x: number; y: number }> {
  const pts: Array<{ x: number; y: number }> = [];
  const spacing = Math.max(2, Math.round(step));
  for (let y = spacing; y < h - spacing; y += spacing) {
    for (let x = spacing; x < w - spacing; x += spacing) pts.push({ x, y });
  }
  return pts;
}
