/**
 * 孪生网络（SiamFC）互相关 vs. 核相关滤波（KCF）响应图教学引擎（第7章 目标跟踪）。
 *
 * 合成 64×64 搜索区域 patch：高斯斑目标 + 1 个细长干扰斑 + 低频正弦纹理，全部确定性；
 * 模板取目标处 20×20 裁剪。
 *
 * 两条支路都真算：
 * - SiamFC：模板在搜索区域上滑动做归一化互相关（NCC），得到 45×45 响应图；
 * - KCF：把模板嵌进 64×64 循环窗，用 radix-2 二维 FFT 做循环互相关，
 *   再按高斯核 k = exp(-||z - x||² / (2σ²)) 得到 64×64 核相关响应，
 *   逐元素乘加与逆变换全部在频域完成（含循环移位的边界效应）。
 *
 * updateDrift 串起若干帧：KCF 每帧用估计位置的外观更新模板（会把遮挡物学进模型），
 * SiamFC 在线零更新（模板永远是第一帧），于是遮挡加重时 KCF 的峰值偏移变大、
 * 而 SiamFC 的峰值响应下降但位置更稳。
 */

export const PATCH_SIZE = 64;
export const TEMPLATE_SIZE = 20;
/** KCF 的模型窗口比目标大一圈，带上下文（真实 KCF 的 search window 通常是目标的 2~3 倍）。 */
export const KCF_CONTEXT_SIZE = 32;

export interface Point {
  x: number;
  y: number;
}

/* ------------------------------------------------------------------ */
/* 复数域与 radix-2 二维 FFT                                            */
/* ------------------------------------------------------------------ */

export interface ComplexField {
  n: number;
  re: Float64Array;
  im: Float64Array;
}

function complexField(n: number): ComplexField {
  return { n, re: new Float64Array(n * n), im: new Float64Array(n * n) };
}

/** 原地 radix-2 一维 FFT / IFFT（长度必须是 2 的幂）。 */
export function fft1d(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]!;
      re[i] = re[j]!;
      re[j] = tr;
      const ti = im[i]!;
      im[i] = im[j]!;
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = ((inverse ? 2 : -2) * Math.PI) / len;
    const wRe = Math.cos(angle);
    const wIm = Math.sin(angle);
    const half = len >> 1;
    for (let start = 0; start < n; start += len) {
      let curRe = 1;
      let curIm = 0;
      for (let k = 0; k < half; k += 1) {
        const aRe = re[start + k]!;
        const aIm = im[start + k]!;
        const bRe = re[start + k + half]!;
        const bIm = im[start + k + half]!;
        const vRe = bRe * curRe - bIm * curIm;
        const vIm = bRe * curIm + bIm * curRe;
        re[start + k] = aRe + vRe;
        im[start + k] = aIm + vIm;
        re[start + k + half] = aRe - vRe;
        im[start + k + half] = aIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i += 1) {
      re[i] = re[i]! / n;
      im[i] = im[i]! / n;
    }
  }
}

function transform2d(field: ComplexField, inverse: boolean): ComplexField {
  const n = field.n;
  const re = Float64Array.from(field.re);
  const im = Float64Array.from(field.im);
  const lineRe = new Float64Array(n);
  const lineIm = new Float64Array(n);

  for (let y = 0; y < n; y += 1) {
    lineRe.set(re.subarray(y * n, y * n + n));
    lineIm.set(im.subarray(y * n, y * n + n));
    fft1d(lineRe, lineIm, inverse);
    re.set(lineRe, y * n);
    im.set(lineIm, y * n);
  }
  for (let x = 0; x < n; x += 1) {
    for (let y = 0; y < n; y += 1) {
      lineRe[y] = re[y * n + x]!;
      lineIm[y] = im[y * n + x]!;
    }
    fft1d(lineRe, lineIm, inverse);
    for (let y = 0; y < n; y += 1) {
      re[y * n + x] = lineRe[y]!;
      im[y * n + x] = lineIm[y]!;
    }
  }
  return { n, re, im };
}

export function fft2(field: ComplexField): ComplexField {
  return transform2d(field, false);
}

export function ifft2(field: ComplexField): ComplexField {
  return transform2d(field, true);
}

/** 实矩阵 → 频域（虚部为 0）。 */
export function toField(values: number[], n: number): ComplexField {
  const field = complexField(n);
  for (let i = 0; i < values.length; i += 1) field.re[i] = values[i]!;
  return field;
}

/** 频域逐元素相乘：a ⊙ conj(b)，用于循环互相关。 */
function correlate(fftA: ComplexField, fftB: ComplexField): ComplexField {
  const n = fftA.n;
  const out = complexField(n);
  for (let i = 0; i < n * n; i += 1) {
    const ar = fftA.re[i]!;
    const ai = fftA.im[i]!;
    const br = fftB.re[i]!;
    const bi = -fftB.im[i]!;
    out.re[i] = ar * br - ai * bi;
    out.im[i] = ar * bi + ai * br;
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* 合成搜索区域与模板                                                   */
/* ------------------------------------------------------------------ */

function gaussianBlob(x: number, y: number, cx: number, cy: number, sx: number, sy: number, amp: number): number {
  const dx = (x - cx) / sx;
  const dy = (y - cy) / sy;
  return amp * Math.exp(-0.5 * (dx * dx + dy * dy));
}

/** 目标真实中心轨迹：每帧向右下缓慢移动（确定性）。 */
export function targetPosition(frame: number): Point {
  return { x: 26 + frame * 2.2, y: 31 + frame * 1.4 };
}

export interface SiamFrame {
  patch: number[][];
  target: Point;
  /** 遮挡条带覆盖的模板行数（0 表示无遮挡）。 */
  occludedRows: number;
}

/**
 * 生成第 frame 帧的搜索区域。
 * occlusion ∈ [0, 0.8]：世界坐标固定的水平遮挡条带覆盖目标模板顶部 20×occlusion 行，
 * 用来模拟柱子、栏杆等静止遮挡物（不随目标移动）。
 */
export function buildSiamFrame(frame: number, occlusion: number): SiamFrame {
  const target = targetPosition(frame);
  const distractor = { x: 46, y: 50 };
  const occludedRows = Math.round(TEMPLATE_SIZE * Math.max(0, Math.min(0.8, occlusion)));
  const bandTop = Math.round(targetPosition(0).y - TEMPLATE_SIZE / 2);
  const patch: number[][] = [];
  for (let y = 0; y < PATCH_SIZE; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < PATCH_SIZE; x += 1) {
      let value = 0.16 + 0.1 * Math.sin(x * 0.29 + y * 0.13) * Math.cos(y * 0.21 - 0.4);
      value += gaussianBlob(x, y, target.x, target.y, 5.5, 5.5, 0.85);
      value += gaussianBlob(x, y, distractor.x, distractor.y, 3, 8.5, 0.55);
      if (occludedRows > 0 && y >= bandTop && y < bandTop + occludedRows && x >= 6 && x < 58) {
        value = 0.52;
      }
      row.push(Math.max(0, Math.min(1, value)));
    }
    patch.push(row);
  }
  return { patch, target, occludedRows };
}

/** 从 patch 上以 center 为中心裁 size×size 窗口（越界处夹取）。 */
export function extractWindow(patch: number[][], center: Point, size: number): number[][] {
  const half = size / 2;
  const left = Math.max(0, Math.min(PATCH_SIZE - size, Math.round(center.x - half)));
  const top = Math.max(0, Math.min(PATCH_SIZE - size, Math.round(center.y - half)));
  const window: number[][] = [];
  for (let y = 0; y < size; y += 1) {
    window.push(patch[top + y]!.slice(left, left + size));
  }
  return window;
}

/** 从 patch 上以 center 为中心裁 20×20 模板（越界处夹取）。 */
export function extractTemplate(patch: number[][], center: Point): number[][] {
  return extractWindow(patch, center, TEMPLATE_SIZE);
}

/* ------------------------------------------------------------------ */
/* SiamFC：滑动归一化互相关                                             */
/* ------------------------------------------------------------------ */

export interface ResponseMap {
  /** [y][x] 响应图。 */
  response: number[][];
  /** 峰值位置（patch 坐标，模板中心）。 */
  peak: Point;
  peakValue: number;
}

function flatten(matrix: number[][]): number[] {
  const out: number[] = [];
  for (const row of matrix) for (const value of row) out.push(value);
  return out;
}

/** 积分图，便于 O(1) 求窗口和。 */
function integralImage(values: number[][]): number[][] {
  const h = values.length;
  const w = values[0]!.length;
  const table: number[][] = Array.from({ length: h + 1 }, () => new Array<number>(w + 1).fill(0));
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      table[y + 1]![x + 1] = values[y]![x]! + table[y]![x + 1]! + table[y + 1]![x]! - table[y]![x]!;
    }
  }
  return table;
}

function windowSum(table: number[][], x: number, y: number, size: number): number {
  return (
    table[y + size]![x + size]! - table[y]![x + size]! - table[y + size]![x]! + table[y]![x]!
  );
}

/** 抛物线拟合做亚像素峰值定位，减小整数网格带来的量化抖动。 */
export function refinePeak(grid: number[][], x: number, y: number): Point {
  const rows = grid.length;
  const cols = grid[0]!.length;
  const at = (row: number, col: number): number => grid[Math.min(rows - 1, Math.max(0, row))]![Math.min(cols - 1, Math.max(0, col))]!;
  const center = at(y, x);
  const clamp = (value: number) => Math.max(-0.5, Math.min(0.5, value));
  const left = at(y, x - 1);
  const right = at(y, x + 1);
  const up = at(y - 1, x);
  const down = at(y + 1, x);
  const denX = left - 2 * center + right;
  const denY = up - 2 * center + down;
  const dx = denX === 0 ? 0 : clamp((0.5 * (left - right)) / denX);
  const dy = denY === 0 ? 0 : clamp((0.5 * (up - down)) / denY);
  return { x: x + dx, y: y + dy };
}

/** SiamFC 互相关响应：模板在搜索区域上滑动，逐位置做归一化互相关（NCC）。 */
export function siamResponse(patch: number[][], template: number[][]): ResponseMap {
  const n = TEMPLATE_SIZE;
  const count = n * n;
  const templateFlat = flatten(template);
  let templateSum = 0;
  for (const value of templateFlat) templateSum += value;
  const templateMean = templateSum / count;
  let varTemplate = 0;
  for (const value of templateFlat) varTemplate += (value - templateMean) ** 2;

  const squared = patch.map((row) => row.map((value) => value * value));
  const sumTable = integralImage(patch);
  const squaredTable = integralImage(squared);

  const size = PATCH_SIZE - n + 1;
  const response: number[][] = [];
  let peakCol = 0;
  let peakRow = 0;
  let peakValue = -Infinity;

  for (let y = 0; y < size; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < size; x += 1) {
      const sum = windowSum(sumTable, x, y, n);
      const sumSq = windowSum(squaredTable, x, y, n);
      const mean = sum / count;
      const varPatch = sumSq - sum * mean;
      let dot = 0;
      for (let ty = 0; ty < n; ty += 1) {
        const patchRow = patch[y + ty]!;
        const offset = ty * n;
        for (let tx = 0; tx < n; tx += 1) {
          dot += patchRow[x + tx]! * templateFlat[offset + tx]!;
        }
      }
      const cov = dot - sum * templateMean - templateSum * mean + count * templateMean * mean;
      const denom = Math.sqrt(Math.max(1e-12, varPatch * varTemplate));
      const ncc = Math.max(-1, Math.min(1, cov / denom));
      row.push(ncc);
      if (ncc > peakValue) {
        peakValue = ncc;
        peakCol = x;
        peakRow = y;
      }
    }
    response.push(row);
  }

  const refined = refinePeak(response, peakCol, peakRow);
  return {
    response,
    peak: { x: refined.x + n / 2, y: refined.y + n / 2 },
    peakValue,
  };
}

/* ------------------------------------------------------------------ */
/* KCF：循环移位 + 高斯核相关                                           */
/* ------------------------------------------------------------------ */

/**
 * KCF 高斯核相关响应。
 * 用频域循环互相关 c(s) = IFFT(FFT(z) ⊙ conj(FFT(x))) 求每个循环移位下
 * 模板与搜索窗口的内积，再用窗口能量图求逐像素均方距离，
 * 最后 exp(-d / 2σ²) 得到取值 (0, 1] 的核相关响应。
 */
export function kcfResponse(
  patch: number[][],
  template: number[][],
  options: { gaussianSigma: number },
): ResponseMap {
  const n = PATCH_SIZE;
  const sigma = Math.max(0.02, options.gaussianSigma);
  const patchFlat = flatten(patch);
  const templateH = template.length;
  const templateW = template[0]!.length;
  // 模板（KCF 的模型窗口，通常带上下文）嵌进 64×64 循环窗中心
  const offsetX = Math.round((n - templateW) / 2);
  const offsetY = Math.round((n - templateH) / 2);
  const model = new Array<number>(n * n).fill(0);
  const mask = new Array<number>(n * n).fill(0);
  let templateEnergy = 0;
  for (let ty = 0; ty < templateH; ty += 1) {
    for (let tx = 0; tx < templateW; tx += 1) {
      const index = (offsetY + ty) * n + offsetX + tx;
      const value = template[ty]![tx]!;
      model[index] = value;
      mask[index] = 1;
      templateEnergy += value * value;
    }
  }

  const fftPatch = fft2(toField(patchFlat, n));
  const fftModel = fft2(toField(model, n));
  const crossFft = correlate(fftPatch, fftModel);
  const cross = ifft2(crossFft).re;

  const squared = patchFlat.map((value) => value * value);
  const energyFft = correlate(fft2(toField(squared, n)), fft2(toField(mask, n)));
  const energy = ifft2(energyFft).re;

  const count = templateW * templateH;
  const kernel = new Array<number>(n * n);
  for (let i = 0; i < n * n; i += 1) {
    const distance = Math.max(0, (energy[i]! + templateEnergy - 2 * cross[i]!) / count);
    kernel[i] = Math.exp(-distance / (2 * sigma * sigma));
  }

  // 循环相关给出的是移位量，折叠回 patch 绝对坐标（n 为 2 的幂，-n/2 ≡ +n/2 mod n）
  const shift = n / 2;
  const response: number[][] = [];
  let peakCol = shift;
  let peakRow = shift;
  let peakValue = -Infinity;
  for (let y = 0; y < n; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < n; x += 1) {
      const value = kernel[((y + shift) % n) * n + ((x + shift) % n)]!;
      row.push(value);
      if (value > peakValue) {
        peakValue = value;
        peakCol = x;
        peakRow = y;
      }
    }
    response.push(row);
  }

  return { response, peak: refinePeak(response, peakCol, peakRow), peakValue };
}

/* ------------------------------------------------------------------ */
/* 模板更新策略对比                                                     */
/* ------------------------------------------------------------------ */

export interface DriftOptions {
  /** 遮挡比例 0~0.8（目标模板被水平条带覆盖的比例）。 */
  occlusion: number;
  /** KCF 高斯核 σ。 */
  gaussianSigma?: number;
}

export interface DriftBranch extends ResponseMap {
  /** 峰值位置与真实目标中心的距离（px）。 */
  error: number;
}

export interface DriftResult {
  occlusion: number;
  frames: number;
  target: Point;
  siam: DriftBranch;
  kcf: DriftBranch;
  /** 逐帧峰值偏移误差。 */
  siamCurve: number[];
  kcfCurve: number[];
}

/**
 * 逐帧对比两种模板策略：
 * - SiamFC：模板永远来自第 0 帧（在线零更新），遮挡时峰值响应下降但位置稳定；
 * - KCF：每帧用当前估计位置的外观更新模板，遮挡物被学进模型后峰值逐步偏离目标。
 */
export function updateDrift({ occlusion, gaussianSigma = 0.18 }: DriftOptions): DriftResult {
  const ratio = Math.max(0, Math.min(0.8, occlusion));
  const clean = buildSiamFrame(0, 0);
  const templateSiam = extractTemplate(clean.patch, clean.target);
  let templateKcf = extractWindow(clean.patch, clean.target, KCF_CONTEXT_SIZE);

  const frames = 5;
  const siamCurve: number[] = [];
  const kcfCurve: number[] = [];
  let siam = siamResponse(clean.patch, templateSiam);
  let kcf = kcfResponse(clean.patch, templateKcf, { gaussianSigma });
  let target = clean.target;

  for (let frame = 1; frame <= frames; frame += 1) {
    const scene = buildSiamFrame(frame, ratio);
    siam = siamResponse(scene.patch, templateSiam);
    kcf = kcfResponse(scene.patch, templateKcf, { gaussianSigma });
    siamCurve.push(Math.hypot(siam.peak.x - scene.target.x, siam.peak.y - scene.target.y));
    kcfCurve.push(Math.hypot(kcf.peak.x - scene.target.x, kcf.peak.y - scene.target.y));
    // KCF 的在线更新：把当前估计位置的外观（含上下文）写回模板
    templateKcf = extractWindow(scene.patch, kcf.peak, KCF_CONTEXT_SIZE);
    target = scene.target;
  }

  return {
    occlusion: ratio,
    frames,
    target,
    siam: { ...siam, error: siamCurve[siamCurve.length - 1]! },
    kcf: { ...kcf, error: kcfCurve[kcfCurve.length - 1]! },
    siamCurve,
    kcfCurve,
  };
}
