/**
 * 频域分析算法（浏览器端纯 TypeScript）：
 * 1) FFT / IFFT 与二维幅度谱；
 * 2) DCT-II 正交变换与低通重建；
 * 3) 单层二维 Haar 小波分解与重建。
 *
 * 显示与统计口径参考 SpectraLab：
 * - 显示谱图使用 log(1 + |F|) 后归一化；
 * - 频带能量统计使用原始功率 r² + i²，避免对数压缩改变占比。
 */

export interface ComplexImage {
  re: Float32Array;
  im: Float32Array;
  width: number;
  height: number;
}

export interface BandEnergies {
  low: number;
  mid: number;
  high: number;
  total: number;
  lowRatio: number;
  midRatio: number;
  highRatio: number;
}

export interface DwtBands {
  ll: Float32Array;
  lh: Float32Array;
  hl: Float32Array;
  hh: Float32Array;
  width: number;
  height: number;
}

/** 一维朴素 DFT，仅用于小尺寸教学与单元测试对照。 */
export function dft1d(signal: ArrayLike<number>): { re: Float32Array; im: Float32Array } {
  const n = signal.length;
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  for (let k = 0; k < n; k += 1) {
    let sumRe = 0;
    let sumIm = 0;
    for (let t = 0; t < n; t += 1) {
      const angle = (-2 * Math.PI * k * t) / n;
      sumRe += signal[t] * Math.cos(angle);
      sumIm += signal[t] * Math.sin(angle);
    }
    re[k] = sumRe;
    im[k] = sumIm;
  }
  return { re, im };
}

function assertPowerOfTwo(value: number, name: string): void {
  if (value < 2 || (value & (value - 1)) !== 0) {
    throw new Error(`${name} 必须是 2 的幂，当前为 ${value}`);
  }
}

/** 原地基 2 FFT；inverse 为 true 时执行逆变换并按 N 归一化。 */
function fft1dInPlace(re: Float32Array, im: Float32Array, inverse: boolean): void {
  const n = re.length;
  assertPowerOfTwo(n, "FFT 长度");

  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; (j & bit) !== 0; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  for (let length = 2; length <= n; length <<= 1) {
    const half = length >> 1;
    const angle = ((inverse ? 2 : -2) * Math.PI) / length;
    const baseRe = Math.cos(angle);
    const baseIm = Math.sin(angle);
    for (let start = 0; start < n; start += length) {
      let curRe = 1;
      let curIm = 0;
      for (let k = 0; k < half; k += 1) {
        const evenIndex = start + k;
        const oddIndex = evenIndex + half;
        const oddRe = re[oddIndex] * curRe - im[oddIndex] * curIm;
        const oddIm = re[oddIndex] * curIm + im[oddIndex] * curRe;
        const evenRe = re[evenIndex];
        const evenIm = im[evenIndex];
        re[evenIndex] = evenRe + oddRe;
        im[evenIndex] = evenIm + oddIm;
        re[oddIndex] = evenRe - oddRe;
        im[oddIndex] = evenIm - oddIm;
        const nextRe = curRe * baseRe - curIm * baseIm;
        curIm = curRe * baseIm + curIm * baseRe;
        curRe = nextRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i += 1) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/** 二维 FFT：先逐行、再逐列。宽高都必须是 2 的幂。 */
export function fft2d(gray: ArrayLike<number>, width: number, height: number): ComplexImage {
  assertPowerOfTwo(width, "图像宽度");
  assertPowerOfTwo(height, "图像高度");
  const re = new Float32Array(width * height);
  const im = new Float32Array(width * height);
  for (let i = 0; i < width * height; i += 1) re[i] = gray[i] ?? 0;

  const rowRe = new Float32Array(width);
  const rowIm = new Float32Array(width);
  for (let y = 0; y < height; y += 1) {
    const offset = y * width;
    for (let x = 0; x < width; x += 1) {
      rowRe[x] = re[offset + x];
      rowIm[x] = im[offset + x];
    }
    fft1dInPlace(rowRe, rowIm, false);
    for (let x = 0; x < width; x += 1) {
      re[offset + x] = rowRe[x];
      im[offset + x] = rowIm[x];
    }
  }

  const colRe = new Float32Array(height);
  const colIm = new Float32Array(height);
  for (let x = 0; x < width; x += 1) {
    for (let y = 0; y < height; y += 1) {
      colRe[y] = re[y * width + x];
      colIm[y] = im[y * width + x];
    }
    fft1dInPlace(colRe, colIm, false);
    for (let y = 0; y < height; y += 1) {
      re[y * width + x] = colRe[y];
      im[y * width + x] = colIm[y];
    }
  }

  return { re, im, width, height };
}

/** 二维 IFFT，返回实部。 */
export function ifft2d(spec: ComplexImage): Float32Array {
  const { width, height } = spec;
  const re = Float32Array.from(spec.re);
  const im = Float32Array.from(spec.im);
  const rowRe = new Float32Array(width);
  const rowIm = new Float32Array(width);
  for (let y = 0; y < height; y += 1) {
    const offset = y * width;
    for (let x = 0; x < width; x += 1) {
      rowRe[x] = re[offset + x];
      rowIm[x] = im[offset + x];
    }
    fft1dInPlace(rowRe, rowIm, true);
    for (let x = 0; x < width; x += 1) {
      re[offset + x] = rowRe[x];
      im[offset + x] = rowIm[x];
    }
  }
  const colRe = new Float32Array(height);
  const colIm = new Float32Array(height);
  for (let x = 0; x < width; x += 1) {
    for (let y = 0; y < height; y += 1) {
      colRe[y] = re[y * width + x];
      colIm[y] = im[y * width + x];
    }
    fft1dInPlace(colRe, colIm, true);
    for (let y = 0; y < height; y += 1) {
      re[y * width + x] = colRe[y];
      im[y * width + x] = colIm[y];
    }
  }
  return re;
}

/**
 * 把零频移到中心的索引映射。
 * 返回中心化布局中的第 (x, y) 个元素对应原谱的线性索引。
 */
export function shiftedIndex(x: number, y: number, width: number, height: number): number {
  const sx = (x + Math.floor(width / 2)) % width;
  const sy = (y + Math.floor(height / 2)) % height;
  return sy * width + sx;
}

/** 中心化布局的原始功率谱 r² + i²（统计口径）。 */
export function powerSpectrum(spec: ComplexImage): Float32Array {
  const { width, height } = spec;
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const source = shiftedIndex(x, y, width, height);
      out[y * width + x] = spec.re[source] * spec.re[source] + spec.im[source] * spec.im[source];
    }
  }
  return out;
}

/** 显示用谱图：log(1 + gain·|F|) 后按最大值归一化到 0~1。 */
export function logSpectrum(power: Float32Array, gain = 1): Float32Array {
  const out = new Float32Array(power.length);
  let max = 0;
  for (let i = 0; i < power.length; i += 1) {
    const value = Math.log1p(gain * Math.sqrt(Math.max(power[i], 0)));
    out[i] = value;
    if (value > max) max = value;
  }
  if (max > 1e-12) {
    for (let i = 0; i < out.length; i += 1) out[i] /= max;
  }
  return out;
}

/**
 * 三频带能量占比：以中心化功率谱为输入。
 * 归一化半径 < 0.12 为低频，0.12~0.35 为中频，其余为高频。
 */
export function bandEnergies(
  power: Float32Array,
  width: number,
  height: number,
): BandEnergies {
  const cx = width / 2;
  const cy = height / 2;
  const radiusScale = Math.max(1e-9, Math.min(width, height) / 2);
  let low = 0;
  let mid = 0;
  let high = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const radius = Math.hypot(x - cx, y - cy) / radiusScale;
      const value = power[y * width + x];
      if (radius < 0.12) low += value;
      else if (radius < 0.35) mid += value;
      else high += value;
    }
  }
  const total = low + mid + high;
  const ratio = (value: number) => (total > 0 ? value / total : 0);
  return {
    low,
    mid,
    high,
    total,
    lowRatio: ratio(low),
    midRatio: ratio(mid),
    highRatio: ratio(high),
  };
}

/** 理想低通：保留归一化半径内的频率分量，再逆变换回空间域。 */
export function idealLowPass(
  spec: ComplexImage,
  cutoffRatio: number,
): Float32Array {
  const { width, height } = spec;
  const re = new Float32Array(spec.re.length);
  const im = new Float32Array(spec.im.length);
  const cutoff = Math.max(0, Math.min(1, cutoffRatio));
  const radiusScale = Math.max(1e-9, Math.min(width, height) / 2);
  const cx = width / 2;
  const cy = height / 2;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const radius = Math.hypot(x - cx, y - cy) / radiusScale;
      if (radius > cutoff) continue;
      const source = shiftedIndex(x, y, width, height);
      re[source] = spec.re[source];
      im[source] = spec.im[source];
    }
  }
  return ifft2d({ re, im, width, height });
}

/** 正交 DCT-II 变换矩阵 C[u][x]。 */
export function dctMatrix(size: number): Float32Array {
  const matrix = new Float32Array(size * size);
  for (let u = 0; u < size; u += 1) {
    const alpha = u === 0 ? Math.sqrt(1 / size) : Math.sqrt(2 / size);
    for (let x = 0; x < size; x += 1) {
      matrix[u * size + x] = alpha * Math.cos((Math.PI * (2 * x + 1) * u) / (2 * size));
    }
  }
  return matrix;
}

function matMul(
  a: Float32Array, aRows: number, aCols: number,
  b: Float32Array, bCols: number,
): Float32Array {
  const out = new Float32Array(aRows * bCols);
  for (let i = 0; i < aRows; i += 1) {
    for (let j = 0; j < bCols; j += 1) {
      let sum = 0;
      for (let k = 0; k < aCols; k += 1) {
        sum += a[i * aCols + k] * b[k * bCols + j];
      }
      out[i * bCols + j] = sum;
    }
  }
  return out;
}

function transpose(matrix: Float32Array, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) out[c * rows + r] = matrix[r * cols + c];
  }
  return out;
}

/** 二维 DCT-II；返回按 (u, v) 排列的系数矩阵。 */
export function dct2d(gray: ArrayLike<number>, width: number, height: number): Float32Array {
  const cw = dctMatrix(width);
  const ch = dctMatrix(height);
  const input = new Float32Array(width * height);
  for (let i = 0; i < input.length; i += 1) input[i] = gray[i] ?? 0;
  // coeff = Cw · f · Chᵀ
  const left = matMul(cw, width, width, input, height);
  const chT = transpose(ch, height, height);
  return matMul(left, width, height, chT, height);
}

/** 二维逆 DCT：f = Cwᵀ · coeff · Ch。 */
export function idct2d(coeff: ArrayLike<number>, width: number, height: number): Float32Array {
  const cw = dctMatrix(width);
  const ch = dctMatrix(height);
  const input = new Float32Array(width * height);
  for (let i = 0; i < input.length; i += 1) input[i] = coeff[i] ?? 0;
  const cwT = transpose(cw, width, width);
  const left = matMul(cwT, width, width, input, height);
  return matMul(left, width, height, ch, height);
}

/** 只保留左上角低频块，模拟 JPEG 式量化压缩。 */
export function keepLowFrequency(
  coeff: ArrayLike<number>,
  width: number,
  height: number,
  keepRatio: number,
): Float32Array {
  const keepW = Math.max(1, Math.min(width, Math.round(width * keepRatio)));
  const keepH = Math.max(1, Math.min(height, Math.round(height * keepRatio)));
  const out = new Float32Array(width * height);
  for (let y = 0; y < keepH; y += 1) {
    for (let x = 0; x < keepW; x += 1) {
      out[y * width + x] = coeff[y * width + x] ?? 0;
    }
  }
  return out;
}

/** 系数平方和占比，用于说明“保留了多少能量”。 */
export function coefficientEnergyRatio(
  original: ArrayLike<number>,
  kept: ArrayLike<number>,
): number {
  let total = 0;
  let keptEnergy = 0;
  for (let i = 0; i < original.length; i += 1) {
    total += original[i] * original[i];
    keptEnergy += kept[i] * kept[i];
  }
  return total > 0 ? keptEnergy / total : 0;
}

/** 单层二维 Haar 小波分解，子带尺寸为 floor(w/2) × floor(h/2)。 */
export function dwt2d(gray: ArrayLike<number>, width: number, height: number): DwtBands {
  const bw = Math.floor(width / 2);
  const bh = Math.floor(height / 2);
  const ll = new Float32Array(bw * bh);
  const lh = new Float32Array(bw * bh);
  const hl = new Float32Array(bw * bh);
  const hh = new Float32Array(bw * bh);
  for (let y = 0; y < bh; y += 1) {
    for (let x = 0; x < bw; x += 1) {
      const x0 = x * 2;
      const y0 = y * 2;
      const a = gray[y0 * width + x0] ?? 0;
      const b = gray[y0 * width + x0 + 1] ?? 0;
      const c = gray[(y0 + 1) * width + x0] ?? 0;
      const d = gray[(y0 + 1) * width + x0 + 1] ?? 0;
      const index = y * bw + x;
      ll[index] = (a + b + c + d) / 2;
      lh[index] = (a - b + c - d) / 2;
      hl[index] = (a + b - c - d) / 2;
      hh[index] = (a - b - c + d) / 2;
    }
  }
  return { ll, lh, hl, hh, width: bw, height: bh };
}

/** 单层 Haar 小波重建，返回 2bw × 2bh 的图像。 */
export function idwt2d(bands: DwtBands): { data: Float32Array; width: number; height: number } {
  const { ll, lh, hl, hh, width: bw, height: bh } = bands;
  const width = bw * 2;
  const height = bh * 2;
  const out = new Float32Array(width * height);
  for (let y = 0; y < bh; y += 1) {
    for (let x = 0; x < bw; x += 1) {
      const index = y * bw + x;
      const a = (ll[index] + lh[index] + hl[index] + hh[index]) / 2;
      const b = (ll[index] - lh[index] + hl[index] - hh[index]) / 2;
      const c = (ll[index] + lh[index] - hl[index] - hh[index]) / 2;
      const d = (ll[index] - lh[index] - hl[index] + hh[index]) / 2;
      const x0 = x * 2;
      const y0 = y * 2;
      out[y0 * width + x0] = a;
      out[y0 * width + x0 + 1] = b;
      out[(y0 + 1) * width + x0] = c;
      out[(y0 + 1) * width + x0 + 1] = d;
    }
  }
  return { data: out, width, height };
}

export interface DwtBandStat {
  key: "ll" | "lh" | "hl" | "hh";
  label: string;
  meanAbs: number;
  energyRatio: number;
}

export function dwtBandStats(bands: DwtBands): DwtBandStat[] {
  const entries: Array<[DwtBandStat["key"], string, Float32Array]> = [
    ["ll", "LL 低频近似", bands.ll],
    ["lh", "LH 水平细节", bands.lh],
    ["hl", "HL 垂直细节", bands.hl],
    ["hh", "HH 对角细节", bands.hh],
  ];
  const energy = entries.map(([, , data]) => data.reduce((sum, value) => sum + value * value, 0));
  const total = energy.reduce((sum, value) => sum + value, 0);
  return entries.map(([key, label, data], index) => ({
    key,
    label,
    meanAbs: data.length > 0 ? data.reduce((sum, value) => sum + Math.abs(value), 0) / data.length : 0,
    energyRatio: total > 0 ? energy[index] / total : 0,
  }));
}

/** 将任意浮点图归一化到 0~255，供 Canvas 显示；min==max 时输出中灰。 */
export function normalizeToBytes(data: ArrayLike<number>): Uint8ClampedArray {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < data.length; i += 1) {
    const value = data[i];
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const out = new Uint8ClampedArray(data.length);
  if (!Number.isFinite(min) || !Number.isFinite(max)) return out;
  const span = max - min;
  for (let i = 0; i < data.length; i += 1) {
    out[i] = span > 1e-9 ? Math.round(((data[i] - min) / span) * 255) : 128;
  }
  return out;
}

/** 频谱归一化值 → 热力颜色（深蓝 → 青 → 黄）。 */
export function spectrumColor(value: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, value));
  if (t < 0.5) {
    const k = t / 0.5;
    return [Math.round(15 + 25 * k), Math.round(23 + 190 * k), Math.round(42 + 210 * k)];
  }
  const k = (t - 0.5) / 0.5;
  return [Math.round(40 + 215 * k), Math.round(213 + 30 * k), Math.round(252 - 190 * k)];
}
