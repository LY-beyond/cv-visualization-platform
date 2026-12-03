/**
 * 感知哈希（pHash）：32×32 灰度 → 8×8 低频 DCT → 中值二值化 → 64 bit 指纹 → 汉明距离。
 *
 * 设计参考：together-yolo 的 `phash()` / `hamming_distance()` 思路（MIT），本文件为独立实现。
 * 用途是「判断两帧画面是否近似相同」的门控，不是模型精度，也不能替代内容理解。
 * 注意：纯色 / 大面积均匀背景会让 DCT 低频几乎全为零，中值阈值退化成噪声判定。
 */

const HASH_SIZE = 32;
const LOW_FREQ = 8;

/** RGBA → 灰度（BT.601 权重）。 */
export function toGray(data: Uint8ClampedArray | number[], width: number, height: number): Float32Array {
  const gray = new Float32Array(width * height);
  for (let index = 0; index < gray.length; index += 1) {
    const offset = index * 4;
    gray[index] = 0.299 * data[offset] + 0.587 * data[offset + 1] + 0.114 * data[offset + 2];
  }
  return gray;
}

/** 双线性缩放灰度图到指定方形尺寸。 */
export function resizeGray(gray: Float32Array, width: number, height: number, size: number): Float32Array {
  const output = new Float32Array(size * size);
  if (width <= 0 || height <= 0) return output;
  for (let y = 0; y < size; y += 1) {
    const sourceY = ((y + 0.5) * height) / size - 0.5;
    const y0 = Math.max(0, Math.min(height - 1, Math.floor(sourceY)));
    const y1 = Math.min(height - 1, y0 + 1);
    const dy = Math.max(0, Math.min(1, sourceY - Math.floor(sourceY)));
    for (let x = 0; x < size; x += 1) {
      const sourceX = ((x + 0.5) * width) / size - 0.5;
      const x0 = Math.max(0, Math.min(width - 1, Math.floor(sourceX)));
      const x1 = Math.min(width - 1, x0 + 1);
      const dx = Math.max(0, Math.min(1, sourceX - Math.floor(sourceX)));
      const top = gray[y0 * width + x0] * (1 - dx) + gray[y0 * width + x1] * dx;
      const bottom = gray[y1 * width + x0] * (1 - dx) + gray[y1 * width + x1] * dx;
      output[y * size + x] = top * (1 - dy) + bottom * dy;
    }
  }
  return output;
}

let cosTable: Float32Array | null = null;
let cosTableSize = 0;

function buildCos(size: number): Float32Array {
  if (cosTable && cosTableSize === size) return cosTable;
  const table = new Float32Array(size * size);
  for (let u = 0; u < size; u += 1) {
    for (let x = 0; x < size; x += 1) {
      table[u * size + x] = Math.cos(((2 * x + 1) * u * Math.PI) / (2 * size));
    }
  }
  cosTable = table;
  cosTableSize = size;
  return table;
}

/** 二维 DCT-II（可分离实现：先行后列）。 */
export function dct2d(input: Float32Array, size: number): Float32Array {
  const cos = buildCos(size);
  const temp = new Float32Array(size * size);
  for (let y = 0; y < size; y += 1) {
    for (let u = 0; u < size; u += 1) {
      let sum = 0;
      for (let x = 0; x < size; x += 1) sum += input[y * size + x] * cos[u * size + x];
      temp[y * size + u] = sum;
    }
  }
  const output = new Float32Array(size * size);
  for (let v = 0; v < size; v += 1) {
    for (let u = 0; u < size; u += 1) {
      let sum = 0;
      for (let y = 0; y < size; y += 1) sum += temp[y * size + u] * cos[v * size + y];
      output[v * size + u] = sum;
    }
  }
  return output;
}

export interface PerceptualHash {
  /** 64 bit 指纹，长度 64，元素为 0/1。 */
  hash: Uint8Array;
  /** 8×8 低频系数（行优先），coefficients[0] 为 DC 分量。 */
  coefficients: Float32Array;
  /** 排除 DC 后 63 个系数的中值，作为二值化阈值。 */
  median: number;
  /** DC 分量单独保留，便于解释“为何排除”。 */
  dc: number;
}

/** 对 32×32 灰度图计算 pHash。 */
export function perceptualHash(gray32: Float32Array): PerceptualHash {
  const spectrum = dct2d(gray32, HASH_SIZE);
  const coefficients = new Float32Array(LOW_FREQ * LOW_FREQ);
  for (let v = 0; v < LOW_FREQ; v += 1) {
    for (let u = 0; u < LOW_FREQ; u += 1) {
      coefficients[v * LOW_FREQ + u] = spectrum[v * HASH_SIZE + u];
    }
  }
  const dc = coefficients[0];
  const rest = Array.from(coefficients.slice(1)).sort((a, b) => a - b);
  const mid = Math.floor(rest.length / 2);
  const median = rest.length % 2 === 0 ? (rest[mid - 1] + rest[mid]) / 2 : rest[mid];
  const hash = new Uint8Array(coefficients.length);
  for (let index = 0; index < coefficients.length; index += 1) {
    hash[index] = coefficients[index] > median ? 1 : 0;
  }
  return { hash, coefficients, median, dc };
}

/** 从任意尺寸 RGBA 图像计算 pHash（内部缩放到 32×32）。 */
export function hashFromImageData(data: Uint8ClampedArray | number[], width: number, height: number): PerceptualHash {
  const gray = resizeGray(toGray(data, width, height), width, height, HASH_SIZE);
  return perceptualHash(gray);
}

export function hammingDistance(a: Uint8Array, b: Uint8Array): number {
  const length = Math.min(a.length, b.length);
  let distance = 0;
  for (let index = 0; index < length; index += 1) {
    if (a[index] !== b[index]) distance += 1;
  }
  return distance;
}

/** 相似度 = 1 − 汉明距离 / 64。 */
export function similarity(a: Uint8Array, b: Uint8Array): number {
  const length = Math.max(1, Math.min(a.length, b.length));
  return 1 - hammingDistance(a, b) / length;
}

/** 指纹转 16 位十六进制。 */
export function hashHex(hash: Uint8Array): string {
  let text = "";
  for (let index = 0; index < hash.length; index += 4) {
    const nibble = (hash[index] << 3) | (hash[index + 1] << 2) | (hash[index + 2] << 1) | hash[index + 3];
    text += nibble.toString(16);
  }
  return text;
}

export { HASH_SIZE, LOW_FREQ };
