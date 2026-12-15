/**
 * 图像复原教学引擎（第2章 · 传统滤波 vs 学习型复原）。
 *
 * 全部数值由确定性合成图真实计算：
 * - syntheticImage() 生成 96×96 灰度教学图（渐变 + 条纹 + 圆 + 方块）；
 * - degrade() 用固定种子的高斯噪声（线性同余 + Box-Muller）与可选 3×3 均值模糊得到退化图；
 * - medianFilter / gaussianFilter 是真实的空间域滤波实现（边界复制填充）；
 * - restoreLearnable() 是**演示用固定算子组合**（可分离高斯平滑 + 边缘引导锐化），
 *   不代表任何训练好的网络，也不参与任何指标对比的「论文数值」；
 * - psnr / ssim 按定义逐像素统计，SSIM 使用不重叠 8×8 窗口并对块结果取平均，
 *   常数按常用取值 C1=(0.01·L)²、C2=(0.03·L)² 固定（教学化简，不做高斯加权窗口）。
 */

/** 灰度图：行优先的二维数组，取值 0..255。 */
export type GrayImage = number[][];

export const IMAGE_SIZE = 96;
/** 灰度动态范围上限，PSNR 使用 L=255。 */
export const MAX_LEVEL = 255;

function clamp255(value: number): number {
  if (value < 0) return 0;
  if (value > MAX_LEVEL) return MAX_LEVEL;
  return value;
}

/** 固定种子线性同余发生器（0 ≤ r < 1）。 */
function lcg(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/** 标准正态采样（Box-Muller），均值 0、方差 1，确定性。 */
function gaussianSampler(seed: number): () => number {
  const random = lcg(seed);
  return () => {
    const u1 = Math.max(random(), 1e-7);
    const u2 = random();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

/** 合成教学图：缓慢竖直渐变 + 斜向条纹 + 圆形高亮 + 方块高亮。 */
export function syntheticImage(): GrayImage {
  const image: GrayImage = [];
  for (let y = 0; y < IMAGE_SIZE; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < IMAGE_SIZE; x += 1) {
      // 缓慢渐变：上暗下亮，叠加轻微横向正弦让背景不是纯一维
      let value = 42 + 92 * (y / (IMAGE_SIZE - 1)) + 16 * Math.sin(x / 9);
      // 斜向条纹：周期 18，占空比 1/2，用来观察滤波对细结构的影响
      if ((x + y) % 18 < 9) value += 28;
      // 圆：中心 (62, 30)，半径 15
      if ((x - 62) ** 2 + (y - 30) ** 2 <= 15 ** 2) value = 222;
      // 方块：[18, 44) × [58, 84)
      if (x >= 18 && x < 44 && y >= 58 && y < 84) value = 244;
      row.push(clamp255(value));
    }
    image.push(row);
  }
  return image;
}

/** 一维可分离卷积（先水平后竖直，边界复制填充）。 */
function convolveSeparable(image: GrayImage, kernel: number[]): GrayImage {
  const height = image.length;
  const width = image[0]?.length ?? 0;
  const radius = Math.floor(kernel.length / 2);

  const horizontal: GrayImage = image.map((row) =>
    row.map((_, x) => {
      let sum = 0;
      for (let k = 0; k < kernel.length; k += 1) {
        const xx = Math.min(width - 1, Math.max(0, x + k - radius));
        sum += row[xx] * kernel[k];
      }
      return sum;
    }),
  );

  return Array.from({ length: height }, (_, y) =>
    Array.from({ length: width }, (_, x) => {
      let sum = 0;
      for (let k = 0; k < kernel.length; k += 1) {
        const yy = Math.min(height - 1, Math.max(0, y + k - radius));
        sum += horizontal[yy][x] * kernel[k];
      }
      return sum;
    }),
  );
}

/** 归一化一维高斯核。 */
function gaussianKernel(size: number): number[] {
  const radius = Math.floor(size / 2);
  const sigma = Math.max(0.6, radius / 2);
  const weights = Array.from({ length: size }, (_, index) => Math.exp(-((index - radius) ** 2) / (2 * sigma * sigma)));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}

/** 3×3 均值模糊（可分离实现，等价于二维盒滤波）。 */
export function boxBlur(image: GrayImage, kernelSize = 3): GrayImage {
  const size = Math.max(3, kernelSize % 2 === 0 ? kernelSize + 1 : kernelSize);
  const kernel = new Array(size).fill(1 / size);
  return convolveSeparable(image, kernel).map((row) => row.map(clamp255));
}

export interface DegradeOptions {
  /** 高斯噪声标准差，0..40（灰度级）。 */
  noiseSigma: number;
  /** 是否先做 3×3 均值模糊。 */
  blur: boolean;
}

export interface DegradedPair {
  /** 未退化的原图（深拷贝，避免调用方误改）。 */
  original: GrayImage;
  /** 退化后的观测图。 */
  degraded: GrayImage;
}

/** 退化模型：先（可选）均值模糊，再叠加固定种子的高斯噪声。 */
export function degrade(image: GrayImage, options: DegradeOptions): DegradedPair {
  const random = gaussianSampler(20260401);
  const base = options.blur ? boxBlur(image, 3) : image.map((row) => [...row]);
  const degraded = base.map((row) => row.map((value) => clamp255(value + random() * options.noiseSigma)));
  return { original: image.map((row) => [...row]), degraded };
}

/** 中值滤波：窗口内取中位数，对孤立噪点（长尾噪声）比均值类滤波更稳。 */
export function medianFilter(image: GrayImage, kernelSize = 3): GrayImage {
  const radius = Math.max(1, Math.floor(kernelSize / 2));
  const height = image.length;
  const width = image[0]?.length ?? 0;
  const output: GrayImage = [];

  for (let y = 0; y < height; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < width; x += 1) {
      const window: number[] = [];
      for (let dy = -radius; dy <= radius; dy += 1) {
        const yy = Math.min(height - 1, Math.max(0, y + dy));
        for (let dx = -radius; dx <= radius; dx += 1) {
          const xx = Math.min(width - 1, Math.max(0, x + dx));
          window.push(image[yy][xx]);
        }
      }
      window.sort((a, b) => a - b);
      row.push(window[Math.floor(window.length / 2)]);
    }
    output.push(row);
  }
  return output;
}

/** 高斯滤波：默认 5×5 可分离高斯核（σ 由窗口大小推出）。 */
export function gaussianFilter(image: GrayImage, kernelSize = 5): GrayImage {
  const size = Math.max(3, kernelSize % 2 === 0 ? kernelSize + 1 : kernelSize);
  return convolveSeparable(image, gaussianKernel(size)).map((row) => row.map(clamp255));
}

/**
 * 「学习型复原」演示算子：固定组合而非训练好的网络。
 *
 * 结构上是可分离的两级高斯（细尺度 5×5、粗尺度 9×9）：
 * 1. 细尺度平滑负责压噪；
 * 2. 用 (细尺度 − 粗尺度) 作为带通细节，按梯度幅值给权重做边缘引导锐化，
 *    平坦区域权重接近 0（不再放大噪声），边缘处权重接近 1（把被平滑掉的锐度找回来）。
 */
export function restoreLearnable(image: GrayImage): GrayImage {
  const height = image.length;
  const width = image[0]?.length ?? 0;
  const fine = convolveSeparable(image, gaussianKernel(5));
  const coarse = convolveSeparable(image, gaussianKernel(9));

  return fine.map((row, y) =>
    row.map((value, x) => {
      const left = fine[y][Math.max(0, x - 1)];
      const right = fine[y][Math.min(width - 1, x + 1)];
      const up = fine[Math.max(0, y - 1)][x];
      const down = fine[Math.min(height - 1, y + 1)][x];
      const gradient = Math.hypot((right - left) / 2, (down - up) / 2);
      // 梯度 ≥ 12 灰度级/像素视为强边缘，权重饱和到 1
      const weight = Math.min(1, gradient / 12);
      return clamp255(value + 1.1 * weight * (value - coarse[y][x]));
    }),
  );
}

/** 峰值信噪比（dB）：MSE 为 0 时返回 Infinity。 */
export function psnr(a: GrayImage, b: GrayImage): number {
  const height = a.length;
  const width = a[0]?.length ?? 0;
  let squaredError = 0;
  let count = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const diff = a[y][x] - (b[y]?.[x] ?? 0);
      squaredError += diff * diff;
      count += 1;
    }
  }
  if (count === 0) return Infinity;
  const mse = squaredError / count;
  if (mse === 0) return Infinity;
  return 10 * Math.log10((MAX_LEVEL * MAX_LEVEL) / mse);
}

/**
 * 结构相似度 SSIM：按不重叠 window×window 块统计均值/方差/协方差后取平均。
 * C1 = (0.01·L)²、C2 = (0.03·L)²，块内使用总体（除以 n）统计量；
 * 真实实现通常用高斯加权滑动窗口，这里是为教学化简的块版本。
 */
export function ssim(a: GrayImage, b: GrayImage, options: { window?: number } = {}): number {
  const window = Math.max(1, Math.floor(options.window ?? 8));
  const height = a.length;
  const width = a[0]?.length ?? 0;
  const c1 = (0.01 * MAX_LEVEL) ** 2;
  const c2 = (0.03 * MAX_LEVEL) ** 2;
  let total = 0;
  let blocks = 0;

  for (let by = 0; by < height; by += window) {
    for (let bx = 0; bx < width; bx += window) {
      const rows = Math.min(window, height - by);
      const cols = Math.min(window, width - bx);
      const n = rows * cols;
      if (n === 0) continue;

      let meanA = 0;
      let meanB = 0;
      for (let y = 0; y < rows; y += 1) {
        for (let x = 0; x < cols; x += 1) {
          meanA += a[by + y][bx + x];
          meanB += b[by + y]?.[bx + x] ?? 0;
        }
      }
      meanA /= n;
      meanB /= n;

      let varA = 0;
      let varB = 0;
      let cov = 0;
      for (let y = 0; y < rows; y += 1) {
        for (let x = 0; x < cols; x += 1) {
          const da = a[by + y][bx + x] - meanA;
          const db = (b[by + y]?.[bx + x] ?? 0) - meanB;
          varA += da * da;
          varB += db * db;
          cov += da * db;
        }
      }
      varA /= n;
      varB /= n;
      cov /= n;

      total += ((2 * meanA * meanB + c1) * (2 * cov + c2)) / ((meanA * meanA + meanB * meanB + c1) * (varA + varB + c2));
      blocks += 1;
    }
  }

  return blocks === 0 ? 1 : total / blocks;
}
