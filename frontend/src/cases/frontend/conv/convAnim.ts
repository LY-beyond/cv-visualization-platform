/**
 * 卷积滑窗动画的纯计算：输出尺寸、窗口序列、感受野、逐项乘积与累加。
 * 分阶段与参考站 convolution.js 对齐：窗口就位 → 逐项相乘 → 累加 → 写入输出。
 */

export type ConvKernelKey = "sobel_x" | "sobel_y" | "laplace" | "blur";

export interface ConvKernel {
  key: string;
  label: string;
  matrix: number[][];
}

export const KERNEL_SIZE = 3;
export const INPUT_SIZE = 7;

/** 单通道输入特征图（7×7）：左侧亮块与右侧暗块交界，便于观察边缘响应。 */
export const CONV_FEATURE: number[][] = [
  [2, 2, 2, 2, 8, 8, 8],
  [1, 2, 3, 2, 7, 9, 8],
  [2, 1, 2, 3, 8, 7, 9],
  [2, 3, 2, 2, 8, 8, 8],
  [8, 8, 8, 8, 1, 1, 1],
  [7, 9, 8, 7, 2, 1, 2],
  [8, 8, 7, 8, 1, 2, 1],
];

export const CONV_KERNELS: Record<string, ConvKernel> = {
  sobel_x: { key: "sobel_x", label: "Sobel 横向", matrix: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  sobel_y: { key: "sobel_y", label: "Sobel 纵向", matrix: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  laplace: { key: "laplace", label: "Laplace", matrix: [[0, 1, 0], [1, -4, 1], [0, 1, 0]] },
  blur: {
    key: "blur",
    label: "均值模糊",
    matrix: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]],
  },
};

export function kernelOf(key: string): ConvKernel {
  return CONV_KERNELS[key] ?? CONV_KERNELS.sobel_x;
}

export function outputSize(inputSize: number, kernelSize: number, stride: number): number {
  const size = Math.round(inputSize);
  const kernel = Math.max(1, Math.round(kernelSize));
  const step = Math.max(1, Math.round(stride));
  if (!Number.isFinite(size) || size < kernel) return 0;
  return Math.floor((size - kernel) / step) + 1;
}

export interface WindowPosition {
  /** 输出特征图中的行号 */
  row: number;
  /** 输出特征图中的列号 */
  col: number;
  /** 窗口左上角在输入中的行偏移 */
  top: number;
  /** 窗口左上角在输入中的列偏移 */
  left: number;
  /** 输出格在行优先顺序中的下标 */
  index: number;
}

/** 按行优先列出滑窗经过的全部位置。 */
export function windowPositions(inputSize: number, kernelSize: number, stride: number): WindowPosition[] {
  const out = outputSize(inputSize, kernelSize, stride);
  const step = Math.max(1, Math.round(stride));
  const positions: WindowPosition[] = [];
  for (let row = 0; row < out; row += 1) {
    for (let col = 0; col < out; col += 1) {
      positions.push({ row, col, top: row * step, left: col * step, index: row * out + col });
    }
  }
  return positions;
}

export function extractPatch(
  feature: number[][],
  top: number,
  left: number,
  kernelSize = KERNEL_SIZE,
): number[][] {
  return Array.from({ length: kernelSize }, (_, row) =>
    Array.from({ length: kernelSize }, (_, col) => feature[top + row]?.[left + col] ?? 0),
  );
}

/** 逐项乘积 x[u,v]·w[u,v]，行优先。 */
export function productsOf(patch: number[][], kernel: number[][]): number[][] {
  return patch.map((line, row) => line.map((value, col) => value * (kernel[row]?.[col] ?? 0)));
}

/** 把 3×3 乘积展平后做前缀和，第 k 项表示“前 k 个乘积的累加”。 */
export function cumulativeSums(products: number[][]): number[] {
  const flat = products.flat();
  const result: number[] = [];
  let sum = 0;
  flat.forEach((value) => {
    sum += value;
    result.push(sum);
  });
  return result;
}

export function windowSum(products: number[][]): number {
  return products.flat().reduce((acc, value) => acc + value, 0);
}

/** 完整卷积（互相关）结果，尺寸为 outputSize×outputSize。 */
export function convMap(feature: number[][], kernel: number[][], stride: number): number[][] {
  const inputSize = feature.length;
  const out = outputSize(inputSize, kernel.length, stride);
  const step = Math.max(1, Math.round(stride));
  return Array.from({ length: out }, (_, row) =>
    Array.from({ length: out }, (_, col) => {
      const patch = extractPatch(feature, row * step, col * step, kernel.length);
      return windowSum(productsOf(patch, kernel));
    }),
  );
}

/** 每个窗口的动画帧数：1 帧就位 + 9 帧逐项乘积 + 1 帧写入输出。 */
export const STEPS_PER_WINDOW = KERNEL_SIZE * KERNEL_SIZE + 2;

export function totalFrames(windowCount: number): number {
  return Math.max(1, windowCount * STEPS_PER_WINDOW);
}

export interface FrameState {
  windowIndex: number;
  /** 窗口内阶段：0 就位，1~9 逐项乘积，10 写入输出 */
  step: number;
  /** 已展示的乘积项数 */
  productCount: number;
  /** 是否已完成累加并写入输出格 */
  writing: boolean;
  /** 是否为最后一帧 */
  finished: boolean;
}

export function frameState(frame: number, windowCount: number): FrameState {
  const total = totalFrames(windowCount);
  const safe = Math.max(0, Math.min(Math.round(frame), total - 1));
  const windowIndex = Math.floor(safe / STEPS_PER_WINDOW);
  const step = safe % STEPS_PER_WINDOW;
  return {
    windowIndex,
    step,
    productCount: Math.max(0, Math.min(KERNEL_SIZE * KERNEL_SIZE, step)),
    writing: step === STEPS_PER_WINDOW - 1,
    finished: safe >= total - 1,
  };
}

/** 各阶段停留时长（毫秒，1× 速度），让“就位”和“写入”比逐项乘积更醒目。 */
export function stepDuration(step: number, speed = 1): number {
  const base = step === 0 ? 420 : step === STEPS_PER_WINDOW - 1 ? 650 : 150;
  const rate = Number.isFinite(speed) && speed > 0 ? speed : 1;
  return Math.max(60, Math.round(base / rate));
}
