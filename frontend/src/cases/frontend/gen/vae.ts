/**
 * 变分自编码器潜空间教学引擎（第11章 · 生成模型）。
 *
 * 这是**教学用示意解码器**，不是训练好的 VAE：
 * - 潜空间取 2 维、范围 [-2, 2]，解码器 = 4 个低频基函数（正弦 / 余弦 / 线性）的加权和，
 *   权重由 (z1, z2) 经 tanh 映射得到，所以 VAE 模式下邻近的 z 一定解码出相近的图（连续）；
 * - AE 模式模拟「自编码器只记住训练样本」的失效模式：12 个固定记忆潜点各自保存一张原型图，
 *   解码时查最近的记忆点，离记忆越远对比度越低、块状量化越强（图越碎、越趋灰）。
 *
 * 数值全部确定性计算，用来对比「潜空间是否连续」，不涉及任何论文指标。
 */

export const LATENT_MIN = -2;
export const LATENT_MAX = 2;
/** 解码输出分辨率（16×16 灰度）。 */
export const DECODE_SIZE = 16;

export type DecodeMode = "vae" | "ae";

export interface Latent {
  z1: number;
  z2: number;
}

export interface LatentCell {
  z: Latent;
  image: number[][];
}

/** 4 个基函数的线性组合系数：w_i = tanh(a·z1 + b·z2 + c)。 */
const WEIGHT_TABLE: [number, number, number][] = [
  [0.78, -0.52, 0.3],
  [-0.46, 0.72, -0.22],
  [0.6, 0.4, 0.48],
  [0.32, -0.66, -0.12],
];

function clamp01(value: number): number {
  if (value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

/** 4 个低频基函数：sin·cos、cos·sin、sin·sin、线性斜坡。 */
function basis(u: number, v: number): number[] {
  return [
    Math.sin(Math.PI * u + 0.4) * Math.cos(Math.PI * v - 0.3),
    Math.cos(Math.PI * u - 0.2) * Math.sin(Math.PI * v + 0.5),
    Math.sin(2 * Math.PI * u - 0.6) * Math.sin(Math.PI * v + 0.1),
    2 * u - 1,
  ];
}

function latentWeights(z: Latent): number[] {
  return WEIGHT_TABLE.map(([a, b, c]) => Math.tanh(a * z.z1 + b * z.z2 + c));
}

function renderWeights(weights: number[]): number[][] {
  const image: number[][] = [];
  for (let y = 0; y < DECODE_SIZE; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < DECODE_SIZE; x += 1) {
      const coefficients = basis(x / (DECODE_SIZE - 1), y / (DECODE_SIZE - 1));
      let sum = 0;
      for (let index = 0; index < weights.length; index += 1) {
        sum += weights[index] * coefficients[index];
      }
      row.push(clamp01(0.5 + sum / 7));
    }
    image.push(row);
  }
  return image;
}

/** 12 个「训练过的」记忆潜点（4×3 网格排布，覆盖 [-2,2]²）。 */
export const AE_TRAIN_POINTS: Latent[] = [
  { z1: -1.7, z2: -1.6 },
  { z1: -0.6, z2: -1.6 },
  { z1: 0.6, z2: -1.6 },
  { z1: 1.7, z2: -1.6 },
  { z1: -1.7, z2: 0 },
  { z1: -0.6, z2: 0 },
  { z1: 0.6, z2: 0 },
  { z1: 1.7, z2: 0 },
  { z1: -1.7, z2: 1.6 },
  { z1: -0.6, z2: 1.6 },
  { z1: 0.6, z2: 1.6 },
  { z1: 1.7, z2: 1.6 },
];

/** 记忆点对应的原型图（就是该点的连续解码结果，代表「网络记住的样本」）。 */
const AE_PROTOTYPES: number[][][] = AE_TRAIN_POINTS.map((z) => renderWeights(latentWeights(z)));

function nearestMemory(z: Latent): { index: number; distance: number } {
  let index = 0;
  let distance = Infinity;
  AE_TRAIN_POINTS.forEach((memory, memoryIndex) => {
    const current = Math.hypot(z.z1 - memory.z1, z.z2 - memory.z2);
    if (current < distance) {
      distance = current;
      index = memoryIndex;
    }
  });
  return { index, distance };
}

/** 确定性伪随机（sin 散列），用于块状破碎的固定纹理。 */
function hash2(a: number, b: number): number {
  const value = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return value - Math.floor(value);
}

/**
 * 解码：mode 为 "vae" 时连续平滑，"ae" 时查最近邻记忆点。
 * AE 的破碎程度按「到最近记忆点的距离」量化成 4 档，所以同一个记忆格内结果基本一致、
 * 跨格时突变——这正是潜空间不连续在可视化上的表现。
 */
export function decode(z: Latent, mode: DecodeMode): number[][] {
  if (mode === "vae") return renderWeights(latentWeights(z));

  const { index, distance } = nearestMemory(z);
  const prototype = AE_PROTOTYPES[index];
  // 距离 0 → 0 档（原样），距离 ≥ 0.9 → 3 档（最碎最灰）
  const level = Math.min(1, distance / 0.9);
  const broken = Math.round(level * 3) / 3;
  const contrast = 1 - 0.55 * broken;
  const blockSize = 1 + Math.round(broken * 3);

  const image: number[][] = [];
  for (let y = 0; y < DECODE_SIZE; y += 1) {
    const row: number[] = [];
    for (let x = 0; x < DECODE_SIZE; x += 1) {
      const blockY = Math.floor(y / blockSize);
      const blockX = Math.floor(x / blockSize);
      const sourceY = Math.min(DECODE_SIZE - 1, Math.floor(blockY * blockSize + blockSize / 2));
      const sourceX = Math.min(DECODE_SIZE - 1, Math.floor(blockX * blockSize + blockSize / 2));
      // 每个块叠加固定偏移：broken 越大偏移越强，视觉上就是块状错位 + 发灰
      const offset = (hash2(blockX + index * 13, blockY + index * 7) - 0.5) * 0.5 * broken;
      row.push(clamp01(0.5 + (prototype[sourceY][sourceX] - 0.5) * contrast + offset));
    }
    image.push(row);
  }
  return image;
}

/**
 * 潜空间网格：steps×steps 个点覆盖 [-2,2]²，按行优先返回，
 * 行从 z2=+2 递减到 z2=-2，列从 z1=-2 递增到 +2（与屏幕坐标一致）。
 */
export function latentGrid(options: { mode: DecodeMode; steps?: number }): LatentCell[] {
  const steps = Math.max(2, Math.round(options.steps ?? 9));
  const cells: LatentCell[] = [];
  for (let row = 0; row < steps; row += 1) {
    for (let col = 0; col < steps; col += 1) {
      const z = {
        z1: LATENT_MIN + ((LATENT_MAX - LATENT_MIN) * col) / (steps - 1),
        z2: LATENT_MAX - ((LATENT_MAX - LATENT_MIN) * row) / (steps - 1),
      };
      cells.push({ z, image: decode(z, options.mode) });
    }
  }
  return cells;
}

/** 潜空间线性插值：t=0 返回 A，t=1 返回 B，中间为 z 与解码图的连续过渡。 */
export function interpolate(
  zA: Latent,
  zB: Latent,
  t: number,
  mode: DecodeMode,
): { t: number; z: Latent; image: number[][] } {
  const clamped = clamp01(t);
  // 端点直接返回输入，避免浮点累积导致 t=1 时 z 与 zB 差一个 ulp
  const z =
    clamped === 0
      ? { z1: zA.z1, z2: zA.z2 }
      : clamped === 1
        ? { z1: zB.z1, z2: zB.z2 }
        : {
            z1: zA.z1 + (zB.z1 - zA.z1) * clamped,
            z2: zA.z2 + (zB.z2 - zA.z2) * clamped,
          };
  return { t: clamped, z, image: decode(z, mode) };
}
