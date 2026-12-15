/**
 * 工业异常检测实验台引擎（第5章 · PatchCore 记忆库思想）。
 *
 * 只学「正常」，不学缺陷：
 * - syntheticSurface 生成 96×96 灰度工业表面（拉丝纹理 + 可选划痕 / 污点缺陷，确定性）；
 * - patchFeatures 把图像切成 patch×patch 的块，每块提取 [均值, 标准差, 梯度能量] 三维特征；
 * - buildMemoryBank 从正常图按固定种子子采样若干块特征作为记忆库，并用全量正常块统计
 *   均值 / 标准差，把特征标准化到同一量纲；
 * - scoreImage 逐块求最近邻欧氏距离，归一化成 0~1 热图，图像级分数取最大距离，
 *   超过阈值即判为异常。
 *
 * 图像与缺陷位置都是仿真数据，但特征、最近邻距离、热图与判定全部真实计算。
 */

export const SURFACE_SIZE = 96;
export const DEFAULT_PATCH = 8;
export const DEFAULT_SAMPLE_RATIO = 0.5;
export const DEFAULT_THRESHOLD = 3.2;

export type DefectType = "none" | "scratch" | "stain";

export interface DefectBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Surface {
  image: number[][];
  defect: DefectType;
  /** 缺陷的包围盒，仅用于 UI 高亮；无缺陷为 null。 */
  defectBox: DefectBox | null;
  seed: number;
}

/** 确定性伪随机（mulberry32），用于固定纹理与采样顺序。 */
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

const clamp01 = (value: number) => Math.max(0, Math.min(1, value));

function smoothstep(edge0: number, edge1: number, value: number): number {
  if (edge1 <= edge0) return value >= edge1 ? 1 : 0;
  const t = Math.max(0, Math.min(1, (value - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/** 划痕所在线段：从 (26,18) 到 (72,78)。 */
const SCRATCH_A = { x: 26, y: 18 };
const SCRATCH_B = { x: 72, y: 78 };
/** 污点中心与半径。 */
const STAIN_CENTER = { x: 62, y: 58 };
const STAIN_SIGMA = 8;

function distanceToScratch(x: number, y: number): number {
  const dx = SCRATCH_B.x - SCRATCH_A.x;
  const dy = SCRATCH_B.y - SCRATCH_A.y;
  const lengthSq = dx * dx + dy * dy;
  const t = Math.max(0, Math.min(1, ((x - SCRATCH_A.x) * dx + (y - SCRATCH_A.y) * dy) / lengthSq));
  const px = SCRATCH_A.x + t * dx;
  const py = SCRATCH_A.y + t * dy;
  return Math.hypot(x - px, y - py);
}

/**
 * 生成工业表面灰度图：拉丝纹理（沿 x 的细条纹）+ 低频斑驳 + 细颗粒，
 * 再按 defect 叠加划痕或污点。seed 只改变纹理，不改变缺陷几何。
 */
export function syntheticSurface({
  defect,
  seed = 0,
}: {
  defect: DefectType;
  seed?: number;
}): Surface {
  const random = mulberry32(17 + seed * 7919);
  const coarseSize = 12;
  const cell = SURFACE_SIZE / coarseSize;
  const coarse: number[][] = Array.from({ length: coarseSize }, () =>
    Array.from({ length: coarseSize }, () => random()),
  );
  const rowPhase: number[] = Array.from({ length: SURFACE_SIZE }, () => random() * Math.PI * 2);
  const image: number[][] = [];
  for (let y = 0; y < SURFACE_SIZE; y += 1) {
    const row: number[] = [];
    const cy = Math.max(0, Math.min(coarseSize - 1.001, y / cell));
    const y0 = Math.floor(cy);
    const y1 = Math.min(coarseSize - 1, y0 + 1);
    const fy = cy - y0;
    for (let x = 0; x < SURFACE_SIZE; x += 1) {
      const cx = Math.max(0, Math.min(coarseSize - 1.001, x / cell));
      const x0 = Math.floor(cx);
      const x1 = Math.min(coarseSize - 1, x0 + 1);
      const fx = cx - x0;
      const top = coarse[y0][x0] * (1 - fx) + coarse[y0][x1] * fx;
      const bottom = coarse[y1][x0] * (1 - fx) + coarse[y1][x1] * fx;
      const blotch = (top * (1 - fy) + bottom * fy - 0.5) * 0.08;
      const brush = 0.03 * Math.sin(x / 2.7 + rowPhase[y]) * (0.65 + 0.35 * Math.sin(y / 11));
      const grain = (random() - 0.5) * 0.02;
      let value = 0.58 + blotch + brush + grain;
      if (defect === "scratch") {
        const distance = distanceToScratch(x + 0.5, y + 0.5);
        const band = 1 - smoothstep(0.7, 2.1, distance);
        value -= 0.34 * band;
      } else if (defect === "stain") {
        const distance = Math.hypot(x + 0.5 - STAIN_CENTER.x, y + 0.5 - STAIN_CENTER.y);
        value -= 0.19 * Math.exp(-(distance * distance) / (2 * STAIN_SIGMA * STAIN_SIGMA));
      }
      row.push(clamp01(value));
    }
    image.push(row);
  }
  let defectBox: DefectBox | null = null;
  if (defect === "scratch") {
    defectBox = {
      x: Math.min(SCRATCH_A.x, SCRATCH_B.x) - 3,
      y: Math.min(SCRATCH_A.y, SCRATCH_B.y) - 3,
      w: Math.abs(SCRATCH_B.x - SCRATCH_A.x) + 6,
      h: Math.abs(SCRATCH_B.y - SCRATCH_A.y) + 6,
    };
  } else if (defect === "stain") {
    defectBox = {
      x: STAIN_CENTER.x - STAIN_SIGMA - 2,
      y: STAIN_CENTER.y - STAIN_SIGMA - 2,
      w: (STAIN_SIGMA + 2) * 2,
      h: (STAIN_SIGMA + 2) * 2,
    };
  }
  return { image, defect, defectBox, seed };
}

export interface PatchFeatureResult {
  patch: number;
  gridX: number;
  gridY: number;
  /** tiles[row][col] = [均值, 标准差, 梯度能量] */
  tiles: number[][][];
}

/**
 * 逐块特征：patch×patch 内的灰度均值、标准差，以及内部像素的平均梯度幅值。
 * 图像边长不能被 patch 整除时丢弃边缘余量。
 */
export function patchFeatures(image: number[][], { patch }: { patch: number }): PatchFeatureResult {
  const height = image.length;
  const width = image[0].length;
  const size = Math.max(4, Math.round(patch));
  const gridX = Math.floor(width / size);
  const gridY = Math.floor(height / size);
  const tiles: number[][][] = [];
  for (let row = 0; row < gridY; row += 1) {
    const tileRow: number[][] = [];
    for (let col = 0; col < gridX; col += 1) {
      const x0 = col * size;
      const y0 = row * size;
      let sum = 0;
      let sumSq = 0;
      let gradient = 0;
      let gradientCount = 0;
      for (let y = y0; y < y0 + size; y += 1) {
        for (let x = x0; x < x0 + size; x += 1) {
          const value = image[y][x];
          sum += value;
          sumSq += value * value;
          if (x0 + 1 <= x && x <= x0 + size - 2 && y0 + 1 <= y && y <= y0 + size - 2) {
            const gx = (image[y][x + 1] - image[y][x - 1]) / 2;
            const gy = (image[y + 1][x] - image[y - 1][x]) / 2;
            gradient += Math.hypot(gx, gy);
            gradientCount += 1;
          }
        }
      }
      const pixels = size * size;
      const mean = sum / pixels;
      const variance = Math.max(0, sumSq / pixels - mean * mean);
      tileRow.push([mean, Math.sqrt(variance), gradientCount > 0 ? gradient / gradientCount : 0]);
    }
    tiles.push(tileRow);
  }
  return { patch: size, gridX, gridY, tiles };
}

export interface MemoryBank {
  patch: number;
  gridX: number;
  gridY: number;
  /** 子采样后的记忆库特征。 */
  features: number[][];
  /** 正常块的块数（子采样前）。 */
  totalTiles: number;
  /** 每个特征维度的均值 / 标准差，用于标准化距离。 */
  mean: number[];
  std: number[];
}

/**
 * 记忆库构建：先对全部正常块统计每维均值方差，再按固定种子洗牌子采样 sampleRatio 比例的块。
 * 真实 PatchCore 用贪心 coreset 选代表块，这里用定额随机子采样近似，效果等价（同为只存正常特征）。
 */
export function buildMemoryBank(
  normalImage: number[][],
  { patch, sampleRatio }: { patch: number; sampleRatio: number },
): MemoryBank {
  const { patch: size, gridX, gridY, tiles } = patchFeatures(normalImage, { patch });
  const flat: number[][] = [];
  for (const tileRow of tiles) for (const tile of tileRow) flat.push(tile);
  const dims = flat[0]?.length ?? 3;
  const mean = new Array<number>(dims).fill(0);
  const std = new Array<number>(dims).fill(0);
  for (const tile of flat) {
    for (let d = 0; d < dims; d += 1) mean[d] += tile[d] / flat.length;
  }
  for (const tile of flat) {
    for (let d = 0; d < dims; d += 1) std[d] += (tile[d] - mean[d]) ** 2 / flat.length;
  }
  for (let d = 0; d < dims; d += 1) std[d] = Math.max(1e-3, Math.sqrt(std[d]));

  const order = flat.map((_, index) => index);
  const random = mulberry32(1234 + size);
  for (let index = order.length - 1; index > 0; index -= 1) {
    const swap = Math.floor(random() * (index + 1));
    const tmp = order[index];
    order[index] = order[swap];
    order[swap] = tmp;
  }
  const ratio = Math.max(0.05, Math.min(1, sampleRatio));
  const take = Math.max(1, Math.round(flat.length * ratio));
  const features = order.slice(0, take).map((index) => flat[index]);
  return { patch: size, gridX, gridY, features, totalTiles: flat.length, mean, std };
}

export interface AnomalyResult {
  /** 归一化到 0~1 的异常热图（行优先，与 tiles 对齐）。 */
  heatmap: number[][];
  /** 标准化后的最近邻距离。 */
  distances: number[][];
  /** 图像级分数 = 最大最近邻距离。 */
  score: number;
  threshold: number;
  decision: "normal" | "anomaly";
  /** 超过阈值的块占比。 */
  anomalyRatio: number;
  /** 距离最大的块坐标。 */
  peak: { row: number; col: number };
  patch: number;
  gridX: number;
  gridY: number;
}

/** 标准化欧氏距离：每维除以正常块的统计标准差，避免均值维淹没纹理维。 */
function scaledDistance(a: number[], b: number[], std: number[]): number {
  let sum = 0;
  for (let d = 0; d < a.length; d += 1) {
    const diff = (a[d] - b[d]) / std[d];
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}

/**
 * 逐块最近邻打分：每个测试块在记忆库中找最近的正常块，距离作为异常分数。
 * 热图按当前图的最大距离归一化，因此峰值恒为 1，便于观色。
 */
export function scoreImage(
  testImage: number[][],
  bank: MemoryBank,
  { patch, threshold }: { patch: number; threshold: number },
): AnomalyResult {
  const { patch: size, gridX, gridY, tiles } = patchFeatures(testImage, { patch });
  const distances: number[][] = [];
  let maxDistance = 0;
  let peak = { row: 0, col: 0 };
  for (let row = 0; row < gridY; row += 1) {
    const distanceRow: number[] = [];
    for (let col = 0; col < gridX; col += 1) {
      const feature = tiles[row][col];
      let nearest = Number.POSITIVE_INFINITY;
      for (const memory of bank.features) {
        const distance = scaledDistance(feature, memory, bank.std);
        if (distance < nearest) nearest = distance;
      }
      if (!Number.isFinite(nearest)) nearest = 0;
      distanceRow.push(nearest);
      if (nearest > maxDistance) {
        maxDistance = nearest;
        peak = { row, col };
      }
    }
    distances.push(distanceRow);
  }
  const scale = maxDistance > 1e-9 ? maxDistance : 1;
  const heatmap = distances.map((row) => row.map((value) => clamp01(value / scale)));
  let above = 0;
  let total = 0;
  for (const row of distances) {
    for (const value of row) {
      total += 1;
      if (value >= threshold) above += 1;
    }
  }
  return {
    heatmap,
    distances,
    score: maxDistance,
    threshold,
    decision: maxDistance >= threshold ? "anomaly" : "normal",
    anomalyRatio: total > 0 ? above / total : 0,
    peak,
    patch: size,
    gridX,
    gridY,
  };
}
