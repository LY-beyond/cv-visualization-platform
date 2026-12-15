/**
 * 关键点热图回归与亚像素解码教学引擎（第10章 · 人体姿态估计）。
 *
 * 真实计算的部分：
 * - cocoKeypoints17() 给出 96×96 画布内一个站姿的 17 个 COCO 关键点（确定性常量）；
 * - gaussianHeatmap() 在 size×size 的网格上按 σ 采样二维高斯真值热图，
 *   与真实训练管线一致地量化到 8 bit（这也是 σ 相对网格过小时峰值被量化为 0 的原因）；
 * - decodePeak() 是 argmax 解码（分辨率量化误差），decodeCentroid() 是峰值邻域加权质心
 *   （亚像素解码），两者都把热图坐标换算回 96×96 原图坐标；
 * - evaluateDecoding() 对 17 点逐个解码并统计平均/最大误差与 PCK@0.2
 *   （阈值为原图短边 96 的 20%，即 19.2 px）。
 *
 * 关节坐标是教学用的合成站姿，不对应任何公开数据集的标注。
 */

/** 原图（关键点坐标系）边长。 */
export const IMAGE_SIZE = 96;
/** PCK 阈值：原图短边的 20%。 */
export const PCK_THRESHOLD = IMAGE_SIZE * 0.2;

export interface Keypoint {
  name: string;
  label: string;
  x: number;
  y: number;
}

export interface Heatmap {
  /** 热图边长（格子数）。 */
  size: number;
  /** 行优先的强度网格，取值 0..1（已量化到 8 bit）。 */
  data: number[][];
}

export interface Point {
  x: number;
  y: number;
}

/** COCO 17 点骨架连接（下标对应 cocoKeypoints17 的顺序）。 */
export const COCO_SKELETON: [number, number][] = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

/** 一个站姿的 17 点真值坐标（96×96 画布，坐标为亚像素小数）。 */
export function cocoKeypoints17(): Keypoint[] {
  return [
    { name: "nose", label: "鼻", x: 48.2, y: 19.6 },
    { name: "left_eye", label: "左眼", x: 44.6, y: 17.2 },
    { name: "right_eye", label: "右眼", x: 51.7, y: 17.4 },
    { name: "left_ear", label: "左耳", x: 41.1, y: 19.3 },
    { name: "right_ear", label: "右耳", x: 55.2, y: 19.5 },
    { name: "left_shoulder", label: "左肩", x: 38.4, y: 33.1 },
    { name: "right_shoulder", label: "右肩", x: 58.1, y: 33.4 },
    { name: "left_elbow", label: "左肘", x: 33.2, y: 45.8 },
    { name: "right_elbow", label: "右肘", x: 63.4, y: 46.1 },
    { name: "left_wrist", label: "左腕", x: 30.1, y: 57.6 },
    { name: "right_wrist", label: "右腕", x: 66.3, y: 58.2 },
    { name: "left_hip", label: "左髋", x: 42.2, y: 56.4 },
    { name: "right_hip", label: "右髋", x: 54.3, y: 56.6 },
    { name: "left_knee", label: "左膝", x: 41.3, y: 71.2 },
    { name: "right_knee", label: "右膝", x: 55.1, y: 71.5 },
    { name: "left_ankle", label: "左踝", x: 40.4, y: 87.3 },
    { name: "right_ankle", label: "右踝", x: 56.2, y: 87.6 },
  ];
}

/** 热图格子 → 原图坐标的缩放比。 */
function cellScale(size: number): number {
  return IMAGE_SIZE / size;
}

/**
 * 由真值点生成高斯热图：第 i 个点在网格中心处采样 exp(−d² / 2σ²)，
 * d 为「格子中心 → 真值点」的原图像素距离，σ 也以原图像素为单位。
 * 结果按 8 bit 量化（round(v·255)/255），与真实热图张量的存储精度同量级。
 */
export function gaussianHeatmap(points: Keypoint[], options: { size: number; sigma: number }): Heatmap[] {
  const size = Math.max(2, Math.round(options.size));
  const sigma = Math.max(0.2, options.sigma);
  const scale = cellScale(size);
  const denominator = 2 * sigma * sigma;

  return points.map((point) => {
    const data: number[][] = [];
    for (let row = 0; row < size; row += 1) {
      const line: number[] = [];
      for (let col = 0; col < size; col += 1) {
        const cx = (col + 0.5) * scale;
        const cy = (row + 0.5) * scale;
        const value = Math.exp(-((cx - point.x) ** 2 + (cy - point.y) ** 2) / denominator);
        line.push(Math.round(value * 255) / 255);
      }
      data.push(line);
    }
    return { size, data };
  });
}

/** argmax 解码：取最大响应格子中心，换算回原图坐标。分辨率量化误差约半个格子。 */
export function decodePeak(heatmap: Heatmap): Point {
  const scale = cellScale(heatmap.size);
  let bestRow = 0;
  let bestCol = 0;
  let best = -Infinity;
  for (let row = 0; row < heatmap.size; row += 1) {
    for (let col = 0; col < heatmap.size; col += 1) {
      const value = heatmap.data[row][col];
      if (value > best) {
        best = value;
        bestRow = row;
        bestCol = col;
      }
    }
  }
  return {
    x: Math.min(IMAGE_SIZE, (bestCol + 0.5) * scale),
    y: Math.min(IMAGE_SIZE, (bestRow + 0.5) * scale),
  };
}

/**
 * 亚像素解码：以峰值格子为中心，在 (2r+1)×(2r+1) 邻域内按响应值加权求质心。
 * 若邻域权重全为 0（热图被量化成全零，说明 σ 相对网格太小），退化为 argmax 结果。
 */
export function decodeCentroid(heatmap: Heatmap, options: { radius?: number } = {}): Point {
  const radius = Math.max(1, Math.floor(options.radius ?? 1));
  const scale = cellScale(heatmap.size);
  const peak = decodePeak(heatmap);
  const peakRow = Math.min(heatmap.size - 1, Math.max(0, Math.floor(peak.y / scale)));
  const peakCol = Math.min(heatmap.size - 1, Math.max(0, Math.floor(peak.x / scale)));

  let weightSum = 0;
  let xSum = 0;
  let ySum = 0;
  for (let row = peakRow - radius; row <= peakRow + radius; row += 1) {
    if (row < 0 || row >= heatmap.size) continue;
    for (let col = peakCol - radius; col <= peakCol + radius; col += 1) {
      if (col < 0 || col >= heatmap.size) continue;
      const weight = heatmap.data[row][col];
      if (weight <= 0) continue;
      weightSum += weight;
      xSum += weight * (col + 0.5) * scale;
      ySum += weight * (row + 0.5) * scale;
    }
  }

  if (weightSum === 0) return peak;
  return {
    x: Math.min(IMAGE_SIZE, xSum / weightSum),
    y: Math.min(IMAGE_SIZE, ySum / weightSum),
  };
}

export interface DecoderStats {
  meanError: number;
  maxError: number;
  /** PCK@0.2：误差 ≤ 19.2 px 的关键点占比。 */
  pck: number;
}

export interface DecodingItem {
  name: string;
  label: string;
  truth: Point;
  peak: Point;
  centroid: Point;
  peakError: number;
  centroidError: number;
}

export interface DecodingResult {
  size: number;
  sigma: number;
  threshold: number;
  peak: DecoderStats;
  centroid: DecoderStats;
  items: DecodingItem[];
}

function statsOf(errors: number[], threshold: number): DecoderStats {
  if (errors.length === 0) return { meanError: 0, maxError: 0, pck: 0 };
  const total = errors.reduce((sum, value) => sum + value, 0);
  return {
    meanError: total / errors.length,
    maxError: Math.max(...errors),
    pck: errors.filter((value) => value <= threshold).length / errors.length,
  };
}

/** 对 17 点分别做 argmax 与质心解码，统计平均误差、最大误差与 PCK@0.2。 */
export function evaluateDecoding(options: { size: number; sigma: number }): DecodingResult {
  const points = cocoKeypoints17();
  const heatmaps = gaussianHeatmap(points, options);
  const items: DecodingItem[] = points.map((point, index) => {
    const heatmap = heatmaps[index];
    const peak = decodePeak(heatmap);
    const centroid = decodeCentroid(heatmap, { radius: 1 });
    return {
      name: point.name,
      label: point.label,
      truth: { x: point.x, y: point.y },
      peak,
      centroid,
      peakError: Math.hypot(peak.x - point.x, peak.y - point.y),
      centroidError: Math.hypot(centroid.x - point.x, centroid.y - point.y),
    };
  });

  return {
    size: Math.max(2, Math.round(options.size)),
    sigma: options.sigma,
    threshold: PCK_THRESHOLD,
    peak: statsOf(items.map((item) => item.peakError), PCK_THRESHOLD),
    centroid: statsOf(items.map((item) => item.centroidError), PCK_THRESHOLD),
    items,
  };
}

export interface SigmaPoint {
  sigma: number;
  pckPeak: number;
  pckCentroid: number;
  meanErrorPeak: number;
  meanErrorCentroid: number;
}

/**
 * σ 扫描：固定热图分辨率，逐点扫描 σ 并返回两种解码器的 PCK 与平均误差。
 * σ 相对格子太小（例如 16×16 网格上 σ=1，格子边长 6 px）时，峰值在格子中心采样后
 * 会被量化成 0，解码退化为全零图上的 argmax，PCK 明显下降——这是真实存在的失效模式。
 */
export function sweepSigma(options: { size?: number; sigmas?: number[] } = {}): SigmaPoint[] {
  const size = Math.max(2, Math.round(options.size ?? 16));
  const sigmas = options.sigmas ?? [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6];
  return sigmas.map((sigma) => {
    const result = evaluateDecoding({ size, sigma });
    return {
      sigma,
      pckPeak: result.peak.pck,
      pckCentroid: result.centroid.pck,
      meanErrorPeak: result.peak.meanError,
      meanErrorCentroid: result.centroid.meanError,
    };
  });
}
