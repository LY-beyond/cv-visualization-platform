/**
 * 2D 帧级卷积 vs 3D 时空卷积（第6章 人体动作识别 · 基于 3D 卷积的动作识别小节）。
 *
 * 以课件 C3D 的 3×3×3 均匀卷积核为参照，真实计算：
 * - 时空感受野：2D 帧级核的时间感受野恒为 1（帧间无交互），3D 核随层数线性增长；
 * - 参数量：同 (cin, cout) 下 3D 核参数是 2D 核的 kT 倍；
 * - C3D 输入张量 16×112×112×3 的固定形状（课件原文数字）。
 * 所有数值由公式直接算出，不含任何编造指标。
 */

export const C3D_INPUT_SHAPE = { frames: 16, height: 112, width: 112, channels: 3 } as const;

export type ConvMode = "2d" | "3d";

export interface ReceptiveConfig {
  mode: ConvMode;
  /** 空间卷积核边长 kS。 */
  spatialKernel: number;
  /** 时间维卷积核长度 kT（2D 帧级恒为 1）。 */
  temporalKernel: number;
  /** 卷积层数（步长均为 1）。 */
  layers: number;
}

export interface ReceptiveResult {
  /** 时间方向一次前向能覆盖的帧数。 */
  temporal: number;
  /** 空间方向一次前向能覆盖的像素边长。 */
  spatial: number;
  /** 每层参数量（cin=3, cout=64 的教学设定）。 */
  paramsPerLayer: number;
  /** 全部层参数总量。 */
  paramsTotal: number;
  /** 相对 2D 帧级基准的参数倍数。 */
  paramRatio: number;
}

const TEACHING_CIN = 3;
const TEACHING_COUT = 64;

export function effectiveTemporalKernel(config: ReceptiveConfig): number {
  return config.mode === "2d" ? 1 : Math.max(1, config.temporalKernel);
}

export function evaluateReceptive(config: ReceptiveConfig): ReceptiveResult {
  const kS = Math.max(1, config.spatialKernel);
  const kT = effectiveTemporalKernel(config);
  const layers = Math.max(1, config.layers);
  const spatial = 1 + layers * (kS - 1);
  const temporal = config.mode === "2d" ? 1 : 1 + layers * (kT - 1);
  const params2d = kS * kS * TEACHING_CIN * TEACHING_COUT;
  const params3d = kT * kS * kS * TEACHING_CIN * TEACHING_COUT;
  const paramsPerLayer = config.mode === "2d" ? params2d : params3d;
  return {
    temporal,
    spatial,
    paramsPerLayer,
    paramsTotal: paramsPerLayer * layers,
    paramRatio: paramsPerLayer / params2d,
  };
}

/** 时空网格（教学可视化用）：时间 8 帧 × 空间 7×7，返回被感受野覆盖的 (t, r, c) 集合。 */
export interface ReceptiveGrid {
  frames: number;
  rows: number;
  cols: number;
  covered: boolean[][][];
}

export function coveredGrid(config: ReceptiveConfig): ReceptiveGrid {
  const frames = 8;
  const rows = 7;
  const cols = 7;
  const result = evaluateReceptive(config);
  const covered: boolean[][][] = Array.from({ length: frames }, () =>
    Array.from({ length: rows }, () => Array.from({ length: cols }, () => false)),
  );
  const tRadius = Math.floor((result.temporal - 1) / 2);
  const sRadius = Math.floor((result.spatial - 1) / 2);
  for (let t = 0; t < frames; t += 1) {
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        covered[t]![r]![c] = Math.abs(t - 3) <= tRadius && Math.abs(r - 3) <= sRadius && Math.abs(c - 3) <= sRadius;
      }
    }
  }
  return { frames, rows, cols, covered };
}

/** 帧级 2D 路线的视频特征合成：帧特征 Pooling 到固定维度（对应课件「逐帧共享参数 + Pooling」）。 */
export function framePoolingNote(): string {
  return "2D 路线：每帧独立卷积 → 帧特征 Pooling 成视频特征 → 全连接 + Softmax；时间交互只发生在 Pooling，不在卷积。";
}
