/**
 * 深度获取方式的教学模型：
 * - 结构光：投射已知图案，用「投射器—相机」基线的三角测量换算深度，本质与双目视差同构；
 * - ToF：测量调制光的相位差/飞行时间，距离与相位成正比，超过 2π 会混叠；
 * - 激光雷达：按固定角分辨率逐点扫描，点间距随距离线性增大。
 * 全部为解析公式的真实计算，参数单位在函数注释中标明。
 */

const LIGHT_SPEED = 299_792_458; // m/s

export type DepthMethod = "structured" | "tof" | "lidar";

export interface DepthPoint {
  distance: number;
  /** 该距离处可达到的深度误差（米），越小越好。 */
  error: number;
}

export interface StructuredParams {
  /** 基线 B（米）。 */
  baseline: number;
  /** 焦距 f（像素）。 */
  focal: number;
  /** 视差 d（像素）。 */
  disparity: number;
  /** 视差量化误差 Δd（像素）。 */
  disparityError: number;
}

/** 结构光/双目三角测量：Z = f·B / d。 */
export function structuredLightDepth({ baseline, focal, disparity }: StructuredParams): number {
  if (disparity <= 0) return Number.POSITIVE_INFINITY;
  return (focal * baseline) / disparity;
}

/** 深度误差传播：ΔZ = Z² / (f·B) · Δd。 */
export function structuredLightError(distance: number, { baseline, focal, disparityError }: StructuredParams): number {
  return ((distance * distance) / (focal * baseline)) * disparityError;
}

export interface TofParams {
  /** 调制频率（MHz）。 */
  modulationMHz: number;
  /** 相位测量误差（度）。 */
  phaseErrorDeg: number;
}

/** ToF 相位测距：Z = c·φ / (4π·f_m)，φ 为弧度。 */
export function tofDepth(phaseDeg: number, { modulationMHz }: TofParams): number {
  const phase = (phaseDeg * Math.PI) / 180;
  const freq = modulationMHz * 1e6;
  return (LIGHT_SPEED * phase) / (4 * Math.PI * freq);
}

/** 最大无模糊距离：Z_max = c / (2·f_m)。 */
export function tofUnambiguousRange({ modulationMHz }: TofParams): number {
  return LIGHT_SPEED / (2 * modulationMHz * 1e6);
}

/** ToF 误差：ΔZ = c·Δφ / (4π·f_m)。 */
export function tofError({ modulationMHz, phaseErrorDeg }: TofParams): number {
  const deltaPhase = (phaseErrorDeg * Math.PI) / 180;
  return (LIGHT_SPEED * deltaPhase) / (4 * Math.PI * modulationMHz * 1e6);
}

export interface LidarParams {
  /** 角分辨率（度）。 */
  angularResolutionDeg: number;
}

/** 激光雷达在距离 Z 处的相邻点间距：Δ = 2·Z·tan(θ/2)。 */
export function lidarSpacing(distance: number, { angularResolutionDeg }: LidarParams): number {
  const theta = (angularResolutionDeg * Math.PI) / 180;
  return 2 * distance * Math.tan(theta / 2);
}

/** 深度误差随距离变化的曲线，用于绘制三种方式的精度衰减。 */
export function depthErrorCurve(
  method: DepthMethod,
  params: { structured: StructuredParams; tof: TofParams; lidar: LidarParams },
  maxDistance = 20,
  steps = 40,
): DepthPoint[] {
  return Array.from({ length: steps }, (_, index) => {
    const distance = (maxDistance / (steps - 1)) * index;
    if (method === "structured") {
      return { distance, error: structuredLightError(distance, params.structured) };
    }
    if (method === "tof") {
      return { distance, error: tofError(params.tof) };
    }
    return { distance, error: lidarSpacing(distance, params.lidar) };
  });
}
