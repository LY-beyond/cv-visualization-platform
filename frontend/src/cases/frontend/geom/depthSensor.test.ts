import { describe, expect, it } from "vitest";

import {
  depthErrorCurve,
  lidarSpacing,
  structuredLightDepth,
  structuredLightError,
  tofDepth,
  tofError,
  tofUnambiguousRange,
  type LidarParams,
  type StructuredParams,
  type TofParams,
} from "./depthSensor";

const structured: StructuredParams = { baseline: 0.12, focal: 600, disparity: 12, disparityError: 0.1 };
const tof: TofParams = { modulationMHz: 30, phaseErrorDeg: 1 };
const lidar: LidarParams = { angularResolutionDeg: 0.2 };

describe("深度获取方式公式", () => {
  it("结构光按 Z = f·B/d 换算深度", () => {
    expect(structuredLightDepth(structured)).toBeCloseTo(6, 6);
  });

  it("视差翻倍时深度减半", () => {
    const near = structuredLightDepth({ ...structured, disparity: 24 });
    expect(near).toBeCloseTo(3, 6);
  });

  it("深度误差随距离平方增长", () => {
    const at5 = structuredLightError(5, structured);
    const at10 = structuredLightError(10, structured);
    expect(at10 / at5).toBeCloseTo(4, 6);
  });

  it("ToF 最大无模糊距离由调制频率决定", () => {
    expect(tofUnambiguousRange(tof)).toBeCloseTo(4.9965, 3);
  });

  it("ToF 相位 180° 对应半个无模糊距离", () => {
    expect(tofDepth(180, tof)).toBeCloseTo(tofUnambiguousRange(tof) / 2, 6);
  });

  it("ToF 误差只由相位精度与调制频率决定，与距离无关", () => {
    const error = tofError(tof);
    expect(error).toBeCloseTo(0.01388, 4);
    const curve = depthErrorCurve("tof", { structured, tof, lidar }, 10, 6);
    curve.forEach((point) => expect(point.error).toBeCloseTo(error, 10));
  });

  it("激光雷达点间距随距离线性增大", () => {
    expect(lidarSpacing(10, lidar)).toBeCloseTo(0.0349, 4);
    expect(lidarSpacing(20, lidar) / lidarSpacing(10, lidar)).toBeCloseTo(2, 6);
  });

  it("误差曲线按距离单调不减", () => {
    const curve = depthErrorCurve("structured", { structured, tof, lidar }, 20, 20);
    for (let i = 1; i < curve.length; i += 1) {
      expect(curve[i]!.error).toBeGreaterThan(curve[i - 1]!.error);
    }
  });
});
