import { describe, expect, it } from "vitest";

import {
  extrinsicsFromPose,
  frustumCornersCamera,
  frustumSegments,
  intrinsicsFromFocal,
  lookAtPose,
  pixelRayWorld,
  projectWithExtrinsics,
  projectWithPose,
  quaternionToRotation,
  rayEndpoint,
  rotationToQuaternion,
  sensorHalfExtent,
  worldToCamera,
} from "./pose";

const K = intrinsicsFromFocal(100, 200, 100);
const IDENTITY_POSE = { position: [0, 0, 0] as [number, number, number], quaternion: [1, 0, 0, 0] as [number, number, number, number] };

describe("相机位姿与投影", () => {
  it("单位位姿下按针孔模型投影到正确像素", () => {
    const result = projectWithPose(IDENTITY_POSE, K, [1, 0.5, 2]);
    expect(result.valid).toBe(true);
    expect(result.u).toBeCloseTo(150, 6); // 100*1/2+100
    expect(result.v).toBeCloseTo(75, 6); // 100*0.5/2+50
    expect(result.depth).toBeCloseTo(2, 6);
  });

  it("相机后方的点标记为无效", () => {
    const result = projectWithPose(IDENTITY_POSE, K, [0, 0, -1]);
    expect(result.valid).toBe(false);
    expect(Number.isNaN(result.u)).toBe(true);
  });

  it("平移位姿与世界→相机变换一致", () => {
    const pose = { position: [1, 0, 0] as [number, number, number], quaternion: [1, 0, 0, 0] as [number, number, number, number] };
    expect(worldToCamera(pose, [2, 0, 3])).toEqual([1, 0, 3]);
    const result = projectWithPose(pose, K, [2, 0, 3]);
    expect(result.u).toBeCloseTo(133.333, 2);
  });

  it("[R|t] 外参与位姿投影等价", () => {
    const pose = lookAtPose([0.5, 0.2, -1], [0, 0, 2]);
    const world: [number, number, number] = [0.3, -0.1, 1.7];
    const fromPose = projectWithPose(pose, K, world);
    const { rotation, translation } = extrinsicsFromPose(pose);
    const fromExtrinsics = projectWithExtrinsics(world, rotation, translation, K);
    expect(fromExtrinsics.u).toBeCloseTo(fromPose.u, 6);
    expect(fromExtrinsics.v).toBeCloseTo(fromPose.v, 6);
  });

  it("四元数与旋转矩阵往返一致，并保持手性", () => {
    const pose = lookAtPose([0, 0, 0], [1, 0, 1]);
    const matrix = quaternionToRotation(pose.quaternion);
    const roundTrip = rotationToQuaternion(matrix);
    const rebuilt = quaternionToRotation(roundTrip);
    matrix.forEach((row, i) => row.forEach((value, j) => {
      expect(rebuilt[i][j]).toBeCloseTo(value, 10);
    }));
  });

  it("像素反投影射线重新投影回同一像素", () => {
    const pose = lookAtPose([0.2, 0.1, -0.5], [0, 0, 2]);
    const endpoint = rayEndpoint(pose, K, 140, 60, 5);
    const projected = projectWithPose(pose, K, endpoint);
    expect(projected.u).toBeCloseTo(140, 6);
    expect(projected.v).toBeCloseTo(60, 6);
    const { origin } = pixelRayWorld(pose, K, 140, 60);
    expect(origin).toEqual(pose.position);
  });

  it("视锥近平面四角投影回图像四角，线段数量可预测", () => {
    const corners = frustumCornersCamera(K, 3);
    expect(corners).toHaveLength(4);
    const projected = corners.map((corner) => projectWithPose(IDENTITY_POSE, K, corner));
    expect(projected[0].u).toBeCloseTo(0, 6);
    expect(projected[0].v).toBeCloseTo(0, 6);
    expect(projected[2].u).toBeCloseTo(200, 6);
    expect(projected[2].v).toBeCloseTo(100, 6);

    expect(frustumSegments(IDENTITY_POSE, K, 3)).toHaveLength(8);
    expect(frustumSegments(IDENTITY_POSE, K, 3, 6)).toHaveLength(16);
  });

  it("FOV 与传感器半宽关系符合 W=2f·tan(FOV/2)", () => {
    expect(sensorHalfExtent(600, 90)).toBeCloseTo(600, 6);
    expect(sensorHalfExtent(600, 60)).toBeCloseTo(600 * Math.tan(Math.PI / 6), 6);
  });
});
