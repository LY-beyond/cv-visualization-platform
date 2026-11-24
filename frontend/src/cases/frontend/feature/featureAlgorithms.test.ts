// @vitest-environment node

import { describe, expect, it } from "vitest";

import {
  applyH,
  computePanoramaBounds,
  homographyFrom4,
  homographyFromPoints,
  ransacHomography,
  stitchPanorama,
  type KeyPoint,
  type Match,
  type Matrix3,
  type Point2,
} from "./featureAlgorithms";

const H_TRUE: Matrix3 = [
  [1.08, 0.06, 12],
  [-0.035, 0.96, -7],
  [0.00035, -0.00025, 1],
];

const SOURCE: Point2[] = [
  [0, 0], [100, 0], [100, 80], [0, 80],
  [25, 20], [75, 15], [80, 60], [20, 65],
  [50, 40], [40, 10], [90, 35], [10, 45],
];

function projectMany(H: Matrix3, points: Point2[]): Point2[] {
  return points.map(([x, y]) => applyH(H, x, y));
}

function meanError(H: Matrix3, source: Point2[], target: Point2[]): number {
  return source.reduce((sum, [x, y], index) => {
    const [px, py] = applyH(H, x, y);
    return sum + Math.hypot(px - target[index][0], py - target[index][1]);
  }, 0) / source.length;
}

function makeMatches(source: Point2[], target: Point2[]): { keysA: KeyPoint[]; keysB: KeyPoint[]; matches: Match[] } {
  const keysA = source.map(([x, y]) => ({ x, y, desc: new Float32Array(64) }));
  const keysB = target.map(([x, y]) => ({ x, y, desc: new Float32Array(64) }));
  const matches = source.map((_, index) => ({ a: index, b: index, dist: 0 }));
  return { keysA, keysB, matches };
}

function solid(width: number, height: number, rgb: [number, number, number]): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let index = 0; index < width * height; index += 1) {
    rgba[index * 4] = rgb[0];
    rgba[index * 4 + 1] = rgb[1];
    rgba[index * 4 + 2] = rgb[2];
    rgba[index * 4 + 3] = 255;
  }
  return rgba;
}

describe("归一化 DLT 单应求解", () => {
  it("保留最小 4 点求解器并恢复已知单应", () => {
    const source = SOURCE.slice(0, 4);
    const target = projectMany(H_TRUE, source);
    const H = homographyFrom4(source, target);
    expect(H).not.toBeNull();
    expect(meanError(H!, source, target)).toBeLessThan(1e-7);
  });

  it("使用全部多点执行归一化 DLT，并对噪声对应点精炼", () => {
    const exact = projectMany(H_TRUE, SOURCE);
    const exactMulti = homographyFromPoints(SOURCE, exact);
    expect(exactMulti).not.toBeNull();
    expect(meanError(exactMulti!, SOURCE, exact)).toBeLessThan(1e-7);

    const noise = [0.18, -0.12, 0.08, -0.16, 0.1, -0.06, 0.14, -0.1, 0.04, -0.14, 0.12, -0.08];
    const noisy = exact.map(([x, y], index): Point2 => [x + noise[index], y - noise[(index + 5) % noise.length] * 0.5]);
    const refined = homographyFromPoints(SOURCE, noisy);
    const fourOnly = homographyFrom4(SOURCE.slice(0, 4), noisy.slice(0, 4));
    expect(refined).not.toBeNull();
    expect(fourOnly).not.toBeNull();
    expect(refined).not.toEqual(fourOnly);
    expect(meanError(refined!, SOURCE, noisy)).toBeLessThan(0.12);
  });

  it("拒绝共线点和非有限值", () => {
    const line: Point2[] = [[0, 0], [1, 1], [2, 2], [3, 3]];
    expect(homographyFrom4(line, line)).toBeNull();
    expect(homographyFromPoints(line, line)).toBeNull();
    const invalid: Point2[] = [[0, 0], [1, 0], [1, 1], [NaN, 1]];
    expect(homographyFromPoints(invalid, invalid)).toBeNull();
  });
});

describe("可复现 RANSAC", () => {
  const exact = projectMany(H_TRUE, SOURCE);
  const target: Point2[] = [
    ...exact,
    [420, -130], [-240, 350], [500, 500], [-350, -220], [260, 480],
  ];
  const { keysA, keysB, matches } = makeMatches(SOURCE, target);

  it("相同随机种子产生完全相同的模型、内点和逐匹配误差", () => {
    const first = ransacHomography(keysA, keysB, matches, 0.5, 160, 2026);
    const second = ransacHomography(keysA, keysB, matches, 0.5, 160, 2026);
    expect(first.H).toEqual(second.H);
    expect(first.inliers).toEqual(second.inliers);
    expect(first.errors).toEqual(second.errors);
    expect(first.failureReason).toBeNull();
  });

  it("过滤外点并用全部内点重拟合到已知单应", () => {
    const result = ransacHomography(keysA, keysB, matches, 0.5, 240, 42);
    expect(result.H).not.toBeNull();
    expect(result.inlierCount).toBe(SOURCE.length);
    expect(result.inliers.slice(0, SOURCE.length).every(Boolean)).toBe(true);
    expect(result.inliers.slice(SOURCE.length).every((inlier) => !inlier)).toBe(true);
    expect(meanError(result.H!, exact, SOURCE)).toBeLessThan(1e-6);
    expect(result.errors.slice(0, SOURCE.length).every((error) => error < 1e-6)).toBe(true);
    expect(result.errors.slice(SOURCE.length).every((error) => error > 0.5)).toBe(true);
  });

  it("匹配不足时返回可读失败原因", () => {
    const result = ransacHomography(keysA, keysB, matches.slice(0, 3), 1, 20, 1);
    expect(result.H).toBeNull();
    expect(result.failureReason).toContain("不足 4 对");
    expect(result.errors).toHaveLength(3);
  });
});

describe("联合全景边界与有效 mask 融合", () => {
  it("两图四角产生负坐标边界并平移到输出画布", () => {
    const H: Matrix3 = [[1, 0, -2], [0, 1, -1], [0, 0, 1]];
    const bounds = computePanoramaBounds(2, 2, 2, 2, H);
    expect(bounds).toMatchObject({ minX: -2, minY: -1, width: 4, height: 3, offsetX: 2, offsetY: 1 });
    const result = stitchPanorama(solid(2, 2, [255, 0, 0]), 2, 2, solid(2, 2, [0, 0, 255]), 2, 2, H);
    expect(result).not.toBeNull();
    const pixel = (x: number, y: number) => Array.from(result!.rgba.slice((y * result!.width + x) * 4, (y * result!.width + x) * 4 + 4));
    expect(pixel(0, 0)).toEqual([0, 0, 255, 255]);
    expect(pixel(2, 1)).toEqual([255, 0, 0, 255]);
  });

  it("非重叠区保留原色，重叠区双向融合且不混入透明黑色", () => {
    const H: Matrix3 = [[1, 0, -1], [0, 1, 0], [0, 0, 1]];
    const result = stitchPanorama(solid(3, 1, [255, 0, 0]), 3, 1, solid(3, 1, [0, 0, 255]), 3, 1, H);
    expect(result).not.toBeNull();
    expect(result!.width).toBe(4);
    const pixel = (x: number) => Array.from(result!.rgba.slice(x * 4, x * 4 + 4));
    expect(pixel(0)).toEqual([0, 0, 255, 255]);
    expect(pixel(3)).toEqual([255, 0, 0, 255]);
    expect(pixel(1)[0]).toBeGreaterThan(0);
    expect(pixel(1)[2]).toBeGreaterThan(0);
    expect(pixel(1)[3]).toBe(255);
    expect(pixel(2)[0]).toBeGreaterThan(0);
    expect(pixel(2)[2]).toBeGreaterThan(0);

    const transparent = solid(3, 1, [0, 0, 0]);
    for (let index = 0; index < 3; index += 1) transparent[index * 4 + 3] = 0;
    const clean = stitchPanorama(solid(3, 1, [200, 100, 50]), 3, 1, transparent, 3, 1, H);
    expect(clean).not.toBeNull();
    expect(Array.from(clean!.rgba.slice(4, 8))).toEqual([200, 100, 50, 255]);
  });
});
