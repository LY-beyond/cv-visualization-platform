import { describe, expect, it } from "vitest";

import { gaussianBlur } from "../shared/imageUtil";
import {
  bidirectionalLK,
  makeGrid,
  pyramidLK,
  syntheticGroundTruth,
} from "./flowAlgorithms";

const W = 96;
const H = 80;

function randomTexture(w: number, h: number, seed = 19): Float32Array {
  let state = seed >>> 0;
  const noise = new Float32Array(w * h);
  for (let i = 0; i < noise.length; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    noise[i] = (state / 4294967296) * 255;
  }
  return gaussianBlur(noise, w, h, 2.2);
}

function sample(source: Float32Array, w: number, h: number, x: number, y: number): number {
  if (x < 0 || y < 0 || x > w - 1 || y > h - 1) return 12;
  const x0 = Math.min(Math.floor(x), w - 2);
  const y0 = Math.min(Math.floor(y), h - 2);
  const fx = x - x0;
  const fy = y - y0;
  const a = source[y0 * w + x0];
  const b = source[y0 * w + x0 + 1];
  const c = source[(y0 + 1) * w + x0];
  const d = source[(y0 + 1) * w + x0 + 1];
  return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy;
}

/** 与 syntheticGroundTruth 相同的正向运动，逆向重采样生成 B。 */
function warp(source: Float32Array, w: number, h: number, dx: number, dy: number, degrees: number): Float32Array {
  const out = new Float32Array(w * h);
  const angle = (degrees * Math.PI) / 180;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const cx = w / 2;
  const cy = h / 2;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const qx = x - cx - dx;
      const qy = y - cy - dy;
      const px = cx + cos * qx + sin * qy;
      const py = cy - sin * qx + cos * qy;
      out[y * w + x] = sample(source, w, h, px, py);
    }
  }
  return out;
}

function meanEndpointError(
  flows: ReturnType<typeof pyramidLK>,
  truth: ReturnType<typeof syntheticGroundTruth>,
): number {
  const errors = flows.flatMap((flow, index) => flow.valid
    ? [Math.hypot(flow.u - truth[index].u, flow.v - truth[index].v)]
    : []);
  return errors.reduce((sum, error) => sum + error, 0) / errors.length;
}

describe("pyramidLK", () => {
  it("跟踪已知平移，并记录逐层轨迹与迭代残差", () => {
    const a = randomTexture(W, H);
    const dx = 5;
    const dy = -3;
    const b = warp(a, W, H, dx, dy, 0);
    const points = makeGrid(W, H, 12).filter(({ x, y }) => x >= 24 && x < W - 24 && y >= 24 && y < H - 24);
    const truth = syntheticGroundTruth(points, W, H, dx, dy, 0);
    const flows = pyramidLK(a, b, W, H, points, 4, 3, { maxIterations: 20 });
    const valid = flows.filter((flow) => flow.valid);

    expect(valid.length).toBeGreaterThanOrEqual(Math.ceil(points.length * 0.75));
    expect(meanEndpointError(flows, truth)).toBeLessThan(0.35);
    for (const item of truth) {
      expect(item.u).toBe(dx);
      expect(item.v).toBe(dy);
    }
    const tracked = valid[0];
    expect(tracked.status).toBe("converged");
    expect(tracked.trajectory.map((trace) => trace.level)).toEqual([2, 1, 0]);
    expect(tracked.trajectory[0].scale).toBe(4);
    expect(tracked.residuals.length).toBeGreaterThan(0);
    expect(tracked.residuals.length).toBeLessThanOrEqual(20);
    expect(Number.isFinite(tracked.residual)).toBe(true);
  });

  it("使用随位置变化的旋转真值，而不是统一位移", () => {
    const points = [
      { x: W / 2, y: H / 2 },
      { x: W / 2 + 16, y: H / 2 },
      { x: W / 2, y: H / 2 + 12 },
      { x: W / 2 - 14, y: H / 2 - 9 },
    ];
    const truth = syntheticGroundTruth(points, W, H, 0.5, -0.25, 8);
    expect(truth[0].u).toBeCloseTo(0.5, 10);
    expect(truth[0].v).toBeCloseTo(-0.25, 10);
    expect(truth[1].u).not.toBeCloseTo(truth[2].u, 3);
    expect(truth[1].v).not.toBeCloseTo(truth[2].v, 3);

    const a = randomTexture(W, H, 23);
    const b = warp(a, W, H, 0.5, -0.25, 5);
    const trackedPoints = makeGrid(W, H, 12).filter(({ x, y }) => x >= 24 && x < W - 24 && y >= 24 && y < H - 24);
    const pointTruth = syntheticGroundTruth(trackedPoints, W, H, 0.5, -0.25, 5);
    const flows = pyramidLK(a, b, W, H, trackedPoints, 4, 3, { maxIterations: 20 });
    expect(flows.filter((flow) => flow.valid).length).toBeGreaterThanOrEqual(Math.ceil(trackedPoints.length * 0.65));
    expect(meanEndpointError(flows, pointTruth)).toBeLessThan(0.8);
  });

  it("弱纹理窗口返回明确失败状态", () => {
    const a = new Float32Array(W * H).fill(90);
    const b = new Float32Array(W * H).fill(90);
    const [flow] = pyramidLK(a, b, W, H, [{ x: 48, y: 40 }], 4, 3);

    expect(flow.valid).toBe(false);
    expect(flow.status).toBe("weak-texture");
    expect(flow.minEigen).toBeCloseTo(0, 8);
    expect(flow.trajectory[flow.trajectory.length - 1]?.status).toBe("weak-texture");
  });

  it("每层轨迹携带双时间轴采样：初始猜测 + 逐迭代残差", () => {
    const a = randomTexture(W, H, 31);
    const b = warp(a, W, H, 5, -3, 0);
    const points = makeGrid(W, H, 16).filter(({ x, y }) => x >= 24 && x < W - 24 && y >= 24 && y < H - 24);
    const flows = pyramidLK(a, b, W, H, points, 4, 3, { maxIterations: 15 });
    const tracked = flows.find((flow) => flow.valid && flow.trajectory.length > 1);
    expect(tracked).toBeDefined();

    for (const trace of tracked!.trajectory) {
      // 采样序列恒为「初始猜测 + 每次迭代一条」，与 residuals 一一对应
      expect(trace.samples.length).toBe(trace.residuals.length + 1);
      expect(trace.samples[0].iteration).toBe(0);
      expect(trace.samples[0].residual).toBeNull();
      trace.samples.slice(1).forEach((entry, index) => {
        expect(entry.iteration).toBe(index + 1);
        expect(entry.residual).toBeCloseTo(trace.residuals[index]!, 10);
      });
    }
    for (const trace of tracked!.trajectory.filter((item) => item.status === "converged")) {
      expect(trace.samples.length - 1).toBe(trace.iterations);
    }
    // 粗层最终位移（换算原图）与细层初始猜测一致
    for (let index = 1; index < tracked!.trajectory.length; index += 1) {
      const coarse = tracked!.trajectory[index - 1]!;
      const fine = tracked!.trajectory[index]!;
      expect(coarse.samples[coarse.samples.length - 1]!.u * coarse.scale)
        .toBeCloseTo(fine.samples[0]!.u * fine.scale, 6);
    }
  });
});

describe("轨迹采样的边界形态", () => {
  it("最粗层的初始猜测恒为 (0,0)，且不记录残差", () => {
    const a = randomTexture(W, H, 37);
    const b = warp(a, W, H, 4, -2, 0);
    const points = makeGrid(W, H, 16).filter(({ x, y }) => x >= 24 && x < W - 24 && y >= 24 && y < H - 24);
    const tracked = pyramidLK(a, b, W, H, points, 4, 3, { maxIterations: 12 })
      .find((flow) => flow.valid && flow.trajectory.length > 1);
    expect(tracked).toBeDefined();
    expect(tracked!.trajectory[0].samples[0]).toEqual({ iteration: 0, u: 0, v: 0, residual: null });
  });

  it("迭代上限约束采样条数：每层最多 maxIterations + 1 条", () => {
    const a = randomTexture(W, H, 41);
    const b = warp(a, W, H, 3, 2, 0);
    const points = makeGrid(W, H, 16).filter(({ x, y }) => x >= 24 && x < W - 24 && y >= 24 && y < H - 24);
    const flows = pyramidLK(a, b, W, H, points, 4, 3, { maxIterations: 3 });
    for (const flow of flows) {
      for (const trace of flow.trajectory) {
        expect(trace.samples.length).toBeLessThanOrEqual(4);
        expect(trace.samples.length).toBeGreaterThanOrEqual(1);
      }
    }
  });

  it("末层采样与 flow.residuals、flow.residual 保持一致", () => {
    const a = randomTexture(W, H, 43);
    const b = warp(a, W, H, -4, 3, 0);
    const points = makeGrid(W, H, 16).filter(({ x, y }) => x >= 24 && x < W - 24 && y >= 24 && y < H - 24);
    const tracked = pyramidLK(a, b, W, H, points, 4, 3, { maxIterations: 12 })
      .find((flow) => flow.valid && flow.trajectory.length > 0);
    expect(tracked).toBeDefined();
    const lastTrace = tracked!.trajectory[tracked!.trajectory.length - 1];
    expect(tracked!.residuals).toEqual(lastTrace.residuals);
    const lastSample = lastTrace.samples[lastTrace.samples.length - 1];
    expect(lastSample.residual).toBeCloseTo(tracked!.residual, 10);
    expect(lastSample.u * lastTrace.scale).toBeCloseTo(tracked!.u, 10);
    expect(lastSample.v * lastTrace.scale).toBeCloseTo(tracked!.v, 10);
  });

  it("弱纹理与越界点同样返回初始猜测采样，供选中面板解释失败时刻", () => {
    const flat = new Float32Array(W * H).fill(120);
    const [weak] = pyramidLK(flat, flat, W, H, [{ x: 48, y: 40 }], 4, 3);
    expect(weak.valid).toBe(false);
    expect(weak.trajectory.length).toBeGreaterThan(0);
    for (const trace of weak.trajectory) {
      expect(trace.samples[0]).toMatchObject({ iteration: 0, residual: null });
      expect(trace.samples.length).toBe(1);
    }

    const a = randomTexture(W, H, 47);
    const b = warp(a, W, H, 4, 2, 0);
    // 起点落在图像外的点在第一层就会触发越界判定，状态确定
    const edge = pyramidLK(a, b, W, H, [{ x: -3, y: 40 }, { x: W + 2, y: 40 }], 4, 3);
    expect(edge.every((flow) => !flow.valid)).toBe(true);
    for (const flow of edge) {
      expect(flow.status).toBe("out-of-bounds");
      expect(flow.trajectory.length).toBeGreaterThan(0);
      expect(flow.trajectory[0].samples).toEqual([{ iteration: 0, u: 0, v: 0, residual: null }]);
    }
  });
});

describe("bidirectionalLK", () => {
  it("接受一致的正反向跟踪，并把遮挡对应标为失败", () => {
    const a = randomTexture(W, H, 19);
    const dx = 5;
    const dy = -3;
    const points = [
      { x: 48, y: 40 },
      { x: 40, y: 40 },
      { x: 24, y: 24 },
      { x: 36, y: 36 },
      { x: 60, y: 48 },
      { x: 60, y: 24 },
      { x: 24, y: 48 },
    ];
    const cleanB = warp(a, W, H, dx, dy, 0);
    const clean = bidirectionalLK(a, cleanB, W, H, points, 4, 3, 1.2, { maxIterations: 20 });
    const consistent = clean.filter((flow) => flow.valid);
    expect(consistent.length, JSON.stringify(clean.map((flow) => ({ x: flow.x, y: flow.y, status: flow.status, fb: flow.fbError, reverse: flow.backward?.status })))).toBeGreaterThan(0);
    for (const flow of consistent) {
      expect(flow.backward).not.toBeNull();
      expect(flow.fbError).not.toBeNull();
      expect(flow.fbError!).toBeLessThanOrEqual(1.2);
    }

    const strict = bidirectionalLK(a, cleanB, W, H, points, 4, 3, 0, { maxIterations: 20 });
    expect(strict.some((flow) => flow.status === "inconsistent" && flow.occluded && (flow.fbError ?? 0) > 0)).toBe(true);

    const occludedB = warp(a, W, H, dx, dy, 0);
    // 第二帧中央出现不透明遮挡块，覆盖前两个点的正向目标位置。
    for (let y = 27; y <= 43; y += 1) {
      for (let x = 43; x <= 61; x += 1) occludedB[y * W + x] = 8;
    }
    const occludedPoints = [...points.slice(0, 2), { x: 92, y: 40 }];
    const occluded = bidirectionalLK(a, occludedB, W, H, occludedPoints, 4, 3, 1.2, { maxIterations: 20 });
    expect(occluded.every((flow) => !flow.valid)).toBe(true);
    expect(occluded.every((flow) => flow.status !== "converged")).toBe(true);
    expect(occluded[2].status).toBe("out-of-bounds");
    expect(occluded[2].occluded).toBe(true);
  });
});
