import { describe, expect, it } from "vitest";

import { changedMask, motionBoxes } from "./motionBoxes";

const W = 64;
const H = 48;

function blank(value = 0): Uint8ClampedArray {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let index = 0; index < W * H; index += 1) {
    const offset = index * 4;
    data[offset] = value;
    data[offset + 1] = value;
    data[offset + 2] = value;
    data[offset + 3] = 255;
  }
  return data;
}

function paint(data: Uint8ClampedArray, left: number, top: number, width: number, height: number, value = 255): void {
  for (let y = top; y < top + height; y += 1) {
    for (let x = left; x < left + width; x += 1) {
      const offset = (y * W + x) * 4;
      data[offset] = value;
      data[offset + 1] = value;
      data[offset + 2] = value;
    }
  }
}

describe("changedMask", () => {
  it("灰度差超过阈值标记为变化", () => {
    const previous = blank(20);
    const current = blank(20);
    paint(current, 8, 8, 8, 8, 200);
    const mask = changedMask(previous, current, W, H, 26);
    const changed = Array.from(mask).filter(Boolean).length;
    expect(changed).toBe(64);
    expect(mask[8 * W + 8]).toBe(1);
    expect(mask[0]).toBe(0);
  });

  it("阈值高于差值时不产生变化", () => {
    const previous = blank(100);
    const current = blank(120);
    expect(Array.from(changedMask(previous, current, W, H, 30))).toEqual(new Array(W * H).fill(0));
  });
});

describe("motionBoxes", () => {
  it("首帧没有参照帧时不产生任何框", () => {
    expect(motionBoxes(null, blank(200), W, H)).toEqual([]);
  });

  it("画面完全静止时返回空数组", () => {
    const frame = blank(90);
    expect(motionBoxes(frame, frame.slice(), W, H)).toEqual([]);
  });

  it("单个运动块产生一个归一化框，位置与块一致", () => {
    const previous = blank(10);
    const current = blank(10);
    paint(current, 16, 8, 16, 16);
    const boxes = motionBoxes(previous, current, W, H);
    expect(boxes).toHaveLength(1);
    const [box] = boxes;
    expect(box!.x).toBeCloseTo(16 / W, 6);
    expect(box!.y).toBeCloseTo(8 / H, 6);
    expect(box!.w).toBeCloseTo(16 / W, 6);
    expect(box!.h).toBeCloseTo(16 / H, 6);
    expect(box!.score).toBeGreaterThan(0.5);
  });

  it("两个互不相邻的运动块产生两个框", () => {
    const previous = blank(10);
    const current = blank(10);
    paint(current, 0, 0, 12, 12);
    paint(current, 40, 32, 12, 12);
    const boxes = motionBoxes(previous, current, W, H);
    expect(boxes).toHaveLength(2);
    expect(boxes[0]!.score).toBeGreaterThanOrEqual(boxes[1]!.score);
  });

  it("所有坐标都归一化在 0~1 内", () => {
    const previous = blank(10);
    const current = blank(10);
    paint(current, 0, 0, W, H);
    for (const box of motionBoxes(previous, current, W, H)) {
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.x + box.w).toBeLessThanOrEqual(1 + 1e-9);
      expect(box.y + box.h).toBeLessThanOrEqual(1 + 1e-9);
      expect(box.score).toBeLessThanOrEqual(1);
    }
  });

  it("minCells 可过滤掉单格噪声，maxBoxes 限制返回数量", () => {
    const previous = blank(10);
    const current = blank(10);
    // 一个 4×4 的极小变化等于单格，会被 minCells=2 过滤
    paint(current, 4, 4, 4, 4);
    expect(motionBoxes(previous, current, W, H, { minCells: 2 })).toHaveLength(0);

    paint(current, 24, 24, 16, 16);
    paint(current, 48, 4, 12, 12);
    expect(motionBoxes(previous, current, W, H, { maxBoxes: 1 })).toHaveLength(1);
  });

  it("宽高为 0 时安全返回空数组", () => {
    expect(motionBoxes(blank(0), blank(255), 0, 0)).toEqual([]);
  });
});
