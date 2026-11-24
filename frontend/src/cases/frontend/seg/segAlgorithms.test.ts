import { describe, expect, it } from "vitest";

import { runGraphCut } from "./segAlgorithms";

describe("runGraphCut", () => {
  it("在双色网格上执行最小割并约束前景/背景种子", () => {
    const width = 6;
    const height = 4;
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const offset = (y * width + x) * 4;
        rgba.set(x < width / 2 ? [240, 30, 30, 255] : [20, 20, 220, 255], offset);
      }
    }
    const objectSeeds = [width + 1];
    const bgSeeds = [width + width - 2];
    const result = runGraphCut(rgba, width, height, objectSeeds, bgSeeds, 3);

    for (let y = 0; y < height; y += 1) {
      expect(Array.from(result.labels.slice(y * width, (y + 1) * width))).toEqual([1, 1, 1, 0, 0, 0]);
    }
    expect(result.labels[objectSeeds[0]]).toBe(1);
    expect(result.labels[bgSeeds[0]]).toBe(0);
    expect(result.boundary.reduce((sum, value) => sum + value, 0)).toBe(height);
    expect(result.objectSeeds).toEqual(objectSeeds);
    expect(result.bgSeeds).toEqual(bgSeeds);
  });
});
