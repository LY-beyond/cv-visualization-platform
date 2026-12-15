import { describe, expect, it } from "vitest";

import {
  AE_TRAIN_POINTS,
  DECODE_SIZE,
  LATENT_MAX,
  LATENT_MIN,
  decode,
  interpolate,
  latentGrid,
  type Latent,
} from "./vae";

function meanAbsDiff(a: number[][], b: number[][]): number {
  let sum = 0;
  let count = 0;
  a.forEach((row, y) => {
    row.forEach((value, x) => {
      sum += Math.abs(value - b[y][x]);
      count += 1;
    });
  });
  return sum / count;
}

const zA: Latent = { z1: -1.5, z2: -1.2 };
const zB: Latent = { z1: 1.3, z2: 1.4 };

describe("解码器", () => {
  it("VAE 解码输出 16×16、取值 0..1，且确定性", () => {
    const image = decode({ z1: 0.4, z2: -0.8 }, "vae");
    expect(image).toHaveLength(DECODE_SIZE);
    expect(image[0]).toHaveLength(DECODE_SIZE);
    const flat = image.flat();
    expect(Math.min(...flat)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...flat)).toBeLessThanOrEqual(1);
    expect(decode({ z1: 0.4, z2: -0.8 }, "vae")).toEqual(image);
    // 不是常数图：确有低频结构
    expect(Math.max(...flat) - Math.min(...flat)).toBeGreaterThan(0.2);
  });

  it("VAE 潜空间连续：邻近 z 的解码差异小于远处 z", () => {
    const base: Latent = { z1: 0, z2: 0 };
    const near = decode({ z1: 0.1, z2: 0.1 }, "vae");
    const far = decode({ z1: 1.8, z2: -1.8 }, "vae");
    expect(meanAbsDiff(decode(base, "vae"), near)).toBeLessThan(meanAbsDiff(decode(base, "vae"), far));
  });

  it("AE 在记忆点上与 VAE 完全一致，远离记忆点时明显偏离", () => {
    const memory = AE_TRAIN_POINTS[5];
    expect(meanAbsDiff(decode(memory, "ae"), decode(memory, "vae"))).toBeLessThan(1e-12);
    const gap = { z1: memory.z1 + 0.6, z2: memory.z2 + 0.6 };
    expect(meanAbsDiff(decode(gap, "ae"), decode(gap, "vae"))).toBeGreaterThan(0.05);
  });

  it("AE 解码结果同样落在 0..1 且与参数无关地可复现", () => {
    const image = decode({ z1: -0.3, z2: 1.1 }, "ae");
    expect(image).toHaveLength(DECODE_SIZE);
    const flat = image.flat();
    expect(Math.min(...flat)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...flat)).toBeLessThanOrEqual(1);
    expect(decode({ z1: -0.3, z2: 1.1 }, "ae")).toEqual(image);
  });
});

describe("潜空间网格与插值", () => {
  it("网格点覆盖 [-2,2]²，9×9 共 81 个缩略图", () => {
    const grid = latentGrid({ mode: "vae", steps: 9 });
    expect(grid).toHaveLength(81);
    const z1Values = grid.map((cell) => cell.z.z1);
    const z2Values = grid.map((cell) => cell.z.z2);
    expect(Math.min(...z1Values)).toBeCloseTo(LATENT_MIN, 10);
    expect(Math.max(...z1Values)).toBeCloseTo(LATENT_MAX, 10);
    expect(Math.min(...z2Values)).toBeCloseTo(LATENT_MIN, 10);
    expect(Math.max(...z2Values)).toBeCloseTo(LATENT_MAX, 10);
    grid.forEach((cell) => expect(cell.image).toHaveLength(DECODE_SIZE));
  });

  it("VAE 网格相邻点的差异明显小于 AE（AE 潜空间不连续）", () => {
    const steps = 9;
    const vae = latentGrid({ mode: "vae", steps });
    const ae = latentGrid({ mode: "ae", steps });
    const meanAdjacentDiff = (cells: { image: number[][] }[]) => {
      let total = 0;
      let pairs = 0;
      for (let row = 0; row < steps; row += 1) {
        for (let col = 0; col < steps; col += 1) {
          const index = row * steps + col;
          if (col + 1 < steps) {
            total += meanAbsDiff(cells[index].image, cells[index + 1].image);
            pairs += 1;
          }
          if (row + 1 < steps) {
            total += meanAbsDiff(cells[index].image, cells[index + steps].image);
            pairs += 1;
          }
        }
      }
      return total / pairs;
    };
    const vaeDiff = meanAdjacentDiff(vae);
    const aeDiff = meanAdjacentDiff(ae);
    expect(vaeDiff).toBeLessThan(aeDiff);
    expect(aeDiff).toBeGreaterThan(vaeDiff * 1.5);
  });

  it("插值端点等于输入，中间点等于线性插值后的 z", () => {
    const start = interpolate(zA, zB, 0, "vae");
    const end = interpolate(zA, zB, 1, "vae");
    const middle = interpolate(zA, zB, 0.5, "vae");
    expect(start.image).toEqual(decode(zA, "vae"));
    expect(end.image).toEqual(decode(zB, "vae"));
    expect(start.z).toEqual(zA);
    expect(middle.z.z1).toBeCloseTo((zA.z1 + zB.z1) / 2, 10);
    expect(middle.z.z2).toBeCloseTo((zA.z2 + zB.z2) / 2, 10);
    // VAE 插值中间帧落在两个端点之间（连续），AE 则可能直接跳变到记忆原型
    const vaeGap = meanAbsDiff(start.image, middle.image);
    expect(vaeGap).toBeGreaterThan(0);
    const aeMiddle = interpolate(zA, zB, 0.5, "ae");
    expect(aeMiddle.image).toHaveLength(DECODE_SIZE);
  });
});
