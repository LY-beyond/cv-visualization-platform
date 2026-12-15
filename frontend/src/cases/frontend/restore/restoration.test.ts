import { describe, expect, it } from "vitest";

import {
  IMAGE_SIZE,
  degrade,
  gaussianFilter,
  medianFilter,
  psnr,
  restoreLearnable,
  ssim,
  syntheticImage,
} from "./restoration";

const original = syntheticImage();

/** 确定性脉冲（椒盐）噪声：固定规律地把少量像素打到 0 或 255。 */
function saltAndPepper(image: number[][], rate: number): number[][] {
  return image.map((row, y) =>
    row.map((value, x) => {
      const key = (x * 37 + y * 91) % 101;
      if (key % 101 < rate * 101) return (x + y) % 2 === 0 ? 0 : 255;
      return value;
    }),
  );
}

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

describe("合成图与退化模型", () => {
  it("合成图是 96×96、取值在 0..255，且每次生成完全一致", () => {
    expect(original).toHaveLength(IMAGE_SIZE);
    expect(original[0]).toHaveLength(IMAGE_SIZE);
    const flat = original.flat();
    expect(Math.min(...flat)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...flat)).toBeLessThanOrEqual(255);
    expect(syntheticImage()).toEqual(original);
    // 结构确实存在：亮部（方块 244）与暗部（背景）差异明显
    expect(Math.max(...flat) - Math.min(...flat)).toBeGreaterThan(120);
  });

  it("噪声 σ 越大 PSNR 越低；σ=0 且不加模糊时退化图等于原图", () => {
    const clean = degrade(original, { noiseSigma: 0, blur: false });
    expect(clean.degraded).toEqual(original);

    const values = [5, 15, 30].map((sigma) =>
      psnr(original, degrade(original, { noiseSigma: sigma, blur: false }).degraded),
    );
    expect(values[0]).toBeGreaterThan(values[1]);
    expect(values[1]).toBeGreaterThan(values[2]);
  });

  it("同一参数两次退化完全一致（固定种子），且 blur 会压低 PSNR", () => {
    const first = degrade(original, { noiseSigma: 18, blur: true });
    const second = degrade(original, { noiseSigma: 18, blur: true });
    expect(first.degraded).toEqual(second.degraded);

    const blurredOnly = degrade(original, { noiseSigma: 0, blur: true }).degraded;
    expect(meanAbsDiff(original, blurredOnly)).toBeGreaterThan(1);
    expect(psnr(original, blurredOnly)).toBeLessThan(psnr(original, original));
  });
});

describe("滤波与「学习型」演示算子", () => {
  it("中值滤波提升高斯噪声图的 PSNR", () => {
    const degraded = degrade(original, { noiseSigma: 25, blur: false }).degraded;
    const before = psnr(original, degraded);
    const after = psnr(original, medianFilter(degraded, 3));
    expect(after).toBeGreaterThan(before);
    expect(after - before).toBeGreaterThan(1);
  });

  it("脉冲（椒盐）噪声下中值滤波明显优于高斯滤波", () => {
    const noisy = saltAndPepper(original, 0.08);
    const median = psnr(original, medianFilter(noisy, 3));
    const gaussian = psnr(original, gaussianFilter(noisy, 5));
    expect(median).toBeGreaterThan(gaussian);
    expect(median).toBeGreaterThan(psnr(original, noisy));
  });

  it("高斯滤波压噪，学习型演示算子在压噪同时补回边缘锐度", () => {
    const degraded = degrade(original, { noiseSigma: 16, blur: false }).degraded;
    const degradedPsnr = psnr(original, degraded);
    const gaussianPsnr = psnr(original, gaussianFilter(degraded, 5));
    const learnable = restoreLearnable(degraded);
    expect(gaussianPsnr).toBeGreaterThan(degradedPsnr);
    expect(psnr(original, learnable)).toBeGreaterThan(degradedPsnr);
    // 边缘引导锐化：结果与过平滑的高斯结果不完全相同
    expect(meanAbsDiff(learnable, gaussianFilter(degraded, 5))).toBeGreaterThan(0.5);
  });

  it("输出尺寸不变，且不产生越界灰度值", () => {
    const degraded = degrade(original, { noiseSigma: 40, blur: true }).degraded;
    [medianFilter(degraded, 3), gaussianFilter(degraded, 5), restoreLearnable(degraded)].forEach((image) => {
      expect(image).toHaveLength(IMAGE_SIZE);
      expect(image[0]).toHaveLength(IMAGE_SIZE);
      const flat = image.flat();
      expect(Math.min(...flat)).toBeGreaterThanOrEqual(0);
      expect(Math.max(...flat)).toBeLessThanOrEqual(255);
    });
  });
});

describe("PSNR 与 SSIM", () => {
  it("同一图像 PSNR 为无穷、SSIM 为 1", () => {
    expect(psnr(original, original)).toBe(Infinity);
    expect(ssim(original, original, { window: 8 })).toBeCloseTo(1, 10);
  });

  it("噪声越大 SSIM 越低，且 SSIM 落在 (−1, 1]", () => {
    const light = ssim(original, degrade(original, { noiseSigma: 8, blur: false }).degraded, { window: 8 });
    const heavy = ssim(original, degrade(original, { noiseSigma: 32, blur: false }).degraded, { window: 8 });
    expect(light).toBeGreaterThan(heavy);
    expect(light).toBeLessThanOrEqual(1);
    expect(heavy).toBeGreaterThan(-1);
    expect(heavy).toBeLessThan(0.9);
  });

  it("PSNR 与 SSIM 对滤波改善方向一致", () => {
    const degraded = degrade(original, { noiseSigma: 22, blur: false }).degraded;
    const filtered = medianFilter(degraded, 3);
    expect(psnr(original, filtered)).toBeGreaterThan(psnr(original, degraded));
    expect(ssim(original, filtered, { window: 8 })).toBeGreaterThan(ssim(original, degraded, { window: 8 }));
  });
});
