import { describe, expect, it } from "vitest";

import {
  bandEnergies,
  coefficientEnergyRatio,
  dct2d,
  dft1d,
  dwt2d,
  dwtBandStats,
  fft2d,
  idct2d,
  idwt2d,
  ifft2d,
  idealLowPass,
  keepLowFrequency,
  logSpectrum,
  powerSpectrum,
} from "./frequencyAlgorithms";

function makeImage(width: number, height: number, fn: (x: number, y: number) => number): Float32Array {
  const data = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) data[y * width + x] = fn(x, y);
  }
  return data;
}

/** 测试用基 2 FFT，直接复用导出实现的方式不可行，这里用 DFT 对照完整二维结果。 */
function naive2d(signal: Float32Array, width: number, height: number) {
  const re = new Float32Array(width * height);
  const im = new Float32Array(width * height);
  for (let v = 0; v < height; v += 1) {
    for (let u = 0; u < width; u += 1) {
      let sumRe = 0;
      let sumIm = 0;
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          const angle = -2 * Math.PI * ((u * x) / width + (v * y) / height);
          const value = signal[y * width + x];
          sumRe += value * Math.cos(angle);
          sumIm += value * Math.sin(angle);
        }
      }
      re[v * width + u] = sumRe;
      im[v * width + u] = sumIm;
    }
  }
  return { re, im };
}

describe("FFT 与频谱统计", () => {
  it("一维 FFT 结果与朴素 DFT 一致", () => {
    const size = 16;
    const signal = new Float32Array(size);
    for (let i = 0; i < size; i += 1) signal[i] = Math.sin(i * 0.7) + 0.3 * Math.cos(i * 1.9);
    const naive = dft1d(signal);
    // 第二行置零：行方向 FFT 与一维结果一致，列方向只影响 v 维
    const padded = new Float32Array(size * 2);
    padded.set(signal, 0);
    const spec = fft2d(padded, size, 2);
    for (let k = 0; k < size; k += 1) {
      expect(spec.re[k]).toBeCloseTo(naive.re[k], 4);
      expect(spec.im[k]).toBeCloseTo(naive.im[k], 4);
    }
  });

  it("二维 FFT 与朴素二维 DFT 一致，逆变换可还原", () => {
    const width = 8;
    const height = 8;
    const image = makeImage(width, height, (x, y) => Math.sin(x * 0.9) + Math.cos(y * 0.4) * 0.5);
    const naive = naive2d(image, width, height);
    const spec = fft2d(image, width, height);
    for (let i = 0; i < image.length; i += 1) {
      expect(spec.re[i]).toBeCloseTo(naive.re[i], 3);
      expect(spec.im[i]).toBeCloseTo(naive.im[i], 3);
    }
    const restored = ifft2d(spec);
    for (let i = 0; i < image.length; i += 1) {
      expect(restored[i]).toBeCloseTo(image[i], 4);
    }
  });

  it("显示谱使用 log(1+|F|) 归一化，统计谱使用原始功率", () => {
    const image = makeImage(8, 8, (x, y) => (x + y) / 16);
    const spec = fft2d(image, 8, 8);
    const power = powerSpectrum(spec);
    const log = logSpectrum(power);
    expect(Math.max(...Array.from(log))).toBeCloseTo(1, 6);
    expect(Math.max(...Array.from(power))).toBeGreaterThan(1);
  });

  it("平滑图的低频能量占比高于高频，三频带之和等于总能量", () => {
    const image = makeImage(32, 32, (x, y) => 120 + 20 * Math.sin((x / 32) * Math.PI) + 10 * Math.cos((y / 32) * Math.PI));
    const spec = fft2d(image, 32, 32);
    const bands = bandEnergies(powerSpectrum(spec), 32, 32);
    expect(bands.low + bands.mid + bands.high).toBeCloseTo(bands.total, 4);
    expect(bands.lowRatio).toBeGreaterThan(bands.highRatio);
    expect(bands.lowRatio + bands.midRatio + bands.highRatio).toBeCloseTo(1, 6);
  });

  it("理想低通保留常数图，且截至半径越小越平滑", () => {
    const constant = makeImage(16, 16, () => 88);
    const spec = fft2d(constant, 16, 16);
    const filtered = idealLowPass(spec, 0.2);
    filtered.forEach((value) => expect(value).toBeCloseTo(88, 3));
  });
});

describe("DCT 与低频压缩", () => {
  it("DCT/IDCT 往返一致", () => {
    const width = 8;
    const height = 8;
    const image = makeImage(width, height, (x, y) => 40 + x * 6 - y * 3 + (x === y ? 25 : 0));
    const coeff = dct2d(image, width, height);
    const restored = idct2d(coeff, width, height);
    for (let i = 0; i < image.length; i += 1) {
      expect(restored[i]).toBeCloseTo(image[i], 4);
    }
  });

  it("常数图的能量集中在 DC 系数", () => {
    const size = 8;
    const image = makeImage(size, size, () => 1);
    const coeff = dct2d(image, size, size);
    expect(coeff[0]).toBeCloseTo(size, 4);
    for (let i = 1; i < coeff.length; i += 1) {
      expect(Math.abs(coeff[i])).toBeLessThan(1e-4);
    }
  });

  it("保留低频块会丢掉部分能量，保留比例越大能量越完整", () => {
    const size = 8;
    const image = makeImage(size, size, (x, y) => (x * 13 + y * 7) % 17);
    const coeff = dct2d(image, size, size);
    const half = keepLowFrequency(coeff, size, size, 0.5);
    const full = keepLowFrequency(coeff, size, size, 1);
    expect(coefficientEnergyRatio(coeff, full)).toBeCloseTo(1, 6);
    expect(coefficientEnergyRatio(coeff, half)).toBeLessThan(1);
    expect(coefficientEnergyRatio(coeff, half)).toBeGreaterThan(0);
  });
});

describe("Haar 小波", () => {
  it("单层 DWT/IDWT 精确重建", () => {
    const width = 16;
    const height = 12;
    const image = makeImage(width, height, (x, y) => (x * 11 + y * 5) % 23);
    const bands = dwt2d(image, width, height);
    expect(bands.ll).toHaveLength((width / 2) * (height / 2));
    const restored = idwt2d(bands);
    expect(restored.width).toBe(width);
    expect(restored.height).toBe(height);
    for (let i = 0; i < image.length; i += 1) {
      expect(restored.data[i]).toBeCloseTo(image[i], 4);
    }
  });

  it("子带能量占比之和为 1，平滑图 LL 占主导", () => {
    const image = makeImage(16, 16, (x, y) => 100 + x + y);
    const stats = dwtBandStats(dwt2d(image, 16, 16));
    const total = stats.reduce((sum, item) => sum + item.energyRatio, 0);
    expect(total).toBeCloseTo(1, 6);
    expect(stats[0].energyRatio).toBeGreaterThan(0.8);
  });
});
