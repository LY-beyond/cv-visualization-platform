// @vitest-environment node

import { describe, expect, it } from "vitest";

import {
  HASH_SIZE,
  dct2d,
  hashFromImageData,
  hashHex,
  hammingDistance,
  perceptualHash,
  resizeGray,
  similarity,
  toGray,
} from "./phash";

function rgba(width: number, height: number, pixel: (x: number, y: number) => [number, number, number]) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, g, b] = pixel(x, y);
      const offset = (y * width + x) * 4;
      data[offset] = r;
      data[offset + 1] = g;
      data[offset + 2] = b;
      data[offset + 3] = 255;
    }
  }
  return data;
}

const sceneA = rgba(64, 64, (x, y) => ((x < 24 && y < 24) ? [240, 60, 60] : [40 + x, 60 + y, 120]));
const sceneB = rgba(64, 64, (x, y) => ((x < 24 && y < 24) ? [240, 60, 60] : [52 + x, 72 + y, 132]));
const sceneShifted = rgba(64, 64, (x, y) => ((x > 3 && y > 3 && x < 27 && y < 27) ? [240, 60, 60] : [40 + x, 60 + y, 120]));
const sceneDifferent = rgba(64, 64, (x, y) => ((x > 30 && y < 40) ? [30, 200, 90] : [x * 2, 20, 200 - y]));

describe("toGray / resizeGray", () => {
  it("按 BT.601 权重转换灰度", () => {
    const gray = toGray(new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]), 2, 1);
    expect(gray[0]).toBeCloseTo(76.245, 3);
    expect(gray[1]).toBeCloseTo(149.685, 3);
  });

  it("同尺寸缩放保持数值", () => {
    const gray = new Float32Array([1, 2, 3, 4]);
    expect(Array.from(resizeGray(gray, 2, 2, 2))).toEqual([1, 2, 3, 4]);
  });

  it("缩放输出尺寸正确且取值在范围内", () => {
    const gray = new Float32Array(64 * 64).map((_value, index) => index % 255);
    const resized = resizeGray(gray, 64, 64, HASH_SIZE);
    expect(resized).toHaveLength(HASH_SIZE * HASH_SIZE);
    resized.forEach((value) => {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(254);
    });
  });
});

describe("dct2d / perceptualHash", () => {
  it("常数图像的 DC 等于 N²·c，其余系数为 0", () => {
    const constant = new Float32Array(32 * 32).fill(2);
    const spectrum = dct2d(constant, 32);
    expect(spectrum[0]).toBeCloseTo(2 * 32 * 32, 3);
    expect(Math.abs(spectrum[1])).toBeLessThan(1e-3);
  });

  it("指纹长度 64 且 DC 单独保留", () => {
    const hash = hashFromImageData(sceneA, 64, 64);
    expect(hash.hash).toHaveLength(64);
    expect(hash.coefficients).toHaveLength(64);
    expect(hash.dc).toBeCloseTo(hash.coefficients[0], 6);
    expect(hashHex(hash.hash)).toMatch(/^[0-9a-f]{16}$/);
  });

  it("纯色画面所有系数接近零，指纹退化（误判反例）", () => {
    const flat = rgba(32, 32, () => [128, 128, 128]);
    const hash = hashFromImageData(flat, 32, 32);
    expect(Math.abs(hash.median)).toBeLessThan(1e-2);
    // 只有 DC 位恒为 1，其余位接近 0：说明均匀画面上中值几乎失去区分度
    expect(hammingDistance(hash.hash, new Uint8Array(64))).toBeLessThanOrEqual(2);
  });
});

describe("汉明距离与相似度", () => {
  it("同一输入距离为 0，相似度 1", () => {
    const a = hashFromImageData(sceneA, 64, 64);
    const b = hashFromImageData(sceneA, 64, 64);
    expect(hammingDistance(a.hash, b.hash)).toBe(0);
    expect(similarity(a.hash, b.hash)).toBe(1);
  });

  it("轻微整体提亮仍保持较低距离", () => {
    const a = hashFromImageData(sceneA, 64, 64);
    const b = hashFromImageData(sceneB, 64, 64);
    const distance = hammingDistance(a.hash, b.hash);
    expect(distance).toBeLessThanOrEqual(16);
  });

  it("不同场景距离明显更大", () => {
    const a = hashFromImageData(sceneA, 64, 64);
    const different = hammingDistance(a.hash, hashFromImageData(sceneDifferent, 64, 64).hash);
    const shifted = hammingDistance(a.hash, hashFromImageData(sceneShifted, 64, 64).hash);
    expect(different).toBeGreaterThan(shifted);
  });

  it("单个高亮像素只改变少量比特（全局低频统计）", () => {
    const base = hashFromImageData(sceneA, 64, 64);
    const noisy = rgba(64, 64, (x, y) => {
      if (x === 40 && y === 40) return [255, 255, 255];
      return (x < 24 && y < 24) ? [240, 60, 60] : [40 + x, 60 + y, 120];
    });
    const distance = hammingDistance(base.hash, hashFromImageData(noisy, 64, 64).hash);
    // DCT 是全局变换，单像素也会影响所有系数，但只有接近中值的少数比特会翻转
    expect(distance).toBeLessThanOrEqual(8);
    expect(distance).toBeLessThan(hammingDistance(base.hash, hashFromImageData(sceneDifferent, 64, 64).hash));
  });

  it("perceptualHash 直接接收 32×32 灰度", () => {
    const gray = new Float32Array(HASH_SIZE * HASH_SIZE).map((_value, index) => (index % 32) * 4);
    expect(perceptualHash(gray).hash).toHaveLength(64);
  });
});
