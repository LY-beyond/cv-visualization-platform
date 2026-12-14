import { describe, expect, it } from "vitest";

import {
  CONV_FEATURE,
  INPUT_SIZE,
  KERNEL_SIZE,
  STEPS_PER_WINDOW,
  convMap,
  cumulativeSums,
  extractPatch,
  frameState,
  kernelOf,
  outputSize,
  productsOf,
  stepDuration,
  totalFrames,
  windowPositions,
  windowSum,
} from "./convAnim";

const sobelX = [
  [-1, 0, 1],
  [-2, 0, 2],
  [-1, 0, 1],
];

describe("outputSize", () => {
  it("按 ⌊(W−K)/S⌋+1 计算输出尺寸", () => {
    expect(outputSize(7, 3, 1)).toBe(5);
    expect(outputSize(7, 3, 2)).toBe(3);
    expect(outputSize(7, 3, 3)).toBe(2);
    expect(outputSize(7, 3, 4)).toBe(2);
  });

  it("输入小于卷积核时输出为 0，步长非法时回落到 1", () => {
    expect(outputSize(2, 3, 1)).toBe(0);
    expect(outputSize(7, 3, 0)).toBe(5);
  });
});

describe("windowPositions", () => {
  it("步长 1 时覆盖 25 个位置，按行优先递增", () => {
    const positions = windowPositions(INPUT_SIZE, KERNEL_SIZE, 1);
    expect(positions).toHaveLength(25);
    expect(positions[0]).toMatchObject({ row: 0, col: 0, top: 0, left: 0, index: 0 });
    expect(positions[1]).toMatchObject({ row: 0, col: 1, top: 0, left: 1 });
    expect(positions[24]).toMatchObject({ row: 4, col: 4, top: 4, left: 4, index: 24 });
  });

  it("步长 2 时窗口左上角逐格跳 2，数量与输出尺寸一致", () => {
    const positions = windowPositions(INPUT_SIZE, KERNEL_SIZE, 2);
    expect(positions).toHaveLength(9);
    expect(positions.map((position) => position.top)).toEqual([0, 0, 0, 2, 2, 2, 4, 4, 4]);
    expect(positions[4]).toMatchObject({ row: 1, col: 1, top: 2, left: 2 });
  });
});

describe("感受野与乘积", () => {
  it("extractPatch 按窗口左上角取 3×3，越界补 0", () => {
    const patch = extractPatch(CONV_FEATURE, 0, 0);
    expect(patch).toEqual(CONV_FEATURE.slice(0, 3).map((line) => line.slice(0, 3)));
    expect(extractPatch(CONV_FEATURE, 6, 6)).toEqual([
      [CONV_FEATURE[6][6], 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ]);
  });

  it("逐项乘积与累加顺序正确", () => {
    const patch = [
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ];
    const products = productsOf(patch, sobelX);
    expect(products).toEqual([
      [-1, 0, 3],
      [-8, 0, 12],
      [-7, 0, 9],
    ]);
    expect(cumulativeSums(products)).toEqual([-1, -1, 2, -6, -6, 6, -1, -1, 8]);
    expect(windowSum(products)).toBe(8);
  });
});

describe("convMap", () => {
  it("输出尺寸与窗口数一致，且等于逐窗口累加", () => {
    const map = convMap(CONV_FEATURE, sobelX, 1);
    expect(map).toHaveLength(5);
    expect(map[0]).toHaveLength(5);
    const positions = windowPositions(INPUT_SIZE, KERNEL_SIZE, 1);
    positions.forEach((position) => {
      const patch = extractPatch(CONV_FEATURE, position.top, position.left);
      expect(map[position.row][position.col]).toBeCloseTo(windowSum(productsOf(patch, sobelX)), 10);
    });
  });

  it("增大步长同时缩小输出尺寸", () => {
    const map = convMap(CONV_FEATURE, sobelX, 2);
    expect(map).toHaveLength(3);
    const patch = extractPatch(CONV_FEATURE, 2, 2);
    expect(map[1][1]).toBeCloseTo(windowSum(productsOf(patch, sobelX)), 10);
  });
});

describe("帧状态机", () => {
  it("每个窗口 11 帧：就位 1 帧、逐项乘积 9 帧、写入 1 帧", () => {
    expect(STEPS_PER_WINDOW).toBe(11);
    expect(frameState(0, 25)).toMatchObject({ windowIndex: 0, step: 0, productCount: 0, writing: false });
    expect(frameState(9, 25)).toMatchObject({ windowIndex: 0, step: 9, productCount: 9, writing: false });
    expect(frameState(10, 25)).toMatchObject({ windowIndex: 0, step: 10, productCount: 9, writing: true });
    expect(frameState(11, 25)).toMatchObject({ windowIndex: 1, step: 0, productCount: 0, writing: false });
  });

  it("最后一帧标记结束，越界帧被夹紧", () => {
    const last = totalFrames(25) - 1;
    expect(frameState(last, 25)).toMatchObject({ windowIndex: 24, step: 10, writing: true, finished: true });
    expect(frameState(last + 500, 25).finished).toBe(true);
    expect(frameState(-3, 25)).toMatchObject({ windowIndex: 0, step: 0 });
  });

  it("阶段时长随速度缩短，且不低于下限", () => {
    expect(stepDuration(0)).toBe(420);
    expect(stepDuration(10)).toBe(650);
    expect(stepDuration(5)).toBe(150);
    expect(stepDuration(0, 2)).toBe(210);
    expect(stepDuration(5, 1000)).toBe(60);
    expect(stepDuration(5, 0)).toBe(150);
  });
});

describe("kernelOf", () => {
  it("未知卷积核回落到 Sobel 横向", () => {
    expect(kernelOf("laplace").matrix[1][1]).toBe(-4);
    expect(kernelOf("not-exist").key).toBe("sobel_x");
  });
});
