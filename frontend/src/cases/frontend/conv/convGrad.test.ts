import { describe, expect, it } from "vitest";

import {
  BIAS,
  K,
  X,
  buildBackwardSteps,
  buildForwardSteps,
  buildUpdateSteps,
  computeForward,
} from "./convGrad";

describe("buildForwardSteps：滑窗与逐项乘积", () => {
  const steps = buildForwardSteps();
  const block = (i: number, j: number) => steps.slice((i * 2 + j) * 12, (i * 2 + j) * 12 + 12);

  it("每个输出位置对应一个 3×3 滑窗，4 个窗口各 12 步", () => {
    expect(steps).toHaveLength(48);
    expect(block(0, 0).every((step) => step.window?.row === 0 && step.window?.col === 0)).toBe(true);
    expect(block(0, 1).every((step) => step.window?.row === 0 && step.window?.col === 1)).toBe(true);
    expect(block(1, 0).every((step) => step.window?.row === 1 && step.window?.col === 0)).toBe(true);
    expect(block(1, 1).every((step) => step.window?.row === 1 && step.window?.col === 1)).toBe(true);
  });

  it("滑窗始终落在 4×4 输入内，窗口尺寸 3×3", () => {
    steps.forEach((step) => {
      expect(step.window).toBeDefined();
      expect(step.window!.row + 3).toBeLessThanOrEqual(4);
      expect(step.window!.col + 3).toBeLessThanOrEqual(4);
    });
  });

  it("乘积按行优先逐项揭示：0→9，写入步骤保持 9 项", () => {
    const shown = block(0, 0).map((step) => step.products!.shown);
    expect(shown).toEqual([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9]);
    const manual = [0, 1, 2].flatMap((u) => [0, 1, 2].map((v) => X[u][v] * K[u][v]));
    expect(block(0, 0)[0].products!.values).toEqual(manual);
  });

  it("累加和等于已揭示乘积之和，最终写入值与 computeForward 一致", () => {
    const Z = computeForward();
    for (let i = 0; i < 2; i += 1) {
      for (let j = 0; j < 2; j += 1) {
        const stepsOfCell = block(i, j);
        stepsOfCell.forEach((step) => {
          const { values, shown, sum } = step.products!;
          const expected = values.slice(0, shown).reduce((acc, value) => acc + value, 0);
          expect(sum).toBeCloseTo(expected, 10);
        });
        const last = stepsOfCell[stepsOfCell.length - 1];
        expect(last.products!.values).toHaveLength(9);
        expect(last.products!.sum + BIAS).toBeCloseTo(Z[i][j], 10);
      }
    }
  });
});

describe("buildBackwardSteps / buildUpdateSteps", () => {
  it("反向模式同样按窗口推进，但不展示前向乘积", () => {
    const steps = buildBackwardSteps();
    expect(steps).toHaveLength(80);
    expect(steps.every((step) => step.window !== undefined)).toBe(true);
    expect(steps.every((step) => step.products === undefined)).toBe(true);
  });

  it("参数更新不涉及感受野，窗口字段缺省", () => {
    const steps = buildUpdateSteps();
    expect(steps.length).toBeGreaterThan(0);
    expect(steps.every((step) => step.window === undefined)).toBe(true);
    expect(steps.every((step) => step.products === undefined)).toBe(true);
  });
});
