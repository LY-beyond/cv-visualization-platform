import { describe, expect, it } from "vitest";

import { TRAINING_PRESETS, curveFor, getPreset, laneComparison } from "./trainingPresets";

describe("TRAINING_PRESETS", () => {
  it("预设 id 唯一且形态参数覆盖慢收敛、标准、加速与发散", () => {
    const ids = TRAINING_PRESETS.map((preset) => preset.id);
    expect(new Set(ids).size).toBe(ids.length);
    const factors = TRAINING_PRESETS.map((preset) => preset.factor).sort((a, b) => a - b);
    expect(factors[0]).toBeLessThan(1);
    expect(factors).toContain(1);
    expect(factors[factors.length - 1]).toBeGreaterThan(1.6);
  });

  it("每个预设都说明适用条件与影响，且不承诺效果数值", () => {
    for (const preset of TRAINING_PRESETS) {
      expect(preset.applies.length).toBeGreaterThan(4);
      expect(preset.affects.length).toBeGreaterThan(4);
      // 不写死任何准确率 / mAP 之类的效果承诺
      expect(preset.affects).not.toMatch(/%\s*的?收益|准确率[达到超]/);
    }
  });

  it("getPreset 对未知 id 回退到标准曲线", () => {
    expect(getPreset("nonexistent").id).toBe("standard");
  });
});

describe("curveFor", () => {
  it("factor=1 时与原教学曲线完全一致", () => {
    const curve = curveFor(30, 1);
    expect(curve.loss[0]).toBeCloseTo(1.9 * Math.exp(-0.13) + 0.11, 2);
    expect(curve.train[0]).toBeCloseTo((0.6 + 0.38 * (1 - Math.exp(-0.16))) * 100, 1);
    expect(curve.val[0]).toBeCloseTo((0.56 + 0.4 * (1 - Math.exp(-0.14)) - 0.015 * Math.sin(0.5)) * 100, 1);
  });

  it("标准与小学习率的损失单调下降，末端损失低于起始", () => {
    for (const factor of [0.25, 1, 1.3]) {
      const curve = curveFor(30, factor);
      expect(curve.loss[curve.loss.length - 1]!).toBeLessThan(curve.loss[0]!);
      for (let index = 1; index < curve.loss.length; index += 1) {
        expect(curve.loss[index]!).toBeLessThanOrEqual(curve.loss[index - 1]! + 1e-9);
      }
    }
  });

  it("过大学习率出现后段回升（发散形态）且验证准确率震荡", () => {
    const curve = curveFor(30, 1.9);
    const minLoss = Math.min(...curve.loss);
    expect(curve.loss[curve.loss.length - 1]!).toBeGreaterThan(minLoss + 0.2);
    const late = curve.val.slice(14);
    expect(Math.max(...late) - Math.min(...late)).toBeGreaterThan(2);
  });

  it("训练准确率不超过 100，损失不低于常数底", () => {
    for (const factor of [0.25, 1, 1.9]) {
      const curve = curveFor(30, factor);
      for (const value of curve.train) expect(value).toBeLessThanOrEqual(100);
      for (const value of curve.loss) expect(value).toBeGreaterThanOrEqual(0.11 - 1e-9);
    }
  });
});

describe("laneComparison", () => {
  it("同一 epoch 末端比较两路并给出差值", () => {
    const a = curveFor(20, 1);
    const b = curveFor(20, 1.9);
    const diff = laneComparison(a, b);
    expect(diff.epochs).toBe(20);
    // 发散曲线末端损失更高，A − B 应为负
    expect(diff.lossDelta).toBeLessThan(0);
    expect(Number.isFinite(diff.valDelta)).toBe(true);
  });

  it("两条相同曲线差值为零", () => {
    const diff = laneComparison(curveFor(10, 1), curveFor(10, 1));
    expect(diff.lossDelta).toBe(0);
    expect(diff.valDelta).toBe(0);
  });
});
