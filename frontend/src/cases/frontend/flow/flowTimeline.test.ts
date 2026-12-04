import { describe, expect, it } from "vitest";

import {
  buildEntityTimeline,
  residualDensity,
  resolveAt,
  resolveByGlobalIteration,
  totalIterations,
  type FlowLevelSample,
} from "./flowTimeline";

function sample(iteration: number, u: number, v: number, residual: number | null): FlowLevelSample {
  return { iteration, u, v, residual };
}

/** 两层轨迹：粗层（level 1, scale 2）2 次正式迭代，细层（level 0, scale 1）1 次正式迭代。 */
function twoLevelTimeline() {
  return buildEntityTimeline(3, 48, 40, [
    {
      level: 1,
      scale: 2,
      status: "converged",
      iterations: 2,
      samples: [sample(0, 1, 0.5, null), sample(1, 1.6, 0.7, 4.2), sample(2, 2.1, 0.9, 1.3)],
    },
    {
      level: 0,
      scale: 1,
      status: "converged",
      iterations: 1,
      samples: [sample(0, 4.2, 1.8, null), sample(1, 4.6, 1.9, 0.4)],
    },
  ]);
}

describe("buildEntityTimeline", () => {
  it("保留实体标识与金字塔层顺序（粗层在前）", () => {
    const timeline = twoLevelTimeline();
    expect(timeline.entityId).toBe(3);
    expect(timeline.x).toBe(48);
    expect(timeline.y).toBe(40);
    expect(timeline.levels.map((level) => level.level)).toEqual([1, 0]);
  });

  it("缺少 samples 的轨迹退化为空采样列表", () => {
    const timeline = buildEntityTimeline(0, 0, 0, [{ level: 0, scale: 1, status: "weak-texture", iterations: 0 }]);
    expect(timeline.levels[0].samples).toEqual([]);
    expect(resolveAt(timeline, 0, 0)).toBeNull();
    expect(totalIterations(timeline)).toBe(0);
  });
});

describe("resolveAt", () => {
  it("把层内坐标位移换算到原图坐标", () => {
    const resolved = resolveAt(twoLevelTimeline(), 0, 2);
    expect(resolved).not.toBeNull();
    expect(resolved?.uOriginal).toBeCloseTo(4.2, 10);
    expect(resolved?.vOriginal).toBeCloseTo(1.8, 10);
    expect(resolved?.residual).toBeCloseTo(1.3, 10);
    expect(resolved?.isLevelEnd).toBe(true);
  });

  it("初始猜测没有残差，且不是层结束", () => {
    const resolved = resolveAt(twoLevelTimeline(), 0, 0);
    expect(resolved?.residual).toBeNull();
    expect(resolved?.isLevelEnd).toBe(false);
    expect(resolved?.globalIteration).toBe(0);
  });

  it("累计迭代时间轴取值 = 之前各层正式迭代之和 + 层内迭代序号", () => {
    const resolved = resolveAt(twoLevelTimeline(), 1, 1);
    expect(resolved?.globalIteration).toBe(3);
    expect(totalIterations(twoLevelTimeline())).toBe(3);
  });

  it("越界返回 null", () => {
    const timeline = twoLevelTimeline();
    expect(resolveAt(timeline, 2, 0)).toBeNull();
    expect(resolveAt(timeline, 0, 5)).toBeNull();
    expect(resolveAt(timeline, -1, 0)).toBeNull();
  });
});

describe("resolveByGlobalIteration", () => {
  it("跨层解析累计迭代序号", () => {
    const timeline = twoLevelTimeline();
    const first = resolveByGlobalIteration(timeline, 0);
    expect(first?.level).toBe(1);
    expect(first?.iteration).toBe(0);

    const lastCoarse = resolveByGlobalIteration(timeline, 2);
    expect(lastCoarse?.level).toBe(1);
    expect(lastCoarse?.iteration).toBe(2);

    const firstFine = resolveByGlobalIteration(timeline, 3);
    expect(firstFine?.level).toBe(0);
    expect(firstFine?.iteration).toBe(1);
    expect(firstFine?.uOriginal).toBeCloseTo(4.6, 10);

    const final = resolveByGlobalIteration(timeline, 3);
    expect(final?.isLevelEnd).toBe(true);
  });

  it("层边界处：上一层最终位移与下一层初始猜测在原图坐标一致", () => {
    const timeline = twoLevelTimeline();
    const endOfCoarse = resolveAt(timeline, 0, 2);
    const guessOfFine = resolveAt(timeline, 1, 0);
    expect(endOfCoarse?.uOriginal).toBeCloseTo(guessOfFine?.uOriginal ?? NaN, 10);
    expect(endOfCoarse?.vOriginal).toBeCloseTo(guessOfFine?.vOriginal ?? NaN, 10);
  });

  it("超出总迭代数时解析到最后一个采样，空轨迹返回 null", () => {
    const timeline = twoLevelTimeline();
    const overflow = resolveByGlobalIteration(timeline, 99);
    expect(overflow?.level).toBe(0);
    expect(overflow?.iteration).toBe(1);
    expect(resolveByGlobalIteration(buildEntityTimeline(0, 0, 0, []), 0)).toBeNull();
  });
});

describe("residualDensity", () => {
  it("初始猜测标记为 estimated，正式迭代给出残差值", () => {
    const density = residualDensity(twoLevelTimeline(), 0);
    expect(density).toHaveLength(3);
    expect(density[0]).toEqual({ iteration: 0, value: 0, estimated: true });
    expect(density[1]).toEqual({ iteration: 1, value: 4.2, estimated: false });
    expect(density[2]).toEqual({ iteration: 2, value: 1.3, estimated: false });
  });

  it("未知层返回空序列", () => {
    expect(residualDensity(twoLevelTimeline(), 5)).toEqual([]);
  });

  it("只有初始猜测的层返回一条 estimated 采样", () => {
    const timeline = buildEntityTimeline(0, 10, 10, [
      { level: 0, scale: 1, status: "weak-texture", iterations: 0, samples: [sample(0, 0.4, 0.2, null)] },
    ]);
    expect(residualDensity(timeline, 0)).toEqual([{ iteration: 0, value: 0, estimated: true }]);
  });
});

describe("buildEntityTimeline 的组件透传", () => {
  it("保留每层状态与正式迭代次数，供选中面板展示", () => {
    const timeline = twoLevelTimeline();
    expect(timeline.levels[0]).toMatchObject({ level: 1, scale: 2, status: "converged", iterations: 2 });
    expect(timeline.levels[1]).toMatchObject({ level: 0, scale: 1, status: "converged", iterations: 1 });
  });

  it("不修改传入的轨迹数组", () => {
    const input = [
      { level: 0, scale: 1, status: "converged", iterations: 1, samples: [sample(0, 0, 0, null)] },
    ];
    buildEntityTimeline(1, 0, 0, input);
    expect(input).toHaveLength(1);
    expect(input[0].samples).toHaveLength(1);
  });
});

describe("两条时间轴的退化输入", () => {
  it("累计迭代取整并夹到 0：负数与小数不会越界", () => {
    const timeline = twoLevelTimeline();
    expect(resolveByGlobalIteration(timeline, -5)?.globalIteration).toBe(0);
    expect(resolveByGlobalIteration(timeline, 1.9)?.globalIteration).toBe(1);
  });

  it("层内采样下标为小数时视为越界", () => {
    expect(resolveAt(twoLevelTimeline(), 0, 1.5)).toBeNull();
  });

  it("跳过没有采样的中间层，不把它计入累计迭代", () => {
    const timeline = buildEntityTimeline(0, 20, 20, [
      { level: 2, scale: 4, status: "converged", iterations: 2, samples: [sample(0, 0, 0, null), sample(1, 1, 1, 3), sample(2, 2, 2, 1)] },
      { level: 1, scale: 2, status: "weak-texture", iterations: 0, samples: [] },
      { level: 0, scale: 1, status: "converged", iterations: 1, samples: [sample(0, 8, 8, null), sample(1, 9, 9, 0.5)] },
    ]);
    expect(totalIterations(timeline)).toBe(3);
    const first = resolveByGlobalIteration(timeline, 0);
    expect([first?.level, first?.iteration]).toEqual([2, 0]);
    const lastCoarse = resolveByGlobalIteration(timeline, 2);
    expect([lastCoarse?.level, lastCoarse?.iteration]).toEqual([2, 2]);
    // 累计第 3 次落在最细层，中间空层被跳过
    const firstFine = resolveByGlobalIteration(timeline, 3);
    expect([firstFine?.level, firstFine?.iteration]).toEqual([0, 1]);
    expect(firstFine?.globalIteration).toBe(3);
  });

  it("只有初始猜测时累计时间轴退化为单点", () => {
    const timeline = buildEntityTimeline(0, 5, 5, [
      { level: 0, scale: 1, status: "max-iterations", iterations: 0, samples: [sample(0, 0.3, -0.2, null)] },
    ]);
    expect(totalIterations(timeline)).toBe(0);
    expect(resolveByGlobalIteration(timeline, 0)?.uOriginal).toBeCloseTo(0.3, 10);
    expect(resolveByGlobalIteration(timeline, 7)?.uOriginal).toBeCloseTo(0.3, 10);
  });
});

describe("两条时间轴的自洽性", () => {
  it("每个累计迭代都能反查到同一位移与同一层内序号", () => {
    const timeline = twoLevelTimeline();
    const total = totalIterations(timeline);
    expect(total).toBe(3);
    for (let global = 0; global <= total; global += 1) {
      const byGlobal = resolveByGlobalIteration(timeline, global);
      expect(byGlobal).not.toBeNull();
      // 累计序号回填自身，保证两条轴互为逆映射
      expect(byGlobal?.globalIteration).toBe(global);
      const levelIndex = timeline.levels.findIndex((item) => item.level === byGlobal?.level);
      const byPair = resolveAt(timeline, levelIndex, byGlobal!.iteration);
      expect(byPair?.uOriginal).toBeCloseTo(byGlobal!.uOriginal, 10);
      expect(byPair?.vOriginal).toBeCloseTo(byGlobal!.vOriginal, 10);
      expect(byPair?.residual).toBe(byGlobal?.residual);
    }
  });

  it("位移随累计迭代推进而与最终结果同向靠近", () => {
    const timeline = twoLevelTimeline();
    const last = resolveByGlobalIteration(timeline, totalIterations(timeline));
    const guess = resolveByGlobalIteration(timeline, 0);
    expect(last?.uOriginal).toBeCloseTo(4.6, 10);
    // 初始猜测来自粗层，与最终位移方向一致但幅度不同
    expect(guess?.isLevelEnd).toBe(false);
    expect(Math.sign(guess!.uOriginal)).toBe(Math.sign(last!.uOriginal));
  });
});
