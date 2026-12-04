import { describe, expect, it } from "vitest";

import { timelineEra } from "./OverviewCases";

describe("timelineEra", () => {
  it("按年份边界划分四个发展阶段", () => {
    expect(timelineEra("1959").label).toBe("生物学启发");
    expect(timelineEra("1985").label).toBe("生物学启发");
    expect(timelineEra("1986").label).toBe("手工特征");
    expect(timelineEra("2001").label).toBe("手工特征");
    expect(timelineEra("2012").label).toBe("深度学习");
    expect(timelineEra("2017").label).toBe("深度学习");
    expect(timelineEra("2020").label).toBe("注意力与新范式");
  });

  it("相邻年份恰好落在各自阶段，不重叠也不留空档", () => {
    expect(timelineEra("1985").id).not.toBe(timelineEra("1986").id);
    expect(timelineEra("2011").id).not.toBe(timelineEra("2012").id);
    expect(timelineEra("2019").id).not.toBe(timelineEra("2020").id);
  });

  it("超出已知范围时回落到最后一个阶段，不返回 undefined", () => {
    expect(timelineEra("2099").id).toBe("foundation");
  });
});
