import { describe, expect, it } from "vitest";

import { buildDataDigest } from "./dataDigest";

const barOption = {
  xAxis: { type: "category", data: ["A", "B", "C"] },
  yAxis: { type: "value" },
  series: [{ name: "计数", type: "bar", data: [3, 7, 5] }],
};

describe("buildDataDigest 数据摘要", () => {
  it("从 ECharts option 提取数据表并计算数值列统计", () => {
    const digest = buildDataDigest({
      images: [],
      overlay: null,
      charts: [{ title: "类别计数", option: barOption }],
      steps: [],
      metrics: { "最终保留": 2 },
      message: "",
    });

    expect(digest.metrics).toContain("最终保留 = 2");
    expect(digest.chart_tables).toHaveLength(1);
    const table = digest.chart_tables[0];
    expect(table.title).toBe("类别计数");
    expect(table.columns).toEqual(["类别", "计数"]);
    expect(table.rows).toEqual([["A", 3], ["B", 7], ["C", 5]]);
    expect(table.stats).toHaveLength(1);
    expect(table.stats[0]).toMatchObject({ column: "计数", min: 3, max: 7, mean: 5 });
  });

  it("statements 汇总指标与图表统计的可读陈述", () => {
    const digest = buildDataDigest({
      images: [],
      overlay: null,
      charts: [{ title: "类别计数", option: barOption }],
      steps: [],
      metrics: {},
      message: "",
    });
    expect(digest.statements.some((line) => line.includes("表「类别计数」"))).toBe(true);
    expect(digest.statements.some((line) => line.includes("min=3") && line.includes("mean=5"))).toBe(true);
  });

  it("非数值为主的列不生成统计，图表缺数据时整体跳过", () => {
    const digest = buildDataDigest({
      images: [{ title: "叠加结果", src: "data:image/png;base64,x" }],
      overlay: null,
      charts: [{ title: "无数据图", option: { series: [{ name: "s", type: "line" }] } }],
      steps: [],
      metrics: {},
      message: "",
    });
    expect(digest.chart_tables).toHaveLength(0);
    expect(digest.images).toEqual([{ title: "叠加结果", caption: undefined }]);
  });
});
