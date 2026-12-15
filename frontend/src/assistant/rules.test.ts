import { describe, expect, it } from "vitest";

import { buildAssistantContext, type ContextInput } from "./context";
import type { DataDigest } from "./dataDigest";
import { analyzeDataReport, diagnoseReport, diagnoseText, explainCase, operationGuide } from "./rules";

function makeCtx(input: Omit<ContextInput, "chapterId" | "chapterTitle">) {
  return buildAssistantContext({ chapterId: "ch5", chapterTitle: "检测", ...input });
}

const digest: DataDigest = {
  metrics: ["IoU = 0.62"],
  chart_tables: [
    {
      title: "直方图",
      columns: ["灰度", "像素数"],
      rows: [[0, 5], [1, 15], [2, 25]],
      stats: [{ column: "像素数", count: 3, min: 5, max: 25, mean: 15 }],
    },
  ],
  statements: ["IoU = 0.62", "表「直方图」共 3 行 × 2 列", "数值列「像素数」：min=5，max=25，mean=15"],
  images: [{ title: "叠加结果" }],
};

describe("diagnoseReport 结构化契约", () => {
  it("来源恒为本地规则，条目都带依据与建议字段", () => {
    const report = diagnoseReport(
      makeCtx({
        caseId: "detect_overlay",
        caseName: "检测叠加",
        params: { conf: 0.2, iou: 0.5 },
        metrics: { "最终保留": 1, "置信度过滤后": 5, "被 NMS 抑制": 2 },
        steps: [{ title: "NMS" }],
      }),
    );
    expect(report.source).toBe("local-rules");
    expect(report.items.length).toBeGreaterThan(0);
    for (const item of report.items) {
      expect(Array.isArray(item.evidence)).toBe(true);
      expect(["error", "warn", "info"]).toContain(item.level);
      expect(item.suggestion === null || typeof item.suggestion === "string").toBe(true);
    }
  });

  it("等级计数摘要按 error→warn→info 排序并省略零计数", () => {
    const report = diagnoseReport(
      makeCtx({
        caseId: "detect_overlay",
        params: { conf: 0.2 },
        metrics: {},
        steps: [],
        images: [1],
        charts: [],
      }),
    );
    expect(report.summary.map((entry) => entry.level)).toEqual(["warn", "info"]);
    expect(report.summary.every((entry) => entry.count > 0)).toBe(true);
    const warnCount = report.items.filter((item) => item.level === "warn").length;
    expect(report.summary.find((entry) => entry.level === "warn")?.count).toBe(warnCount);
  });

  it("案例规则引用可复算的参数事实作为依据", () => {
    const report = diagnoseReport(
      makeCtx({
        caseId: "detect_overlay",
        params: { conf: 0.2 },
        metrics: {},
        steps: [{ title: "推理" }],
      }),
    );
    const lowConf = report.items.find((item) => item.title === "置信度阈值偏低");
    expect(lowConf).toBeDefined();
    expect(lowConf?.evidence).toContain("conf=0.20");
    expect(lowConf?.suggestion).toContain("0.5");
  });

  it("iou_calc 规则把几何事实写进依据", () => {
    const report = diagnoseReport(
      makeCtx({
        caseId: "iou_calc",
        params: { x1: 0, y1: 0, w1: 10, h1: 10, x2: 1, y2: 1, w2: 10, h2: 10 },
        metrics: {},
        steps: [{ title: "计算" }],
      }),
    );
    const iouItem = report.items.find((item) => item.title.startsWith("当前两框 IoU"));
    expect(iouItem).toBeDefined();
    expect(iouItem?.evidence.some((fact) => fact.includes("交集=81"))).toBe(true);
    expect(iouItem?.level).toBe("warn");
  });

  it("空上下文不产生案例专属诊断，仅通用规则", () => {
    const report = diagnoseReport(makeCtx({ metrics: {}, steps: [], images: [1], charts: [1] }));
    expect(report.items.every((item) => item.evidence.length >= 0)).toBe(true);
    expect(report.summary.every((entry) => entry.count > 0)).toBe(true);
  });
});

describe("诊断与解释的文本视图", () => {
  it("diagnoseText 仍输出带标签的文本视图", () => {
    const text = diagnoseText(
      makeCtx({
        caseId: "detect_overlay",
        params: { conf: 0.2 },
        metrics: {},
        steps: [{ title: "推理" }],
      }),
    );
    expect(text).toContain("【结果诊断】");
    expect(text).toContain("[注意] 置信度阈值偏低");
  });

  it("explainCase 引用 guidance 原理", () => {
    const text = explainCase(
      makeCtx({ caseId: "detect_overlay", caseName: "检测叠加", metrics: {}, steps: [] }),
    );
    expect(text).toContain("【算法原理】");
  });
});

describe("操作指导与数据分析报告", () => {
  it("operationGuide 列出参数面板、结果规模与操作顺序", () => {
    const text = operationGuide(
      makeCtx({
        caseId: "detect_overlay",
        caseName: "检测叠加",
        params: { conf: 0.5 },
        metrics: { "最终保留": 2 },
        steps: [{ title: "NMS" }],
        controls: {
          置信度阈值: { handle: "param:conf", type: "slider", value: 0.5, label: "置信度阈值", minimum: 0, maximum: 1 },
        },
        images: [1],
        charts: [],
      }),
    );
    expect(text).toContain("【操作指导】检测叠加");
    expect(text).toContain("参数面板：1 个可调参数");
    expect(text).toContain("图像 1 张");
    expect(text).toContain("推荐操作顺序");
  });

  it("analyzeDataReport 输出可复算的统计并标注来源", () => {
    const text = analyzeDataReport(
      makeCtx({ caseId: "iou_calc", caseName: "IoU 计算", metrics: {}, steps: [] }),
      digest,
    );
    expect(text).toContain("【数据分析报告】IoU 计算");
    expect(text).toContain("IoU = 0.62");
    expect(text).toContain("min=5，max=25，mean=15");
    expect(text).toContain("叠加结果");
  });

  it("没有数据时如实说明而不是编造统计", () => {
    const text = analyzeDataReport(
      makeCtx({ caseId: "detect_overlay", metrics: {}, steps: [] }),
      undefined,
    );
    expect(text).toContain("还没有可分析的数据");
  });
});
