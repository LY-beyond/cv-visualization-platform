import { describe, expect, it, vi } from "vitest";

import type { ExperimentSnapshot } from "../experiments/types";
import { embedReportImages, escapeHtml, renderReportHtml, reportFilename, safeFileStem, serializeReportJson } from "./exportReport";
import { createExperimentReport, REPORT_SCHEMA_VERSION } from "./reportModel";

const pixel = "data:image/png;base64,iVBORw0KGgo=";

function snapshot(patch: Partial<ExperimentSnapshot> = {}): ExperimentSnapshot {
  return {
    caseId: "case-<unsafe>",
    caseName: "案例 </title><script>alert(1)</script>",
    runId: "run-<img src=x onerror=alert(1)>",
    revision: 2,
    sequence: 3,
    algorithm: "测试 <b>算法</b>",
    algorithmVersion: "v1",
    executionSource: "frontend",
    inputSource: "upload",
    parameters: { threshold: 0.5, text: "\"><script>alert(2)</script>" },
    metrics: { residual: 0.25, "<img>": "<script>alert(3)</script>" },
    steps: [{ title: "步骤 <一>", description: "保持 <事实>" }],
    status: "succeeded",
    groundTruth: { available: false, label: "真实上传没有真值" },
    startedAt: 100,
    finishedAt: 200,
    publishedAt: 200,
    message: "完成 <script>alert(4)</script>",
    output: {
      images: [{ title: "结果 <img>", caption: "说明 <script>alert(5)</script>", src: pixel }],
      charts: [{
        title: "曲线 <chart>",
        option: {
          xAxis: { data: ["A", "B"] },
          series: [{ name: "训练 <loss>", data: [1, 0.5] }],
        },
      }],
      steps: [],
      metrics: { residual: 0.25, "<img>": "<script>alert(3)</script>" },
      message: "完成 <script>alert(4)</script>",
    },
    ...patch,
  };
}

describe("experiment report", () => {
  it("无真值时完整保留事实，不虚构真值指标", async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    const report = createExperimentReport(snapshot(), { generatedAt: "2026-01-01T00:00:00.000Z" });

    expect(report.narrative.source).toBe("offline");
    expect(report.narrative.text).toContain("不据此生成或推断 EPE、准确率、深度真值误差");
    expect(report.metrics).toEqual([
      { name: "residual", value: 0.25 },
      { name: "<img>", value: "<script>alert(3)</script>" },
    ]);
    expect(report.images[0].src).toBeUndefined();
    expect(serializeReportJson(report)).not.toContain(pixel);
    expect(renderReportHtml(report)).toContain("图像内容未嵌入");
    expect(await embedReportImages(report)).toBe(report);
    expect(fetchSpy).not.toHaveBeenCalled();
    vi.unstubAllGlobals();
  });

  it("HTML 转义案例、文件名、参数、指标、步骤和用户结论文本", () => {
    const report = createExperimentReport(snapshot(), {
      notes: "我的结论 </p><script>alert(6)</script>",
      generatedAt: "2026-01-01T00:00:00.000Z",
    });
    report.narrative = { text: "润色 <script>alert(7)</script>", source: "llm", model: "model<script>" };
    const html = renderReportHtml(report);

    for (const raw of [
      "<script>alert(1)</script>",
      "<script>alert(2)</script>",
      "<script>alert(3)</script>",
      "<script>alert(4)</script>",
      "<script>alert(5)</script>",
      "<script>alert(6)</script>",
      "<script>alert(7)</script>",
      "<img src=x onerror=alert(1)>",
      "<b>算法</b>",
    ]) {
      expect(html).not.toContain(raw);
    }
    expect(html).toContain("&lt;script&gt;alert(6)&lt;/script&gt;");
    expect(html).toContain("在线大模型润色");
    expect(html).toContain("model&lt;script&gt;");
    expect(escapeHtml("<&\"'>")).toBe("&lt;&amp;&quot;&#39;&gt;");
  });

  it("用户显式选择后才嵌入栅格图像，HTML 无外部资源依赖", () => {
    const report = createExperimentReport(snapshot(), { includeImages: true });
    const html = renderReportHtml(report);

    expect(report.imagePolicy).toBe("embedded");
    expect(report.images[0].src).toBe(pixel);
    expect(html).toContain(`src="${pixel}"`);
    expect(html).not.toMatch(/<(?:script|img)[^>]+src=["']https?:/i);
    expect(serializeReportJson(report)).toContain(pixel);
  });

  it("结构化 JSON 包含版本、步骤、图表数据与用户文本", () => {
    const report = createExperimentReport(snapshot(), { notes: "可复现结论" });
    const parsed = JSON.parse(serializeReportJson(report)) as ReturnType<typeof createExperimentReport>;

    expect(parsed.schemaVersion).toBe(REPORT_SCHEMA_VERSION);
    expect(parsed.steps[0]).toMatchObject({ title: "步骤 <一>", description: "保持 <事实>" });
    expect(parsed.charts[0].tables[0]).toMatchObject({
      columns: ["类别", "训练 <loss>"],
      rows: [["A", 1], ["B", 0.5]],
    });
    expect(parsed.notes).toBe("可复现结论");
    expect(parsed.groundTruth.available).toBe(false);
  });

  it("文件名移除路径和注入字符并保留可用回退名", () => {
    expect(safeFileStem("../../<>:\"\\|?* 实验 ")).not.toMatch(/[<>:"/\\|?*]/);
    expect(safeFileStem(" ... ")).toBe("experiment-report");
    const report = createExperimentReport(snapshot());
    expect(reportFilename(report, "html")).toMatch(/\.html$/);
    expect(reportFilename(report, "json")).not.toContain("/");
  });

  it("检测类结果在报告首页附二次统计，无框时保持为空", () => {
    const base = snapshot();
    const withBoxes = createExperimentReport(snapshot({
      output: {
        ...base.output!,
        overlay: {
          boxes: [
            { box: [0, 0, 40, 40], label: "小框", score: 0.8 },
            { box: [10, 10, 200, 200], label: "大框", score: 0.6 },
          ],
        },
      },
    }));
    expect(withBoxes.detection?.total).toBe(2);
    expect(withBoxes.detection?.groups).toHaveLength(2);
    const html = renderReportHtml(withBoxes);
    expect(html).toContain("检测结果二次统计");
    expect(html).toContain("小目标");
    expect(createExperimentReport(snapshot()).detection).toBeNull();
  });
});
