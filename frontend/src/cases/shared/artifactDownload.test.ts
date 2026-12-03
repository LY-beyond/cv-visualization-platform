import { describe, expect, it } from "vitest";

import { artifactStem, buildOutputJson, metricsToCsv } from "./artifactDownload";

describe("metricsToCsv", () => {
  it("输出 key,value 两列并以 CRLF 结尾", () => {
    const csv = metricsToCsv({ "有效跟踪率": 0.85, "算法": "LK" });
    const lines = csv.trim().split("\r\n");
    expect(lines[0]).toBe("key,value");
    expect(lines).toContain("有效跟踪率,0.85");
    expect(lines).toContain("算法,LK");
    expect(csv.endsWith("\r\n")).toBe(true);
  });

  it("含逗号、引号与换行的值按 CSV 规则转义", () => {
    const csv = metricsToCsv({ note: 'a,b"c', multi: "x\ny", obj: { k: 1 } });
    expect(csv).toContain('"a,b""c"');
    expect(csv).toContain('"x\ny"');
    expect(csv).toContain('obj,"{""k"":1}"');
  });

  it("空指标只返回表头", () => {
    expect(metricsToCsv({}).trim()).toBe("key,value");
  });
});

describe("buildOutputJson", () => {
  it("生成带 schema、来源与参数的结构化 JSON，键序稳定", () => {
    const json = buildOutputJson({
      caseId: "detect_overlay",
      caseName: "检测叠加",
      params: { conf: 0.5 },
      output: { metrics: { "最终保留": 3 } },
      exportedAt: "2026-01-01T00:00:00.000Z",
    });
    const parsed = JSON.parse(json) as Record<string, unknown>;
    expect(parsed.schemaVersion).toBe("cvp.case-artifact.v1");
    expect(parsed.source).toBe("local-browser");
    expect(parsed.exportedAt).toBe("2026-01-01T00:00:00.000Z");
    const obj = JSON.parse(json) as { case: { id: string; name: string }; parameters: Record<string, unknown>; output: unknown };
    expect(obj.case.id).toBe("detect_overlay");
    expect(obj.case.name).toBe("检测叠加");
    expect(obj.parameters.conf).toBe(0.5);
    expect(json.endsWith("\n")).toBe(true);
  });

  it("缺省 caseName 与 params 时仍有合法形状", () => {
    const parsed = JSON.parse(buildOutputJson({ caseId: "x", output: null })) as {
      case: { name: string };
      parameters: Record<string, unknown>;
      output: unknown;
    };
    expect(parsed.case.name).toBe("");
    expect(parsed.parameters).toEqual({});
    expect(parsed.output).toBeNull();
  });
});

describe("artifactStem", () => {
  it("清理文件名非法字符并截断", () => {
    expect(artifactStem("case", "检测/叠加:演示")).toBe("检测-叠加-演示");
    expect(artifactStem("case", "   ")).toBe("case");
    expect(artifactStem("case", `长${"x".repeat(120)}`)).toHaveLength(60);
  });

  it("拼接运行提示", () => {
    expect(artifactStem("case", "示例", "run-1")).toBe("示例-run-1");
  });
});
