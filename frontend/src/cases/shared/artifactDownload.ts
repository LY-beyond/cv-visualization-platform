/**
 * 结果级多产物下载（借鉴 computer-vision-streamlit / face-recognition-hub 的
 * 「多入口 + 多产物下载」交互骨架概念；两个仓库均无许可授权，仅吸收思路）：
 * 图像 PNG、指标 CSV、结构化 JSON 三类产物都从同一次 CaseOutput 派生，
 * 全部在浏览器本地生成，不经过任何服务器。
 */

function safeStem(value: string): string {
  const cleaned = value
    .normalize("NFKC")
    .replace(/[<>:"/\\|?*]/g, "-")
    .replace(/\s+/g, "-")
    .replace(/^[.\s-]+|[.\s-]+$/g, "")
    .slice(0, 60)
    .replace(/[.\s-]+$/g, "");
  return cleaned || "case-artifact";
}

/** 触发浏览器下载；仅本地 Blob，不做任何网络请求。 */
export function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadText(filename: string, content: string, mime: string): void {
  downloadBlob(filename, new Blob([content], { type: mime }));
}

/** 指标 → CSV 文本：两列 key,value；复合值 JSON 序列化，含逗号/引号时按 CSV 转义。 */
export function metricsToCsv(metrics: Record<string, unknown>): string {
  const cell = (value: unknown): string => {
    const text = typeof value === "object" && value !== null
      ? JSON.stringify(value)
      : String(value ?? "");
    return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  const rows = ["key,value"];
  for (const [key, value] of Object.entries(metrics)) {
    rows.push(`${cell(key)},${cell(value)}`);
  }
  return `${rows.join("\r\n")}\r\n`;
}

/** 结构化 JSON 产物：CaseOutput + 参数与元信息，键序稳定、缩进 2 空格。 */
export function buildOutputJson(payload: {
  caseId: string;
  caseName?: string;
  params?: Record<string, unknown>;
  output: unknown;
  exportedAt?: string;
}): string {
  const ordered = {
    schemaVersion: "cvp.case-artifact.v1",
    case: { id: payload.caseId, name: payload.caseName ?? "" },
    exportedAt: payload.exportedAt ?? new Date().toISOString(),
    source: "local-browser",
    parameters: payload.params ?? {},
    output: payload.output ?? null,
  };
  return `${JSON.stringify(ordered, null, 2)}\n`;
}

/** 下载单张结果图像：data: / blob: / 同源 http(s) 均先转为 Blob 再保存。 */
export async function downloadImage(src: string, filename: string): Promise<void> {
  const url = new URL(src, window.location.href);
  if (!["data:", "blob:", "http:", "https:"].includes(url.protocol)) {
    throw new Error("不支持的图像来源");
  }
  const response = await fetch(url.href);
  if (!response.ok) throw new Error(`图像获取失败（HTTP ${response.status}）`);
  const type = response.headers.get("content-type") ?? "image/png";
  downloadBlob(filename, new Blob([await response.blob()], { type }));
}

export function artifactStem(caseId: string, caseName?: string, runHint?: string): string {
  const name = caseName?.trim();
  const hint = runHint?.trim();
  return safeStem([name || caseId, hint].filter(Boolean).join("-"));
}
