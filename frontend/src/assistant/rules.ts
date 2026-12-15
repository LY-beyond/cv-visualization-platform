/**
 * 离线规则引擎：基于当前案例参数、指标与步骤给出解释、参数分析、结果诊断与讲解稿。
 * 所有结论都附带依据，不依赖外部服务；在线大模型仅作为可选增强。
 */

import { getGuidance } from "../cases/guidance";
import type { DataDigest } from "./dataDigest";
import type { AssistantContext } from "./context";

export type DiagnosisLevel = "info" | "warn" | "error";

/**
 * 结构化诊断契约（借鉴 visual-systems-copilot 的「契约 → 多视图渲染」与
 * 「Why? 证据解释」交互，由本地规则生成，不依赖任何模型）：
 * 同一份 Diagnosis 可渲染为列表、摘要计数与可复制文本三种视图。
 */
export interface Diagnosis {
  level: DiagnosisLevel;
  title: string;
  detail: string;
  /** 依据：本结论引用的参数 / 指标事实（可复算，非模型自述）。 */
  evidence?: string[];
  /** 建议的下一步动作（可选）。 */
  suggestion?: string;
}

/** 诊断的多视图渲染契约：摘要计数 + 带依据的条目列表。 */
export interface DiagnosisReport {
  /** 来源恒为本地规则，渲染方必须显式标注，不得伪装成模型输出。 */
  source: "local-rules";
  summary: { level: DiagnosisLevel; count: number }[];
  items: {
    level: DiagnosisLevel;
    title: string;
    detail: string;
    evidence: string[];
    suggestion: string | null;
  }[];
}

export type AssistantAction = "explain" | "analyze" | "diagnose" | "script";

function toNumber(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    const parsed = Number.parseFloat(value.replace(/[^\d.+-]/g, ""));
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function paramNumber(ctx: AssistantContext, name: string): number | null {
  return toNumber(ctx.params[name]);
}

function metricNumber(ctx: AssistantContext, key: string): number | null {
  return toNumber(ctx.metrics[key]);
}

function findMetric(ctx: AssistantContext, suffix: string): [string, number] | null {
  for (const [key, value] of Object.entries(ctx.metrics)) {
    if (key.endsWith(suffix)) {
      const parsed = toNumber(value);
      if (parsed !== null) return [key, parsed];
    }
  }
  return null;
}

/** 通用诊断：结果是否为空、步骤是否完整、指标是否缺失。 */
function genericRules(ctx: AssistantContext): Diagnosis[] {
  const items: Diagnosis[] = [];
  const { images, charts } = ctx.resultSummary;

  if (images === 0 && charts === 0) {
    items.push({
      level: "error",
      title: "当前没有可视化结果",
      detail: "案例尚未返回图片或图表。请确认后端案例已实现，并检查输入图片与参数范围后重新计算。",
      evidence: ["images=0", "charts=0"],
      suggestion: "检查后端案例实现与输入参数后重新计算。",
    });
  }
  if (ctx.steps.length === 0) {
    items.push({
      level: "warn",
      title: "缺少步骤信息",
      detail: "该案例未返回中间步骤，无法回放计算过程；可先观察输入与最终输出。",
      evidence: ["steps=0"],
    });
  } else if (ctx.steps.length === 1) {
    items.push({
      level: "info",
      title: "步骤较少",
      detail: "只返回了 1 个步骤，说明流程被合并或提前结束；可检查参数是否使算法一次性完成。",
      evidence: ["steps=1"],
    });
  }
  if (Object.keys(ctx.metrics).length === 0) {
    items.push({
      level: "info",
      title: "没有量化指标",
      detail: "该案例以视觉结果为主，建议结合步骤说明定性判断。",
      evidence: ["metrics=0"],
    });
  }
  return items;
}

/** 案例专属规则：结论必须引用具体参数或指标。 */
function caseRules(ctx: AssistantContext): Diagnosis[] {
  const items: Diagnosis[] = [];
  const id = ctx.caseId ?? "";

  if (id === "detect_overlay") {
    const conf = paramNumber(ctx, "conf");
    const iou = paramNumber(ctx, "iou");
    const kept = metricNumber(ctx, "最终保留");
    const suppressed = metricNumber(ctx, "被 NMS 抑制");
    const filtered = metricNumber(ctx, "置信度过滤后");

    if (conf !== null && conf < 0.3) {
      items.push({
        level: "warn",
        title: "置信度阈值偏低",
        detail: `当前 conf=${conf.toFixed(2)}，低分候选框会被保留，容易出现背景误检；建议提升到 0.5 左右再对比。`,
        evidence: [`conf=${conf.toFixed(2)}`],
        suggestion: "把 conf 提升到 0.5 附近，对比背景误检数量变化。",
      });
    }
    if (conf !== null && conf > 0.85) {
      items.push({
        level: "warn",
        title: "置信度阈值偏高",
        detail: `当前 conf=${conf.toFixed(2)}，部分真实目标（如得分 0.84 的三角形）会被过滤掉，注意漏检。`,
        evidence: [`conf=${conf.toFixed(2)}`],
        suggestion: "降低 conf，或核对被过滤目标的实际得分。",
      });
    }
    if (iou !== null && iou > 0.65) {
      items.push({
        level: "warn",
        title: "NMS 抑制不足",
        detail: `当前 IoU 阈值 ${iou.toFixed(2)} 偏大，同类重叠框难以被抑制，结果中可能残留重复框。`,
        evidence: [`iou=${iou.toFixed(2)}`],
        suggestion: "调低 IoU 阈值，观察重复框是否被抑制。",
      });
    }
    if (iou !== null && iou < 0.25) {
      items.push({
        level: "info",
        title: "NMS 抑制较强",
        detail: `当前 IoU 阈值 ${iou.toFixed(2)} 偏小，相邻目标可能被误删，建议观察密集区域。`,
        evidence: [`iou=${iou.toFixed(2)}`],
      });
    }
    if (kept !== null && kept === 1 && filtered !== null && filtered > 2) {
      items.push({
        level: "info",
        title: "最终只保留 1 个框",
        detail: `过滤后仍有 ${filtered} 个候选框，但 NMS 只保留 1 个，说明多数候选框高度重叠。`,
        evidence: [`最终保留=${kept}`, `置信度过滤后=${filtered}`],
      });
    }
    if (suppressed !== null && suppressed > 0) {
      items.push({
        level: "info",
        title: "存在被抑制的重复框",
        detail: `本次共抑制 ${suppressed} 个重复框，可与灰色细框对照，理解 NMS 的作用。`,
        evidence: [`被 NMS 抑制=${suppressed}`],
      });
    }
  }

  if (id === "kmeans_seg") {
    const k = paramNumber(ctx, "k");
    const maxIter = paramNumber(ctx, "max_iter");
    const used = metricNumber(ctx, "实际迭代");
    const foreground = metricNumber(ctx, "前景像素占比");

    if (k !== null && k >= 10) {
      items.push({
        level: "warn",
        title: "簇数偏大导致碎片化",
        detail: `当前 K=${k}，颜色相近的区域会被拆成多个簇，分割结果容易碎片化；建议先取 2~6 观察主体结构。`,
        evidence: [`k=${k}`],
        suggestion: "先把 K 降到 2~6，观察主体结构是否完整。",
      });
    }
    if (maxIter !== null && maxIter < 5) {
      items.push({
        level: "warn",
        title: "迭代轮数不足",
        detail: `当前最大迭代 ${maxIter} 轮，聚类可能尚未收敛；可提高轮数并观察 SSE 曲线是否走平。`,
        evidence: [`max_iter=${maxIter}`],
        suggestion: "增大 max_iter 并观察 SSE 曲线是否走平。",
      });
    }
    if (used !== null && maxIter !== null && used < maxIter) {
      items.push({
        level: "info",
        title: "提前收敛",
        detail: `第 ${used} 轮簇心位移已小于 0.5，聚类提前结束，说明当前 K 下结构较稳定。`,
        evidence: [`实际迭代=${used}`, `max_iter=${maxIter}`],
      });
    }
    if (foreground !== null && foreground < 5) {
      items.push({
        level: "info",
        title: "前景占比偏低",
        detail: `前景像素仅占 ${foreground.toFixed(1)}%，可能是背景颜色被选为前景簇，可换个输入图或调整 K。`,
        evidence: [`前景像素占比=${foreground.toFixed(1)}%`],
      });
    }
  }

  if (id === "canny_steps") {
    const low = paramNumber(ctx, "low");
    const high = paramNumber(ctx, "high");
    const sigma = paramNumber(ctx, "sigma");
    const ratio = metricNumber(ctx, "边缘占比");

    if (low !== null && high !== null) {
      if (low >= high) {
        items.push({
          level: "error",
          title: "双阈值顺序异常",
          detail: `低阈值 ${low} 不小于高阈值 ${high}，后端已自动交换，建议手动设置低阈值小于高阈值。`,
          evidence: [`low=${low}`, `high=${high}`],
          suggestion: "手动设置 low < high 后重新计算。",
        });
      } else if (high / Math.max(low, 1) > 4) {
        items.push({
          level: "warn",
          title: "双阈值比例过大",
          detail: `高/低阈值为 ${high}/${low}，弱边缘连接条件苛刻，边缘容易断裂。`,
          evidence: [`low=${low}`, `high=${high}`, `高低比=${(high / Math.max(low, 1)).toFixed(1)}`],
        });
      } else if (high / Math.max(low, 1) < 2) {
        items.push({
          level: "warn",
          title: "双阈值过于接近",
          detail: `高/低阈值为 ${high}/${low}，弱边缘几乎全部保留，纹理噪声会增多。`,
          evidence: [`low=${low}`, `high=${high}`, `高低比=${(high / Math.max(low, 1)).toFixed(1)}`],
        });
      }
    }
    if (sigma !== null && sigma >= 3) {
      items.push({
        level: "warn",
        title: "高斯平滑过强",
        detail: `当前 σ=${sigma.toFixed(1)}，细节会被明显抹平；可降到 1.0~1.5 对比。`,
        evidence: [`sigma=${sigma.toFixed(1)}`],
        suggestion: "把 σ 降到 1.0~1.5 对比细节保留情况。",
      });
    }
    if (ratio !== null) {
      if (ratio > 15) {
        items.push({
          level: "warn",
          title: "边缘像素过多",
          detail: `边缘占比 ${ratio.toFixed(2)}%，很可能把纹理噪声也判为边缘。`,
          evidence: [`边缘占比=${ratio.toFixed(2)}%`],
        });
      } else if (ratio < 0.5) {
        items.push({
          level: "info",
          title: "边缘像素很少",
          detail: `边缘占比仅 ${ratio.toFixed(2)}%，可适当降低低阈值补充弱边缘。`,
          evidence: [`边缘占比=${ratio.toFixed(2)}%`],
        });
      }
    }
  }

  if (id === "threshold_compare") {
    const threshold = paramNumber(ctx, "threshold");
    const otsu = metricNumber(ctx, "Otsu 阈值");
    if (threshold !== null && otsu !== null) {
      const gap = Math.abs(threshold - otsu);
      items.push({
        level: "info",
        title: "固定阈值与 Otsu 对比",
        detail: `固定阈值 ${threshold}，Otsu 自动阈值 ${otsu}，相差 ${gap.toFixed(0)} 个灰度级；差距越大，两种结果差异越明显。`,
        evidence: [`threshold=${threshold}`, `Otsu 阈值=${otsu}`, `差值=${gap.toFixed(0)}`],
      });
    }
    if (threshold !== null && (threshold < 30 || threshold > 225)) {
      items.push({
        level: "warn",
        title: "固定阈值位于灰度极值附近",
        detail: `当前 T=${threshold}，前景占比会接近 0% 或 100%，不利于观察结构。`,
        evidence: [`threshold=${threshold}`],
      });
    }
  }

  if (id === "model_compare") {
    const best = findMetric(ctx, "最佳准确率");
    const count = metricNumber(ctx, "对比模型数");
    if (best && best[1] < 70) {
      items.push({
        level: "warn",
        title: "最佳模型准确率偏低",
        detail: `当前最佳准确率 ${best[1].toFixed(1)}%，可检查训练轮数、数据集划分与特征表示。`,
        evidence: [`${best[0]}=${best[1].toFixed(1)}`],
        suggestion: "检查训练轮数、数据集划分与特征表示后重新训练。",
      });
    }
    if (best && best[1] >= 90) {
      items.push({
        level: "info",
        title: "模型表现良好",
        detail: `最佳准确率 ${best[1].toFixed(1)}%，可进一步比较参数量与推理开销，而不是只看精度。`,
        evidence: [`${best[0]}=${best[1].toFixed(1)}`],
      });
    }
    if (count !== null && count < 2) {
      items.push({
        level: "info",
        title: "对比模型不足",
        detail: "当前只有 1 个模型的结果，建议在分类章训练 LeNet-5 或 SVM 后再对比。",
        evidence: [`对比模型数=${count}`],
        suggestion: "在分类章训练 LeNet-5 或 SVM 后再回到本案例对比。",
      });
    }
  }

  if (id === "confusion_gallery") {
    const weakest = ctx.metrics["召回最低类别"];
    if (typeof weakest === "string" && weakest !== "-") {
      items.push({
        level: "warn",
        title: "存在召回最低类别",
        detail: `召回最低的是 ${weakest}，结合错误样例查看是否被相邻类别系统性混淆。`,
        evidence: [`召回最低类别=${weakest}`],
      });
    }
  }

  if (id === "feature_embedding") {
    const method = String(ctx.params["method"] ?? "tsne");
    const source = String(ctx.metrics["数据来源"] ?? "");
    if (method === "pca") {
      items.push({
        level: "info",
        title: "PCA 只做线性投影",
        detail: "PCA 保留方差最大方向，类别重叠较常见；切换到 t-SNE 更易观察局部簇结构。",
        evidence: [`method=${method}`],
      });
    }
    if (source === "示例分布") {
      items.push({
        level: "info",
        title: "当前为示例分布",
        detail: "本地没有可用样本特征，展示的是合成分布；训练后会自动切换为真实特征。",
        evidence: [`数据来源=${source}`],
      });
    }
  }

  if (id === "ransac_filter") {
    const threshold = paramNumber(ctx, "threshold");
    if (threshold !== null && threshold < 2) {
      items.push({
        level: "warn",
        title: "误差阈值过小",
        detail: `当前阈值 ${threshold.toFixed(1)}，内点数量可能不足，单应矩阵估计不稳定。`,
        evidence: [`threshold=${threshold.toFixed(1)}`],
      });
    }
    if (threshold !== null && threshold > 12) {
      items.push({
        level: "warn",
        title: "误差阈值过大",
        detail: `当前阈值 ${threshold.toFixed(1)}，误匹配可能被当作内点，拼接会出现错位。`,
        evidence: [`threshold=${threshold.toFixed(1)}`],
      });
    }
  }

  if (id === "feature_matching") {
    const maxMatches = paramNumber(ctx, "max_matches");
    if (maxMatches !== null && maxMatches > 120) {
      items.push({
        level: "info",
        title: "匹配数量较多",
        detail: `当前上限 ${maxMatches}，连线过密会掩盖误匹配；建议先看 30~50 条再逐步增加。`,
        evidence: [`max_matches=${maxMatches}`],
        suggestion: "先把上限调到 30~50，观察明显误匹配后再逐步增加。",
      });
    }
  }

  if (id === "nms_steps") {
    const iou = paramNumber(ctx, "iou_threshold");
    if (iou !== null && iou > 0.7) {
      items.push({
        level: "warn",
        title: "NMS 阈值偏大",
        detail: `当前 IoU 阈值 ${iou.toFixed(2)}，重叠框不易被抑制，最终保留框会偏多。`,
        evidence: [`iou_threshold=${iou.toFixed(2)}`],
      });
    }
    if (iou !== null && iou < 0.2) {
      items.push({
        level: "info",
        title: "NMS 阈值偏小",
        detail: `当前 IoU 阈值 ${iou.toFixed(2)}，相邻目标可能被误抑制。`,
        evidence: [`iou_threshold=${iou.toFixed(2)}`],
      });
    }
  }

  if (id === "iou_calc") {
    const x1 = paramNumber(ctx, "x1");
    const y1 = paramNumber(ctx, "y1");
    const w1 = paramNumber(ctx, "w1");
    const h1 = paramNumber(ctx, "h1");
    const x2 = paramNumber(ctx, "x2");
    const y2 = paramNumber(ctx, "y2");
    const w2 = paramNumber(ctx, "w2");
    const h2 = paramNumber(ctx, "h2");
    if ([x1, y1, w1, h1, x2, y2, w2, h2].every((value) => value !== null)) {
      const interW = Math.max(0, Math.min(x1! + w1!, x2! + w2!) - Math.max(x1!, x2!));
      const interH = Math.max(0, Math.min(y1! + h1!, y2! + h2!) - Math.max(y1!, y2!));
      const intersection = interW * interH;
      const union = w1! * h1! + w2! * h2! - intersection;
      const iou = union > 0 ? intersection / union : 0;
      items.push({
        level: iou >= 0.5 ? "warn" : "info",
        title: `当前两框 IoU ≈ ${iou.toFixed(3)}`,
        detail:
          iou >= 0.5
            ? "重叠程度较高，若属于同类目标，NMS 通常会抑制其中一个。"
            : "重叠程度较低，两个框可以同时保留。",
        evidence: [
          `框1=(${x1},${y1},${w1}×${h1})`,
          `框2=(${x2},${y2},${w2}×${h2})`,
          `交集=${intersection.toFixed(0)} 并集=${union.toFixed(0)}`,
        ],
      });
    }
  }

  return items;
}

/** 综合诊断：通用规则在前，专属规则在后。 */
export function diagnose(ctx: AssistantContext): Diagnosis[] {
  return [...genericRules(ctx), ...caseRules(ctx)];
}

/**
 * 诊断的结构化报告视图：同一份契约渲染为「摘要计数 + 带依据条目」。
 * 摘要按 error → warn → info 排序并省略零计数；依据与建议由本地规则给出，
 * 全部数值可在参数与指标中复算，不引入模型自述的置信度。
 */
export function diagnoseReport(ctx: AssistantContext): DiagnosisReport {
  const items = diagnose(ctx).map((item) => ({
    level: item.level,
    title: item.title,
    detail: item.detail,
    evidence: item.evidence ?? [],
    suggestion: item.suggestion ?? null,
  }));
  const summary = (["error", "warn", "info"] as DiagnosisLevel[])
    .map((level) => ({ level, count: items.filter((item) => item.level === level).length }))
    .filter((entry) => entry.count > 0);
  return { source: "local-rules", summary, items };
}

function formatParams(ctx: AssistantContext): string {
  const entries = Object.entries(ctx.params);
  if (entries.length === 0) return "该案例没有可调参数。";
  return entries.map(([key, value]) => `- ${key} = ${String(value)}`).join("\n");
}

function formatMetrics(ctx: AssistantContext): string {
  const entries = Object.entries(ctx.metrics);
  if (entries.length === 0) return "（无量化指标）";
  return entries.map(([key, value]) => `- ${key}：${String(value)}`).join("\n");
}

function formatSteps(ctx: AssistantContext): string {
  if (ctx.steps.length === 0) return "（无步骤信息）";
  return ctx.steps
    .map((step, index) => `${index + 1}. ${step.title ?? "步骤"}：${step.description ?? ""}`)
    .join("\n");
}

export function explainCase(ctx: AssistantContext): string {
  const guidance = getGuidance(ctx.caseId ?? "");
  const lines = [
    `【算法原理】${guidance.principle}`,
    guidance.formula ? `\n【核心公式】${guidance.formula}` : "",
    `\n【本案例】${ctx.caseName ?? ctx.caseId ?? "未选择案例"}（${ctx.chapterTitle}）`,
    ctx.steps.length > 0 ? `\n【执行流程】\n${formatSteps(ctx)}` : "",
  ];
  return lines.filter(Boolean).join("\n");
}

export function analyzeParams(ctx: AssistantContext): string {
  const guidance = getGuidance(ctx.caseId ?? "");
  const lines = [
    `【当前参数】\n${formatParams(ctx)}`,
    `\n【建议尝试】\n${guidance.hints.map((hint) => `- ${hint}`).join("\n")}`,
  ];
  if (guidance.pitfalls && guidance.pitfalls.length > 0) {
    lines.push(`\n【常见误区】\n${guidance.pitfalls.map((item) => `- ${item}`).join("\n")}`);
  }
  lines.push(`\n【当前指标】\n${formatMetrics(ctx)}`);
  return lines.join("\n");
}

export function diagnoseText(ctx: AssistantContext): string {
  const items = diagnose(ctx);
  const label: Record<DiagnosisLevel, string> = { info: "提示", warn: "注意", error: "问题" };
  const body = items
    .map((item) => `- [${label[item.level]}] ${item.title}：${item.detail}`)
    .join("\n");
  return `【结果诊断】\n${body}`;
}

export function generateScript(ctx: AssistantContext): string {
  const guidance = getGuidance(ctx.caseId ?? "");
  const items = diagnose(ctx).filter((item) => item.level !== "info");
  return [
    `【讲解稿】${ctx.caseName ?? ctx.caseId ?? "案例"}`,
    `\n各位好，本案例属于「${ctx.chapterTitle}」，主题是${ctx.caseName ?? "算法演示"}。`,
    `\n它的核心思想是：${guidance.principle}`,
    guidance.formula ? `\n对应的核心公式为：${guidance.formula}。` : "",
    `\n本次使用的参数是：${Object.entries(ctx.params)
      .map(([key, value]) => `${key}=${String(value)}`)
      .join("，") || "无"}。`,
    `\n运行后得到的关键指标为：\n${formatMetrics(ctx)}`,
    ctx.steps.length > 0 ? `\n算法过程分为 ${ctx.steps.length} 步：${ctx.steps.map((s) => s.title ?? "步骤").join(" → ")}。` : "",
    items.length > 0
      ? `\n需要特别说明的是：${items.map((item) => item.detail).join(" ")}`
      : "\n当前参数下结果整体稳定，可以继续调整参数观察变化。",
    "\n以上就是本案例的演示，谢谢。",
  ]
    .filter(Boolean)
    .join("\n");
}

/** 简单关键词路由，让自由提问也能得到可用回答。 */
export function answerQuestion(question: string, ctx: AssistantContext, digest?: DataDigest): string {
  const text = question.trim();
  if (!text) return "请输入问题，或直接点击上方的快捷动作。";
  if (/讲解稿|讲稿|演示稿|串词/.test(text)) return generateScript(ctx);
  if (/怎么操作|如何操作|不知道怎么|步骤|指引|点哪里|怎么用/.test(text)) return operationGuide(ctx);
  if (/分析|统计|数据|图表|报告/.test(text)) return analyzeDataReport(ctx, digest);
  if (/调参|调到|设为|改成|阈值/.test(text) && !/参数.*含义|含义.*参数/.test(text)) return analyzeParams(ctx);
  if (/诊断|结果|为什么|原因|问题/.test(text)) return diagnoseText(ctx);
  return `${explainCase(ctx)}\n\n【针对你的问题】\n当前自由提问仅支持离线规则回答，可尝试“操作指导”“分析数据”“分析参数”或“诊断结果”。`;
}

/**
 * 操作指导：根据上下文（参数控件、结果规模、案例指引）生成编号操作步骤。
 * 只引用上下文中确实存在的能力，不虚构页面上没有的按钮。
 */
export function operationGuide(ctx: AssistantContext): string {
  const guidance = getGuidance(ctx.caseId ?? "");
  const controlEntries = Object.entries(ctx.controls ?? {});
  const { images, charts } = ctx.resultSummary;
  const lines: string[] = [
    `【操作指导】${ctx.caseName ?? ctx.caseId ?? "当前案例"}（${ctx.chapterTitle}）`,
    "",
    "当前页面具备的能力：",
  ];

  if (controlEntries.length > 0) {
    lines.push(
      `- 参数面板：${controlEntries.length} 个可调参数（${controlEntries
        .slice(0, 6)
        .map(([label, control]) => {
          const range = typeof control.minimum === "number" && typeof control.maximum === "number"
            ? `，范围 ${control.minimum}~${control.maximum}`
            : "";
          return `${label}=当前 ${String(control.value)}${range}`;
        })
        .join("；")}${controlEntries.length > 6 ? " 等" : ""}）`,
    );
  } else {
    lines.push("- 本案例没有可调参数面板，直接观察结果即可。");
  }
  lines.push(`- 结果区：指标 ${Object.keys(ctx.metrics).length} 项、图像 ${images} 张、图表 ${charts} 张${ctx.steps.length > 0 ? `、步骤回放 ${ctx.steps.length} 步` : ""}。`);
  lines.push("- 产物下载：结果图像 PNG、指标 CSV、结构化 JSON，以及右上角「实验报告」对话框（HTML/JSON/打印）。");
  lines.push("- 学习助手：可以让我代你改参数、扫参、导出文件或跳转案例。");

  if (guidance.hints.length > 0) {
    lines.push("", "结合案例指引的尝试路径：");
    guidance.hints.slice(0, 4).forEach((hint, index) => lines.push(`${index + 1}. ${hint}`));
  }

  lines.push(
    "",
    "推荐操作顺序：",
    "1. 按上面的参数建议在面板中调整一两个关键参数；",
    ctx.steps.length > 0 ? "2. 观察结果区指标卡与图像变化，用步骤回放逐步查看中间过程；" : "2. 观察结果区指标卡与图像变化；",
    "3. 把疑惑直接输入对话框问我，例如「把阈值调到 80 再对比」「分析当前图表数据」。",
  );
  return lines.join("\n");
}

/**
 * 数据分析报告（离线）：基于 dataDigest（图表数据表 + 指标）做极值/均值/规模统计。
 * 所有数字均来自上下文，可复算；没有数据时如实说明。
 */
export function analyzeDataReport(ctx: AssistantContext, digest?: DataDigest): string {
  const lines: string[] = [`【数据分析报告】${ctx.caseName ?? ctx.caseId ?? "当前案例"}`];
  const statements = digest?.statements ?? [];

  if (statements.length === 0) {
    return `${lines.join("\n")}\n\n当前还没有可分析的数据：请先运行案例，产生指标、图像或图表后再点「分析数据」。`;
  }

  lines.push("", "一、指标概览");
  digest!.metrics.forEach((line) => lines.push(`- ${line}`));

  if (digest!.chart_tables.length > 0) {
    lines.push("", "二、图表数据统计");
    for (const table of digest!.chart_tables) {
      lines.push(`- 表「${table.title}」：${table.rows.length} 行 × ${table.columns.length} 列（列：${table.columns.join("、")}）`);
      for (const stat of table.stats) {
        if (stat.min === undefined || stat.max === undefined || stat.mean === undefined) continue;
        lines.push(
          `  · 数值列「${stat.column}」：min=${fmt(stat.min)}，max=${fmt(stat.max)}，mean=${fmt(stat.mean)}`,
        );
      }
    }
  }

  const numericStatements = statements.filter((line) => /min=/.test(line));
  lines.push("", "三、客观结论");
  if (numericStatements.length > 0) {
    lines.push("- 以上统计全部来自当前运行结果的数据表，可在指标卡与图表中逐一对应核对。");
  } else {
    lines.push("- 本次结果以分类/文本型指标为主，缺少可统计的数值序列，建议结合图像定性判断。");
  }
  if (digest!.images.length > 0) {
    lines.push(`- 本次共输出 ${digest!.images.length} 张结果图像（${digest!.images.map((image) => image.title).join("、")}），可对照图表数据交叉验证。`);
  }
  lines.push("", "四、建议");
  lines.push("- 想要趋势结论，可让我扫参（例如「把阈值从 30 扫到 120」）后再次运行并重新分析。");
  lines.push("- 需要写入实验报告时，点「实验报告」可导出包含同样数据表的 HTML/JSON。");
  return lines.join("\n");
}

function fmt(value: number): string {
  if (Math.abs(value) >= 1000) return value.toFixed(0);
  return value.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}
