import { useCallback, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";

import type { CaseOutput } from "../api/types";
import { useAssistantUiActions, type RegisteredAssistantAction } from "../assistant/actions";
import { diagnoseReport, type DiagnosisLevel } from "../assistant/rules";
import Formula from "../viz/Formula";
import StepPlayer, { type StepPlayerStep } from "../viz/StepPlayer";
import ThemedChart from "../viz/ThemedChart";
import DetectionStatsCard from "./DetectionStatsCard";
import {
  artifactStem,
  buildOutputJson,
  downloadImage,
  downloadText,
  metricsToCsv,
} from "./shared/artifactDownload";
import { detectionFromOverlay } from "./shared/detectionStats";

interface CaseImage {
  title?: string;
  src: string;
  caption?: string;
}

interface CaseChart {
  title?: string;
  option: EChartsOption;
  height?: number;
}

const LEVEL_STYLE: Record<DiagnosisLevel, string> = {
  info: "border-brand-200 bg-brand-50 text-brand-700 dark:border-brand-900/60 dark:bg-brand-900/20 dark:text-brand-300",
  warn: "border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-900/60 dark:bg-amber-900/20 dark:text-amber-300",
  error: "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-900/60 dark:bg-rose-900/20 dark:text-rose-300",
};

const LEVEL_TEXT: Record<DiagnosisLevel, string> = { info: "提示", warn: "注意", error: "问题" };

const SUMMARY_STYLE: Record<DiagnosisLevel, string> = {
  info: "bg-brand-50 text-brand-700 dark:bg-brand-900/30 dark:text-brand-300",
  warn: "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300",
  error: "bg-rose-50 text-rose-700 dark:bg-rose-900/30 dark:text-rose-300",
};

interface CaseResultProps {
  output: CaseOutput;
  caseId?: string;
  caseName?: string;
  params?: Record<string, unknown>;
}

/** 统一渲染 CaseOutput：指标、图像、图表、当前计算、结果诊断与步骤回放。 */
export default function CaseResult({ output, caseId = "", caseName, params = {} }: CaseResultProps) {
  const images = useMemo(() => (output.images ?? []) as unknown as CaseImage[], [output]);
  const charts = useMemo(() => (output.charts ?? []) as unknown as CaseChart[], [output]);
  const steps = useMemo(() => (output.steps ?? []) as unknown as StepPlayerStep[], [output]);
  const detection = useMemo(() => detectionFromOverlay(output.overlay), [output]);
  const metrics = Object.entries(output.metrics ?? {});
  const [currentStep, setCurrentStep] = useState<StepPlayerStep | null>(null);

  const onStepChange = useCallback((step: StepPlayerStep) => setCurrentStep(step), []);
  const activeStep = currentStep ?? steps[0];

  const diagnoses = useMemo(
    () =>
      diagnoseReport({
        chapterId: "",
        chapterTitle: "",
        caseId,
        caseName,
        params,
        metrics: output.metrics ?? {},
        steps,
        resultSummary: { images: images.length, charts: charts.length },
      }),
    // 同一份 output 只计算一次诊断
    [caseId, caseName, params, output, steps, images.length],
  );

  // —— 多产物下载：图像 PNG / 指标 CSV / 结构化 JSON / 诊断 JSON，全部本地生成 ——
  const [artifactNote, setArtifactNote] = useState<string | null>(null);
  const stem = artifactStem(caseId || "case", caseName);

  const exportMetricsCsv = useCallback(() => {
    downloadText(`${stem}-指标.csv`, metricsToCsv(output.metrics ?? {}), "text/csv;charset=utf-8");
    setArtifactNote(`已导出指标 CSV（${metrics.length} 项）`);
  }, [metrics.length, output, stem]);
  const exportOutputJson = useCallback(() => {
    downloadText(
      `${stem}-结果.json`,
      buildOutputJson({ caseId, caseName, params, output }),
      "application/json;charset=utf-8",
    );
    setArtifactNote("已导出结构化 JSON（参数 + 结果，本地生成）");
  }, [caseId, caseName, output, params, stem]);
  const exportDiagnosisJson = useCallback(() => {
    const payload = {
      schemaVersion: "cvp.diagnosis.v1",
      source: diagnoses.source,
      case: { id: caseId, name: caseName ?? "" },
      summary: diagnoses.summary,
      items: diagnoses.items,
    };
    downloadText(`${stem}-诊断.json`, `${JSON.stringify(payload, null, 2)}\n`, "application/json;charset=utf-8");
    setArtifactNote("已导出诊断 JSON（本地规则生成）");
  }, [caseId, caseName, diagnoses, stem]);
  const saveImage = useCallback(async (src: string, index: number, title?: string) => {
    try {
      const name = `${stem}-${title ? artifactStem(title) : `图${index + 1}`}.png`;
      await downloadImage(src, name);
      setArtifactNote(`已保存「${name}」`);
    } catch (error) {
      setArtifactNote(error instanceof Error ? error.message : "图像保存失败");
    }
  }, [stem]);

  // —— 把产物下载按钮注册为学习助手可代执行动作 ——
  const assistantActions = useMemo<RegisteredAssistantAction[]>(() => {
    const list: RegisteredAssistantAction[] = [
      { handle: "export_output_json", label: "导出结构化 JSON", kind: "export", run: exportOutputJson },
    ];
    if (metrics.length > 0) {
      list.push({ handle: "export_metrics_csv", label: "导出指标 CSV", kind: "export", run: exportMetricsCsv });
    }
    if (diagnoses.items.length > 0) {
      list.push({ handle: "export_diagnosis_json", label: "导出诊断 JSON", kind: "export", run: exportDiagnosisJson });
    }
    images.forEach((item, index) => {
      list.push({
        handle: `export_image_${index + 1}`,
        label: `下载图像「${item.title ?? `图${index + 1}`}」`,
        kind: "export",
        run: () => void saveImage(item.src, index, item.title),
      });
    });
    return list;
  }, [diagnoses, exportDiagnosisJson, exportMetricsCsv, exportOutputJson, images, metrics.length, saveImage]);
  useAssistantUiActions(assistantActions);

  return (
    <div className="space-y-5">
      {output.message && (
        <p className="rounded-xl bg-gradient-to-r from-brand-50 to-violet-50 px-3 py-2 text-sm text-brand-700 ring-1 ring-brand-100 dark:from-brand-900/25 dark:to-violet-900/20 dark:text-brand-200 dark:ring-brand-900/40">
          {output.message}
        </p>
      )}

      {metrics.length > 0 && (
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {metrics.map(([key, value]) => (
            <div
              key={key}
              className="group relative overflow-hidden rounded-xl border border-slate-200 bg-white px-3 py-2.5 transition-all duration-300 hover:-translate-y-0.5 hover:border-brand-300 hover:shadow-card-hover dark:border-slate-700 dark:bg-slate-900 dark:hover:border-brand-700"
            >
              <div className="absolute inset-x-0 top-0 h-0.5 bg-gradient-to-r from-brand-500 via-violet-500 to-accent-400 opacity-0 transition-opacity duration-300 group-hover:opacity-100" />
              <p className="truncate text-xs text-slate-400" title={key}>
                {key}
              </p>
              <p className="mt-0.5 break-words font-mono text-sm font-semibold text-slate-700 dark:text-slate-200">
                {typeof value === "object" ? JSON.stringify(value) : String(value)}
              </p>
            </div>
          ))}
        </div>
      )}

      {(images.length > 0 || metrics.length > 0 || diagnoses.items.length > 0) && (
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900">
          <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">产物下载</p>
          <span className="text-[10px] text-slate-400">同一结果派生多种产物 · 全部在浏览器本地生成</span>
          <div className="flex flex-wrap gap-1.5">
            {metrics.length > 0 && (
              <button
                type="button"
                onClick={exportMetricsCsv}
                className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-600 transition-colors hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300"
              >
                指标 CSV
              </button>
            )}
            <button
              type="button"
              onClick={exportOutputJson}
              className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-600 transition-colors hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300"
            >
              结构化 JSON
            </button>
            {diagnoses.items.length > 0 && (
              <button
                type="button"
                onClick={exportDiagnosisJson}
                className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-600 transition-colors hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300"
              >
                诊断 JSON
              </button>
            )}
          </div>
          {artifactNote && (
            <p aria-live="polite" className="w-full text-[10px] text-slate-400">
              {artifactNote}
            </p>
          )}
        </div>
      )}

      {detection && <DetectionStatsCard summary={detection} />}

      {images.length > 0 && (
        <div className="grid gap-4 md:grid-cols-2">
          {images.map((item, index) => (
            <figure
              key={`${item.title ?? "image"}-${index}`}
              className="group overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm transition-all duration-300 hover:border-brand-300 hover:shadow-card-hover dark:border-slate-700 dark:bg-slate-900 dark:hover:border-brand-700"
            >
              <div className="overflow-hidden bg-gradient-to-br from-slate-50 to-slate-100 dark:from-slate-800 dark:to-slate-900">
                <img
                  src={item.src}
                  alt={item.title ?? "案例结果"}
                  className="w-full object-contain transition-transform duration-500 group-hover:scale-[1.02]"
                />
              </div>
              {(item.title || item.caption) && (
                <figcaption className="border-t border-slate-100 px-3 py-2 dark:border-slate-800">
                  {item.title && (
                    <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">{item.title}</p>
                  )}
                  {item.caption && <p className="mt-0.5 text-xs text-slate-400">{item.caption}</p>}
                </figcaption>
              )}
              <div className="flex justify-end border-t border-slate-100 px-3 py-1.5 dark:border-slate-800">
                <button
                  type="button"
                  onClick={() => void saveImage(item.src, index, item.title)}
                  className="rounded-lg border border-slate-200 px-2 py-1 text-[10px] text-slate-500 transition-colors hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300"
                >
                  下载 PNG
                </button>
              </div>
            </figure>
          ))}
        </div>
      )}

      {charts.length > 0 && (
        <div className="grid gap-4">
          {charts.map((item, index) => (
            <div
              key={`${item.title ?? "chart"}-${index}`}
              className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-700 dark:bg-slate-900"
            >
              {item.title && (
                <div className="flex items-center gap-2 border-b border-slate-100 bg-gradient-to-r from-slate-50 to-brand-50/50 px-4 py-2 dark:border-slate-800 dark:from-slate-800/60 dark:to-brand-900/10">
                  <span className="h-1.5 w-1.5 rounded-full bg-gradient-to-br from-brand-500 to-violet-500" />
                  <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">{item.title}</p>
                </div>
              )}
              <div className="p-3">
                <ThemedChart option={item.option} height={item.height ?? 260} />
              </div>
            </div>
          ))}
        </div>
      )}

      {activeStep && (activeStep.formula || activeStep.description) && (
        <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-gradient-to-br from-white to-brand-50/40 px-4 py-3 dark:border-slate-700 dark:from-slate-900 dark:to-brand-900/10">
          <p className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            <span className="h-1.5 w-1.5 rounded-full bg-gradient-to-br from-brand-500 to-violet-500" />
            当前计算
          </p>
          <p className="mt-1 text-sm font-semibold text-slate-700 dark:text-slate-200">
            {activeStep.title ?? "步骤"}
          </p>
          {(activeStep.latex || activeStep.formula) && (
            <Formula
              latex={activeStep.latex}
              fallback={activeStep.formula}
              className="mt-2 rounded-lg bg-white/80 px-3 py-1.5 font-mono text-xs text-brand-700 shadow-sm dark:bg-slate-800/60 dark:text-brand-300"
            />
          )}
          {activeStep.description && (
            <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
              {activeStep.description}
            </p>
          )}
        </div>
      )}

      {diagnoses.items.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 dark:border-slate-700 dark:bg-slate-900">
          <div className="flex flex-wrap items-center gap-2">
            <p className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M9 11l3 3L22 4" />
                <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11" />
              </svg>
              结果诊断
            </p>
            {/* 摘要视图：同一契约的等级计数（copilot「一份数据多处渲染」） */}
            <div className="flex flex-wrap gap-1">
              {diagnoses.summary.map((entry) => (
                <span
                  key={entry.level}
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${SUMMARY_STYLE[entry.level]}`}
                >
                  {LEVEL_TEXT[entry.level]} {entry.count}
                </span>
              ))}
            </div>
            <span className="ml-auto rounded-full bg-slate-100 px-2 py-0.5 text-[10px] text-slate-500 dark:bg-slate-800 dark:text-slate-300">
              来源 · 本地规则（非模型生成）
            </span>
          </div>
          <ul className="mt-2 space-y-2">
            {diagnoses.items.slice(0, 4).map((item, index) => (
              <li
                key={`${item.title}-${index}`}
                className={`rounded-lg border border-l-4 px-3 py-2 transition-all duration-200 hover:translate-x-0.5 ${LEVEL_STYLE[item.level]}`}
              >
                <p className="text-xs font-semibold">
                  [{LEVEL_TEXT[item.level]}] {item.title}
                </p>
                <p className="mt-0.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{item.detail}</p>
                {(item.evidence.length > 0 || item.suggestion) && (
                  <div className="mt-1.5 space-y-1.5">
                    {item.evidence.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1">
                        <span className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">依据</span>
                        {item.evidence.map((fact) => (
                          <code
                            key={fact}
                            className="break-all rounded bg-white/70 px-1.5 py-0.5 font-mono text-[10px] text-slate-600 ring-1 ring-slate-200 dark:bg-slate-950/60 dark:text-slate-300 dark:ring-slate-700"
                          >
                            {fact}
                          </code>
                        ))}
                      </div>
                    )}
                    {item.suggestion && (
                      <details className="group">
                        <summary className="cursor-pointer list-none text-[10px] font-semibold text-brand-600 hover:underline dark:text-brand-300">
                          为什么 · 下一步建议
                          <span className="ml-1 inline-block transition-transform group-open:rotate-90">›</span>
                        </summary>
                        <p className="mt-1 text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">{item.suggestion}</p>
                      </details>
                    )}
                  </div>
                )}
              </li>
            ))}
          </ul>
          {diagnoses.items.length > 4 && (
            <details className="mt-2">
              <summary className="cursor-pointer text-[11px] text-slate-500 hover:text-brand-600 dark:text-slate-400">
                其余 {diagnoses.items.length - 4} 条诊断
              </summary>
              <ul className="mt-1.5 space-y-1.5">
                {diagnoses.items.slice(4).map((item, index) => (
                  <li key={`${item.title}-more-${index}`} className="text-xs text-slate-500 dark:text-slate-400">
                    <span className="font-semibold text-slate-700 dark:text-slate-200">[{LEVEL_TEXT[item.level]}] {item.title}</span>
                    <span className="ml-1">{item.detail}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}

      {steps.length > 0 && (
        <div className="space-y-3">
          <StepPlayer steps={steps} onStepChange={onStepChange} />
          <details className="group rounded-xl border border-slate-200 transition-colors duration-200 hover:border-brand-200 dark:border-slate-700 dark:hover:border-brand-800">
            <summary className="flex cursor-pointer items-center gap-2 px-4 py-2.5 text-xs font-semibold text-slate-600 transition-colors hover:text-brand-600 dark:text-slate-300 dark:hover:text-brand-300">
              查看全部步骤（{steps.length}）
              <svg viewBox="0 0 24 24" className="chevron ml-auto h-3.5 w-3.5 transition-transform duration-200" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="6 9 12 15 18 9" />
              </svg>
            </summary>
            <ol className="space-y-2 px-4 pb-3">
              {steps.map((step, index) => (
                <li key={`${step.title ?? "step"}-${index}`} className="text-xs text-slate-500 dark:text-slate-400">
                  <span className="font-semibold text-slate-700 dark:text-slate-200">
                    {index + 1}. {step.title}
                  </span>
                  {step.description && <span className="ml-1">{step.description}</span>}
                </li>
              ))}
            </ol>
          </details>
        </div>
      )}
    </div>
  );
}
