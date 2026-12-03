import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { createPortal } from "react-dom";

import { api } from "../api/client";
import DetectionStatsCard from "../cases/DetectionStatsCard";
import type { ExperimentSnapshot } from "../experiments/types";
import { downloadExperimentReport, printExperimentReport } from "./exportReport";
import { createExperimentReport, type ReportNarrative } from "./reportModel";

interface ReportDialogProps {
  snapshot?: ExperimentSnapshot;
  chapterTitle?: string;
  onClose: () => void;
}

type BusyAction = "polish" | "html" | "json" | "print" | null;

const focusableSelector = 'button:not([disabled]), textarea, input:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';
const statusLabels = { running: "运行中", succeeded: "成功", failed: "失败", cancelled: "已取消" } as const;
const sourceLabels = { frontend: "浏览器本地", backend: "后端", precomputed: "预计算回放" } as const;
const inputLabels = { synthetic: "离线合成", upload: "本地上传", video: "视频采样", example: "内置示例", dataset: "数据集" } as const;

export default function ReportDialog({ snapshot, chapterTitle = "", onClose }: ReportDialogProps) {
  const [notes, setNotes] = useState("");
  const [includeImages, setIncludeImages] = useState(false);
  const [busy, setBusy] = useState<BusyAction>(null);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [polished, setPolished] = useState<(ReportNarrative & { key: string }) | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const ticketRef = useRef(0);

  const baseReport = useMemo(
    () => snapshot ? createExperimentReport(snapshot, { includeImages, notes, chapterTitle }) : null,
    [chapterTitle, includeImages, notes, snapshot],
  );
  const polishKey = snapshot ? `${snapshot.runId}:${notes}` : "";
  const report = baseReport && polished?.key === polishKey
    ? { ...baseReport, narrative: { text: polished.text, source: polished.source, model: polished.model } }
    : baseReport;

  useEffect(() => {
    const previousFocus = document.activeElement as HTMLElement | null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.requestAnimationFrame(() => closeRef.current?.focus());
    return () => {
      ticketRef.current += 1;
      document.body.style.overflow = previousOverflow;
      previousFocus?.focus();
    };
  }, []);

  const onDialogKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      onClose();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(focusableSelector) ?? []);
    if (focusable.length === 0) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  const polish = async () => {
    if (!snapshot || !baseReport || busy) return;
    const ticket = ++ticketRef.current;
    setBusy("polish");
    setError("");
    setMessage("");
    try {
      const result = await api.assistant.script({
        chapter_title: chapterTitle,
        case_id: snapshot.caseId,
        case_name: snapshot.caseName,
        params: baseReport.parameters,
        metrics: Object.fromEntries(baseReport.metrics.map((item) => [item.name, item.value])),
        steps: baseReport.steps,
        offline_draft: baseReport.narrative.text,
      });
      if (ticket !== ticketRef.current) return;
      setPolished({ key: polishKey, text: result.script || baseReport.narrative.text, source: result.source, model: result.model });
      setMessage(result.source === "llm" ? `已由 ${result.model} 润色；原始事实字段未改写。` : result.message || "在线模型不可用，保留离线事实模板。");
    } catch (reason) {
      if (ticket === ticketRef.current) setError(reason instanceof Error ? `${reason.message}；离线报告仍可导出。` : "在线润色失败；离线报告仍可导出。");
    } finally {
      if (ticket === ticketRef.current) setBusy(null);
    }
  };

  const exportFile = async (format: "html" | "json") => {
    if (!report || busy) return;
    setBusy(format);
    setError("");
    setMessage("");
    try {
      await downloadExperimentReport(report, format);
      setMessage(`${format.toUpperCase()} 报告已生成。`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "报告导出失败");
    } finally {
      setBusy(null);
    }
  };

  const print = async () => {
    if (!report || busy) return;
    setBusy("print");
    setError("");
    try {
      await printExperimentReport(report);
      setMessage("已打开浏览器打印对话框，可选择“另存为 PDF”。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "无法打开打印预览");
    } finally {
      setBusy(null);
    }
  };

  return createPortal(
    <div
      className="fixed inset-0 z-[90] flex items-center justify-center bg-slate-950/65 p-2 backdrop-blur-sm sm:p-5"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="experiment-report-title"
        className="flex max-h-[94dvh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl dark:border-slate-700 dark:bg-slate-900"
        onKeyDown={onDialogKeyDown}
      >
        <header className="flex items-start justify-between gap-3 border-b border-slate-200 px-4 py-3 dark:border-slate-800 sm:px-5">
          <div className="min-w-0">
            <h2 id="experiment-report-title" className="text-lg font-bold text-slate-900 dark:text-white">实验报告预览与导出</h2>
            <p className="mt-0.5 break-words text-xs text-slate-500 dark:text-slate-400">
              {snapshot ? `${snapshot.caseName} · ${snapshot.runId}` : "当前案例尚未发布实验快照"}
            </p>
          </div>
          <button ref={closeRef} type="button" onClick={onClose} disabled={Boolean(busy)} aria-label="关闭实验报告" className="shrink-0 rounded-lg px-2.5 py-1.5 text-slate-500 hover:bg-slate-100 disabled:opacity-50 dark:text-slate-300 dark:hover:bg-slate-800">✕</button>
        </header>

        {!snapshot || !report ? (
          <div className="p-6 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            先运行当前案例，再打开实验报告。成功、失败和取消状态都会如实保留；未接入运行时的旧实验暂不能生成快照报告。
          </div>
        ) : (
          <>
            <div className="scrollbar-thin flex-1 space-y-5 overflow-y-auto px-4 py-4 sm:px-5">
              <div className="flex flex-wrap gap-2 text-[11px]">
                <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">状态：{statusLabels[report.run.status]}</span>
                <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">{sourceLabels[report.run.executionSource]} · {inputLabels[report.run.inputSource]}</span>
                <span className={`rounded-full px-2.5 py-1 ${report.narrative.source === "llm" ? "bg-brand-50 text-brand-700 dark:bg-brand-900/30 dark:text-brand-300" : "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300"}`}>
                  {report.narrative.source === "llm" ? `在线润色 · ${report.narrative.model || "大模型"}` : "离线事实模板"}
                </span>
              </div>

              <p className={`rounded-xl border px-3 py-2 text-xs leading-relaxed ${report.groundTruth.available ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-900/20 dark:text-emerald-300" : "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-900/20 dark:text-amber-300"}`}>
                <strong>真值声明：</strong>{report.groundTruth.label}
                {!report.groundTruth.available && "；不生成或推断 EPE、准确率、深度真值误差等真值指标。"}
              </p>

              <section aria-labelledby="report-narrative-heading">
                <h3 id="report-narrative-heading" className="text-sm font-semibold text-slate-800 dark:text-slate-100">实验叙述</h3>
                <div data-testid="report-narrative" className="mt-2 whitespace-pre-wrap break-words rounded-xl bg-slate-50 p-3 text-xs leading-relaxed text-slate-700 dark:bg-slate-950/70 dark:text-slate-200">{report.narrative.text}</div>
              </section>

              <section aria-labelledby="report-metrics-heading">
                <h3 id="report-metrics-heading" className="text-sm font-semibold text-slate-800 dark:text-slate-100">参数与指标事实</h3>
                <div className="mt-2 grid gap-3 md:grid-cols-2">
                  <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                    <p className="bg-slate-50 px-3 py-2 text-xs font-semibold dark:bg-slate-800">参数（{Object.keys(report.parameters).length}）</p>
                    <ul className="max-h-44 overflow-y-auto px-3 py-2 text-xs">
                      {Object.entries(report.parameters).map(([key, value]) => <li key={key} className="break-words py-0.5"><strong>{key}</strong>：{typeof value === "object" ? JSON.stringify(value) : String(value)}</li>)}
                      {Object.keys(report.parameters).length === 0 && <li className="text-slate-400">未记录参数</li>}
                    </ul>
                  </div>
                  <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                    <p className="bg-slate-50 px-3 py-2 text-xs font-semibold dark:bg-slate-800">指标（{report.metrics.length}）</p>
                    <ul className="max-h-44 overflow-y-auto px-3 py-2 text-xs">
                      {report.metrics.map((item) => <li key={item.name} className="break-words py-0.5"><strong>{item.name}</strong>：{String(item.value)}</li>)}
                      {report.metrics.length === 0 && <li className="text-slate-400">未返回指标</li>}
                    </ul>
                  </div>
                </div>
                <p className="mt-2 text-[11px] text-slate-400">结构化报告还包含 {report.steps.length} 个步骤、{report.charts.length} 个图表及其可提取数据表。</p>
              </section>

              {report.detection && <DetectionStatsCard summary={report.detection} compact />}

              <div>
                <label htmlFor="experiment-report-notes" className="text-xs font-medium text-slate-700 dark:text-slate-200">我的实验结论（可选）</label>
                <textarea id="experiment-report-notes" rows={3} value={notes} onChange={(event) => { setNotes(event.target.value); setPolished(null); }} placeholder="只记录从当前结果中观察到的结论；文本会原样进入 JSON，并在 HTML 中转义。" className="mt-1 w-full resize-y rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs leading-relaxed outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200" />
              </div>

              <label className="flex cursor-pointer items-start gap-2 rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-600 dark:border-slate-700 dark:text-slate-300">
                <input type="checkbox" checked={includeImages} onChange={(event) => setIncludeImages(event.target.checked)} className="mt-0.5" />
                <span><strong>嵌入结果图像</strong><br /><span className="text-slate-400">默认仅导出图像标题与说明。嵌入可能显著增大 HTML/JSON；本地图像不会因此上传到服务器。</span></span>
              </label>

              {includeImages && report.images.length > 0 && (
                <div className="grid gap-3 sm:grid-cols-2">
                  {report.images.map((image, index) => <figure key={`${image.title}-${index}`} className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">{image.src && <img src={image.src} alt={image.title} className="max-h-56 w-full object-contain" />}<figcaption className="px-3 py-2 text-xs">{image.title}{image.caption && <span className="ml-1 text-slate-400">{image.caption}</span>}</figcaption></figure>)}
                </div>
              )}

              {(message || error) && <p role={error ? "alert" : "status"} className={`rounded-lg px-3 py-2 text-xs ${error ? "bg-rose-50 text-rose-700 dark:bg-rose-900/20 dark:text-rose-300" : "bg-emerald-50 text-emerald-700 dark:bg-emerald-900/20 dark:text-emerald-300"}`}>{error || message}</p>}
            </div>

            <footer className="flex flex-wrap gap-2 border-t border-slate-200 p-3 dark:border-slate-800 sm:px-5">
              <button type="button" onClick={() => void exportFile("html")} disabled={Boolean(busy)} className="rounded-lg bg-brand-600 px-3 py-2 text-xs font-medium text-white disabled:opacity-50">{busy === "html" ? "正在生成…" : "导出 HTML"}</button>
              <button type="button" onClick={() => void exportFile("json")} disabled={Boolean(busy)} className="rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 disabled:opacity-50 dark:border-slate-700 dark:text-slate-200">{busy === "json" ? "正在生成…" : "导出 JSON"}</button>
              <button type="button" onClick={() => void print()} disabled={Boolean(busy)} className="rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 disabled:opacity-50 dark:border-slate-700 dark:text-slate-200">打印 / 保存 PDF</button>
              <button type="button" onClick={() => void polish()} disabled={Boolean(busy)} className="rounded-lg border border-violet-200 px-3 py-2 text-xs font-medium text-violet-700 disabled:opacity-50 dark:border-violet-800 dark:text-violet-300">{busy === "polish" ? "正在润色…" : "可选：在线润色"}</button>
              <span className="w-full text-[11px] text-slate-400 sm:ml-auto sm:w-auto sm:self-center">HTML、JSON 和打印均可离线使用；在线润色不是导出的前提。</span>
            </footer>
          </>
        )}
      </div>
    </div>,
    document.body,
  );
}
