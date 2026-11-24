import { useCallback, useEffect, useRef, useState } from "react";

import { api } from "../api/client";
import type { CaseInputs, CaseMeta, CaseOutput } from "../api/types";
import { buildAssistantContext, buildControls, useAssistantStore } from "../assistant/context";
import { findChapter } from "../chapters/config";
import ParamPanel from "../components/ParamPanel";
import { useLabRuntime } from "../experiments/LabRuntime";
import { compactParameters, createRunId, type ExperimentMetric, type InputSource } from "../experiments/types";
import { useProgressStore } from "../stores/progressStore";
import CaseResult from "./CaseResult";
import { defaultValues } from "./params";

const EMPTY_PARAMS: Record<string, unknown> = {};

interface Props {
  meta: CaseMeta;
  /** 当前模式固定参数；不会写入大型图像或掩码。 */
  fixedParams?: Record<string, unknown>;
  /** 可选扩展输入，仅在 meta.supported_inputs 声明后传入。 */
  inputs?: CaseInputs;
  inputSource?: InputSource;
  autoRun?: boolean;
}

/** 通用后端运行面板：参数、扩展输入、结构化结果与实验快照共用同一运行链。 */
export default function BackendCaseRunner({
  meta,
  fixedParams = EMPTY_PARAMS,
  inputs,
  inputSource,
  autoRun = true,
}: Props) {
  const [values, setValues] = useState<Record<string, unknown>>(() => defaultValues(meta.params));
  const [output, setOutput] = useState<CaseOutput | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const requestId = useRef(0);
  const setAssistantContext = useAssistantStore((state) => state.setContext);
  const setController = useAssistantStore((state) => state.setController);
  const visitCase = useProgressStore((state) => state.visitCase);
  const publishSnapshot = useLabRuntime();

  const canRun = meta.implemented && meta.implementation !== "frontend";

  useEffect(() => {
    if (!canRun || meta.params.length === 0) {
      setController(null);
      return;
    }
    setController({
      specs: meta.params,
      setParam: (name, value) => setValues((previous) => ({ ...previous, [name]: value })),
    });
    return () => setController(null);
  }, [canRun, meta.id, meta.params, setController]);

  useEffect(() => {
    const chapter = findChapter(meta.chapter);
    setAssistantContext(
      buildAssistantContext({
        chapterId: meta.chapter,
        chapterTitle: chapter?.title ?? meta.chapter,
        caseId: meta.id,
        caseName: meta.name,
        params: { ...values, ...fixedParams },
        metrics: output?.metrics ?? {},
        steps: (output?.steps ?? []) as unknown as { title?: string; description?: string; formula?: string }[],
        controls: buildControls(meta.params, values),
        images: output?.images ?? [],
        charts: output?.charts ?? [],
      }),
    );
  }, [fixedParams, meta.chapter, meta.id, meta.name, meta.params, values, output, setAssistantContext]);

  useEffect(() => {
    requestId.current += 1;
    setValues(defaultValues(meta.params));
    setOutput(null);
    setError(null);
    setRunning(false);
  }, [meta.id, meta.params]);

  useEffect(() => () => {
    requestId.current += 1;
  }, []);

  const run = useCallback(async () => {
    if (!canRun) return;
    const ticket = requestId.current + 1;
    requestId.current = ticket;
    const startedAt = Date.now();
    const runId = createRunId(meta.id);
    const requestValues = { ...values, ...fixedParams };
    const parameters = compactParameters(requestValues);
    const source = inputSource ?? (inputs || Object.values(values).some(
      (value) => typeof value === "string" && value.startsWith("data:"),
    ) ? "upload" : "example");
    const groundTruth = { available: false, label: "该通用后端案例未声明真值" };
    setRunning(true);
    setError(null);
    publishSnapshot({
      caseName: meta.name,
      runId,
      algorithm: meta.name,
      algorithmVersion: "case-v1",
      executionSource: "backend",
      inputSource: source,
      parameters,
      metrics: {},
      steps: [],
      status: "running",
      groundTruth,
      startedAt,
    });
    try {
      const result = await api.cases.execute(meta.id, { params: requestValues, inputs });
      if (ticket !== requestId.current) return;
      setOutput(result);
      visitCase(meta.chapter, meta.id);
      const metrics = Object.fromEntries(
        Object.entries(result.metrics).map(([key, value]) => [
          key,
          (["string", "number", "boolean"].includes(typeof value) || value === null
            ? value
            : JSON.stringify(value)) as ExperimentMetric,
        ]),
      );
      publishSnapshot({
        caseName: meta.name,
        runId,
        algorithm: meta.name,
        algorithmVersion: "case-v1",
        executionSource: "backend",
        inputSource: source,
        parameters,
        metrics,
        steps: result.steps,
        status: "succeeded",
        groundTruth,
        startedAt,
        finishedAt: Date.now(),
        message: result.message,
        output: result,
      });
    } catch (err) {
      if (ticket !== requestId.current) return;
      const message = err instanceof Error ? err.message : "案例执行失败";
      setOutput(null);
      setError(message);
      publishSnapshot({
        caseName: meta.name,
        runId,
        algorithm: meta.name,
        algorithmVersion: "case-v1",
        executionSource: "backend",
        inputSource: source,
        parameters,
        metrics: {},
        steps: [],
        status: "failed",
        groundTruth,
        startedAt,
        finishedAt: Date.now(),
        message,
      });
    } finally {
      if (ticket === requestId.current) setRunning(false);
    }
  }, [canRun, fixedParams, inputSource, inputs, meta, publishSnapshot, values, visitCase]);

  useEffect(() => {
    if (!autoRun || !canRun) return;
    const timer = window.setTimeout(() => void run(), 350);
    return () => window.clearTimeout(timer);
  }, [autoRun, canRun, run]);

  return (
    <>
      <ParamPanel
        specs={meta.params}
        values={values}
        onChange={(name, value) => setValues((previous) => ({ ...previous, [name]: value }))}
      />

      {canRun && (
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={running}
            onClick={() => void run()}
            className="btn-gradient !px-4 !py-2 !text-xs disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:translate-y-0"
          >
            {running ? (
              <span className="flex items-center gap-2">
                <span className="h-3 w-3 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                计算中…
              </span>
            ) : (
              <span className="flex items-center gap-2">
                <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M21 12a9 9 0 1 1-3-6.7" />
                  <polyline points="21 3 21 9 15 9" />
                </svg>
                运行后端计算
              </span>
            )}
          </button>
          <span className="text-xs text-slate-400">
            {autoRun ? "参数或输入变化后会自动更新结果" : "调整输入后点击运行，结果才会更新"}
          </span>
        </div>
      )}

      {!canRun && (
        <p className="rounded-xl bg-gradient-to-r from-amber-50 to-orange-50 px-3 py-2 text-xs text-amber-700 ring-1 ring-amber-200 dark:from-amber-900/25 dark:to-orange-900/20 dark:text-amber-300 dark:ring-amber-500/30">
          {meta.implementation === "frontend" ? "该前端交互组件尚未注册，敬请期待。" : "该案例的后端计算尚未接入。"}
        </p>
      )}

      {error && (
        <p role="alert" className="rounded-xl bg-gradient-to-r from-rose-50 to-orange-50 px-3 py-2 text-xs text-rose-700 ring-1 ring-rose-200 dark:from-rose-900/25 dark:to-orange-900/20 dark:text-rose-300 dark:ring-rose-500/30">
          {error}
        </p>
      )}
      {running && !output && <p role="status" className="py-8 text-center text-sm text-slate-400">正在计算案例结果…</p>}
      {output && <CaseResult output={output} caseId={meta.id} caseName={meta.name} params={{ ...values, ...fixedParams }} />}
    </>
  );
}
