import { Suspense, useEffect, useMemo } from "react";

import type { CaseMeta } from "../api/types";
import { buildAssistantContext, buildControls, useAssistantStore } from "../assistant/context";
import { findChapter } from "../chapters/config";
import { LabRuntime } from "../experiments/LabRuntime";
import { useProgressStore } from "../stores/progressStore";
import BackendCaseRunner from "./BackendCaseRunner";
import CaseFrame from "./CaseFrame";
import { defaultValues } from "./params";
import { getCaseComponent } from "./registry";

export default function CaseWorkbench({ meta }: { meta: CaseMeta }) {
  const setAssistantContext = useAssistantStore((state) => state.setContext);
  const setController = useAssistantStore((state) => state.setController);
  const visitCase = useProgressStore((state) => state.visitCase);
  const Custom = getCaseComponent(meta.id);
  const values = useMemo(() => defaultValues(meta.params), [meta.params]);

  // 自定义实验仍保留原有学习助手上下文；通用后端上下文由运行面板维护。
  useEffect(() => {
    if (!Custom) return;
    const chapter = findChapter(meta.chapter);
    setController(null);
    setAssistantContext(
      buildAssistantContext({
        chapterId: meta.chapter,
        chapterTitle: chapter?.title ?? meta.chapter,
        caseId: meta.id,
        caseName: meta.name,
        params: values,
        metrics: {},
        steps: [],
        controls: buildControls(meta.params, values),
        images: [],
        charts: [],
      }),
    );
  }, [Custom, meta.chapter, meta.id, meta.name, setAssistantContext, setController, values]);

  // 前端交互案例没有执行请求，打开即视为访问。
  useEffect(() => {
    if (Custom) visitCase(meta.chapter, meta.id);
  }, [Custom, meta.chapter, meta.id, visitCase]);

  const CustomComponent = Custom;
  if (CustomComponent) {
    return (
      <LabRuntime caseId={meta.id} caseName={meta.name}>
        <Suspense fallback={<p role="status" className="rounded-2xl border border-slate-200 p-8 text-center text-sm text-slate-500 dark:border-slate-800">正在加载交互实验…</p>}>
          <CustomComponent meta={meta} />
        </Suspense>
      </LabRuntime>
    );
  }

  return (
    <LabRuntime caseId={meta.id} caseName={meta.name}>
      <CaseFrame meta={meta}>
        <BackendCaseRunner meta={meta} />
      </CaseFrame>
    </LabRuntime>
  );
}
