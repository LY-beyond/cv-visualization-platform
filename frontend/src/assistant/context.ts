/**
 * 学习助手上下文：由案例工作台写入当前章节、案例、参数、指标、步骤与可操作控件，
 * 助手抽屉与结果诊断卡共用同一份数据；参数控制器用于让助手回写页面。
 */

import { create } from "zustand";

import type { ParamSpec } from "../api/types";

export interface AssistantStep {
  title?: string;
  description?: string;
  formula?: string;
}

export interface AssistantControl {
  handle: string;
  type: string;
  value: unknown;
  label: string;
  minimum?: number | null;
  maximum?: number | null;
  step?: number | null;
  options?: { label: string; value: string }[];
}

export interface AssistantContext {
  chapterId: string;
  chapterTitle: string;
  caseId?: string;
  caseName?: string;
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  steps: AssistantStep[];
  controls?: Record<string, AssistantControl>;
  resultSummary: { images: number; charts: number };
}

/** 页面参数写入桥：只允许助手修改安全的白名单参数。 */
export interface AssistantController {
  specs: ParamSpec[];
  setParam: (name: string, value: unknown) => void;
}

interface AssistantStore {
  context: AssistantContext | null;
  controller: AssistantController | null;
  open: boolean;
  setContext: (context: AssistantContext) => void;
  setController: (controller: AssistantController | null) => void;
  setOpen: (open: boolean) => void;
  toggle: () => void;
}

export const useAssistantStore = create<AssistantStore>((set, get) => ({
  context: null,
  controller: null,
  open: false,
  setContext: (context) => set({ context }),
  setController: (controller) => set({ controller }),
  setOpen: (open) => set({ open }),
  toggle: () => set({ open: !get().open }),
}));

export interface ContextInput {
  chapterId: string;
  chapterTitle: string;
  caseId?: string;
  caseName?: string;
  params?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  steps?: AssistantStep[];
  controls?: Record<string, AssistantControl>;
  images?: unknown[];
  charts?: unknown[];
}

export function buildAssistantContext(input: ContextInput): AssistantContext {
  return {
    chapterId: input.chapterId,
    chapterTitle: input.chapterTitle,
    caseId: input.caseId,
    caseName: input.caseName,
    params: input.params ?? {},
    metrics: input.metrics ?? {},
    steps: input.steps ?? [],
    controls: input.controls ?? {},
    resultSummary: {
      images: input.images?.length ?? 0,
      charts: input.charts?.length ?? 0,
    },
  };
}

/** 把参数契约转换成助手可引用的控件字典，句柄格式统一为 param:<name>。 */
export function buildControls(
  specs: ParamSpec[],
  values: Record<string, unknown>,
): Record<string, AssistantControl> {
  const controls: Record<string, AssistantControl> = {};
  for (const spec of specs) {
    controls[spec.label || spec.name] = {
      handle: `param:${spec.name}`,
      type: spec.type,
      value: values[spec.name],
      label: spec.label,
      minimum: spec.minimum ?? null,
      maximum: spec.maximum ?? null,
      step: spec.step ?? null,
      options: (spec.options ?? []).map((option) => ({ label: option.label, value: String(option.value) })),
    };
  }
  return controls;
}
