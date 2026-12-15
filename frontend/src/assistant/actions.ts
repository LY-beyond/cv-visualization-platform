/**
 * 学习助手可代执行动作注册表：页面组件把按钮能力（导出、运行、打开对话框等）
 * 注册进来，助手通过 [CLICK: handle] 控制符代用户触发；只允许触发已注册动作。
 */

import { useEffect } from "react";
import { create } from "zustand";

export type AssistantActionKind = "export" | "navigate" | "dialog" | "compute" | "camera" | "custom";

export interface AssistantUiAction {
  handle: string;
  label: string;
  kind: AssistantActionKind;
}

export interface RegisteredAssistantAction extends AssistantUiAction {
  run: () => void | Promise<void>;
}

interface AssistantActionStore {
  actions: Record<string, RegisteredAssistantAction>;
  register: (action: RegisteredAssistantAction) => void;
  unregister: (handle: string) => void;
  run: (handle: string) => Promise<RegisteredAssistantAction | null>;
  list: () => AssistantUiAction[];
  labelOf: (handle: string) => string;
}

export const useAssistantActionStore = create<AssistantActionStore>((set, get) => ({
  actions: {},
  register: (action) => set((state) => ({ actions: { ...state.actions, [action.handle]: action } })),
  unregister: (handle) =>
    set((state) => {
      if (!(handle in state.actions)) return state;
      const next = { ...state.actions };
      delete next[handle];
      return { actions: next };
    }),
  run: async (handle) => {
    const action = get().actions[handle];
    if (!action) return null;
    await action.run();
    return action;
  },
  list: () => Object.values(get().actions).map(({ handle, label, kind }) => ({ handle, label, kind })),
  labelOf: (handle) => get().actions[handle]?.label ?? handle,
}));

/** 组件用这个 hook 把按钮注册为助手可代执行动作；卸载时自动注销。 */
export function useAssistantUiActions(items: RegisteredAssistantAction[]): void {
  const register = useAssistantActionStore((state) => state.register);
  const unregister = useAssistantActionStore((state) => state.unregister);
  useEffect(() => {
    items.forEach((item) => register(item));
    return () => items.forEach((item) => unregister(item.handle));
  }, [items, register, unregister]);
}
