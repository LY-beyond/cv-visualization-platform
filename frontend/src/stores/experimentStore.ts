import { create } from "zustand";

import type { ExperimentSnapshot, ExperimentSnapshotInput } from "../experiments/types";
import { useProgressStore } from "./progressStore";

interface ExperimentStore {
  snapshots: Record<string, ExperimentSnapshot>;
  latestSequence: number;
  publish: (caseId: string, input: ExperimentSnapshotInput) => ExperimentSnapshot;
  clear: () => void;
}

export const useExperimentStore = create<ExperimentStore>((set, get) => ({
  snapshots: {},
  latestSequence: 0,
  publish: (caseId, input) => {
    const current = get().snapshots[caseId];
    // 双保险：组件自己的 ticket 之外，再拒绝开始时间更早的迟到响应。
    if (current && current.runId !== input.runId && input.startedAt < current.startedAt) {
      return current;
    }
    const snapshot: ExperimentSnapshot = {
      ...input,
      caseId,
      revision: current?.runId === input.runId ? current.revision + 1 : 1,
      sequence: get().latestSequence + 1,
      publishedAt: Date.now(),
    };
    set((state) => ({
      snapshots: { ...state.snapshots, [caseId]: snapshot },
      latestSequence: state.latestSequence + 1,
    }));
    if (snapshot.status === "succeeded") {
      useProgressStore.getState().recordRun(snapshot);
    }
    return snapshot;
  },
  clear: () => set({ snapshots: {}, latestSequence: 0 }),
}));
