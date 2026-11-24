import { createContext, useCallback, useContext, useEffect, useMemo, type ReactNode } from "react";

import { useExperimentStore } from "../stores/experimentStore";
import type { ExperimentSnapshotInput } from "./types";

interface LabRuntimeValue {
  caseId: string;
  caseName: string;
}

const LabRuntimeContext = createContext<LabRuntimeValue | null>(null);

export function LabRuntime({
  caseId,
  caseName,
  children,
}: LabRuntimeValue & { children: ReactNode }) {
  const value = useMemo(() => ({ caseId, caseName }), [caseId, caseName]);
  return (
    <LabRuntimeContext.Provider value={value}>
      {children}
    </LabRuntimeContext.Provider>
  );
}

/** 未接入 Runtime 的旧实验室返回空操作，不改变原有行为。 */
export function useLabRuntime() {
  const context = useContext(LabRuntimeContext);
  const publish = useExperimentStore((state) => state.publish);
  return useCallback(
    (snapshot: ExperimentSnapshotInput) => {
      if (context) publish(context.caseId, snapshot);
    },
    [context, publish],
  );
}

/** 声明式结果适配：结果对象变化时发布一个新修订。 */
export function useExperimentSnapshot(snapshot: ExperimentSnapshotInput | null) {
  const publish = useLabRuntime();
  useEffect(() => {
    if (snapshot) publish(snapshot);
  }, [publish, snapshot]);
}
