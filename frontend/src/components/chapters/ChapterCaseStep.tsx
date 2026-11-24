import { NavLink, useParams, useSearchParams } from "react-router-dom";

import CaseWorkbench from "../../cases/CaseWorkbench";
import { findLevel, learningLevels } from "../../chapters/learningPath";
import { getLevelTasks } from "../../chapters/learningTasks";
import LevelTaskPanel from "../learning/LevelTaskPanel";
import { useModuleContext } from "./ModuleShell";

export default function ChapterCaseStep() {
  const { caseId } = useParams();
  const [searchParams] = useSearchParams();
  const { chapter, cases, casesLoading } = useModuleContext();

  const index = cases.findIndex((item) => item.id === caseId);
  const activeCase = index >= 0 ? cases[index] : null;
  const prevCase = index > 0 ? cases[index - 1] : null;
  const nextCase = index >= 0 && index < cases.length - 1 ? cases[index + 1] : null;
  const requestedLevel = findLevel(searchParams.get("level") ?? "");
  const queryLevel = requestedLevel?.cases.some((item) => item.caseId === caseId)
    ? requestedLevel
    : undefined;
  const inferredLevel = learningLevels.find(
    (level) => getLevelTasks(level.id) && level.cases.some((item) => item.caseId === caseId),
  );
  const activeLevel = queryLevel ?? inferredLevel;

  if (casesLoading) {
    return (
      <div className="section-card text-sm text-slate-400">案例加载中…</div>
    );
  }

  if (!activeCase) {
    return (
      <div className="section-card text-center">
        <p className="text-sm font-medium text-slate-600 dark:text-slate-300">案例不存在或已下线</p>
        <NavLink to={`/chapters/${chapter.id}/lab`} className="mt-3 inline-block text-sm text-brand-600 hover:underline">
          返回案例列表
        </NavLink>
      </div>
    );
  }

  return (
    <section className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="font-mono text-xs text-slate-500 dark:text-slate-400">
          CASE {String(index + 1).padStart(2, "0")} / {String(cases.length).padStart(2, "0")} · 独立案例页
        </p>
        <NavLink
          to={`/chapters/${chapter.id}/lab`}
          className="rounded-xl border border-slate-200 px-4 py-2 text-sm text-slate-600 transition-all duration-200 hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300 dark:hover:border-brand-700 dark:hover:text-brand-200"
        >
          ← 返回案例列表
        </NavLink>
      </div>

      {activeLevel && <LevelTaskPanel levelId={activeLevel.id} currentCaseId={activeCase.id} />}

      <CaseWorkbench key={activeCase.id} meta={activeCase} />

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-4 dark:border-slate-800">
        {prevCase ? (
          <NavLink
            to={`/chapters/${chapter.id}/case/${prevCase.id}`}
            className="text-sm text-slate-500 transition-colors hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-200"
          >
            ← 上一个案例：{prevCase.name}
          </NavLink>
        ) : (
          <span />
        )}
        {nextCase ? (
          <NavLink
            to={`/chapters/${chapter.id}/case/${nextCase.id}`}
            className="text-sm text-slate-500 transition-colors hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-200"
          >
            下一个案例：{nextCase.name} →
          </NavLink>
        ) : (
          <span />
        )}
      </div>
    </section>
  );
}
