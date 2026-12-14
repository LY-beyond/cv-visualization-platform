import { NavLink } from "react-router-dom";

import { activeChapters, chapterSteps, type ChapterStepKey } from "../../chapters/config";
import { chapterMechanisms } from "../../chapters/mechanism";
import { useProgressStore } from "../../stores/progressStore";
import { useModuleContext } from "./ModuleShell";

export default function ChapterHomePage() {
  const { chapter, cases, models } = useModuleContext();
  const visitedChapters = useProgressStore((state) => state.visitedChapters);
  const steps = chapterSteps(chapter);
  const chapterModels = models.filter((item) => item.chapter === chapter.id);
  const trainableCount = chapterModels.filter((item) => item.level === "trainable").length;
  const prerequisites = (chapter.requires ?? []).flatMap((id) => {
    const item = activeChapters.find((candidate) => candidate.id === id);
    return item ? [item] : [];
  });

  // 每一步的“内容量”摘要，让目录页能看出会学到什么
  const summary: Record<ChapterStepKey, string> = {
    concept: `${chapter.knowledge.length} 个知识点${chapter.formulas?.length ? ` · ${chapter.formulas.length} 个公式` : ""}`,
    mechanism: `${(chapterMechanisms[chapter.id] ?? chapter.figures ?? []).length} 个算法拆解专题`,
    lab: `${cases.length} 个交互案例`,
    train: `${trainableCount} 个可训练模型 · ${chapterModels.length} 个关联模型`,
  };

  const index = activeChapters.findIndex((item) => item.id === chapter.id);
  const prevChapter = index > 0 ? activeChapters[index - 1] : null;
  const nextChapter = index >= 0 && index < activeChapters.length - 1 ? activeChapters[index + 1] : null;

  return (
    <div className="space-y-10">
      <section>
        <div className="mb-5">
          <h2 className="text-xl font-semibold text-slate-900 dark:text-white">前置模块</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">先完成这些模块，本章理解起来会更顺。</p>
        </div>
        {prerequisites.length > 0 ? (
          <div className="grid gap-4 sm:grid-cols-2">
            {prerequisites.map((item) => {
              const done = visitedChapters.includes(item.id);
              return (
                <NavLink key={item.id} to={`/chapters/${item.id}`} className="card-interactive flex items-center gap-4 p-4">
                  <span
                    className={[
                      "badge shrink-0",
                      done
                        ? "bg-emerald-50 text-emerald-600 dark:bg-emerald-900/30 dark:text-emerald-300"
                        : "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300",
                    ].join(" ")}
                  >
                    {done ? "已访问" : "建议先学"}
                  </span>
                  <div className="min-w-0">
                    <p className="truncate text-sm font-semibold text-slate-800 dark:text-slate-100">
                      {item.order} {item.title}
                    </p>
                    <p className="truncate text-xs text-slate-500 dark:text-slate-400">{item.subtitle}</p>
                  </div>
                  <span className="ml-auto shrink-0 text-xs text-brand-600 dark:text-brand-300">进入 →</span>
                </NavLink>
              );
            })}
          </div>
        ) : (
          <p className="rounded-2xl border border-dashed border-slate-200 p-5 text-sm text-slate-400 dark:border-slate-700">
            本章没有前置模块，可以直接开始。
          </p>
        )}
      </section>

      <section>
        <div className="mb-5">
          <h2 className="text-xl font-semibold text-slate-900 dark:text-white">本章学习路径</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            按顺序完成 {steps.length} 个步骤，每一步只做一件事。
          </p>
        </div>
        <div className="grid gap-4 sm:grid-cols-2">
          {steps.map((step, stepIndex) => (
            <NavLink
              key={step.key}
              to={`/chapters/${chapter.id}/${step.key}`}
              className="card-interactive flex flex-col gap-2 p-5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs font-bold tracking-wider text-gradient-brand">
                  STEP {String(stepIndex + 1).padStart(2, "0")}
                </span>
                <span className="badge bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-300">
                  {step.badge}
                </span>
              </div>
              <p className="text-base font-semibold text-slate-900 dark:text-white">{step.label}</p>
              <p className="text-sm leading-relaxed text-slate-500 dark:text-slate-400">{step.goal}</p>
              <p className="mt-auto pt-2 text-xs text-slate-400">{summary[step.key]}</p>
              <span className="text-xs font-medium text-brand-600 dark:text-brand-300">进入这一步 →</span>
            </NavLink>
          ))}
        </div>
      </section>

      <section>
        <div className="mb-5">
          <h2 className="text-xl font-semibold text-slate-900 dark:text-white">课程位置</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">本章在整门课程中的前后衔接。</p>
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          {prevChapter ? (
            <NavLink to={`/chapters/${prevChapter.id}`} className="card-interactive p-5">
              <p className="text-xs text-slate-400">上一模块</p>
              <p className="mt-1 text-sm font-semibold text-slate-800 dark:text-slate-100">
                {prevChapter.order} {prevChapter.title}
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{prevChapter.subtitle}</p>
            </NavLink>
          ) : (
            <div className="rounded-2xl border border-dashed border-slate-200 p-5 text-xs text-slate-400 dark:border-slate-700">
              本章是课程的起点。
            </div>
          )}
          {nextChapter ? (
            <NavLink to={`/chapters/${nextChapter.id}`} className="card-interactive p-5">
              <p className="text-xs text-slate-400">下一模块</p>
              <p className="mt-1 text-sm font-semibold text-slate-800 dark:text-slate-100">
                {nextChapter.order} {nextChapter.title}
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{nextChapter.subtitle}</p>
            </NavLink>
          ) : (
            <div className="rounded-2xl border border-dashed border-slate-200 p-5 text-xs text-slate-400 dark:border-slate-700">
              本章是课程的最后一块。
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
