import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { findLevel } from "../../chapters/learningPath";
import { getLevelTasks, taskEvidenceKey, type LearningTask } from "../../chapters/learningTasks";
import { useExperimentStore } from "../../stores/experimentStore";
import { deriveLevelProgress, useProgressStore } from "../../stores/progressStore";

interface Props {
  levelId: string;
  currentCaseId?: string;
}

const statusLabel = {
  passed: "已通过",
  submitted: "已提交",
  failed: "需重试",
} as const;

export default function LevelTaskPanel({ levelId, currentCaseId }: Props) {
  const level = findLevel(levelId);
  const taskSet = getLevelTasks(levelId);
  const progress = useProgressStore();
  const snapshot = useExperimentStore((state) =>
    taskSet ? state.snapshots[taskSet.tasks[1].caseId] : undefined,
  );
  const [searchParams, setSearchParams] = useSearchParams();
  const requestedTask = searchParams.get("task");
  const initialTask = taskSet?.tasks.some((task) => task.id === requestedTask)
    ? requestedTask!
    : taskSet?.tasks.find((task) => {
        const evidence = progress.taskEvidence[taskEvidenceKey(levelId, task.id)];
        return evidence?.status !== "passed" && evidence?.status !== "submitted";
      })?.id ?? taskSet?.tasks[0].id;
  const [activeTaskId, setActiveTaskId] = useState(initialTask ?? "");
  const [answer, setAnswer] = useState("");
  const [explanation, setExplanation] = useState("");
  const panelRef = useRef<HTMLElement>(null);

  useEffect(() => {
    if (requestedTask && taskSet?.tasks.some((task) => task.id === requestedTask)) {
      setActiveTaskId(requestedTask);
      if (searchParams.get("level") === levelId) {
        panelRef.current?.scrollIntoView({ block: "nearest", behavior: "auto" });
      }
    }
  }, [levelId, requestedTask, searchParams, taskSet]);

  const activeTask = taskSet?.tasks.find((task) => task.id === activeTaskId) ?? taskSet?.tasks[0];
  const evidence = activeTask
    ? progress.taskEvidence[taskEvidenceKey(levelId, activeTask.id)]
    : undefined;
  const derived = useMemo(
    () => (level ? deriveLevelProgress(level, progress) : null),
    [level, progress],
  );

  if (!level || !derived) return null;

  const selectTask = (task: LearningTask) => {
    setActiveTaskId(task.id);
    const next = new URLSearchParams(searchParams);
    next.set("level", levelId);
    next.set("task", task.id);
    setSearchParams(next, { preventScrollReset: true });
    if (task.kind === "prediction") {
      setAnswer(progress.taskEvidence[taskEvidenceKey(levelId, task.id)]?.answer ?? "");
    }
    if (task.kind === "explanation") {
      setExplanation(progress.taskEvidence[taskEvidenceKey(levelId, task.id)]?.text ?? "");
    }
  };

  const targetCase = activeTask?.kind === "experiment"
    ? level.cases.find((item) => item.caseId === activeTask.caseId)
    : undefined;
  const targetPath = targetCase && activeTask
    ? `/chapters/${targetCase.chapterId}/case/${targetCase.caseId}?level=${levelId}&task=${activeTask.id}`
    : "";

  return (
    <section
      ref={panelRef}
      data-testid="level-task-panel"
      aria-labelledby={`level-task-title-${levelId}`}
      className="scroll-mt-24 rounded-2xl border border-brand-100 bg-white p-4 shadow-sm dark:border-brand-900/40 dark:bg-slate-900 sm:p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-brand-600 dark:text-brand-300">Learning evidence</p>
          <h2 id={`level-task-title-${levelId}`} className="mt-1 text-base font-bold text-slate-900 dark:text-white">
            {level.title} · {taskSet ? "学习任务" : "探索证据"}
          </h2>
        </div>
        <div className="flex flex-wrap gap-2 text-[11px]">
          <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">
            浏览 {derived.browsed}/{derived.totalCases}
          </span>
          <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">
            成功运行 {derived.successfulRuns}
          </span>
          {taskSet && (
            <span className="rounded-full bg-brand-50 px-2.5 py-1 text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">
              任务 {derived.terminalTasks}/{derived.totalTasks}
            </span>
          )}
        </div>
      </div>

      {!taskSet ? (
        <p className="mt-4 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          {derived.explorationComplete
            ? "探索完成：本关案例均已浏览，并至少有一次成功运行。"
            : "浏览全部关联案例，并在已接入运行时的案例中至少成功运行一次，即可完成探索。浏览本身不会算作任务通过。"}
        </p>
      ) : (
        <>
          <div className="mt-4 flex flex-wrap gap-2" role="tablist" aria-label="学习任务步骤">
            {taskSet.tasks.map((task, index) => {
              const item = progress.taskEvidence[taskEvidenceKey(levelId, task.id)];
              const terminal = item?.status === "passed" || item?.status === "submitted";
              return (
                <button
                  key={task.id}
                  type="button"
                  role="tab"
                  aria-selected={activeTask?.id === task.id}
                  onClick={() => selectTask(task)}
                  className={`rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${
                    activeTask?.id === task.id
                      ? "border-brand-600 bg-brand-600 text-white"
                      : terminal
                        ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-800 dark:bg-emerald-900/20 dark:text-emerald-300"
                        : "border-slate-200 text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
                  }`}
                >
                  {index + 1}. {task.kind === "prediction" ? "预测" : task.kind === "experiment" ? "实验" : "解释"}
                  {item && <span className="ml-1 opacity-80">· {statusLabel[item.status]}</span>}
                </button>
              );
            })}
          </div>

          {activeTask && (
            <div role="tabpanel" className="mt-4 rounded-xl bg-slate-50 p-4 dark:bg-slate-950/60">
              <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100">{activeTask.title}</h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{activeTask.prompt}</p>

              {activeTask.kind === "prediction" && (
                <form
                  className="mt-3 space-y-3"
                  onSubmit={(event) => {
                    event.preventDefault();
                    if (answer) progress.recordPrediction(levelId, activeTask.id, answer);
                  }}
                >
                  <fieldset className="space-y-2">
                    <legend className="sr-only">选择一个预测</legend>
                    {activeTask.options.map((option) => (
                      <label key={option.id} className="flex cursor-pointer items-start gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">
                        <input
                          type="radio"
                          name={activeTask.id}
                          value={option.id}
                          checked={answer === option.id}
                          onChange={() => setAnswer(option.id)}
                          className="mt-0.5"
                        />
                        {option.label}
                      </label>
                    ))}
                  </fieldset>
                  <button type="submit" disabled={!answer} className="rounded-lg bg-brand-600 px-3 py-2 text-xs font-medium text-white disabled:opacity-50">
                    记录预测
                  </button>
                </form>
              )}

              {activeTask.kind === "experiment" && (
                <div className="mt-3 space-y-3">
                  {targetCase && currentCaseId !== activeTask.caseId ? (
                    <Link to={targetPath} className="inline-block rounded-lg bg-brand-600 px-3 py-2 text-xs font-medium text-white">
                      进入 {targetCase.label ?? activeTask.caseId} 完成实验
                    </Link>
                  ) : (
                    <button
                      type="button"
                      onClick={() => progress.recordExperiment(levelId, activeTask.id, snapshot)}
                      className="rounded-lg bg-brand-600 px-3 py-2 text-xs font-medium text-white"
                    >
                      验收本次实验结果
                    </button>
                  )}
                  <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                    {snapshot
                      ? `当前快照：${snapshot.runId} · ${snapshot.status === "succeeded" ? "成功" : snapshot.status === "failed" ? "失败" : snapshot.status === "cancelled" ? "已取消" : "运行中"} · ${activeTask.metricLabel} ${String(snapshot.metrics[activeTask.metric] ?? "未提供")}`
                      : "尚未收到当前案例快照。调整参数或运行实验后，再点击验收。"}
                  </p>
                </div>
              )}

              {activeTask.kind === "explanation" && (
                <form
                  className="mt-3 space-y-2"
                  onSubmit={(event) => {
                    event.preventDefault();
                    progress.submitExplanation(levelId, activeTask.id, explanation);
                  }}
                >
                  <label htmlFor={`${activeTask.id}-text`} className="text-xs font-medium text-slate-600 dark:text-slate-300">
                    我的结果解释（至少 {activeTask.minLength} 字）
                  </label>
                  <textarea
                    id={`${activeTask.id}-text`}
                    rows={4}
                    value={explanation}
                    onChange={(event) => setExplanation(event.target.value)}
                    className="w-full resize-y rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs leading-relaxed text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                    placeholder="只解释你从当前参数与结果中观察到的现象，不需要编造指标。"
                  />
                  <button type="submit" className="rounded-lg bg-brand-600 px-3 py-2 text-xs font-medium text-white">
                    提交解释
                  </button>
                </form>
              )}

              {evidence?.message && (
                <p
                  role="status"
                  className={`mt-3 rounded-lg px-3 py-2 text-xs leading-relaxed ${
                    evidence.status === "failed"
                      ? "bg-amber-50 text-amber-800 dark:bg-amber-900/20 dark:text-amber-300"
                      : "bg-emerald-50 text-emerald-700 dark:bg-emerald-900/20 dark:text-emerald-300"
                  }`}
                >
                  {evidence.message}
                </p>
              )}
            </div>
          )}
          <p className="mt-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            预测、成功运行与解释提交是不同证据；解释提交不代表 AI 已认证掌握。
          </p>
        </>
      )}
    </section>
  );
}
