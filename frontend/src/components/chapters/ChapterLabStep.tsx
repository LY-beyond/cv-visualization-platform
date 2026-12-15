import { useEffect } from "react";
import { NavLink, useLocation } from "react-router-dom";

import CaseWorkbench from "../../cases/CaseWorkbench";
import ImageUploader from "../ImageUploader";
import ResultPanel from "../ResultPanel";
import { useModuleContext } from "./ModuleShell";

export default function ChapterLabStep() {
  const { chapter, datasets, datasetId, selectDataset, cases, casesLoading, casesError, activeCaseId, setActiveCaseId } =
    useModuleContext();
  const location = useLocation();

  const chapterDatasets = datasets.filter((item) => item.chapter === chapter.id);
  const hasChapterDatasets = chapterDatasets.length > 0;
  const activeCase = cases.find((item) => item.id === activeCaseId) ?? null;

  // 支持 /chapters/:id/lab#case-xxx 直达案例
  useEffect(() => {
    const hash = location.hash.replace(/^#/, "");
    if (!hash.startsWith("case-")) return;
    const caseId = hash.slice("case-".length);
    if (cases.some((item) => item.id === caseId)) setActiveCaseId(caseId);
  }, [location.hash, cases, setActiveCaseId]);

  return (
    <section className="space-y-4">
      <div>
        <h2 className="text-xl font-semibold text-slate-900 dark:text-white">交互实验</h2>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          选择数据集与案例，调节参数后观察结果；训练与模型对比见“训练与结果”页。
        </p>
      </div>

      <div className="grid gap-4 rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900 md:grid-cols-2">
        {hasChapterDatasets ? (
          <label className="text-sm">
            <span className="text-slate-500 dark:text-slate-400">数据集</span>
            <select
              value={datasetId ?? ""}
              onChange={(event) => selectDataset(event.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              {chapterDatasets.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <div className="text-sm">
            <span className="text-slate-500 dark:text-slate-400">数据集</span>
            <p className="mt-1.5 rounded-lg bg-slate-50 px-3 py-2 text-xs leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
              本章案例使用合成视频或实验原始数据，不依赖数据集下载；相关真实结果见「实验七真实结果面板」。
            </p>
          </div>
        )}
        <div className="text-sm">
          <span className="text-slate-500 dark:text-slate-400">输入图片</span>
          <div className="mt-1.5">
            <ImageUploader />
          </div>
        </div>
      </div>

      {casesError && (
        <p className="rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:bg-rose-900/30 dark:text-rose-300">
          {casesError}
        </p>
      )}

      <div className="flex flex-wrap gap-2">
        {cases.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setActiveCaseId(item.id)}
            className={[
              "rounded-full border px-4 py-1.5 text-sm font-medium transition-all duration-200",
              item.id === activeCaseId
                ? "border-transparent bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-glow"
                : "border-slate-200 bg-white text-slate-600 hover:-translate-y-0.5 hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-brand-700 dark:hover:text-brand-200",
            ].join(" ")}
          >
            {item.name}
          </button>
        ))}
        {cases.length === 0 && !casesError && (
          <p className="text-sm text-slate-400">{casesLoading ? "案例加载中…" : "该章节暂未登记交互案例。"}</p>
        )}
      </div>

      {activeCase && (
        <div className="flex justify-end">
          <NavLink
            to={`/chapters/${chapter.id}/case/${activeCase.id}`}
            className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-300"
          >
            在独立页打开「{activeCase.name}」→
          </NavLink>
        </div>
      )}

      {activeCase ? (
        <CaseWorkbench key={activeCase.id} meta={activeCase} />
      ) : (
        <ResultPanel title="案例工作台" hint="从上方选择一个案例开始。" />
      )}
    </section>
  );
}
