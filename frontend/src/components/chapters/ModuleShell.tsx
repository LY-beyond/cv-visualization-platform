import { useEffect, useMemo, useState } from "react";
import {
  Link,
  Navigate,
  NavLink,
  Outlet,
  useLocation,
  useNavigate,
  useOutletContext,
  useParams,
} from "react-router-dom";

import { ApiError, api } from "../../api/client";
import type { CaseMeta, DatasetMeta, ModelMeta } from "../../api/types";
import {
  activeChapters,
  chapterSteps,
  findChapter,
  type ChapterConfig,
  type ChapterStepKey,
} from "../../chapters/config";
import { useDatasetStore } from "../../stores/datasetStore";
import { useModelStore } from "../../stores/modelStore";
import { useProgressStore } from "../../stores/progressStore";

/** 子页通过 Outlet context 共享本章数据，避免每个子页各拉一遍接口。 */
export interface ModuleContext {
  chapter: ChapterConfig;
  datasets: DatasetMeta[];
  datasetId: string | null;
  selectDataset: (id: string) => void;
  cases: CaseMeta[];
  casesLoading: boolean;
  casesError: string | null;
  activeCaseId: string | null;
  setActiveCaseId: (id: string) => void;
  models: ModelMeta[];
}

export function useModuleContext(): ModuleContext {
  return useOutletContext<ModuleContext>();
}

const STEP_KEYS: ChapterStepKey[] = ["concept", "mechanism", "lab", "train"];

export default function ModuleShell() {
  const { chapterId } = useParams();
  const chapter = findChapter(chapterId);
  const location = useLocation();
  const navigate = useNavigate();

  const { items: datasets, currentId: datasetId, load: loadDatasets, select: selectDataset } = useDatasetStore();
  const { items: models, load: loadModels } = useModelStore();
  const visitChapter = useProgressStore((state) => state.visitChapter);

  const [cases, setCases] = useState<CaseMeta[]>([]);
  const [casesLoading, setCasesLoading] = useState(true);
  const [activeCaseId, setActiveCaseId] = useState<string | null>(null);
  const [casesError, setCasesError] = useState<string | null>(null);

  const steps = useMemo(() => (chapter ? chapterSteps(chapter) : []), [chapter]);
  const segments = location.pathname.split("/").filter(Boolean);
  // 案例独立页 /chapters/:id/case/:caseId 归属交互实验步，导航高亮仍落在实验页
  const isCaseRoute = segments.length >= 2 && segments[segments.length - 2] === "case";
  const stepSegment = isCaseRoute ? "lab" : segments[segments.length - 1] ?? "";
  const matched = steps.find((step) => step.key === stepSegment);
  // 模块首页：路径停在 /chapters/:id，不指向任何子页
  const isHome = !matched && !STEP_KEYS.includes(stepSegment as ChapterStepKey);
  const currentIndex = matched ? steps.indexOf(matched) : -1;
  const currentStep = matched ?? null;
  const isUnknownStep = STEP_KEYS.includes(stepSegment as ChapterStepKey) && !matched;

  useEffect(() => {
    void loadDatasets();
    void loadModels();
  }, [loadDatasets, loadModels]);

  // 记录模块访问，供首页与前置模块显示完成状态
  useEffect(() => {
    if (chapter) visitChapter(chapter.id);
  }, [chapter, visitChapter]);

  // 数据集是全局选择；切换章节时收敛到本章数据集，避免训练面板拿到别章的数据集
  useEffect(() => {
    if (!chapter || chapter.status !== "active") return;
    const scoped = datasets.filter((item) => item.chapter === chapter.id);
    const candidates = scoped.length > 0 ? scoped : datasets;
    if (candidates.length === 0) return;
    if (datasetId && candidates.some((item) => item.id === datasetId)) return;
    selectDataset(candidates[0].id);
  }, [chapter, datasets, datasetId, selectDataset]);

  useEffect(() => {
    if (!chapter || chapter.status !== "active") return;
    setCasesError(null);
    setCasesLoading(true);
    api.cases
      .list(chapter.id)
      .then((items) => {
        setCases(items);
        setActiveCaseId(items[0]?.id ?? null);
      })
      .catch((error) => {
        setCases([]);
        setCasesError(error instanceof ApiError ? error.message : "案例列表加载失败");
      })
      .finally(() => setCasesLoading(false));
  }, [chapter]);

  // 老链接 /chapters/:id#case-xxx 落到任意子页时，统一转到交互实验页
  useEffect(() => {
    if (!chapter || !location.hash.startsWith("#case-")) return;
    if (!chapterSteps(chapter).some((step) => step.key === "lab")) return;
    if (matched?.key === "lab") return;
    navigate(`/chapters/${chapter.id}/lab${location.hash}`, { replace: true });
  }, [chapter, location.hash, matched, navigate]);

  if (!chapter) {
    return (
      <div className="section-card text-center">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-white">章节不存在</h2>
        <Link to="/" className="mt-3 inline-block text-sm text-brand-600 hover:underline">
          返回首页
        </Link>
      </div>
    );
  }

  if (chapter.status === "planned") {
    return (
      <div className="space-y-6">
        <header>
          <p className="font-mono text-xs text-slate-500 dark:text-slate-400">{chapter.order}</p>
          <h1 className="mt-1 text-3xl font-bold text-slate-900 dark:text-white">{chapter.title}</h1>
          <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">{chapter.description}</p>
        </header>
        <div className="section-card border-dashed text-center">
          <p className="text-sm font-medium text-slate-600 dark:text-slate-300">本期不实现，架构中保留扩展入口</p>
          <p className="mt-2 text-xs text-slate-400">
            后续按“新增章节”步骤补充导航、页面模板、数据集与案例注册即可接入。
          </p>
          <Link to="/" className="mt-4 inline-block text-sm text-brand-600 hover:underline">
            返回首页
          </Link>
        </div>
      </div>
    );
  }

  if (isUnknownStep) {
    return <Navigate to={`/chapters/${chapter.id}/${steps[0].key}`} replace />;
  }

  const prevStep = currentIndex > 0 ? steps[currentIndex - 1] : null;
  const nextStep = currentStep && currentIndex < steps.length - 1 ? steps[currentIndex + 1] : null;
  const chapterIndex = activeChapters.findIndex((item) => item.id === chapter.id);
  const nextChapter = chapterIndex >= 0 ? activeChapters[chapterIndex + 1] : undefined;

  const context: ModuleContext = {
    chapter,
    datasets,
    datasetId,
    selectDataset,
    cases,
    casesLoading,
    casesError,
    activeCaseId,
    setActiveCaseId,
    models,
  };

  return (
    <div className="space-y-8">
      <nav className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
        <Link to="/" className="transition-colors hover:text-brand-600">
          课程地图
        </Link>
        <span>/</span>
        {isHome ? (
          <span className="text-slate-600 dark:text-slate-300">
            {chapter.order} {chapter.title}
          </span>
        ) : (
          <>
            <Link to={`/chapters/${chapter.id}`} className="transition-colors hover:text-brand-600">
              {chapter.order} {chapter.title}
            </Link>
            <span>/</span>
            <span className="text-slate-600 dark:text-slate-300">{currentStep?.label}</span>
          </>
        )}
      </nav>

      <header className="relative overflow-hidden rounded-3xl border border-slate-200 bg-gradient-brand-soft p-6 shadow-card dark:border-slate-800 dark:from-slate-900 dark:via-slate-900 dark:to-slate-950 lg:p-8">
        <div className="pointer-events-none absolute -right-10 -top-10 h-40 w-40 rounded-full bg-gradient-to-br from-brand-300/30 to-violet-300/20 blur-3xl dark:from-brand-700/20 dark:to-violet-700/10" />

        <div className="relative">
          <div className="flex flex-wrap items-center gap-3">
            <span className="font-mono text-xs font-bold tracking-wider text-gradient-brand">
              MODULE {chapter.order}
            </span>
            <span className="badge bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-sm">
              {currentStep ? currentStep.badge : "模块导览"}
            </span>
            <span className="badge bg-white/70 text-slate-500 dark:bg-slate-800/70 dark:text-slate-300">
              {currentStep ? `第 ${currentIndex + 1} / ${steps.length} 步` : `共 ${steps.length} 步`}
            </span>
          </div>
          <h1 className="mt-3 text-3xl font-extrabold leading-tight text-slate-900 dark:text-white lg:text-4xl">
            <span className="text-gradient-brand">{chapter.title}</span>
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">{chapter.subtitle}</p>
          <p className="mt-3 max-w-3xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            {chapter.description}
          </p>
        </div>
      </header>

      <nav className="rounded-2xl border border-slate-200 bg-white p-2 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <ol className="flex flex-wrap items-center gap-2">
          {steps.map((step, index) => {
            const active = step.key === currentStep?.key;
            return (
              <li key={step.key} className="flex-1">
                <NavLink
                  to={`/chapters/${chapter.id}/${step.key}`}
                  className={[
                    "flex items-center justify-center gap-2 rounded-xl px-3 py-2 text-sm font-medium transition-all duration-200",
                    active
                      ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-glow"
                      : "text-slate-600 hover:bg-slate-50 hover:text-brand-600 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-brand-200",
                  ].join(" ")}
                >
                  <span className={active ? "font-mono text-xs text-white/80" : "font-mono text-xs text-slate-500 dark:text-slate-400"}>
                    {String(index + 1).padStart(2, "0")}
                  </span>
                  <span className="truncate">{step.label}</span>
                </NavLink>
              </li>
            );
          })}
        </ol>
      </nav>

      {currentStep && (
        <p className="text-sm text-slate-500 dark:text-slate-400">
          <span className="font-medium text-slate-700 dark:text-slate-200">本步目标：</span>
          {currentStep.goal}
        </p>
      )}

      <Outlet context={context} />

      {currentStep && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-6 dark:border-slate-800">
          {prevStep ? (
            <NavLink
              to={`/chapters/${chapter.id}/${prevStep.key}`}
              className="rounded-xl border border-slate-200 px-4 py-2 text-sm text-slate-600 transition-all duration-200 hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300 dark:hover:border-brand-700 dark:hover:text-brand-200"
            >
              ← 上一步：{prevStep.label}
            </NavLink>
          ) : (
            <NavLink
              to={`/chapters/${chapter.id}`}
              className="rounded-xl border border-slate-200 px-4 py-2 text-sm text-slate-600 transition-all duration-200 hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300 dark:hover:border-brand-700 dark:hover:text-brand-200"
            >
              ← 回模块首页
            </NavLink>
          )}
          {nextStep ? (
            <NavLink
              to={`/chapters/${chapter.id}/${nextStep.key}`}
              className="rounded-xl bg-gradient-to-r from-brand-500 to-violet-500 px-4 py-2 text-sm font-medium text-white shadow-glow transition-all duration-200 hover:-translate-y-0.5"
            >
              下一步：{nextStep.label} →
            </NavLink>
          ) : nextChapter ? (
            <NavLink
              to={`/chapters/${nextChapter.id}`}
              className="rounded-xl bg-gradient-to-r from-brand-500 to-violet-500 px-4 py-2 text-sm font-medium text-white shadow-glow transition-all duration-200 hover:-translate-y-0.5"
            >
              下一模块：{nextChapter.title} →
            </NavLink>
          ) : (
            <span />
          )}
        </div>
      )}
    </div>
  );
}
