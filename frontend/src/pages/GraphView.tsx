import { useCallback, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import { activeChapters } from "../chapters/config";
import { findLevel, learningLevels, learningWorlds, type LearningLevel } from "../chapters/learningPath";
import { labs } from "../data/labs";
import { deriveLevelProgress, progressPercent, useProgressStore } from "../stores/progressStore";
import ThemedChart from "../viz/ThemedChart";
import {
  buildGraphModel,
  resolveGraphAction,
  WORLD_COLOR,
  type GraphNode,
  type GraphSource,
} from "./graph/graphModel";
import { buildGraphOption, graphKindText, type GraphLayoutKind } from "./graph/graphOptions";

/** 七次上机实验对应的主章节，用于图谱过滤与连线。 */
const LAB_CHAPTER: Record<string, string> = {
  lab1: "ch1",
  lab2: "ch2",
  lab3: "ch3",
  lab4: "ch4",
  lab5: "ch5",
  lab6: "ch6",
  lab7: "ch6-action",
};

const CASE_BUDGET = 200;

/** 知识图谱：解析 → 图模型 → 布局 → 绘制四段分离，交互与绘制解耦。 */
export default function GraphView() {
  const navigate = useNavigate();
  const progress = useProgressStore();
  const { visitedCases } = progress;
  const [chapterFilter, setChapterFilter] = useState("all");
  const [showCases, setShowCases] = useState(true);
  const [layout, setLayout] = useState<GraphLayoutKind>("force");
  const [selectedLevelId, setSelectedLevelId] = useState<string | null>(null);

  const selectedLevel = selectedLevelId ? findLevel(selectedLevelId) ?? null : null;
  const selectedProgress = selectedLevel ? deriveLevelProgress(selectedLevel, progress) : null;

  const source = useMemo<GraphSource>(() => ({
    chapters: activeChapters.map((chapter) => ({ id: chapter.id, title: chapter.title })),
    levels: learningLevels.map((level) => {
      const derived = deriveLevelProgress(level, progress);
      return {
        id: level.id,
        title: level.title,
        worldId: level.worldId,
        complete: derived.complete,
        prerequisites: level.prerequisites,
        cases: level.cases.map((item) => ({
          caseId: item.caseId,
          label: item.label,
          chapterId: item.chapterId,
        })),
      };
    }),
    labs: labs.map((lab) => ({
      id: lab.id,
      title: lab.title,
      chapterId: LAB_CHAPTER[lab.id] ?? "",
      caseIds: Array.from(new Set(lab.sections.flatMap((section) => section.caseIds ?? []))),
    })),
    visitedCases,
  }), [progress, visitedCases]);

  const model = useMemo(
    () => buildGraphModel(source, { chapterFilter, showCases, caseBudget: CASE_BUDGET }),
    [source, chapterFilter, showCases],
  );

  // 节点数超阈值时自动换确定性布局并关闭动画，避免力导向在大图上来回抖动
  const effectiveLayout: GraphLayoutKind = model.stats.degraded ? "layered" : layout;

  const option = useMemo(
    () => buildGraphOption(model, { layout: effectiveLayout, showCases }),
    [model, effectiveLayout, showCases],
  );

  const activateNode = useCallback((node: GraphNode) => {
    const action = resolveGraphAction(node);
    if (!action) return;
    if (action.kind === "navigate") navigate(action.path);
    else if (action.kind === "filter") setChapterFilter(action.chapterId);
    else setSelectedLevelId(action.levelId);
  }, [navigate]);

  const onEvents = useMemo(
    () => ({
      click: (params: unknown) => {
        const id = (params as { data?: { id?: string } }).data?.id;
        const node = id ? model.nodes.find((item) => item.id === id) : undefined;
        if (node) activateNode(node);
      },
    }),
    [model, activateNode],
  );

  const pathCaseIds = new Set(learningLevels.flatMap((level) => level.cases.map((item) => item.caseId)));
  const browsedCases = Array.from(pathCaseIds).filter((caseId) => visitedCases.includes(caseId)).length;
  const derivedLevels = learningLevels.map((level) => deriveLevelProgress(level, progress));
  const terminalTasks = derivedLevels.reduce((sum, item) => sum + item.terminalTasks, 0);
  const totalTasks = derivedLevels.reduce((sum, item) => sum + item.totalTasks, 0);
  const completedTaskLevels = derivedLevels.filter((item) => item.taskComplete).length;
  const taskLevelCount = derivedLevels.filter((item) => item.totalTasks > 0).length;
  const explorationLevels = derivedLevels.filter((item) => item.totalTasks === 0 && item.explorationComplete).length;

  return (
    <div className="space-y-6">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.2em] text-brand-600">Knowledge Graph</p>
        <h1 className="mt-2 text-2xl font-bold text-slate-900 dark:text-white lg:text-3xl">知识图谱</h1>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          章节、关卡、案例与上机实验构成四层知识网络。支持滚轮缩放与拖拽，点击案例节点进入对应章节实验，点击红色实验节点打开实验档案。
        </p>
      </header>

      <div className="flex flex-wrap items-center gap-3">
        <label className="text-xs text-slate-500 dark:text-slate-400">
          章节
          <select
            value={chapterFilter}
            onChange={(event) => setChapterFilter(event.target.value)}
            className="ml-2 rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
          >
            <option value="all">全部章节</option>
            {activeChapters.map((chapter) => (
              <option key={chapter.id} value={chapter.id}>
                {chapter.title}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
          <input
            type="checkbox"
            checked={showCases}
            onChange={(event) => setShowCases(event.target.checked)}
            className="h-3.5 w-3.5 rounded border-slate-300 text-brand-600"
          />
          显示案例节点
        </label>
        <label className="text-xs text-slate-500 dark:text-slate-400">
          布局
          <select
            value={effectiveLayout}
            onChange={(event) => setLayout(event.target.value as GraphLayoutKind)}
            className="ml-2 rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
          >
            <option value="force">力导向</option>
            <option value="layered">确定性分层</option>
          </select>
        </label>
        <button
          type="button"
          onClick={() => {
            setChapterFilter("all");
            setShowCases(true);
            setLayout("force");
            setSelectedLevelId(null);
          }}
          className="rounded-lg border border-slate-200 px-3 py-1 text-xs text-slate-500 transition-colors hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
        >
          回到全量视图
        </button>
        <span className="badge bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400" data-testid="graph-learning-progress">
          案例浏览 {browsedCases}/{pathCaseIds.size} · {progressPercent(browsedCases, pathCaseIds.size)}%
        </span>
        <span className="badge bg-violet-50 text-violet-600 dark:bg-violet-900/30 dark:text-violet-300">
          任务完成 {terminalTasks}/{totalTasks} 项 · {completedTaskLevels}/{taskLevelCount} 关
        </span>
        <span className="badge bg-emerald-50 text-emerald-600 dark:bg-emerald-900/30 dark:text-emerald-300">
          探索完成 {explorationLevels} 关
        </span>
        <span className="badge bg-amber-50 text-amber-600 dark:bg-amber-900/30 dark:text-amber-300" data-testid="graph-node-budget">
          节点 {model.stats.total}（案例 {model.stats.case} · 折叠 {model.stats.foldedCases}）
        </span>
      </div>

      {(model.stats.foldedCases > 0 || model.stats.degraded) && (
        <p className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800 dark:border-amber-900/60 dark:bg-amber-900/20 dark:text-amber-200">
          {model.stats.foldedCases > 0 && `为控制渲染规模，已折叠 ${model.stats.foldedCases} 个案例节点（预算 ${CASE_BUDGET}）；用章节筛选或关闭案例节点可查看其余内容。`}
          {model.stats.degraded && " 当前节点数超过阈值，已自动切换到确定性分层布局并关闭动画。"}
        </p>
      )}

      <div className="section-card p-2">
        <ThemedChart
          option={option}
          height={560}
          onEvents={onEvents}
          description="章节、关卡、案例与实验的关系图。可直接操作图形，或在下方展开文本节点列表，用 Tab 与回车完成相同导航。"
        />
        <details className="mx-2 mb-2 rounded-lg border border-slate-200 text-xs dark:border-slate-700">
          <summary className="cursor-pointer px-3 py-2 font-medium text-slate-600 dark:text-slate-300">
            使用文本列表浏览图谱（{model.nodes.length} 个节点）
          </summary>
          <p className="px-3 pb-2 leading-relaxed text-slate-500 dark:text-slate-400">
            章节节点用于筛选；关卡节点展开关联案例；案例与实验节点直接进入对应页面。
          </p>
          <ul className="grid max-h-80 gap-2 overflow-y-auto p-3 pt-0 sm:grid-cols-2 lg:grid-cols-3">
            {model.nodes.map((node) => (
              <li key={node.id}>
                <button
                  type="button"
                  onClick={() => activateNode(node)}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-left text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
                >
                  <span className="mr-2 text-slate-400">{graphKindText(node.kind)}</span>
                  {node.name}
                  {node.kind === "case" && node.visited && (
                    <span className="ml-2 text-emerald-600 dark:text-emerald-400">已浏览</span>
                  )}
                </button>
              </li>
            ))}
          </ul>
        </details>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        {learningWorlds.map((world) => (
          <div key={world.id} className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: WORLD_COLOR[world.id] }} />
              <p className="text-sm font-medium text-slate-700 dark:text-slate-200">{world.title}</p>
            </div>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {world.levels.length} 个关卡 ·{" "}
              {world.levels.reduce((total, level) => total + level.cases.length, 0)} 个案例
            </p>
          </div>
        ))}
      </div>

      {selectedLevel && (
        <div className="section-card">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <p className="text-xs text-slate-400">{selectedLevel.worldTitle}</p>
              <h2 className="text-base font-semibold text-slate-900 dark:text-white">{selectedLevel.title}</h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                {selectedLevel.summary}
              </p>
              {selectedProgress && (
                <p className="mt-2 text-xs font-medium text-slate-600 dark:text-slate-300">
                  案例浏览 {selectedProgress.browsed}/{selectedProgress.totalCases} · 成功运行 {selectedProgress.successfulRuns} 次 · 任务 {selectedProgress.terminalTasks}/{selectedProgress.totalTasks}
                  {selectedProgress.complete ? ` · ${selectedProgress.taskComplete ? "任务通过" : "探索完成"}` : ""}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => setSelectedLevelId(null)}
              className="rounded-lg border border-slate-200 px-2 py-1 text-xs text-slate-500 dark:border-slate-700 dark:text-slate-300"
            >
              关闭
            </button>
          </div>
          <LevelCases level={selectedLevel} />
        </div>
      )}
    </div>
  );
}

function LevelCases({ level }: { level: LearningLevel & { worldTitle: string } }) {
  const navigate = useNavigate();
  const { visitedCases } = useProgressStore();
  return (
    <div className="mt-3 flex flex-wrap gap-2">
      {level.cases.map((item) => (
        <button
          key={item.caseId}
          type="button"
          onClick={() => navigate(`/chapters/${item.chapterId}/case/${item.caseId}`)}
          className={[
            "rounded-full border px-2.5 py-1 text-xs transition-colors",
            visitedCases.includes(item.caseId)
              ? "border-emerald-300 text-emerald-700 dark:border-emerald-700 dark:text-emerald-300"
              : "border-slate-200 text-slate-500 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300",
          ].join(" ")}
        >
          {item.label ?? item.caseId}
        </button>
      ))}
    </div>
  );
}
