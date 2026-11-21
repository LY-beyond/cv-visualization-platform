import { useEffect } from "react";
import { Link } from "react-router-dom";

import { activeChapters, chapterSteps } from "../chapters/config";
import { learningLevels } from "../chapters/learningPath";
import { labs } from "../data/labs";
import { useDatasetStore } from "../stores/datasetStore";
import { useModelStore } from "../stores/modelStore";
import { useProgressStore } from "../stores/progressStore";

export default function HomePage() {
  const { items: datasets, load: loadDatasets } = useDatasetStore();
  const { items: models, load: loadModels } = useModelStore();
  const visitedChapters = useProgressStore((state) => state.visitedChapters);

  useEffect(() => {
    void loadDatasets();
    void loadModels();
  }, [loadDatasets, loadModels]);

  const stats = [
    { label: "课程模块", value: activeChapters.length, hint: "每个模块 2–4 步", color: "from-brand-500 to-violet-500" },
    { label: "学习关卡", value: learningLevels.length, hint: "按前置关系组织", color: "from-violet-500 to-accent-500" },
    { label: "注册数据集", value: datasets.length || "—", hint: "可平滑扩展大数据集", color: "from-accent-500 to-amber-400" },
    { label: "注册模型", value: models.length || "—", hint: "现场训练 / 预训练 / 结构展示", color: "from-emerald-500 to-teal-500" },
  ];

  return (
    <div className="space-y-12">
      {/* Hero 区 */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-200 bg-gradient-brand-soft p-8 shadow-card dark:border-slate-800 dark:from-slate-900 dark:via-slate-900 dark:to-slate-950 lg:p-12">
        {/* 装饰光团 */}
        <div className="pointer-events-none absolute -left-16 -top-16 h-64 w-64 rounded-full bg-gradient-to-br from-brand-300/30 to-violet-300/20 blur-3xl dark:from-brand-700/20 dark:to-violet-700/10" />
        <div className="pointer-events-none absolute -right-12 top-10 h-48 w-48 rounded-full bg-gradient-to-br from-accent-400/20 to-brand-400/20 blur-3xl dark:from-accent-700/10 dark:to-brand-700/10" />
        <div className="pointer-events-none absolute bottom-0 right-1/3 h-32 w-32 rounded-full bg-gradient-to-br from-violet-300/25 to-transparent blur-2xl dark:from-violet-700/15" />

        <div className="relative">
          <div className="flex items-center gap-2">
            <span className="inline-flex h-2 w-2 rounded-full bg-gradient-to-br from-brand-500 to-violet-500 animate-pulse-glow" />
            <p className="text-xs font-bold uppercase tracking-[0.25em] text-gradient-brand">
              Computer Vision Course Project
            </p>
          </div>
          <h1 className="mt-3 max-w-3xl text-3xl font-extrabold leading-tight text-slate-900 dark:text-white lg:text-5xl">
            <span className="text-gradient-brand">计算机视觉</span>
            <span className="text-slate-900 dark:text-white"> 交互式教学可视化平台</span>
          </h1>
          <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-600 dark:text-slate-300 lg:text-base">
            每个模块拆成「概念与公式 → 算法拆解 → 交互实验 → 训练与结果」，按前置关系推进，一步只做一件事。
          </p>

          {/* 统计卡片 */}
          <div className="mt-8 grid grid-cols-2 gap-4 lg:grid-cols-4">
            {stats.map((stat) => (
              <div
                key={stat.label}
                className="group relative overflow-hidden rounded-2xl border border-white/60 bg-white/70 p-5 shadow-soft backdrop-blur-sm transition-all duration-300 ease-smooth hover:-translate-y-1 hover:shadow-card-hover dark:border-slate-800/60 dark:bg-slate-900/70"
              >
                {/* 渐变装饰条 */}
                <div className={`absolute inset-x-0 top-0 h-1 bg-gradient-to-r ${stat.color} opacity-80`} />
                <p className={`text-3xl font-extrabold bg-gradient-to-r ${stat.color} bg-clip-text text-transparent`}>
                  {stat.value}
                </p>
                <p className="mt-1 text-sm font-semibold text-slate-700 dark:text-slate-200">{stat.label}</p>
                <p className="mt-0.5 text-xs text-slate-400">{stat.hint}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* 课程模块 */}
      <section>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-slate-900 dark:text-white">
              <span className="text-gradient-brand">课程模块</span>
            </h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              共 {activeChapters.length} 个模块，卡片上标注了步骤与前置模块。
            </p>
          </div>
          <Link to="/path" className="btn-ghost !px-3 !py-1.5 !text-xs">按学习路径查看</Link>
        </div>

        <div className="mt-5 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {activeChapters.map((chapter) => {
            const steps = chapterSteps(chapter);
            const prerequisites = (chapter.requires ?? []).flatMap((id) => {
              const item = activeChapters.find((candidate) => candidate.id === id);
              return item ? [item] : [];
            });
            const prerequisitesDone =
              prerequisites.length > 0 && prerequisites.every((item) => visitedChapters.includes(item.id));
            const visited = visitedChapters.includes(chapter.id);

            return (
              <Link key={chapter.id} to={`/chapters/${chapter.id}`} className="group card-interactive flex flex-col p-5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-bold tracking-wider text-gradient-brand">
                    MODULE {chapter.order}
                  </span>
                  <span className="flex items-center gap-1.5">
                    {visited && (
                      <span className="badge bg-emerald-50 text-emerald-600 dark:bg-emerald-900/30 dark:text-emerald-300">
                        已访问
                      </span>
                    )}
                    <span className="badge bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                      {steps.length} 步
                    </span>
                  </span>
                </div>
                <h3 className="mt-2 text-lg font-bold text-slate-900 transition-colors duration-200 group-hover:text-gradient-brand dark:text-white">
                  {chapter.title}
                </h3>
                <p className="text-xs text-slate-400">{chapter.subtitle}</p>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {steps.map((step) => (
                    <span
                      key={step.key}
                      className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400"
                    >
                      {step.label}
                    </span>
                  ))}
                </div>
                <p className="mt-3 line-clamp-2 text-sm leading-relaxed text-slate-500 dark:text-slate-400">
                  {chapter.description}
                </p>
                <div className="mt-auto flex items-center justify-between gap-2 pt-4 text-xs">
                  {prerequisites.length === 0 ? (
                    <span className="text-slate-400">无前置要求</span>
                  ) : prerequisitesDone ? (
                    <span className="text-emerald-600 dark:text-emerald-300">前置已完成</span>
                  ) : (
                    <span className="text-amber-600 dark:text-amber-300">
                      建议先学：{prerequisites.map((item) => item.order).join(" · ")}
                    </span>
                  )}
                  <span className="font-medium text-brand-600 dark:text-brand-300">进入模块 →</span>
                </div>
              </Link>
            );
          })}
        </div>
      </section>

      {/* 其他入口 */}
      <section>
        <div className="mb-5">
          <h2 className="text-2xl font-bold text-slate-900 dark:text-white">
            <span className="text-gradient-brand">其他入口</span>
          </h2>
        </div>
        <div className="grid gap-4 md:grid-cols-3">
          <Link to="/path" className="card-interactive p-5">
            <p className="font-mono text-xs text-slate-400">PATH</p>
            <p className="mt-1 text-base font-semibold text-slate-900 dark:text-white">学习路径</p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {learningLevels.length} 个关卡，把案例按前置关系串起来。
            </p>
          </Link>
          <Link to="/graph" className="card-interactive p-5">
            <p className="font-mono text-xs text-slate-400">GRAPH</p>
            <p className="mt-1 text-base font-semibold text-slate-900 dark:text-white">知识图谱</p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">查看模块、任务与模型之间的依赖关系。</p>
          </Link>
          <Link to="/labs" className="card-interactive p-5">
            <p className="font-mono text-xs text-slate-400">LABS</p>
            <p className="mt-1 text-base font-semibold text-slate-900 dark:text-white">上机实验中心</p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {labs.length} 次上机实验的过程与结果图。
            </p>
          </Link>
        </div>
      </section>
    </div>
  );
}
