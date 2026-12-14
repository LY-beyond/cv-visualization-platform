import { chapterMechanisms } from "../../chapters/mechanism";
import Diagram from "../../chapters/mechanism/diagrams";
import Formula from "../../viz/Formula";
import { useModuleContext } from "./ModuleShell";

/** 渲染一个算法专题：点题 → 流程 → 讲解 → 公式 → 课件图 → 出处。 */
function MechanismArticle({ index, section }: { index: number; section: (typeof chapterMechanisms)[string][number] }) {
  return (
    <article
      id={`algo-${section.id}`}
      data-testid={`algo-${section.id}`}
      className="scroll-mt-24 overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
    >
      {/* 标题 + 一句话点题 */}
      <header className="border-b border-slate-100 px-4 py-4 dark:border-slate-800 sm:px-5">
        <div className="flex items-start gap-3">
          <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-brand-500 to-violet-500 text-xs font-bold text-white shadow-sm">
            {String(index + 1).padStart(2, "0")}
          </span>
          <div className="min-w-0">
            <h3 className="text-base font-semibold text-slate-900 dark:text-white">{section.title}</h3>
            <p className="mt-1.5 rounded-lg bg-brand-50 px-3 py-2 text-sm leading-relaxed text-brand-800 dark:bg-brand-900/25 dark:text-brand-200">
              {section.takeaway}
            </p>
          </div>
        </div>
      </header>

      <div className="space-y-5 px-4 py-4 dark:border-slate-800 sm:px-5">
        {/* 流程步骤条 */}
        {section.pipeline && section.pipeline.length >= 2 && (
          <div>
            <p className="mb-2 text-xs font-semibold text-slate-500 dark:text-slate-400">算法流程</p>
            <ol className="flex flex-wrap items-stretch gap-x-1.5 gap-y-2">
              {section.pipeline.map((step, stepIndex) => (
                <li key={step} className="flex items-center gap-1.5">
                  <span className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800/70 dark:text-slate-200">
                    <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-brand-600 text-[10px] font-bold text-white">
                      {stepIndex + 1}
                    </span>
                    {step}
                  </span>
                  {stepIndex < section.pipeline!.length - 1 && (
                    <span aria-hidden="true" className="text-slate-300 dark:text-slate-600">
                      →
                    </span>
                  )}
                </li>
              ))}
            </ol>
          </div>
        )}

        {/* 详细讲解 */}
        <div className="space-y-2.5">
          {section.paragraphs.map((paragraph, pIndex) => (
            <p key={pIndex} className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
              {paragraph}
            </p>
          ))}
        </div>

        {/* 关键公式 */}
        {section.formulas && section.formulas.length > 0 && (
          <div>
            <p className="mb-2 text-xs font-semibold text-slate-500 dark:text-slate-400">关键公式</p>
            <div className="grid gap-2 sm:grid-cols-2">
              {section.formulas.map((formula) => (
                <div
                  key={formula.name}
                  className="rounded-xl border border-slate-200 bg-slate-50/70 px-3 py-2.5 dark:border-slate-700 dark:bg-slate-800/50"
                >
                  <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">{formula.name}</p>
                  <div className="mt-1.5">
                    <Formula latex={formula.latex} fallback={formula.expression} className="text-brand-800 dark:text-brand-200" />
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{formula.note}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* 配图 + 解读 + 来源 */}
        {section.figures && section.figures.length > 0 && (
          <div className={`grid gap-4 ${section.figures.length > 1 ? "lg:grid-cols-2" : ""}`}>
            {section.figures.map((figure) => (
              <figure
                key={figure.caption}
                className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900"
              >
                {figure.src ? (
                  <img src={figure.src} alt={figure.caption} loading="lazy" className="w-full bg-white object-contain" />
                ) : figure.diagram ? (
                  <div className="border-b border-slate-100 bg-slate-50/70 px-3 py-3 dark:border-slate-800 dark:bg-slate-800/30">
                    <div className="overflow-x-auto">
                      <div className="min-w-[520px]">
                        <Diagram spec={figure.diagram} />
                      </div>
                    </div>
                    <p className="mt-1.5 text-[10px] text-slate-400 dark:text-slate-500 lg:hidden">
                      示意图可左右滑动查看完整内容
                    </p>
                  </div>
                ) : null}
                <figcaption className="px-3 py-2.5">
                  <p className="text-xs font-medium text-slate-600 dark:text-slate-300">{figure.caption}</p>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{figure.explanation}</p>
                  <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400 dark:text-slate-500">
                    图示来源：{figure.source ?? "课程课件"}
                  </p>
                </figcaption>
              </figure>
            ))}
          </div>
        )}

        {/* 论文出处 */}
        <div>
          <p className="mb-1.5 text-xs font-semibold text-slate-500 dark:text-slate-400">参考文献</p>
          <ul className="space-y-1">
            {section.sources.map((source) => (
              <li key={source.label} className="text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                ·{" "}
                {source.link ? (
                  <a
                    href={source.link}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="text-brand-600 underline decoration-brand-300 underline-offset-2 hover:text-brand-700 dark:text-brand-300 dark:hover:text-brand-200"
                  >
                    {source.label}
                    <span aria-hidden="true"> ↗</span>
                  </a>
                ) : (
                  <span>{source.label}</span>
                )}
                {source.note && <span className="text-slate-400 dark:text-slate-500">（{source.note}）</span>}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </article>
  );
}

export default function ChapterMechanismStep() {
  const { chapter } = useModuleContext();
  const sections = chapterMechanisms[chapter.id] ?? [];

  if (sections.length === 0) {
    // 兜底：没有整理过算法拆解的章节退回课件结构图网格
    const figures = chapter.figures ?? [];
    return (
      <section>
        <div className="mb-5">
          <h2 className="text-xl font-semibold text-slate-900 dark:text-white">课件结构图</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            从课程课件提取的结构图与示意图，离线环境同样可用。
          </p>
        </div>
        {figures.length > 0 ? (
          <div className="grid gap-4 md:grid-cols-2">
            {figures.map((figure) => (
              <figure
                key={figure.src}
                className="overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
              >
                <img src={figure.src} alt={figure.caption} loading="lazy" className="w-full bg-white object-contain" />
                <figcaption className="border-t border-slate-100 px-3 py-2 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  {figure.caption}
                </figcaption>
              </figure>
            ))}
          </div>
        ) : (
          <div className="section-card border-dashed text-center">
            <p className="text-sm text-slate-500 dark:text-slate-400">本章暂未整理结构图，可先完成前两步。</p>
          </div>
        )}
      </section>
    );
  }

  return (
    <section>
      <div className="mb-5">
        <h2 className="text-xl font-semibold text-slate-900 dark:text-white">算法拆解</h2>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          每个算法按「一句话点题 → 流程 → 逐步讲解 → 关键公式 → 课件配图 → 论文出处」展开；图示来自课程课件，讲解结合原始论文整理，链接可直接查看论文原文。
        </p>
      </div>
      <div className="space-y-5">
        {sections.map((section, index) => (
          <MechanismArticle key={section.id} index={index} section={section} />
        ))}
      </div>
    </section>
  );
}
