import { useModuleContext } from "./ModuleShell";

export default function ChapterMechanismStep() {
  const { chapter } = useModuleContext();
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
              <img
                src={figure.src}
                alt={figure.caption}
                loading="lazy"
                className="w-full bg-white object-contain"
              />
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
