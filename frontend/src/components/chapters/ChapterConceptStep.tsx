import KnowledgeCard from "../KnowledgeCard";
import Formula from "../../viz/Formula";
import { useModuleContext } from "./ModuleShell";

export default function ChapterConceptStep() {
  const { chapter } = useModuleContext();

  return (
    <div className="space-y-10">
      <section>
        <div className="mb-5">
          <h2 className="text-xl font-semibold text-slate-900 dark:text-white">知识点讲解</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">文案依据课程课件整理，可按章补充结构图与公式。</p>
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          {chapter.knowledge.map((block, index) => (
            <KnowledgeCard key={block.title} index={index} title={block.title} points={block.points} />
          ))}
        </div>
      </section>

      {chapter.formulas && chapter.formulas.length > 0 && (
        <section>
          <div className="mb-5">
            <h2 className="text-xl font-semibold text-slate-900 dark:text-white">核心公式</h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">公式表述依据课程课件整理。</p>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            {chapter.formulas.map((formula) => (
              <div key={formula.name} className="section-card">
                <p className="text-sm font-semibold text-slate-800 dark:text-slate-100">{formula.name}</p>
                <div className="mt-2 rounded-lg bg-slate-50 px-3 py-2 text-sm text-brand-700 dark:bg-slate-800/60 dark:text-brand-300">
                  <Formula latex={formula.latex} fallback={formula.expression} />
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{formula.note}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {chapter.table && (
        <section>
          <div className="mb-5">
            <h2 className="text-xl font-semibold text-slate-900 dark:text-white">{chapter.table.title}</h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">对比结论依据课程课件表述整理。</p>
          </div>
          <div className="section-card overflow-x-auto">
            <table className="w-full min-w-[560px] border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-700">
                  {chapter.table.columns.map((column) => (
                    <th
                      key={column}
                      className="px-3 py-2 text-left font-medium text-slate-600 dark:text-slate-300"
                    >
                      {column}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {chapter.table.rows.map((row) => (
                  <tr key={row[0]} className="border-b border-slate-100 last:border-0 dark:border-slate-800">
                    {row.map((cell, cellIndex) => (
                      <td
                        key={`${row[0]}-${cellIndex}`}
                        className={[
                          "px-3 py-2 align-top",
                          cellIndex === 0
                            ? "font-medium text-slate-700 dark:text-slate-200"
                            : "text-slate-600 dark:text-slate-300",
                        ].join(" ")}
                      >
                        {cell}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
