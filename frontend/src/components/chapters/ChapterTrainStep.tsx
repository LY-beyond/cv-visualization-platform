import ModelCard from "../ModelCard";
import ModelComparison from "../ModelComparison";
import TrainingPanel from "../TrainingPanel";
import ConfusionMatrix from "../../viz/ConfusionMatrix";
import EmbeddingScatter, { type EmbeddingPoint } from "../../viz/EmbeddingScatter";
import ErrorSamples from "../../viz/ErrorSamples";
import TrainingCurve from "../../viz/TrainingCurve";
import TrainingVisuals from "../../viz/TrainingVisuals";
import { useTaskStore } from "../../stores/taskStore";
import { useModuleContext } from "./ModuleShell";

export default function ChapterTrainStep() {
  const { chapter, datasets, datasetId, selectDataset, models } = useModuleContext();
  const { metrics, evaluation, current } = useTaskStore();

  const chapterDatasets = datasets.filter((item) => item.chapter === chapter.id);
  const visibleDatasets = chapterDatasets.length > 0 ? chapterDatasets : datasets;
  const visibleModels = models.filter((item) => item.chapter === chapter.id);
  // 可训练/预训练模型优先展示，最新模型卡（结构展示）折叠为参考清单，避免页面过长
  const primaryModels = visibleModels.filter((item) => item.level !== "structure");
  const referenceModels = visibleModels.filter((item) => item.level === "structure");
  const embeddingPoints: EmbeddingPoint[] = (evaluation?.embedding ?? []).flatMap((point) => {
    const x = Number(point.x);
    const y = Number(point.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return [];
    return [{ x, y, label: String(point.label ?? "未知") }];
  });
  // GAN 等无监督任务没有分类评估，历史接口可能返回空对象，需与“有评估”区分
  const hasEvaluation = Boolean(evaluation?.task_id);
  const hasTrainable = visibleModels.some((model) => model.level === "trainable");

  return (
    <div className="space-y-10">
      {hasTrainable ? (
        <section>
          <TrainingPanel
            datasets={visibleDatasets}
            datasetId={datasetId}
            onDatasetChange={selectDataset}
            models={visibleModels}
          />
        </section>
      ) : (
        <div className="section-card border-dashed text-center">
          <p className="text-sm text-slate-500 dark:text-slate-400">本章暂无可训练模型，可直接使用交互实验页的预训练推理。</p>
        </div>
      )}

      <section>
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold text-slate-900 dark:text-white">结果展示</h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              训练曲线随 SSE 实时更新，训练结束后展示混淆矩阵、错误样例与特征投影。
            </p>
          </div>
          {hasEvaluation && evaluation && (
            <div className="flex flex-wrap gap-2">
              {evaluation.map50 != null ? (
                <>
                  <span className="badge bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-sm">
                    mAP@0.5 {(evaluation.map50 * 100).toFixed(2)}%
                  </span>
                  {evaluation.precision != null && (
                    <span className="badge bg-gradient-to-r from-slate-100 to-slate-200 text-slate-600 dark:from-slate-800 dark:to-slate-700 dark:text-slate-300">
                      精确率 {(evaluation.precision * 100).toFixed(2)}%
                    </span>
                  )}
                  {evaluation.recall != null && (
                    <span className="badge bg-gradient-to-r from-slate-100 to-slate-200 text-slate-600 dark:from-slate-800 dark:to-slate-700 dark:text-slate-300">
                      召回率 {(evaluation.recall * 100).toFixed(2)}%
                    </span>
                  )}
                </>
              ) : evaluation.pck != null ? (
                <span className="badge bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-sm">
                  PCK@0.2 {(evaluation.pck * 100).toFixed(2)}%
                </span>
              ) : (
                <>
                  <span className="badge bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-sm">
                    Top-1 {(((evaluation.accuracy ?? 0) * 100)).toFixed(2)}%
                  </span>
                  {evaluation.top5_accuracy != null && (
                    <span className="badge bg-gradient-to-r from-slate-100 to-slate-200 text-slate-600 dark:from-slate-800 dark:to-slate-700 dark:text-slate-300">
                      Top-5 {(evaluation.top5_accuracy * 100).toFixed(2)}%
                    </span>
                  )}
                </>
              )}
              {evaluation.map50 == null && evaluation.pck == null && (
                <span className="badge bg-gradient-to-r from-rose-500 to-orange-400 text-white shadow-sm">
                  错分 {evaluation?.error_samples?.length ?? 0} 例
                </span>
              )}
            </div>
          )}
        </div>
        <div className={hasEvaluation ? "grid gap-4 lg:grid-cols-3" : "grid gap-4"}>
          <div className="section-card">
            <p className="mb-2 text-sm font-medium text-slate-700 dark:text-slate-200">训练曲线</p>
            <TrainingCurve data={metrics} />
          </div>
          {hasEvaluation && (
            <div className="section-card">
              <p className="mb-2 text-sm font-medium text-slate-700 dark:text-slate-200">混淆矩阵</p>
              <ConfusionMatrix
                matrix={evaluation?.confusion_matrix ?? []}
                classNames={evaluation?.class_names ?? []}
              />
            </div>
          )}
          {hasEvaluation && (
            <div className="section-card">
              <p className="mb-2 text-sm font-medium text-slate-700 dark:text-slate-200">特征嵌入投影</p>
              <EmbeddingScatter points={embeddingPoints} />
            </div>
          )}
        </div>
        <div className="section-card mt-4">
          <p className="mb-3 text-sm font-medium text-slate-700 dark:text-slate-200">逐轮训练样例</p>
          <TrainingVisuals data={metrics} />
        </div>
        {hasEvaluation && (
          <div className="section-card mt-4">
            <p className="mb-3 text-sm font-medium text-slate-700 dark:text-slate-200">错误样例</p>
            <ErrorSamples samples={evaluation?.error_samples ?? []} />
          </div>
        )}
      </section>

      {hasTrainable && datasetId && (
        <section>
          <ModelComparison
            datasetId={datasetId}
            refreshKey={`${current?.id ?? ""}:${current?.state ?? ""}:${evaluation?.task_id ?? ""}:${datasetId}`}
          />
        </section>
      )}

      {visibleModels.length > 0 && (
        <section>
          <div className="mb-5">
            <h2 className="text-xl font-semibold text-slate-900 dark:text-white">关联模型</h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">模型卡片信息来自后端注册表。</p>
          </div>
          {primaryModels.length > 0 && (
            <div className="grid gap-4 md:grid-cols-2">
              {primaryModels.map((model) => (
                <ModelCard key={model.id} model={model} />
              ))}
            </div>
          )}
          {referenceModels.length > 0 && (
            <details className="group card-interactive mt-4 !p-0">
              <summary className="relative cursor-pointer select-none rounded-2xl px-5 py-4 text-sm font-medium text-slate-700 dark:text-slate-200">
                {/* 渐变装饰角标 */}
                <div className="pointer-events-none absolute inset-0 rounded-2xl bg-gradient-to-br from-brand-50 via-violet-50/50 to-accent-50/40 opacity-60 dark:from-brand-900/15 dark:via-violet-900/10 dark:to-accent-900/10" />
                <div className="relative flex items-center gap-2">
                  <span className="inline-flex h-2 w-2 rounded-full bg-gradient-to-br from-brand-500 to-violet-500" />
                  最新模型参考清单（
                  <span className="font-bold text-gradient-brand">{referenceModels.length}</span>
                  个，含论文与官方代码）
                  <svg viewBox="0 0 24 24" className="chevron ml-auto h-4 w-4 transition-transform duration-200" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <polyline points="6 9 12 15 18 9" />
                  </svg>
                </div>
              </summary>
              <div className="mt-4 grid gap-4 md:grid-cols-2">
                {referenceModels.map((model) => (
                  <ModelCard key={model.id} model={model} />
                ))}
              </div>
            </details>
          )}
        </section>
      )}
    </div>
  );
}
