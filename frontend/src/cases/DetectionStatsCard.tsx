import type { DetectionSummary } from "./shared/detectionStats";

const BUCKET_COLOR: Record<string, string> = {
  small: "bg-amber-400",
  medium: "bg-brand-500",
  large: "bg-emerald-500",
};

function formatPercent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function formatScore(value: number | null): string {
  return value === null ? "—" : value.toFixed(3);
}

/** 检测结果二次统计卡片：总量、类别分组、尺寸分档与 TopN。 */
export default function DetectionStatsCard({ summary, compact = false }: { summary: DetectionSummary; compact?: boolean }) {
  const tiles = [
    { label: "框总数", value: String(summary.total) },
    { label: "类别数", value: String(summary.groups.length) },
    { label: "平均置信度", value: formatScore(summary.meanScore) },
    { label: "平均面积 px²", value: summary.meanArea.toFixed(0) },
  ];

  return (
    <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 bg-gradient-to-r from-slate-50 to-brand-50/40 px-4 py-2 dark:border-slate-800 dark:from-slate-800/60 dark:to-brand-900/10">
        <div className="flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-gradient-to-br from-brand-500 to-violet-500" />
          <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">检测结果二次统计</p>
        </div>
        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">
          来源：本次返回的保留框
        </span>
      </header>

      <div className="space-y-4 px-4 py-3">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {tiles.map((tile) => (
            <div key={tile.label} className="rounded-xl bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
              <p className="text-[11px] text-slate-400">{tile.label}</p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-slate-700 dark:text-slate-200">{tile.value}</p>
            </div>
          ))}
        </div>

        <div>
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>尺寸分档</span>
            <span className="text-[11px] text-slate-400">阈值：32² / 96² px</span>
          </div>
          <div className="mt-1.5 flex h-2.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
            {summary.buckets.map((bucket) =>
              bucket.count > 0 ? (
                <span
                  key={bucket.key}
                  className={`h-full ${BUCKET_COLOR[bucket.key]}`}
                  style={{ width: `${Math.max(2, bucket.share * 100)}%` }}
                  title={`${bucket.label} ${bucket.count} 个（${formatPercent(bucket.share)}）`}
                />
              ) : null,
            )}
          </div>
          <div className="mt-1.5 grid grid-cols-3 gap-2 text-[11px] text-slate-500 dark:text-slate-400">
            {summary.buckets.map((bucket) => (
              <span key={bucket.key} className="flex items-center gap-1.5">
                <i className={`h-2 w-2 rounded-full ${BUCKET_COLOR[bucket.key]}`} />
                {bucket.label} {bucket.count} · {formatPercent(bucket.share)}
              </span>
            ))}
          </div>
        </div>

        <div className={`grid gap-3 ${compact ? "" : "sm:grid-cols-2"}`}>
          <div>
            <p className="text-xs text-slate-500 dark:text-slate-400">按类别分组</p>
            <ul className="mt-1 space-y-1">
              {summary.groups.slice(0, compact ? 3 : 6).map((group) => (
                <li key={group.label} className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
                  <span className="w-24 truncate" title={group.label}>{group.label}</span>
                  <span className="font-mono text-slate-500 dark:text-slate-400">{group.count}</span>
                  <span className="flex-1">
                    <span className="block h-1.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <span className="block h-full rounded-full bg-brand-400" style={{ width: `${Math.max(4, group.share * 100)}%` }} />
                    </span>
                  </span>
                  <span className="w-9 text-right text-[11px] text-slate-400">{formatPercent(group.share)}</span>
                  <span className="w-10 text-right font-mono text-[11px] text-slate-400">{formatScore(group.meanScore)}</span>
                </li>
              ))}
              {summary.groups.length === 0 && <li className="text-xs text-slate-400">无可分组结果</li>}
            </ul>
          </div>
          <div>
            <p className="text-xs text-slate-500 dark:text-slate-400">高分 Top{summary.top.length}</p>
            <ul className="mt-1 space-y-1">
              {summary.top.map((item, index) => (
                <li key={`${item.label}-${index}`} className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
                  <span className="w-4 text-[11px] text-slate-400">{index + 1}</span>
                  <span className="w-24 truncate" title={item.label}>{item.label}</span>
                  <span className="ml-auto font-mono text-[11px] text-slate-500 dark:text-slate-400">{formatScore(item.score)}</span>
                  <span className="w-16 text-right font-mono text-[11px] text-slate-400">{item.area.toFixed(0)} px²</span>
                </li>
              ))}
              {summary.top.length === 0 && <li className="text-xs text-slate-400">无检测框</li>}
            </ul>
          </div>
        </div>

        <p className="rounded-lg bg-slate-50 px-2.5 py-1.5 text-[11px] leading-relaxed text-slate-400 dark:bg-slate-800/50">
          口径：{summary.sizeRule}。统计只描述本次输出的框，不代表精度、召回或真值误差。
        </p>
      </div>
    </section>
  );
}
