import { useEffect, useState } from "react";

import type { MetricPoint } from "../api/types";

/** 8×8 粗粒度权重热力图：越亮代表该卷积通道的权重幅值越大。 */
function WeightHeatmap({ label, grid }: { label: string; grid: unknown }) {
  if (!Array.isArray(grid) || grid.length === 0) return null;
  const values = (grid as number[][]).flat();
  // 前端再做一次极差拉伸，兼容旧任务里未做对比度归一化的数据
  const low = Math.min(...values);
  const span = Math.max(...values) - low || 1;
  return (
    <div className="space-y-1">
      <p className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">{label}</p>
      <div className="grid grid-cols-8 gap-0.5">
        {values.map((value, index) => (
          <span
            key={index}
            title={value.toFixed(3)}
            className="aspect-square rounded-[2px]"
            style={{ backgroundColor: `rgba(139, 92, 246, ${0.12 + 0.88 * ((value - low) / span)})` }}
          />
        ))}
      </div>
      <p className="text-[10px] text-slate-400">首层卷积通道权重 |w| 均值，归一化</p>
    </div>
  );
}

/**
 * 逐轮训练样例回放：后端把 PNG 以 data URL 放进 MetricPoint.visuals.samples，
 * 同时落盘到任务目录的 samples/epoch_XX.png（可通过 sample_url 下载）。
 */
export default function TrainingVisuals({ data }: { data: MetricPoint[] }) {
  const frames = data.filter((point) => typeof point.visuals?.samples === "string");
  const [index, setIndex] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);

  const activeIndex = index === null ? frames.length - 1 : Math.min(index, frames.length - 1);
  const active = frames[activeIndex];

  useEffect(() => {
    if (!playing) return;
    if (activeIndex >= frames.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setIndex(activeIndex + 1), 900);
    return () => window.clearTimeout(timer);
  }, [playing, activeIndex, frames.length]);

  if (frames.length === 0) {
    return (
      <p className="py-8 text-center text-xs text-slate-400">
        该任务没有逐轮样例图。关键点与生成模型训练时，每轮会推送一张样例或 4×4 生成网格。
      </p>
    );
  }

  const source = String(active.visuals?.samples ?? "");
  const sampleUrl = typeof active.visuals?.sample_url === "string" ? active.visuals.sample_url : "";
  const sampleFile = typeof active.visuals?.sample_file === "string" ? active.visuals.sample_file : "";
  const gradG = typeof active.visuals?.grad_g === "number" ? active.visuals.grad_g : null;
  const gradD = typeof active.visuals?.grad_d === "number" ? active.visuals.grad_d : null;
  const gradPeak = Math.max(
    1e-9,
    ...frames.map((frame) => Math.max(Number(frame.visuals?.grad_g ?? 0), Number(frame.visuals?.grad_d ?? 0))),
  );

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        {frames.map((frame, frameIndex) => (
          <button
            key={frame.epoch}
            type="button"
            onClick={() => {
              setPlaying(false);
              setIndex(frameIndex);
            }}
            className={`rounded-md px-2 py-1 text-[11px] font-semibold transition ${
              frameIndex === activeIndex
                ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow"
                : "bg-slate-100 text-slate-500 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-400 dark:hover:bg-slate-700"
            }`}
          >
            E{frame.epoch}
          </button>
        ))}
        <span className="ml-auto text-[11px] text-slate-400">共 {frames.length} 轮样例</span>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            setIndex(Math.max(0, activeIndex - 1));
          }}
          disabled={activeIndex === 0}
          className="rounded-md bg-slate-100 px-2 py-1 text-[11px] font-semibold text-slate-600 disabled:opacity-40 dark:bg-slate-800 dark:text-slate-300"
        >
          上一轮
        </button>
        <button
          type="button"
          onClick={() => {
            if (activeIndex >= frames.length - 1) setIndex(0);
            setPlaying((value) => !value);
          }}
          className="rounded-md bg-brand-500 px-2.5 py-1 text-[11px] font-semibold text-white"
        >
          {playing ? "暂停" : "播放"}
        </button>
        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            setIndex(Math.min(frames.length - 1, activeIndex + 1));
          }}
          disabled={activeIndex >= frames.length - 1}
          className="rounded-md bg-slate-100 px-2 py-1 text-[11px] font-semibold text-slate-600 disabled:opacity-40 dark:bg-slate-800 dark:text-slate-300"
        >
          下一轮
        </button>
        {sampleUrl ? (
          <a
            href={`/api${sampleUrl}`}
            target="_blank"
            rel="noreferrer"
            className="ml-auto text-[11px] text-brand-600 hover:underline dark:text-brand-300"
          >
            下载 {sampleFile || "样例 PNG"}
          </a>
        ) : null}
      </div>

      <div className="flex justify-center overflow-hidden rounded-xl bg-slate-950 p-3">
        <img
          key={active.epoch}
          src={source}
          alt={`第 ${active.epoch} 轮训练样例`}
          className="max-h-[300px] w-auto max-w-full rounded-lg object-contain"
          style={{ imageRendering: active.visuals?.kind === "gan" ? "pixelated" : "auto" }}
        />
      </div>
      <p className="text-[11px] text-slate-400">
        第 {active.epoch} 轮
        {active.visuals?.kind === "gan"
          ? " · 固定潜变量生成的 4×4 样本网格"
          : active.visuals?.kind === "pose"
            ? " · 绿圈为真值关键点，红叉为预测点（教学缩小版，非 MoveNet 复现）"
            : ""}
      </p>

      {gradG !== null || gradD !== null ? (
        <div className="space-y-1.5">
          <p className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">
            首层梯度范数（本轮均值）
          </p>
          {[
            { label: "生成器 G", value: gradG, color: "bg-brand-500" },
            { label: "判别器 D", value: gradD, color: "bg-violet-500" },
          ].map((item) =>
            item.value === null ? null : (
              <div key={item.label} className="flex items-center gap-2">
                <span className="w-16 shrink-0 text-[11px] text-slate-400">{item.label}</span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                  <div
                    className={`h-full rounded-full ${item.color}`}
                    style={{ width: `${Math.max(2, (item.value / gradPeak) * 100)}%` }}
                  />
                </div>
                <span className="w-14 text-right text-[11px] tabular-nums text-slate-400">
                  {item.value.toFixed(3)}
                </span>
              </div>
            ),
          )}
        </div>
      ) : null}

      {active.visuals?.weight_g || active.visuals?.weight_d ? (
        <div className="grid grid-cols-2 gap-3 rounded-xl border border-slate-200 p-3 dark:border-slate-700">
          <WeightHeatmap label="生成器首层权重" grid={active.visuals?.weight_g} />
          <WeightHeatmap label="判别器首层权重" grid={active.visuals?.weight_d} />
        </div>
      ) : null}
    </div>
  );
}
