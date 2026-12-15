import { useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";
import { LabPanel, SliderRow, Stat } from "./shared/labUi";
import {
  FRAME_COUNT,
  FRAME_SIZE,
  comparePhaseOrders,
  pointDescriptor,
  synthesizeClip,
  type StipPoint,
} from "./action/stipBow";

function FrameThumb({
  frame,
  index,
  points,
}: {
  frame: number[][];
  index: number;
  points: StipPoint[];
}) {
  const strongest = points
    .filter((point) => point.t === index)
    .sort((a, b) => b.response - a.response)
    .slice(0, 12);
  return (
    <div className="overflow-hidden rounded-lg border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900">
      <svg viewBox={`0 0 ${FRAME_SIZE} ${FRAME_SIZE}`} className="block w-full" role="img" aria-label={`第 ${index} 帧与时空兴趣点`}>
        {frame.map((row, r) =>
          row.map((value, c) => (
            <rect
              key={`${r}-${c}`}
              x={c}
              y={r}
              width={1}
              height={1}
              fill={`rgba(37, 99, 235, ${(0.06 + value * 0.8).toFixed(2)})`}
            />
          )),
        )}
        {strongest.map((point) => (
          <circle key={`${point.r}-${point.c}`} cx={point.c + 0.5} cy={point.r + 0.5} r={0.55} className="fill-amber-400" />
        ))}
      </svg>
      <p className="py-0.5 text-center text-[9px] text-slate-400">
        帧 {index} · {points.filter((point) => point.t === index).length} 点
      </p>
    </div>
  );
}

function HistogramBars({ values, tone }: { values: number[]; tone: string }) {
  const max = Math.max(...values, 0.0001);
  return (
    <div className="flex items-end gap-1">
      {values.map((value, index) => (
        <div key={index} className="flex flex-1 flex-col items-center gap-1">
          <span className="text-[9px] font-mono text-slate-400">{value.toFixed(2)}</span>
          <div
            className={`w-full rounded-t ${tone}`}
            style={{ height: `${Math.max(4, (value / max) * 64)}px` }}
            title={`词 ${index + 1}：${(value * 100).toFixed(0)}%`}
          />
          <span className="text-[9px] text-slate-400">词{index + 1}</span>
        </div>
      ))}
    </div>
  );
}

function DescriptorBars({ hog, hof }: { hog: number[]; hof: number[] }) {
  const row = (values: number[], tone: string) => {
    const max = Math.max(...values, 0.0001);
    return (
      <div className="mt-1 flex h-8 items-end gap-0.5">
        {values.map((value, index) => (
          <div
            key={index}
            className={`flex-1 rounded-t ${tone}`}
            style={{ height: `${Math.max(6, (value / max) * 100)}%` }}
            title={`第 ${index + 1} 桶：${value.toFixed(2)}`}
          />
        ))}
      </div>
    );
  };
  return (
    <div className="space-y-1.5">
      <div>
        <p className="text-[10px] text-slate-400">HOG · 空间梯度方向（8 桶，无符号 0°~180°）</p>
        {row(hog, "bg-brand-500/80")}
      </div>
      <div>
        <p className="text-[10px] text-slate-400">HOF · 帧间运动方向（8 桶，有符号 0°~360°）</p>
        {row(hof, "bg-violet-500/80")}
      </div>
    </div>
  );
}

export default function StipBowLab({ meta }: { meta: CaseMeta }) {
  const [speed, setSpeed] = useState(2);
  const [threshold, setThreshold] = useState(0.1);
  const [vocabSize, setVocabSize] = useState(4);

  const comparison = useMemo(
    () => comparePhaseOrders(speed, threshold, vocabSize),
    [speed, threshold, vocabSize],
  );

  const topPoints = useMemo(
    () => [...comparison.forward.points].sort((a, b) => b.response - a.response).slice(0, 20),
    [comparison],
  );

  const meanDescriptor = useMemo(() => {
    const sum = new Array(16).fill(0);
    topPoints.forEach((point) => {
      pointDescriptor(point).forEach((value, index) => {
        sum[index] += value / topPoints.length;
      });
    });
    return { hog: sum.slice(0, 8), hof: sum.slice(8) };
  }, [topPoints]);

  const frames = useMemo(() => synthesizeClip(speed, false), [speed]);

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件对应小节：STIP 时空兴趣点 → HOG/HOF 描述 → K-Means 词表 → 词频直方图。下面的合成视频、响应值、词表与直方图全部真实计算；
        唯一近似是 HOF 方向由帧间差分与空间梯度比值（u ≈ −I_t / I_x）估计，而非完整光流。
      </p>

      <div className="grid gap-4 lg:grid-cols-[1.15fr_1fr]">
        <LabPanel title="时空立方体与兴趣点" hint="橙点 = 该帧响应最强的兴趣点（最多 12 个）；亮带横扫方向与速度随时间变化。">
          <div className="grid grid-cols-4 gap-1.5">
            {frames.slice(1, FRAME_COUNT - 1).map((frame, offset) => (
              <FrameThumb key={offset} frame={frame} index={offset + 1} points={comparison.forward.points} />
            ))}
          </div>
          <div className="mt-2 grid grid-cols-3 gap-1.5">
            <Stat label="兴趣点总数" value={comparison.forward.points.length} />
            <Stat label="词表大小" value={comparison.centers.length} />
            <Stat label="每帧平均" value={(comparison.forward.points.length / (FRAME_COUNT - 2)).toFixed(1)} />
          </div>
        </LabPanel>

        <div className="space-y-3">
          <LabPanel title="控制参数">
            <div className="space-y-2.5">
              <SliderRow label="运动速度" value={speed} min={1} max={4} step={1} onChange={setSpeed} suffix="×" />
              <SliderRow
                label="兴趣点阈值"
                value={threshold}
                min={0.06}
                max={0.5}
                step={0.02}
                onChange={setThreshold}
                hint="阈值越低兴趣点越多，词袋越稠密但单点判别力越弱。"
              />
              <SliderRow
                label="词表大小 k"
                value={vocabSize}
                min={3}
                max={5}
                step={1}
                onChange={setVocabSize}
                hint="K-Means 的簇数；k 增大直方图变稀疏，过小则不同动作被映射到同一个词。"
              />
            </div>
          </LabPanel>

          <LabPanel
            title="强兴趣点的平均描述子"
            hint={
              topPoints.length > 0
                ? `取响应最强的 ${topPoints.length} 个兴趣点求平均；最强点位于 t=${topPoints[0].t}、(${topPoints[0].r}, ${topPoints[0].c})，响应 ${topPoints[0].response.toFixed(3)}。`
                : "当前阈值下没有兴趣点，试着调低阈值。"
            }
          >
            {topPoints.length > 0 ? (
              <DescriptorBars hog={meanDescriptor.hog} hof={meanDescriptor.hof} />
            ) : (
              <p className="text-[11px] text-slate-400">无兴趣点</p>
            )}
          </LabPanel>
        </div>
      </div>

      <LabPanel
        title="词袋直方图：动作顺序对调后几乎不变"
        hint="上：先慢后快；下：先快后慢。两段动作的帧集合完全相同、时间顺序不同，词频统计几乎无法区分。"
        right={
          <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-700 dark:bg-amber-900/30 dark:text-amber-300">
            余弦相似度 {comparison.similarity.toFixed(3)}
          </span>
        }
      >
        <div className="space-y-3">
          <div>
            <p className="mb-1 text-[10px] font-medium text-slate-500 dark:text-slate-400">A · 先慢后快（{comparison.forward.points.length} 个兴趣点）</p>
            <HistogramBars values={comparison.forward.histogram} tone="bg-brand-500/80" />
          </div>
          <div>
            <p className="mb-1 text-[10px] font-medium text-slate-500 dark:text-slate-400">B · 先快后慢（{comparison.reversed.points.length} 个兴趣点）</p>
            <HistogramBars values={comparison.reversed.histogram} tone="bg-violet-500/80" />
          </div>
          <p className="rounded-lg bg-amber-50/70 px-3 py-2 text-[11px] leading-relaxed text-amber-800 dark:bg-amber-900/20 dark:text-amber-200">
            两段动作的顺序完全对调，词袋直方图的余弦相似度仍为 {comparison.similarity.toFixed(3)}——高度相似。
            剩余差异只来自「相位交界」的少数兴趣点：HOF 是带符号的运动方向，交界处帧间差分方向改变会被记录下来。
            这正是课件的结论：词袋几乎不编码「谁先谁后」，真实系统需要叠加时间金字塔、轨迹描述子，或直接交给 3D 卷积 / 双流网络。
          </p>
        </div>
      </LabPanel>
    </CaseFrame>
  );
}
