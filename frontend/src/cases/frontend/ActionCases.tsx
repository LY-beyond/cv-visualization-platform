import { useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import { HEAT_ORANGE, heatColor } from "./shared/vizPalette";
import {
  C3D_INPUT_SHAPE,
  coveredGrid,
  evaluateReceptive,
  type ConvMode,
} from "./action/convReceptive";
import {
  DEFAULT_WINDOW_SCALES,
  GROUND_TRUTH,
  TIMELINE_SECONDS,
  bottomUpProposals,
  buildMotionCurve,
  evaluateProposals,
  slidingWindowProposals,
  twoStageProposals,
} from "./action/temporalAction";

type StrategyMode = "sliding" | "twostage" | "bottomup";

const STRATEGY_LABEL: Record<StrategyMode, string> = {
  sliding: "滑动窗口",
  twostage: "两阶段",
  bottomup: "自底向上（BSN）",
};

const STRATEGY_NOTE: Record<StrategyMode, string> = {
  sliding: "多尺度窗口沿时间轴滑动，窗口平均运动能量超过阈值即判为动作候选；候选多且重叠，需要后处理。",
  twostage: "先合并相邻正窗口生成候选区间，再按运动能量细化边界——类比两阶段目标检测的「提议 + 修正」。",
  bottomup: "BSN 思想：先用运动强度的一阶差分给每一秒打「开始 / 结束」分，再把峰配对成候选区间。",
};

/** 60 秒时间轴：运动能量条 + 真值段 + 提案区间。 */
function TimelineStrip({
  curve,
  proposals,
  threshold,
}: {
  curve: number[];
  proposals: { start: number; end: number; score: number }[];
  threshold: number;
}) {
  const pct = (value: number) => `${(value / TIMELINE_SECONDS) * 100}%`;
  return (
    <div className="space-y-1.5">
      <div className="flex h-14 items-end gap-px">
        {curve.map((value, index) => (
          <div
            key={index}
            className="flex-1 rounded-t-sm"
            style={{ height: `${Math.max(4, value * 100)}%`, backgroundColor: heatColor(value, HEAT_ORANGE) }}
            title={`第 ${index + 1} 秒 · 运动能量 ${value.toFixed(2)}`}
          />
        ))}
      </div>
      <div className="relative h-5 rounded-md bg-slate-100 dark:bg-slate-800">
        {GROUND_TRUTH.map((segment) => (
          <div
            key={segment.label}
            className="absolute top-0 flex h-5 items-center justify-center rounded-md bg-emerald-500/80 text-[10px] font-semibold text-white"
            style={{ left: pct(segment.start), width: pct(segment.end - segment.start) }}
          >
            {segment.label} 真值
          </div>
        ))}
      </div>
      <div className="relative h-5 rounded-md bg-slate-100 dark:bg-slate-800">
        {proposals.map((proposal, index) => (
          <div
            key={`${proposal.start}-${proposal.end}-${index}`}
            className="absolute top-0.5 h-4 rounded-sm border border-brand-400/70 bg-brand-500/40"
            style={{ left: pct(proposal.start), width: pct(Math.max(0.6, proposal.end - proposal.start)) }}
            title={`候选 ${proposal.start}–${proposal.end}s · 分数 ${proposal.score.toFixed(2)}`}
          />
        ))}
      </div>
      <div className="flex justify-between text-[10px] text-slate-400">
        <span>0s</span>
        <span>分类阈值 {threshold.toFixed(2)}</span>
        <span>{TIMELINE_SECONDS}s</span>
      </div>
    </div>
  );
}

export function TemporalLocalizationLab({ meta }: { meta: CaseMeta }) {
  const [strategy, setStrategy] = useState<StrategyMode>("sliding");
  const [threshold, setThreshold] = useState(0.3);
  const [peakThreshold, setPeakThreshold] = useState(0.12);

  const curve = useMemo(() => buildMotionCurve(), []);
  const proposals = useMemo(() => {
    const options = { threshold };
    if (strategy === "sliding") return slidingWindowProposals(curve, options);
    if (strategy === "twostage") return twoStageProposals(curve, options);
    return bottomUpProposals(curve, { peakThreshold });
  }, [curve, strategy, threshold, peakThreshold]);
  const result = useMemo(() => evaluateProposals(proposals, GROUND_TRUTH), [proposals]);

  return (
    <CaseFrame meta={meta}>
      <LabPanel
        title="识别还是定位？"
        hint="动作识别给整段视频打一个标签；动作定位要回答「何时发生」。下面用同一条逐秒运动能量信号，对比三种定位范式生成的候选区间与真实 IoU。"
      >
        <Segmented<StrategyMode>
          label="定位范式"
          value={strategy}
          onChange={setStrategy}
          options={[
            { value: "sliding", label: "滑动窗口" },
            { value: "twostage", label: "两阶段" },
            { value: "bottomup", label: "自底向上" },
          ]}
        />
        <p className="text-xs leading-relaxed text-slate-500 dark:text-slate-400">{STRATEGY_NOTE[strategy]}</p>
        {strategy === "bottomup" ? (
          <SliderRow label="开始/结束峰阈值" value={peakThreshold} min={0.04} max={0.3} step={0.01} onChange={setPeakThreshold} />
        ) : (
          <>
            <SliderRow label="运动能量分类阈值" value={threshold} min={0.15} max={0.6} step={0.01} onChange={setThreshold} />
            <p className="text-[11px] text-slate-400">窗口尺度：{DEFAULT_WINDOW_SCALES.map((scale) => `${scale}s`).join(" / ")} · 步长 2s</p>
          </>
        )}
      </LabPanel>

      <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
        <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">
          时间轴（上：运动能量 · 中：真值段 · 下：{STRATEGY_LABEL[strategy]}候选）
        </p>
        <TimelineStrip curve={curve} proposals={result.proposals} threshold={threshold} />
      </div>

      <div className="grid gap-2 sm:grid-cols-4">
        <Stat label="候选区间数" value={result.proposals.length} />
        <Stat label="平均最佳 IoU" value={result.meanBestIou.toFixed(3)} />
        <Stat label="召回 @ IoU≥0.5" value={`${Math.round(result.recallAt05 * 100)}%`} />
        <Stat
          label="每段最佳 IoU"
          value={result.bestIouPerGt.map((value) => value.toFixed(2)).join(" / ")}
        />
      </div>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-xs leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        运动能量是确定性合成信号（动作段内隆起），候选判定只依赖能量阈值与差分峰，评估全部按区间 IoU 真实计算——调高阈值可观察漏检、调低可观察候选爆炸。课件对应小节：时间滑动窗口 / 候选时序区间两阶段 / 自底向上（BSN）。
      </p>
    </CaseFrame>
  );
}

export function Conv3dReceptiveLab({ meta }: { meta: CaseMeta }) {
  const [mode, setMode] = useState<ConvMode>("3d");
  const [layers, setLayers] = useState(2);
  const grid = useMemo(() => coveredGrid({ mode, spatialKernel: 3, temporalKernel: 3, layers }), [mode, layers]);
  const result = useMemo(() => evaluateReceptive({ mode, spatialKernel: 3, temporalKernel: 3, layers }), [mode, layers]);
  const tRadius = Math.floor((result.temporal - 1) / 2);
  const sRadius = Math.floor((result.spatial - 1) / 2);

  return (
    <CaseFrame meta={meta}>
      <LabPanel
        title="2D 帧级卷积 vs 3D 时空卷积"
        hint={`课件 C3D 的输入张量是 ${C3D_INPUT_SHAPE.frames}×${C3D_INPUT_SHAPE.height}×${C3D_INPUT_SHAPE.width}×${C3D_INPUT_SHAPE.channels}（帧×高×宽×通道），核心是 3×3×3 均匀卷积核。下面真实计算两种核的时空感受野与参数量。`}
      >
        <Segmented<ConvMode>
          label="卷积核类型"
          value={mode}
          onChange={setMode}
          options={[
            { value: "2d", label: "2D 帧级 1×3×3" },
            { value: "3d", label: "3D 3×3×3" },
          ]}
        />
        <SliderRow label="卷积层数" value={layers} min={1} max={5} step={1} onChange={(value) => setLayers(Math.round(value))} />
      </LabPanel>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">时间 × 空间（一维展开，中心帧高亮）</p>
          <div className="space-y-1">
            {grid.covered.map((_frame, t) => (
              <div key={t} className="flex items-center gap-1">
                <span className="w-8 shrink-0 font-mono text-[10px] text-slate-400">帧{t + 1}</span>
                <div className="flex flex-1 gap-1">
                  {Array.from({ length: grid.cols }, (_, c) => {
                    const covered = Math.abs(t - 3) <= tRadius && Math.abs(c - 3) <= sRadius;
                    return (
                      <div
                        key={c}
                        className={`h-4 flex-1 rounded-sm ${covered ? "bg-brand-500/70" : "bg-slate-200 dark:bg-slate-800"}`}
                        title={`帧 ${t + 1} · 空间位置 ${c + 1}${covered ? " · 被感受野覆盖" : ""}`}
                      />
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            {mode === "2d"
              ? "2D 帧级核：时间感受野恒为 1，帧与帧之间没有任何卷积交互——时序信息只能靠后续 Pooling。"
              : `3D 核：${layers} 层后时间感受野覆盖 ${result.temporal} 帧，帧间关系在卷积内部建模。`}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">空间平面（中间帧 7×7）</p>
          <div className="grid grid-cols-7 gap-1">
            {Array.from({ length: 49 }, (_, index) => {
              const r = Math.floor(index / 7);
              const c = index % 7;
              const covered = Math.abs(r - 3) <= sRadius && Math.abs(c - 3) <= sRadius;
              return (
                <div
                  key={index}
                  className={`aspect-square rounded-sm ${covered ? "bg-brand-500/70" : "bg-slate-200 dark:bg-slate-800"}`}
                  title={`行 ${r + 1} · 列 ${c + 1}${covered ? " · 被感受野覆盖" : ""}`}
                />
              );
            })}
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <Stat label="时间感受野（帧）" value={result.temporal} />
            <Stat label="空间感受野（px）" value={result.spatial} />
            <Stat label="每层参数（3→64）" value={result.paramsPerLayer.toLocaleString()} />
            <Stat label="相对 2D 参数倍数" value={`${result.paramRatio}×`} />
          </div>
        </div>
      </div>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-xs leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件结论：C3D 端到端提取时空特征、避免双流法计算光流的开销，但 11 层网络仅 321MB 参数（超过 ResNet-152 的 235MB，约为 I3D 的 2.2 倍），收敛慢、不适合移动端。感受野与参数量均按公式真实计算（步长 1）。
      </p>
    </CaseFrame>
  );
}
