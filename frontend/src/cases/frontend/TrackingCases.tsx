import { useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import type { EChartsOption } from "echarts";
import CaseFrame from "../CaseFrame";
import ThemedChart from "../../viz/ThemedChart";
import { LabPanel, SliderRow, Stat } from "./shared/labUi";
import { evaluateTracking, groundTruthBoxes, predictedBoxes } from "./tracking/sotMetric";

const W = 320;
const H = 240;

/** 轨迹叠加小视图：蓝线为真值，橙线为预测（仿真数据，确定性种子）。 */
function TrajectoryOverlay({ noise, drift, occlusionStart, occlusionLength }: {
  noise: number;
  drift: number;
  occlusionStart: number;
  occlusionLength: number;
}) {
  const { gt, pred } = useMemo(() => {
    const truth = groundTruthBoxes(100);
    return { gt: truth, pred: predictedBoxes(truth, { noise, drift, occlusionStart, occlusionLength }) };
  }, [noise, drift, occlusionStart, occlusionLength]);
  const toPoints = (boxes: typeof gt) =>
    boxes
      .map((box) => `${((box.x + box.w / 2) / W) * 300},${((box.y + box.h / 2) / H) * 180}`)
      .join(" ");
  const occluding = pred
    .map((_, t) => t >= occlusionStart && t < occlusionStart + occlusionLength)
    .reduce<number[]>((acc, flag, t) => (flag ? [...acc, t] : acc), []);

  return (
    <svg viewBox="0 0 300 180" className="h-44 w-full rounded-lg bg-slate-50 dark:bg-slate-950" role="img" aria-label="真值与预测轨迹叠加图">
      <polyline points={toPoints(gt)} fill="none" stroke="#3b82f6" strokeWidth="1.6" />
      <polyline points={toPoints(pred)} fill="none" stroke="#f97316" strokeWidth="1.6" strokeDasharray="4 3" />
      {occluding.map((t) => {
        const box = pred[t]!;
        return (
          <circle
            key={t}
            cx={((box.x + box.w / 2) / W) * 300}
            cy={((box.y + box.h / 2) / H) * 180}
            r="2.2"
            fill="#e11d48"
            opacity="0.8"
          />
        );
      })}
      <g fontSize="10" fill="currentColor" className="text-slate-400">
        <text x="8" y="14">蓝：真值轨迹</text>
        <text x="8" y="28">橙：预测轨迹（虚线）</text>
        <text x="8" y="42">红点：遮挡期间</text>
      </g>
    </svg>
  );
}

export function SotMetricLab({ meta }: { meta: CaseMeta }) {
  const [noise, setNoise] = useState(4);
  const [drift, setDrift] = useState(0.4);
  const [occlusionStart, setOcclusionStart] = useState(40);
  const [occlusionLength, setOcclusionLength] = useState(10);
  const result = useMemo(
    () => evaluateTracking({ noise, drift, occlusionStart, occlusionLength }),
    [noise, drift, occlusionStart, occlusionLength],
  );

  const option: EChartsOption = {
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 44, right: 20, top: 34, bottom: 34 },
    xAxis: {
      type: "value",
      name: "IoU 阈值",
      min: 0,
      max: 1,
    },
    yAxis: { type: "value", name: "成功率", min: 0, max: 1 },
    series: [
      {
        name: "Success 曲线",
        type: "line",
        smooth: true,
        symbol: "none",
        data: result.successCurve.map((point) => [point.threshold, point.sr]),
        itemStyle: { color: "#3b82f6" },
        areaStyle: { opacity: 0.12 },
      },
      {
        name: "SR@0.5 参考线",
        type: "line",
        symbol: "none",
        data: [
          [0, result.srAt05],
          [1, result.srAt05],
        ],
        lineStyle: { type: "dashed", color: "#10b981" },
        itemStyle: { color: "#10b981" },
      },
    ],
  };

  return (
    <CaseFrame meta={meta}>
      <LabPanel
        title="SOT 指标实验台"
        hint="OTB 评测三指标：Success（IoU 超阈值的帧占比）与 AUC（Success 曲线下面积）、Precision@20px（中心位置误差 CLE 小于 20px 的帧占比——SOT 语境的 Precision 不是分类精确率）。轨迹为确定性仿真，指标按公式真实计算。"
      >
        <SliderRow label="观测噪声 σ（px）" value={noise} min={0} max={16} step={0.5} onChange={setNoise} />
        <SliderRow label="每帧漂移（px）" value={drift} min={0} max={2} step={0.1} onChange={setDrift} />
        <SliderRow label="遮挡起始帧" value={occlusionStart} min={0} max={90} step={1} onChange={(value) => setOcclusionStart(Math.round(value))} />
        <SliderRow label="遮挡持续帧数" value={occlusionLength} min={0} max={40} step={1} onChange={(value) => setOcclusionLength(Math.round(value))} />
      </LabPanel>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">中心轨迹叠加（100 帧）</p>
          <TrajectoryOverlay noise={noise} drift={drift} occlusionStart={occlusionStart} occlusionLength={occlusionLength} />
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">Success 曲线（面积即 AUC）</p>
          <ThemedChart option={option} height={210} />
        </div>
      </div>

      <div className="grid gap-2 sm:grid-cols-4">
        <Stat label="AUC" value={result.auc.toFixed(3)} />
        <Stat label="SR@0.5" value={`${Math.round(result.srAt05 * 100)}%`} />
        <Stat label="Precision@20px" value={`${Math.round(result.precisionAt20 * 100)}%`} />
        <Stat label="平均 IoU" value={result.meanIou.toFixed(3)} />
      </div>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-xs leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        遮挡期间预测按帧累积误差（红点），结束后重新捕获：遮挡越长、漂移越大，Success 曲线右侧塌得越快，AUC 与 SR@0.5 同步下降；CLE 只看中心点，所以 Precision@20px 通常高于 SR@0.5。课件对应小节：7.4 单目标跟踪评价指标（OTB 属性体系另见章节页）。
      </p>
    </CaseFrame>
  );
}
