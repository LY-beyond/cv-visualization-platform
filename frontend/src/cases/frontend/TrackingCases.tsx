import { Fragment, useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import type { EChartsOption } from "echarts";
import CaseFrame from "../CaseFrame";
import ThemedChart from "../../viz/ThemedChart";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import { evaluateTracking, groundTruthBoxes, predictedBoxes } from "./tracking/sotMetric";
import {
  COLOR_DISTRACTOR,
  SCENE_SIZE,
  TARGET_RADIUS,
  buildConfidenceMap,
  meanShiftTrack,
} from "./tracking/meanShift";
import { PATCH_SIZE, updateDrift } from "./tracking/siamKcf";
import { associate, syntheticFrame, type AssocMode } from "./tracking/motAssoc";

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

/* ------------------------------------------------------------------ */
/* 共用：数值图 → 热力图（canvas 生成 PNG，再放进带 viewBox 的 SVG）        */
/* ------------------------------------------------------------------ */

const HEAT_STOPS: Array<[number, number, number]> = [
  [9, 14, 38],
  [28, 74, 200],
  [8, 176, 200],
  [248, 200, 40],
  [254, 250, 224],
];

function rampColor(value: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, value));
  const scaled = clamped * (HEAT_STOPS.length - 1);
  const index = Math.min(HEAT_STOPS.length - 2, Math.floor(scaled));
  const local = scaled - index;
  const from = HEAT_STOPS[index]!;
  const to = HEAT_STOPS[index + 1]!;
  return [
    Math.round(from[0] + (to[0] - from[0]) * local),
    Math.round(from[1] + (to[1] - from[1]) * local),
    Math.round(from[2] + (to[2] - from[2]) * local),
  ];
}

/** 把 [0,1] 的数值图渲染成 PNG data URL，避免在 SVG 里堆上万个 rect。 */
function heatmapUrl(values: number[], size: number, min: number, max: number): string {
  if (typeof document === "undefined") return "";
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext("2d");
  if (!context) return "";
  const image = context.createImageData(size, size);
  const span = max - min || 1;
  for (let i = 0; i < values.length; i += 1) {
    const [r, g, b] = rampColor((values[i]! - min) / span);
    image.data[i * 4] = r;
    image.data[i * 4 + 1] = g;
    image.data[i * 4 + 2] = b;
    image.data[i * 4 + 3] = 255;
  }
  context.putImageData(image, 0, 0);
  return canvas.toDataURL("image/png");
}

function rangeOf(values: number[]): { min: number; max: number } {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return { min, max };
}

/* ------------------------------------------------------------------ */
/* 7.x MeanShift：颜色置信图 + 加权质心迭代                              */
/* ------------------------------------------------------------------ */

export function MeanShiftLab({ meta }: { meta: CaseMeta }) {
  const [bandwidth, setBandwidth] = useState(18);
  const [sigmaColor, setSigmaColor] = useState(40);
  const [targetShift, setTargetShift] = useState(0);

  const confidence = useMemo(
    () => buildConfidenceMap({ sigmaColor, targetShift }),
    [sigmaColor, targetShift],
  );
  const track = useMemo(
    () => meanShiftTrack({ bandwidth, sigmaColor, targetShift }),
    [bandwidth, sigmaColor, targetShift],
  );
  const heatUrl = useMemo(() => heatmapUrl(confidence.weights, SCENE_SIZE, 0, 1), [confidence]);

  const half = bandwidth / 2;
  const start = track.trajectory[0]!;
  const last = track.trajectory[track.trajectory.length - 1]!;
  const trajectory = track.trajectory.map((point) => `${point.x.toFixed(2)},${point.y.toFixed(2)}`).join(" ");
  const failed = track.error > half;

  return (
    <CaseFrame meta={meta}>
      <LabPanel
        title="MeanShift 置信图与质心迭代"
        hint="权重图 w 由「像素颜色与目标颜色的高斯似然」真实计算；窗口内用 w 做加权质心迭代，质心即下一帧的窗口中心。绿圈是目标真实位置，红圈是颜色最接近目标的背景色块。"
      >
        <div className="grid gap-3 lg:grid-cols-3">
          <SliderRow
            label="窗口带宽（px）"
            value={bandwidth}
            min={8}
            max={30}
            step={1}
            onChange={setBandwidth}
            hint="窗口边长。太小只能看到平坦的颜色区域，质心几乎不动；太大则容易把背景拉进来。"
          />
          <SliderRow
            label="目标色差 σ"
            value={sigmaColor}
            min={10}
            max={80}
            step={2}
            onChange={setSigmaColor}
            hint="颜色似然的高斯宽度：σ 越大，颜色模型越宽松，背景也开始有权重。"
          />
          <SliderRow
            label="目标位移（px）"
            value={targetShift}
            min={0}
            max={40}
            step={1}
            onChange={setTargetShift}
            hint="模拟两帧之间的快速运动。位移过大时目标直接跳出窗口。"
          />
        </div>
      </LabPanel>

      <div className="grid gap-3 lg:grid-cols-[1.1fr_1fr]">
        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">置信图 + 窗口 + 迭代轨迹</p>
          <svg viewBox={`0 0 ${SCENE_SIZE} ${SCENE_SIZE}`} className="block w-full rounded-lg bg-slate-950" role="img" aria-label="MeanShift 置信图、当前窗口与迭代轨迹">
            {heatUrl && <image href={heatUrl} width={SCENE_SIZE} height={SCENE_SIZE} />}
            <rect
              x={start.x - half}
              y={start.y - half}
              width={bandwidth}
              height={bandwidth}
              fill="none"
              stroke="#e2e8f0"
              strokeWidth={0.7}
              strokeDasharray="2 2"
            />
            <polyline points={trajectory} fill="none" stroke="#f8fafc" strokeWidth={0.9} />
            {track.trajectory.map((point, index) => (
              <circle key={index} cx={point.x} cy={point.y} r={1} fill="#f8fafc" />
            ))}
            <rect
              x={last.x - half}
              y={last.y - half}
              width={bandwidth}
              height={bandwidth}
              fill="none"
              stroke="#fb923c"
              strokeWidth={1}
            />
            <circle cx={track.trueCenter.x} cy={track.trueCenter.y} r={TARGET_RADIUS} fill="none" stroke="#22c55e" strokeWidth={0.9} />
            <line x1={track.trueCenter.x - 4} y1={track.trueCenter.y} x2={track.trueCenter.x + 4} y2={track.trueCenter.y} stroke="#22c55e" strokeWidth={0.6} />
            <line x1={track.trueCenter.x} y1={track.trueCenter.y - 4} x2={track.trueCenter.x} y2={track.trueCenter.y + 4} stroke="#22c55e" strokeWidth={0.6} />
            <circle cx={COLOR_DISTRACTOR.x} cy={COLOR_DISTRACTOR.y} r={6} fill="none" stroke="#f43f5e" strokeWidth={0.8} strokeDasharray="2 1.6" />
          </svg>
          <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-slate-500 dark:text-slate-400">
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-slate-300" />白虚线：初始窗口</span>
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-orange-400" />橙框：收敛窗口</span>
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-emerald-500" />绿圈：目标真实位置</span>
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-rose-500" />红圈：背景颜色陷阱</span>
          </div>
        </div>

        <div className="space-y-3">
          <div className="grid grid-cols-3 gap-2">
            <Stat label="收敛步数" value={track.steps} />
            <Stat label="最终误差" value={`${track.error.toFixed(1)} px`} />
            <Stat label="窗口权重和" value={track.weightSum.toFixed(1)} />
          </div>
          <LabPanel
            title="这帧发生了什么"
            hint={`第 ${track.steps} 步后窗口中心停在 (${last.x.toFixed(1)}, ${last.y.toFixed(1)})，目标真实中心 (${track.trueCenter.x.toFixed(1)}, ${track.trueCenter.y.toFixed(1)})。`}
          >
            <p
              className={`rounded-lg px-3 py-2 text-[11px] leading-relaxed ${
                failed
                  ? "bg-rose-50 text-rose-700 dark:bg-rose-900/30 dark:text-rose-200"
                  : "bg-emerald-50 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-200"
              }`}
            >
              {failed
                ? "误差已超过半个带宽：目标跳出窗口后，窗口只能看到背景，被背景中颜色接近目标的色块拖走，迭代收敛到了错误的位置——这一步无法恢复。"
                : "误差小于半个带宽：质心迭代把窗口拉回目标颜色区域。注意权重和越大，说明窗口内的目标像素越多。"}
            </p>
            <p className="mt-2 rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
              MeanShift 每个位置只计算一次颜色权重，不需要穷举搜索窗口，计算量小；但它没有运动模型——无需搜索窗口的代价就是对快速运动与外观突变非常敏感：目标一旦在相邻帧之间移动超过窗口半径，或者目标颜色被遮挡物取代，质心就会被背景拉走，并且不可逆地丢失目标。课件对应小节：7.2 经典跟踪方法（MeanShift / CamShift）。
            </p>
          </LabPanel>
        </div>
      </div>
    </CaseFrame>
  );
}

/* ------------------------------------------------------------------ */
/* 7.x SiamFC 互相关 vs KCF 核相关滤波                                  */
/* ------------------------------------------------------------------ */

function ResponsePanel({
  title,
  values,
  size,
  peak,
  target,
  accent,
  caption,
}: {
  title: string;
  values: number[];
  size: number;
  peak: { x: number; y: number };
  target: { x: number; y: number };
  accent: string;
  caption: string;
}) {
  const url = useMemo(() => {
    const { min, max } = rangeOf(values);
    return heatmapUrl(values, size, min, max);
  }, [values, size]);
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-2.5 dark:border-slate-700 dark:bg-slate-900">
      <p className="mb-1.5 text-[11px] font-semibold text-slate-600 dark:text-slate-300">{title}</p>
      <svg viewBox={`0 0 ${size} ${size}`} className="block w-full rounded-lg bg-slate-950" role="img" aria-label={title}>
        {url && <image href={url} width={size} height={size} />}
        <rect x={target.x - 10} y={target.y - 10} width={20} height={20} fill="none" stroke="#e2e8f0" strokeWidth={0.6} strokeDasharray="2 1.6" />
        <circle cx={peak.x} cy={peak.y} r={4} fill="none" stroke={accent} strokeWidth={1.1} />
        <line x1={peak.x - 7} y1={peak.y} x2={peak.x + 7} y2={peak.y} stroke={accent} strokeWidth={0.6} />
        <line x1={peak.x} y1={peak.y - 7} x2={peak.x} y2={peak.y + 7} stroke={accent} strokeWidth={0.6} />
      </svg>
      <p className="mt-1 text-[10px] leading-relaxed text-slate-400">{caption}</p>
    </div>
  );
}

export function SiamKcfLab({ meta }: { meta: CaseMeta }) {
  const [occlusion, setOcclusion] = useState(0);
  const [gaussianSigma, setGaussianSigma] = useState(0.18);

  const drift = useMemo(() => updateDrift({ occlusion, gaussianSigma }), [occlusion, gaussianSigma]);
  const siamValues = useMemo(() => drift.siam.response.flat(), [drift]);
  const kcfValues = useMemo(() => drift.kcf.response.flat(), [drift]);
  const peakRatio = drift.siam.peakValue > 1e-6 ? drift.kcf.peakValue / drift.siam.peakValue : 0;

  return (
    <CaseFrame meta={meta}>
      <LabPanel
        title="互相关响应图对比"
        hint="两张图都在做「模板在搜索区域上滑动找最像的位置」：左边是 SiamFC 的归一化互相关（空域滑动，45×45），右边是 KCF 的核相关响应（循环移位，频域 FFT 计算，64×64）。白虚线是目标真实位置，绿圈是响应峰值。"
      >
        <div className="grid gap-3 sm:grid-cols-2">
          <SliderRow
            label="遮挡比例"
            value={occlusion}
            min={0}
            max={0.8}
            step={0.05}
            onChange={setOcclusion}
            hint="静止遮挡条带盖住目标模板顶部的比例，逐帧演化 5 帧。"
          />
          <SliderRow
            label="高斯核 σ"
            value={gaussianSigma}
            min={0.06}
            max={0.6}
            step={0.02}
            onChange={setGaussianSigma}
            hint="KCF 的高斯核带宽：越小响应越尖锐、越容易锁死在局部极大；越大响应越平坦。"
          />
        </div>
      </LabPanel>

      <div className="grid grid-cols-2 gap-3">
        <ResponsePanel
          title="SiamFC · 归一化互相关"
          values={siamValues}
          size={PATCH_SIZE}
          peak={drift.siam.peak}
          target={drift.target}
          accent="#34d399"
          caption={`峰值 (${drift.siam.peak.x.toFixed(1)}, ${drift.siam.peak.y.toFixed(1)})，响应 ${drift.siam.peakValue.toFixed(3)}。模板永远是第 0 帧，在线零更新。`}
        />
        <ResponsePanel
          title="KCF · 高斯核相关"
          values={kcfValues}
          size={PATCH_SIZE}
          peak={drift.kcf.peak}
          target={drift.target}
          accent="#fbbf24"
          caption={`峰值 (${drift.kcf.peak.x.toFixed(1)}, ${drift.kcf.peak.y.toFixed(1)})，响应 ${drift.kcf.peakValue.toFixed(3)}。每帧用估计位置的外观更新模型（含上下文）。`}
        />
      </div>

      <div className="grid grid-cols-3 gap-2">
        <Stat label="SiamFC 峰值偏移" value={`${drift.siam.error.toFixed(1)} px`} />
        <Stat label="KCF 峰值偏移" value={`${drift.kcf.error.toFixed(1)} px`} />
        <Stat label="响应峰值比 KCF/Siam" value={peakRatio.toFixed(2)} />
      </div>

      <div className="grid gap-2 sm:grid-cols-2">
        <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
          SiamFC（在线零更新）：模板永远是最干净的第 0 帧。遮挡比例上升时峰值响应单调下降（{drift.siam.peakValue.toFixed(3)}），但峰值位置始终贴着真实目标，偏移只有 {drift.siam.error.toFixed(1)} px——它不会把遮挡物学进模板，也就不会「越更新越错」。
        </p>
        <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
          KCF（逐帧更新模板）：每帧把估计位置周围的外观写回模型，遮挡物与背景被一起学进去。峰值响应看起来仍然很高（{drift.kcf.peakValue.toFixed(3)}，给人「很自信」的假象），但峰值位置已经偏离目标 {drift.kcf.error.toFixed(1)} px，而且误差会随帧累积。这就是相关滤波「模型漂移」的根源；SiamFC 的取舍是牺牲对目标外观变化的适应能力，换取零更新的稳定性。
        </p>
      </div>
    </CaseFrame>
  );
}

/* ------------------------------------------------------------------ */
/* 7.x 多目标数据关联：SORT vs ByteTrack                                */
/* ------------------------------------------------------------------ */

const MOT_W = 164;
const MOT_H = 106;

function boxCenter(box: { x: number; y: number; w: number; h: number }) {
  return { x: box.x + box.w / 2, y: box.y + box.h / 2 };
}

export function MotAssocLab({ meta }: { meta: CaseMeta }) {
  const [mode, setMode] = useState<AssocMode>("sort");
  const [highThreshold, setHighThreshold] = useState(0.5);
  const [iouGate, setIouGate] = useState(0.3);

  const frame = useMemo(() => syntheticFrame({}), []);
  const result = useMemo(
    () => associate({ highThreshold, iouGate, mode }),
    [highThreshold, iouGate, mode],
  );

  const matchedPairs = useMemo(
    () => new Set(result.pairs.map((pair) => `${pair.trackId}-${pair.detId}`)),
    [result],
  );
  const matchedTrackIds = new Set(result.pairs.map((pair) => pair.trackId));
  const matchedDetIds = new Set(result.pairs.map((pair) => pair.detId));

  return (
    <CaseFrame meta={meta}>
      <LabPanel
        title="帧关联实验台"
        hint="蓝框：5 条轨迹的卡尔曼预测；绿框：高分检测；黄虚线：低分检测（0.1~0.5）；灰框：未匹配检测。第一阶段用高分框做匈牙利最优分配，第二阶段是否用低分框补救由关联策略决定。"
      >
        <div className="grid gap-3 sm:grid-cols-[auto_1fr_1fr] sm:items-end">
          <div className="space-y-1">
            <p className="text-[11px] text-slate-500 dark:text-slate-400">关联策略</p>
            <Segmented<AssocMode>
              label="关联策略"
              value={mode}
              onChange={setMode}
              options={[
                { value: "sort", label: "SORT" },
                { value: "bytetrack", label: "ByteTrack" },
              ]}
            />
          </div>
          <SliderRow
            label="高分阈值"
            value={highThreshold}
            min={0.3}
            max={0.95}
            step={0.01}
            onChange={setHighThreshold}
            hint="score 高于该值的检测进入第一轮关联。"
          />
          <SliderRow
            label="IoU 门限"
            value={iouGate}
            min={0.1}
            max={0.8}
            step={0.05}
            onChange={setIouGate}
            hint="低于该 IoU 的配对不允许，避免把远处的框硬配给轨迹。"
          />
        </div>
      </LabPanel>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">预测框与检测框</p>
          <svg viewBox={`0 0 ${MOT_W} ${MOT_H}`} className="block w-full rounded-lg bg-slate-50 dark:bg-slate-950" role="img" aria-label="多目标跟踪的预测框、检测框与匹配关系">
            {result.pairs.map((pair) => {
              const track = frame.tracks.find((item) => item.id === pair.trackId)!;
              const det = frame.dets.find((item) => item.id === pair.detId)!;
              const from = boxCenter(track);
              const to = boxCenter(det);
              return (
                <line
                  key={`${pair.trackId}-${pair.detId}`}
                  x1={from.x}
                  y1={from.y}
                  x2={to.x}
                  y2={to.y}
                  stroke={pair.stage === 1 ? "#10b981" : "#f59e0b"}
                  strokeWidth={0.8}
                  strokeDasharray={pair.stage === 1 ? undefined : "1.6 1.2"}
                />
              );
            })}
            {frame.tracks.map((track) => {
              const matched = matchedTrackIds.has(track.id);
              return (
                <g key={`track-${track.id}`}>
                  <rect
                    x={track.x}
                    y={track.y}
                    width={track.w}
                    height={track.h}
                    fill="none"
                    stroke={matched ? "#3b82f6" : "#f43f5e"}
                    strokeWidth={0.9}
                    strokeDasharray={matched ? undefined : "2 1.5"}
                  />
                  <text
                    x={track.x + 1}
                    y={track.y - 1.5}
                    fontSize={5}
                    className={matched ? "fill-blue-600 dark:fill-blue-300" : "fill-rose-600 dark:fill-rose-300"}
                  >
                    {track.label}
                  </text>
                </g>
              );
            })}
            {frame.dets.map((det) => {
              const low = det.score < highThreshold;
              const matched = matchedDetIds.has(det.id);
              return (
                <g key={`det-${det.id}`}>
                  <rect
                    x={det.x}
                    y={det.y}
                    width={det.w}
                    height={det.h}
                    fill="none"
                    stroke={!matched ? "#94a3b8" : low ? "#f59e0b" : "#10b981"}
                    strokeWidth={0.9}
                    strokeDasharray={low ? "2 1.5" : undefined}
                  />
                  <text x={det.x + 1} y={det.y + det.h + 4.5} fontSize={4.6} className="fill-slate-500 dark:fill-slate-400">
                    {det.id}·{det.score.toFixed(2)}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-slate-500 dark:text-slate-400">
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-blue-500" />已匹配轨迹</span>
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-rose-500" />未匹配（ID 风险）</span>
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-emerald-500" />高分检测</span>
            <span className="flex items-center gap-1"><i className="h-1.5 w-1.5 rounded-full bg-amber-500" />低分检测</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">IoU 代价矩阵</p>
            <span className="text-[10px] text-slate-400">行 = 轨迹，列 = 检测</span>
          </div>
          <div
            className="grid gap-[2px]"
            style={{ gridTemplateColumns: `26px repeat(${frame.dets.length}, minmax(0, 1fr))` }}
          >
            <span />
            {frame.dets.map((det) => (
              <span key={`head-${det.id}`} className="text-center font-mono text-[8px] text-slate-400">
                {det.id}
              </span>
            ))}
            {frame.tracks.map((track, row) => (
              <Fragment key={`row-${track.id}`}>
                <span className="flex items-center font-mono text-[9px] text-slate-500 dark:text-slate-400">{track.label}</span>
                {frame.dets.map((det, col) => {
                  const iou = result.iou[row]![col]!;
                  const matched = matchedPairs.has(`${track.id}-${det.id}`);
                  return (
                    <span
                      key={`cell-${track.id}-${det.id}`}
                      title={`${track.label} → D${det.id}：IoU ${iou.toFixed(3)}，score ${det.score.toFixed(2)}`}
                      className={`flex h-5 items-center justify-center rounded-[2px] font-mono text-[8px] text-slate-600 dark:text-slate-200 ${
                        matched ? "ring-1 ring-emerald-500/80" : ""
                      }`}
                      style={{ backgroundColor: `rgba(56, 189, 248, ${(0.08 + iou * 0.45).toFixed(2)})` }}
                    >
                      {iou.toFixed(2).slice(1)}
                    </span>
                  );
                })}
              </Fragment>
            ))}
          </div>
          <p className="mt-1.5 text-[10px] leading-relaxed text-slate-400">
            单元格数字是 IoU（省略前导 0），绿圈为该策略最终接受的配对；IoU 低于门限的格子即使被分配也会被丢弃。
          </p>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-2">
        <Stat label="匹配对数" value={`${result.matchedCount} / 5`} />
        <Stat label="救回数" value={result.rescued} />
        <Stat label="ID 风险（未匹配轨迹）" value={result.unmatchedTrackCount} />
      </div>

      <LabPanel
        title="这一帧的关联明细"
        hint={`高分检测 ${result.highCount} 个、低分检测 ${result.lowCount} 个；未匹配检测 ${result.unmatchedDetCount} 个。`}
      >
        <div className="flex flex-wrap gap-1.5">
          {result.pairs.map((pair) => (
            <span
              key={`${pair.trackId}-${pair.detId}`}
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                pair.stage === 1
                  ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300"
                  : "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300"
              }`}
            >
              A{pair.trackId} → D{pair.detId} · IoU {pair.iou.toFixed(2)}
              {pair.stage === 2 ? " · 低分救回" : ""}
            </span>
          ))}
          {result.unmatchedTracks.map((id) => (
            <span key={`miss-${id}`} className="rounded-full bg-rose-50 px-2 py-0.5 text-[10px] font-medium text-rose-700 dark:bg-rose-900/30 dark:text-rose-300">
              A{id} 未匹配
            </span>
          ))}
        </div>
        <p className="mt-2 rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
          SORT 只用高分框：低分框（常出现在遮挡、运动模糊时）被直接丢掉，对应轨迹立即失去观测，只能靠卡尔曼预测硬撑，超时就被删掉、目标再出现时拿到新 ID（ID Switch）。ByteTrack 把低分框也利用起来：高分框先匹配全部轨迹，剩下的轨迹再和低分框做第二次匹配，并且规定低分框绝不新建 ID——于是 A3、A5 这样的目标被「救回」。代价是低分框更不可靠，必须靠 IoU 门限严格控制。课件对应小节：7.5 多目标跟踪与数据关联。
        </p>
      </LabPanel>
    </CaseFrame>
  );
}
