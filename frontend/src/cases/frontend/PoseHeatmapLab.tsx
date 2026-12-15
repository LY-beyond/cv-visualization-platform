import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import {
  COCO_SKELETON,
  IMAGE_SIZE,
  cocoKeypoints17,
  evaluateDecoding,
  gaussianHeatmap,
  sweepSigma,
  type Heatmap,
  type SigmaPoint,
} from "./pose/heatmap";

type Resolution = "16" | "32" | "64";

const RESOLUTIONS: { value: Resolution; label: string }[] = [
  { value: "16", label: "16×16" },
  { value: "32", label: "32×32" },
  { value: "64", label: "64×64" },
];

/** 热图色带：低响应深蓝 → 中响应紫红 → 高响应亮黄。 */
function heatColor(value: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, value));
  return [
    Math.round(255 * Math.pow(t, 0.8)),
    Math.round(230 * Math.pow(t, 2.2)),
    Math.round(210 * Math.pow(1 - t, 1.2) + 40 * t),
  ];
}

/** 单点热图 / 全部点叠加热图都画到 96px 级别的 canvas 上（按热图分辨率绘制后由 CSS 拉伸）。 */
function HeatmapCanvas({ heatmap, label }: { heatmap: Heatmap; label: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    canvas.width = heatmap.size;
    canvas.height = heatmap.size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const data = ctx.createImageData(heatmap.size, heatmap.size);
    for (let row = 0; row < heatmap.size; row += 1) {
      for (let col = 0; col < heatmap.size; col += 1) {
        const [r, g, b] = heatColor(heatmap.data[row][col]);
        const offset = (row * heatmap.size + col) * 4;
        data.data[offset] = r;
        data.data[offset + 1] = g;
        data.data[offset + 2] = b;
        data.data[offset + 3] = 255;
      }
    }
    ctx.putImageData(data, 0, 0);
  }, [heatmap]);

  return (
    <canvas
      ref={ref}
      role="img"
      aria-label={label}
      className="absolute inset-0 h-full w-full [image-rendering:pixelated]"
    />
  );
}

function SweepChart({ points, size }: { points: SigmaPoint[]; size: number }) {
  if (points.length < 2) return null;
  const width = 300;
  const height = 104;
  const padLeft = 24;
  const padRight = 26;
  const padTop = 10;
  const padBottom = 20;
  const minSigma = points[0].sigma;
  const maxSigma = points[points.length - 1].sigma;
  const maxError = Math.max(...points.map((point) => point.meanErrorCentroid), 0.001);

  const x = (sigma: number) => padLeft + ((sigma - minSigma) / (maxSigma - minSigma)) * (width - padLeft - padRight);
  const yPck = (value: number) => padTop + (1 - value) * (height - padTop - padBottom);
  const yError = (value: number) => padTop + (1 - value / maxError) * (height - padTop - padBottom);
  const polyline = (values: number[], scale: (value: number) => number) =>
    values.map((value, index) => `${x(points[index].sigma).toFixed(1)},${scale(value).toFixed(1)}`).join(" ");

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full" role="img" aria-label={`${size}×${size} 热图下的 σ 扫描曲线`}>
        <rect x={0} y={0} width={width} height={height} className="fill-transparent" />
        {[0, 0.5, 1].map((value) => (
          <g key={value}>
            <line
              x1={padLeft}
              x2={width - padRight}
              y1={yPck(value)}
              y2={yPck(value)}
              className="stroke-slate-200 dark:stroke-slate-700"
              strokeWidth={0.6}
              strokeDasharray={value === 0 ? undefined : "2 2"}
            />
            <text x={padLeft - 3} y={yPck(value) + 2} textAnchor="end" fontSize={6} className="fill-slate-400">
              {value.toFixed(1)}
            </text>
          </g>
        ))}
        {[minSigma, (minSigma + maxSigma) / 2, maxSigma].map((sigma) => (
          <text key={sigma} x={x(sigma)} y={height - 8} textAnchor="middle" fontSize={6} className="fill-slate-400">
            σ={sigma.toFixed(1)}
          </text>
        ))}

        <polyline
          points={polyline(points.map((point) => point.meanErrorCentroid), yError)}
          fill="none"
          className="stroke-amber-400"
          strokeWidth={1.2}
          strokeDasharray="3 2"
        />
        <polyline
          points={polyline(points.map((point) => point.pckPeak), yPck)}
          fill="none"
          className="stroke-slate-400"
          strokeWidth={1.4}
        />
        <polyline
          points={polyline(points.map((point) => point.pckCentroid), yPck)}
          fill="none"
          className="stroke-brand-500"
          strokeWidth={1.8}
        />
        {points.map((point) => (
          <circle key={point.sigma} cx={x(point.sigma)} cy={yPck(point.pckCentroid)} r={1.1} className="fill-brand-500" />
        ))}
      </svg>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-slate-400">
        <span className="flex items-center gap-1">
          <span className="h-0.5 w-4 rounded bg-brand-500" />质心 PCK@0.2
        </span>
        <span className="flex items-center gap-1">
          <span className="h-0.5 w-4 rounded bg-slate-400" />argmax PCK@0.2
        </span>
        <span className="flex items-center gap-1">
          <span className="h-0.5 w-4 rounded bg-amber-400" />质心平均误差（右轴 0~{maxError.toFixed(2)} px）
        </span>
      </div>
    </div>
  );
}

export function PoseHeatmapLab({ meta }: { meta: CaseMeta }) {
  const [resolution, setResolution] = useState<Resolution>("32");
  const [sigma, setSigma] = useState(3);
  const [selected, setSelected] = useState(-1);

  const size = Number(resolution);
  const points = useMemo(() => cocoKeypoints17(), []);
  const heatmaps = useMemo(() => gaussianHeatmap(points, { size, sigma }), [points, size, sigma]);
  const result = useMemo(() => evaluateDecoding({ size, sigma }), [size, sigma]);
  const curve = useMemo(() => sweepSigma({ size }), [size]);

  const displayedHeatmap = useMemo<Heatmap>(() => {
    if (selected >= 0) return heatmaps[selected];
    const data = heatmaps[0].data.map((row, rowIndex) =>
      row.map((_, colIndex) => Math.max(...heatmaps.map((heatmap) => heatmap.data[rowIndex][colIndex]))),
    );
    return { size, data };
  }, [heatmaps, selected, size]);

  const emptyCount = result.items.filter((item) => item.peakError > result.threshold).length;

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件对应小节：热图回归 → argmax 解码 → 亚像素质心解码 → PCK 评价。96×96 画布内的 17 点站姿与高斯热图都在本页真实生成，
        argmax 与质心两种解码器逐点真实计算误差；PCK@0.2 的阈值取原图短边的 20%（19.2 px）。σ 以原图像素为单位，
        热图按 8 bit 量化，因此 σ 相对格子过小时峰值会被量化成 0，解码直接失效。
      </p>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel
          title="真值热图与骨架"
          hint={
            selected >= 0
              ? `当前显示「${points[selected].label}」的热图；骨架与绿点为 17 点真值。`
              : "当前显示 17 点热图逐格取最大后的叠加结果；骨架与绿点为 17 点真值。"
          }
        >
          <div className="relative aspect-square overflow-hidden rounded-lg bg-slate-950">
            <HeatmapCanvas heatmap={displayedHeatmap} label="关键点热图" />
            <svg viewBox={`0 0 ${IMAGE_SIZE} ${IMAGE_SIZE}`} className="absolute inset-0 h-full w-full">
              {COCO_SKELETON.map(([a, b]) => (
                <line
                  key={`${a}-${b}`}
                  x1={points[a].x}
                  y1={points[a].y}
                  x2={points[b].x}
                  y2={points[b].y}
                  className="stroke-slate-100/70"
                  strokeWidth={0.9}
                />
              ))}
              {points.map((point, index) => (
                <circle
                  key={point.name}
                  cx={point.x}
                  cy={point.y}
                  r={selected === index ? 2.2 : 1.4}
                  className={selected === index ? "fill-emerald-300" : "fill-emerald-400"}
                />
              ))}
            </svg>
          </div>
          <div className="mt-2 grid grid-cols-2 gap-2">
            <Stat label="热图边长" value={`${size} × ${size}`} />
            <Stat label="格子边长" value={`${(IMAGE_SIZE / size).toFixed(2)} px`} />
          </div>
        </LabPanel>

        <LabPanel title="解码对比" hint="绿 = 真值，红 = argmax 峰值，蓝 = 峰值邻域加权质心（半径 1 格）。">
          <div className="relative aspect-square overflow-hidden rounded-lg bg-slate-950">
            <svg viewBox={`0 0 ${IMAGE_SIZE} ${IMAGE_SIZE}`} className="absolute inset-0 h-full w-full">
              {[24, 48, 72].map((value) => (
                <g key={value}>
                  <line x1={value} y1={0} x2={value} y2={IMAGE_SIZE} className="stroke-slate-700/60" strokeWidth={0.4} />
                  <line x1={0} y1={value} x2={IMAGE_SIZE} y2={value} className="stroke-slate-700/60" strokeWidth={0.4} />
                </g>
              ))}
              {COCO_SKELETON.map(([a, b]) => (
                <line
                  key={`${a}-${b}`}
                  x1={points[a].x}
                  y1={points[a].y}
                  x2={points[b].x}
                  y2={points[b].y}
                  className="stroke-slate-100/40"
                  strokeWidth={0.7}
                />
              ))}
              {result.items.map((item) => (
                <g key={item.name}>
                  {item.centroidError > 1.5 && (
                    <line
                      x1={item.truth.x}
                      y1={item.truth.y}
                      x2={item.centroid.x}
                      y2={item.centroid.y}
                      className="stroke-amber-300/70"
                      strokeWidth={0.5}
                    />
                  )}
                  <circle cx={item.truth.x} cy={item.truth.y} r={1.5} className="fill-emerald-400" />
                  <circle cx={item.peak.x} cy={item.peak.y} r={1.2} className="fill-rose-500" />
                  <circle cx={item.centroid.x} cy={item.centroid.y} r={1.2} className="fill-sky-400" />
                </g>
              ))}
            </svg>
          </div>
          <div className="mt-2 grid grid-cols-3 gap-2">
            <Stat label="平均误差（质心）" value={`${result.centroid.meanError.toFixed(2)} px`} />
            <Stat label="最大误差（质心）" value={`${result.centroid.maxError.toFixed(2)} px`} />
            <Stat label="PCK@0.2" value={`${(result.centroid.pck * 100).toFixed(1)}%`} />
          </div>
          <p className="mt-1.5 text-[10px] leading-relaxed text-slate-400">
            argmax 解码：平均误差 {result.peak.meanError.toFixed(2)} px，最大误差 {result.peak.maxError.toFixed(2)} px，
            PCK@0.2 {(result.peak.pck * 100).toFixed(1)}%。阈值 {result.threshold.toFixed(1)} px。
          </p>
        </LabPanel>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel title="热图参数">
          <div className="space-y-3">
            <div className="space-y-1">
              <p className="text-[11px] text-slate-500 dark:text-slate-400">热图分辨率</p>
              <Segmented options={RESOLUTIONS} value={resolution} onChange={setResolution} label="热图分辨率" />
            </div>
            <SliderRow
              label="高斯 σ"
              value={sigma}
              min={1}
              max={6}
              step={0.5}
              onChange={setSigma}
              suffix=" px"
              hint="σ 是原图像素尺度的高斯宽度：过小则峰值落在格子之间、量化后丢失；过大则邻域质心被压向格子中心。"
            />
            <div className="space-y-1">
              <label htmlFor="pose-heatmap-point" className="text-[11px] text-slate-500 dark:text-slate-400">
                叠加显示的热图
              </label>
              <select
                id="pose-heatmap-point"
                value={selected}
                onChange={(event) => setSelected(Number(event.target.value))}
                className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <option value={-1}>全部关键点（逐格取最大）</option>
                {points.map((point, index) => (
                  <option key={point.name} value={index}>
                    {index + 1}. {point.label}
                  </option>
                ))}
              </select>
            </div>
            {emptyCount > 0 && (
              <p className="rounded-lg bg-rose-50 px-2.5 py-2 text-[11px] leading-relaxed text-rose-600 dark:bg-rose-900/20 dark:text-rose-300">
                有 {emptyCount} 个关键点的热图在 8 bit 量化后整幅为 0，argmax 退化为左上角格子——当前 σ 相对格子太小。
              </p>
            )}
          </div>
        </LabPanel>

        <LabPanel
          title={`σ 扫描（${size}×${size}）`}
          hint="固定分辨率、只改 σ：PCK@0.2 大部分区间饱和在 1，真正的差别体现在平均误差的 U 形上；σ 极小时热图被量化成 0，PCK 才明显掉落。"
        >
          <SweepChart points={curve} size={size} />
          <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
            {size === 16
              ? "16×16 网格格子边长 6 px，σ=0.5 时高斯在格子中心采样后全部量化为 0；σ≥1 后 PCK@0.2 恒为 1，平均误差在 σ≈3 处最小。"
              : size === 32
                ? "32×32 网格格子边长 3 px，σ 在 1~6 内热图都不会被量化掉，PCK@0.2 恒为 1，平均误差随 σ 增大缓慢上升。"
                : "64×64 网格格子边长 1.5 px，量化问题基本消失，质心解码误差在 σ≈1 时最小，σ 越大越被邻域平均拉偏。"}
          </p>
        </LabPanel>
      </div>
    </CaseFrame>
  );
}

export default PoseHeatmapLab;
