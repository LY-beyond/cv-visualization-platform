import { useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import { HEAT_COOL, heatColor } from "./shared/vizPalette";
import {
  DEFAULT_PATCH,
  DEFAULT_SAMPLE_RATIO,
  DEFAULT_THRESHOLD,
  SURFACE_SIZE,
  buildMemoryBank,
  scoreImage,
  syntheticSurface,
} from "./detect/anomalyDetect";
import { compare, syntheticDetections } from "./detect/detrMatch";
import {
  DETECT_NMS_IOU,
  SCENE_SIZE,
  TEMPLATE_SIZE,
  buildTemplate,
  compareSumCost,
  detectCandidates,
  nccTemplateMatch,
  syntheticScene,
  type RectRegion,
} from "./detect/traditionalDetect";

/** 把 0~1 的灰度矩阵画进离屏 canvas，返回可直接放进 SVG 的 dataURL（浏览器端真实成像）。 */
function imageDataUrl(image: number[][]): string {
  if (typeof document === "undefined") return "";
  const height = image.length;
  const width = image[0]?.length ?? 0;
  if (height === 0 || width === 0) return "";
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) return "";
  const data = context.createImageData(width, height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const value = Math.round(Math.max(0, Math.min(1, image[y][x])) * 255);
      const offset = (y * width + x) * 4;
      data.data[offset] = value;
      data.data[offset + 1] = value;
      data.data[offset + 2] = value;
      data.data[offset + 3] = 255;
    }
  }
  context.putImageData(data, 0, 0);
  return canvas.toDataURL("image/png");
}

function LegendDot({ className }: { className: string }) {
  return <span className={`inline-block h-2 w-2 rounded-sm ${className}`} />;
}

/** 45 个 16×16 矩形特征（Viola-Jones 每个扫描窗口的典型特征数量），用于积分图代价对比。 */
const FORTY_FIVE_RECTS: RectRegion[] = Array.from({ length: 45 }, (_, index) => {
  const column = index % 9;
  const row = Math.floor(index / 9);
  return { x0: column * 9 + 2, y0: row * 17 + 2, x1: column * 9 + 18, y1: row * 17 + 18 };
});

export function TraditionalDetectLab({ meta }: { meta: CaseMeta }) {
  const [stride, setStride] = useState(4);
  const [threshold, setThreshold] = useState(0.75);
  const [scales, setScales] = useState(1);

  const scene = useMemo(() => syntheticScene({ shape: "ring", scale: 1 }), []);
  const template = useMemo(() => buildTemplate({ shape: "ring" }), []);
  const match = useMemo(() => nccTemplateMatch(scene.image, template, { stride }), [scene, template, stride]);
  const detection = useMemo(
    () => detectCandidates({ stride, threshold, scales }),
    [stride, threshold, scales],
  );
  const sumCost = useMemo(() => compareSumCost(scene.image, FORTY_FIVE_RECTS), [scene]);
  const sceneUrl = useMemo(() => imageDataUrl(scene.image), [scene]);
  const templateUrl = useMemo(() => imageDataUrl(template), [template]);

  const peak = match.peaks[0];
  const columns = match.response[0]?.length ?? 0;
  const maxPositive = useMemo(() => {
    let max = 0;
    for (const row of match.response) for (const value of row) max = Math.max(max, value);
    return max > 1e-6 ? max : 1;
  }, [match]);

  const heatCells = useMemo(
    () =>
      match.response.map((row, rowIndex) =>
        row.map((value, columnIndex) => (
          <rect
            key={`${rowIndex}-${columnIndex}`}
            x={columnIndex}
            y={rowIndex}
            width={1}
            height={1}
            fill={heatColor(Math.max(0, value) / maxPositive, HEAT_COOL)}
          />
        )),
      ),
    [match, maxPositive],
  );

  const windowLines: number[] = [];
  for (let index = 0; index < match.positions; index += 1) windowLines.push(index * stride);
  windowLines.push((match.positions - 1) * stride + match.templateSize);

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件对应小节：传统检测的滑窗 + 模板匹配（NCC）、多尺度与 NMS，以及 Viola-Jones 的积分图加速。
        下面的场景、响应图、候选框与运算次数全部由前端真实计算：NCC 为像素级的零均值归一化互相关，
        积分图求和与逐像素求和的结果逐位一致。
      </p>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel
          title="合成场景（96×96）与滑窗候选"
          hint={`绿框 = 阈值过滤 + NMS 后的候选；琥珀虚线 = 真值；蓝虚线 = 当前最强 NCC 窗口（${peak ? peak.score.toFixed(3) : "无"}）。`}
          right={
            <span className="flex items-center gap-1 text-[10px] text-slate-400">
              <img
                alt="模板"
                src={templateUrl}
                width={TEMPLATE_SIZE}
                height={TEMPLATE_SIZE}
                className="h-6 w-6 rounded border border-slate-300 [image-rendering:pixelated] dark:border-slate-600"
              />
              模板 {TEMPLATE_SIZE}×{TEMPLATE_SIZE}
            </span>
          }
        >
          <svg
            viewBox={`0 0 ${SCENE_SIZE} ${SCENE_SIZE}`}
            className="w-full rounded-lg border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-800"
            role="img"
            aria-label="合成场景、滑窗网格与候选框"
          >
            <image href={sceneUrl} width={SCENE_SIZE} height={SCENE_SIZE} preserveAspectRatio="none" />
            {windowLines.map((position) => (
              <g key={`line-${position}`} stroke="rgba(148,163,184,0.45)" strokeWidth={0.25}>
                <line x1={position} y1={0} x2={position} y2={SCENE_SIZE} />
                <line x1={0} y1={position} x2={SCENE_SIZE} y2={position} />
              </g>
            ))}
            <rect
              x={scene.target.x}
              y={scene.target.y}
              width={scene.target.w}
              height={scene.target.h}
              fill="none"
              stroke="#f59e0b"
              strokeWidth={0.7}
              strokeDasharray="2 1.5"
            />
            {peak && (
              <rect
                x={peak.x}
                y={peak.y}
                width={peak.w}
                height={peak.h}
                fill="rgba(37,99,235,0.08)"
                stroke="#2563eb"
                strokeWidth={0.6}
                strokeDasharray="2 1.2"
              />
            )}
            {detection.candidates.map((candidate, index) => (
              <rect
                key={`candidate-${index}`}
                x={candidate.x}
                y={candidate.y}
                width={candidate.w}
                height={candidate.h}
                fill="rgba(16,185,129,0.14)"
                stroke="#059669"
                strokeWidth={0.7}
              />
            ))}
          </svg>
          <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <LegendDot className="bg-emerald-500" />候选框（NMS 后）
            </span>
            <span className="flex items-center gap-1">
              <LegendDot className="bg-amber-500" />真值框
            </span>
            <span className="flex items-center gap-1">
              <LegendDot className="bg-brand-500" />最强 NCC 窗口
            </span>
          </div>
        </LabPanel>

        <LabPanel
          title="NCC 响应热图"
          hint={`每个格子是一次滑窗位置，色标按当前峰值 ${maxPositive.toFixed(3)} 归一化；浅色 = 低响应，深紫 = 高响应。`}
        >
          <svg
            viewBox={`0 0 ${columns} ${match.response.length}`}
            className="w-full rounded-lg border border-slate-200 dark:border-slate-700"
            shapeRendering="crispEdges"
            role="img"
            aria-label="NCC 响应热图"
          >
            {heatCells}
            {peak && (
              <rect
                x={(peak.x / stride)}
                y={(peak.y / stride)}
                width={1}
                height={1}
                fill="none"
                stroke="#ef4444"
                strokeWidth={0.18}
              />
            )}
          </svg>
          <div className="mt-2 grid grid-cols-3 gap-1.5">
            <Stat label="滑窗次数" value={match.windows} />
            <Stat label="候选数" value={detection.candidates.length} />
            <Stat label="最佳 IoU" value={detection.bestIou.toFixed(3)} />
          </div>
        </LabPanel>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel title="控制参数">
          <div className="space-y-2.5">
            <SliderRow
              label="滑窗步长"
              value={stride}
              min={2}
              max={8}
              step={1}
              onChange={setStride}
              suffix=" px"
              hint="步长越小窗口越密、越不容易漏检，但滑窗次数按平方增长。"
            />
            <SliderRow
              label="NCC 阈值"
              value={threshold}
              min={0.5}
              max={0.99}
              step={0.01}
              onChange={setThreshold}
              hint={`当前各尺度峰值 ${detection.scalePeaks.map((item) => item.peak.toFixed(2)).join(" / ")}；阈值超过峰值就会漏检。`}
            />
            <SliderRow
              label="尺度数"
              value={scales}
              min={1}
              max={3}
              step={1}
              onChange={setScales}
              hint="尺度 = 模板尺寸 16 / 20 / 24 px；与目标尺寸不匹配的尺度响应很低，却照样消耗算力。"
            />
          </div>
          <div className="mt-2 space-y-1 rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800/60">
            {detection.scalePeaks.map((item) => (
              <div key={item.scale} className="flex items-center justify-between text-[10px] text-slate-500 dark:text-slate-400">
                <span>
                  尺度 {item.scale} · {item.size}px 模板 · {item.windows} 次滑窗
                </span>
                <span className="font-mono text-slate-600 dark:text-slate-300">峰值 {item.peak.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </LabPanel>

        <LabPanel title="本次计算的读数">
          <div className="space-y-1.5 text-[11px] text-slate-500 dark:text-slate-400">
            <div className="flex justify-between">
              <span>NCC 峰值（尺度 1）</span>
              <span className="font-mono text-slate-700 dark:text-slate-200">{maxPositive.toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span>阈值前高分窗口 / NMS 后候选</span>
              <span className="font-mono text-slate-700 dark:text-slate-200">
                {detection.rawCount} / {detection.candidates.length}
              </span>
            </div>
            <div className="flex justify-between">
              <span>NMS 去重的 IoU 阈值</span>
              <span className="font-mono text-slate-700 dark:text-slate-200">{DETECT_NMS_IOU}</span>
            </div>
            <div className="flex justify-between">
              <span>总滑窗次数（含全部尺度）</span>
              <span className="font-mono text-slate-700 dark:text-slate-200">{detection.cost}</span>
            </div>
            <div className="flex justify-between">
              <span>真值框尺寸</span>
              <span className="font-mono text-slate-700 dark:text-slate-200">
                {scene.target.w.toFixed(1)} × {scene.target.h.toFixed(1)} px
              </span>
            </div>
            <p className="pt-1 leading-relaxed">
              {detection.best
                ? `最佳候选 (${detection.best.x}, ${detection.best.y}) 与真值 IoU = ${detection.bestIou.toFixed(3)}。`
                : "当前参数下没有候选：阈值高于 NCC 峰值，或步长过大导致窗口错过了目标中心。"}
            </p>
          </div>
        </LabPanel>
      </div>

      <LabPanel title="积分图：一次建表，任意矩形 O(1) 求和">
        <div className="grid gap-2 sm:grid-cols-2">
          <div className="rounded-lg border border-slate-200 p-2 dark:border-slate-700">
            <p className="text-[10px] text-slate-400">逐像素求和 · 45 个 16×16 矩形</p>
            <p className="mt-0.5 font-mono text-sm text-slate-700 dark:text-slate-200">{sumCost.directOps.toLocaleString()} 次加法</p>
            <p className="mt-1 text-[10px] leading-relaxed text-slate-400">每个矩形都要遍历 256 个像素。</p>
          </div>
          <div className="rounded-lg border border-slate-200 p-2 dark:border-slate-700">
            <p className="text-[10px] text-slate-400">积分图 · 同一批 45 个矩形</p>
            <p className="mt-0.5 font-mono text-sm text-slate-700 dark:text-slate-200">{sumCost.integralOps} 次查表</p>
            <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
              建表一次性 {sumCost.buildOps.toLocaleString()} 次加法，快 {sumCost.speedup.toFixed(0)} 倍。
            </p>
          </div>
        </div>
        <p className="mt-2 rounded-lg bg-amber-50/70 px-3 py-2 text-[11px] leading-relaxed text-amber-800 dark:bg-amber-900/20 dark:text-amber-200">
          注意画面尺寸：在 96×96 的小图上，建表成本（{sumCost.buildOps.toLocaleString()} 次加法）比 45 个特征本身还贵，
          积分图只在「大图 + 成千上万个扫描窗口」时才真正划算。Viola-Jones 正是扫描数十万个窗口、每个窗口算几十个 Haar 特征，
          所以积分图把每个特征从 256 次加法降到 4 次查表才成为关键优化。
        </p>
      </LabPanel>

      <LabPanel title="Viola-Jones 与 DPM：传统检测的两条主线">
        <div className="space-y-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">Viola-Jones（2001，人脸检测）：</span>
            用 Haar 类矩形特征描述「明暗对比」，积分图让每个特征只需 4 次查表；再用 AdaBoost 从数十万个特征里挑出几千个弱分类器，
            级联成强分类器。级联的意义是「早期否决」：绝大多数背景窗口在前几级就被丢掉，只有极少数窗口走完全部级联。
            本页只做文字说明，未实现 Haar 特征与级联，但滑窗计数与积分图代价是真实算出来的。
          </p>
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">DPM（2008~2010）：</span>
            把目标拆成若干部件（例如「头 + 躯干 + 腿」），每个部件一个 HOG 模板，检测分数 = 各部件根模板得分 + 部件相对根位置的形变代价，
            用 latent SVM 训练。DPM 需要多尺度图像金字塔 + 部件组合，计算量远高于单模板滑窗，也是 HOG + SVM 时代的精度上限。
          </p>
          <p>
            共同的局限：模板是人工设计、尺寸固定、对形变与视角鲁棒性差。把模板换成卷积核、把手工特征换成学习到的特征，
            就自然过渡到后面的两阶段（R-CNN 系列）与单阶段（YOLO 系列）检测器。
          </p>
        </div>
      </LabPanel>
    </CaseFrame>
  );
}

type DetrMode = "nms" | "set";

export function DetrMatchLab({ meta }: { meta: CaseMeta }) {
  const [mode, setMode] = useState<DetrMode>("nms");
  const [iouThreshold, setIouThreshold] = useState(0.5);
  const detectionSet = useMemo(() => syntheticDetections(), []);
  const data = useMemo(() => compare(iouThreshold), [iouThreshold]);

  const boxStatus = (index: number): "kept" | "suppressed" | "matched" | "rejected" | "noObject" => {
    if (mode === "nms") return data.nms.kept.includes(index) ? "kept" : "suppressed";
    if (data.set.matches.some((match) => match.prediction === index)) return "matched";
    const assigned = data.set.assignment[index];
    return assigned >= 0 && assigned < data.gtCount ? "rejected" : "noObject";
  };

  const strokeOf = (status: ReturnType<typeof boxStatus>) => {
    if (status === "kept") return "#059669";
    if (status === "matched") return "#2563eb";
    if (status === "rejected") return "#e11d48";
    return "#94a3b8";
  };

  const setDuplicates =
    data.set.matches.length - new Set(data.set.matches.map((match) => match.gt)).size;

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件对应小节：第三代检测器 DETR 的集合预测，与「锚框 + NMS」后处理的对比。
        同一组 8 个候选框上，左侧按当前路线着色：NMS 路线保留/抑制重复框；集合预测路线用匈牙利算法做一对一匹配，
        未匹配的查询直接判为 no-object。所有 IoU、匹配与去重结果都是真实计算。
      </p>

      <div className="flex flex-wrap items-center gap-2">
        <div className="min-w-[220px] flex-1">
          <Segmented
            options={[
              { value: "nms", label: "锚框 + NMS" },
              { value: "set", label: "集合预测（匈牙利）" },
            ]}
            value={mode}
            onChange={setMode}
            label="后处理路线"
          />
        </div>
        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">
          真值 3 个 · 候选 8 个
        </span>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel
          title="候选框与真值"
          hint={
            mode === "nms"
              ? "绿 = 保留，灰色虚线 = 被同类别 NMS 抑制。NMS 按类别独立执行，因此错分类的重复框不会被抑制。"
              : "蓝 = 与真值匹配上的查询，红色虚线 = 分配到真值但 IoU 未达阈值，灰色虚线 = no-object（背景）。"
          }
        >
          <svg
            viewBox="0 0 320 240"
            className="w-full rounded-lg border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900"
            role="img"
            aria-label="真值框与候选框"
          >
            {detectionSet.groundTruth.map((truth) => (
              <g key={truth.id}>
                <rect
                  x={truth.box[0]}
                  y={truth.box[1]}
                  width={truth.box[2] - truth.box[0]}
                  height={truth.box[3] - truth.box[1]}
                  fill="rgba(245,158,11,0.06)"
                  stroke="#f59e0b"
                  strokeWidth={1.6}
                  strokeDasharray="5 3"
                />
                <text x={truth.box[0] + 3} y={truth.box[1] - 4} fontSize={10} fill="#b45309">
                  {truth.id} {truth.label}
                </text>
              </g>
            ))}
            {detectionSet.predictions.map((prediction, index) => {
              const status = boxStatus(index);
              const stroke = strokeOf(status);
              const suppressedLike = status === "suppressed" || status === "noObject" || status === "rejected";
              return (
                <g key={prediction.id} opacity={suppressedLike ? 0.65 : 1}>
                  <rect
                    x={prediction.box[0]}
                    y={prediction.box[1]}
                    width={prediction.box[2] - prediction.box[0]}
                    height={prediction.box[3] - prediction.box[1]}
                    fill={status === "matched" || status === "kept" ? "rgba(37,99,235,0.10)" : "rgba(148,163,184,0.06)"}
                    stroke={stroke}
                    strokeWidth={suppressedLike ? 1.2 : 2}
                    strokeDasharray={suppressedLike ? "5 3" : undefined}
                  />
                  <text x={prediction.box[0] + 3} y={prediction.box[3] - 4} fontSize={9} fill={stroke}>
                    {prediction.id} {prediction.label} {prediction.score.toFixed(2)}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <LegendDot className="bg-amber-500" />真值
            </span>
            <span className="flex items-center gap-1">
              <LegendDot className="bg-emerald-500" />NMS 保留
            </span>
            <span className="flex items-center gap-1">
              <LegendDot className="bg-brand-500" />匈牙利匹配
            </span>
            <span className="flex items-center gap-1">
              <LegendDot className="bg-rose-500" />IoU 未达标
            </span>
            <span className="flex items-center gap-1">
              <LegendDot className="bg-slate-400" />抑制 / no-object
            </span>
          </div>
        </LabPanel>

        <div className="space-y-3">
          <LabPanel title="IoU 矩阵（行 = 查询，列 = 真值）" hint="单元格底色越深表示 IoU 越高；蓝框表示匈牙利算法当前匹配上的那一对。">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-[10px]">
                <thead>
                  <tr>
                    <th className="px-1 py-1 text-left font-normal text-slate-400">查询</th>
                    {detectionSet.groundTruth.map((truth) => (
                      <th key={truth.id} className="px-1 py-1 text-center font-normal text-slate-400">
                        {truth.id}
                      </th>
                    ))}
                    <th className="px-1 py-1 text-center font-normal text-slate-400">类别</th>
                  </tr>
                </thead>
                <tbody>
                  {detectionSet.predictions.map((prediction, row) => (
                    <tr key={prediction.id}>
                      <td className="px-1 py-0.5 text-slate-500 dark:text-slate-400">
                        {prediction.id} · {prediction.score.toFixed(2)}
                      </td>
                      {data.set.iouMatrix[row].map((value, column) => {
                        const matched =
                          mode === "set" &&
                          data.set.matches.some((match) => match.prediction === row && match.gt === column);
                        return (
                          <td
                            key={column}
                            className={`px-1 py-0.5 text-center font-mono ${
                              matched
                                ? "rounded ring-1 ring-brand-500 text-brand-700 dark:text-brand-300"
                                : "text-slate-600 dark:text-slate-300"
                            }`}
                            style={{ backgroundColor: `rgba(37, 99, 235, ${(value * 0.28).toFixed(3)})` }}
                          >
                            {value.toFixed(2)}
                          </td>
                        );
                      })}
                      <td className={`px-1 py-0.5 text-center ${prediction.sameClass ? "text-slate-400" : "text-rose-500"}`}>
                        {prediction.sameClass ? "同类" : "错类"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </LabPanel>

          <LabPanel title="IoU 阈值">
            <SliderRow
              label="IoU 阈值"
              value={iouThreshold}
              min={0.3}
              max={0.8}
              step={0.05}
              onChange={setIouThreshold}
              hint="NMS 用它判断「是否算重复框」；集合预测用它判断「这个匹配还算不算命中」。"
            />
          </LabPanel>
        </div>
      </div>

      <div>
        <p className="mb-1 text-[10px] text-slate-400">左值 = 锚框 + NMS，右值 = 集合预测（匈牙利）</p>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <Stat label="保留框数" value={`${data.nms.kept.length} / ${data.set.matches.length}`} />
          <Stat label="重复框数" value={`${data.nms.duplicateCount} / ${setDuplicates}`} />
          <Stat label="no-object 查询" value={`— / ${data.set.noObject}`} />
          <Stat label="平均匹配 IoU" value={data.set.meanIou.toFixed(3)} />
        </div>
      </div>

      <LabPanel title="为什么集合预测能消掉重复框">
        <div className="space-y-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">NMS 的阈值是超参：</span>
            当前 IoU 阈值 {iouThreshold.toFixed(2)} 时，NMS 保留 {data.nms.kept.length} 个框，其中重复框{" "}
            {data.nms.duplicateCount} 个；阈值调到 0.3 时抑制更多，阈值调到 0.8 时几乎不去重。
            低阈值会误杀挨得近的不同目标，高阈值会留下同一目标的多个框——没有一组参数对所有场景都合适。
          </p>
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">集合预测用匈牙利一对一消解重复：</span>
            把「查询 × 真值」的 1 − IoU（外加类别不一致惩罚）当成代价矩阵，用匈牙利算法求全局最优的一对一分配，
            每个真值最多被一个查询认领；剩下的查询通过 no-object 虚拟列收走。
            本次匹配 {data.set.matches.length} 对，覆盖 {data.gtCount - data.set.unmatchedGt} / {data.gtCount} 个真值，
            平均 IoU {data.set.meanIou.toFixed(3)}，重复框数量为 {setDuplicates}（每个真值最多被一个查询认领）。
          </p>
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">代价：</span>
            DETR 没有锚框先验、也不需要 NMS，但二分图匹配损失让收敛变慢，需要数百 epoch 与 Transformer 全局注意力；
            小目标与密集场景仍是它的弱项（后续 DINO、RT-DETR 等改进方向）。
          </p>
        </div>
      </LabPanel>
    </CaseFrame>
  );
}

type AnomalyView = "normal" | "defect";

export function AnomalyDetectLab({ meta }: { meta: CaseMeta }) {
  const [view, setView] = useState<AnomalyView>("normal");
  const [patch, setPatch] = useState(DEFAULT_PATCH);
  const [sampleRatio, setSampleRatio] = useState(DEFAULT_SAMPLE_RATIO);
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);

  const normalImage = useMemo(() => syntheticSurface({ defect: "none", seed: 0 }).image, []);
  const bank = useMemo(
    () => buildMemoryBank(normalImage, { patch, sampleRatio }),
    [normalImage, patch, sampleRatio],
  );
  const testSurface = useMemo(
    () => syntheticSurface({ defect: view === "normal" ? "none" : "scratch", seed: 7 }),
    [view],
  );
  const result = useMemo(
    () => scoreImage(testSurface.image, bank, { patch, threshold }),
    [testSurface, bank, patch, threshold],
  );
  const testUrl = useMemo(() => imageDataUrl(testSurface.image), [testSurface]);

  const heatCells = useMemo(
    () =>
      result.heatmap.map((row, rowIndex) =>
        row.map((value, columnIndex) => (
          <rect
            key={`${rowIndex}-${columnIndex}`}
            x={columnIndex}
            y={rowIndex}
            width={1}
            height={1}
            fill={heatColor(value)}
          />
        )),
      ),
    [result],
  );

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件对应小节：工业异常检测的 PatchCore 思路——只用正常样本建模，缺陷靠「离正常有多远」被发现。
        左侧被检测图（正常图与记忆库使用不同纹理种子，属于没见过的正常样本），右侧是逐块最近邻距离归一化后的异常热图。
        分块特征、最近邻距离、图像级分数与判定全部真实计算。
      </p>

      <div className="flex flex-wrap items-center gap-2">
        <div className="min-w-[220px] flex-1">
          <Segmented
            options={[
              { value: "normal", label: "正常样本" },
              { value: "defect", label: "缺陷样本" },
            ]}
            value={view}
            onChange={setView}
            label="被检测样本"
          />
        </div>
        <span
          className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
            result.decision === "anomaly"
              ? "bg-rose-50 text-rose-600 dark:bg-rose-900/30 dark:text-rose-300"
              : "bg-emerald-50 text-emerald-600 dark:bg-emerald-900/30 dark:text-emerald-300"
          }`}
        >
          判定：{result.decision === "anomaly" ? "异常" : "正常"}
        </span>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel
          title="被检测表面（96×96）与超阈值分块"
          hint={`红框 = 最近邻距离 ≥ 阈值 ${threshold.toFixed(1)} 的分块；当前 ${Math.round(result.anomalyRatio * 100)}% 的分块超标。`}
        >
          <svg
            viewBox={`0 0 ${SURFACE_SIZE} ${SURFACE_SIZE}`}
            className="w-full rounded-lg border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-800"
            role="img"
            aria-label="工业表面图像与异常分块高亮"
          >
            <image href={testUrl} width={SURFACE_SIZE} height={SURFACE_SIZE} preserveAspectRatio="none" />
            {result.distances.map((row, rowIndex) =>
              row.map((value, columnIndex) =>
                value >= threshold ? (
                  <rect
                    key={`${rowIndex}-${columnIndex}`}
                    x={columnIndex * patch}
                    y={rowIndex * patch}
                    width={patch}
                    height={patch}
                    fill="rgba(239,68,68,0.16)"
                    stroke="#ef4444"
                    strokeWidth={0.5}
                  />
                ) : null,
              ),
            )}
            <rect
              x={result.peak.col * patch}
              y={result.peak.row * patch}
              width={patch}
              height={patch}
              fill="none"
              stroke="#7c3aed"
              strokeWidth={0.8}
            />
          </svg>
          <p className="mt-1.5 text-[10px] text-slate-400">
            紫色框 = 距离最大的分块（第 {result.peak.row + 1} 行第 {result.peak.col + 1} 列，距离{" "}
            {result.score.toFixed(2)}）。
          </p>
        </LabPanel>

        <LabPanel
          title={`异常热图（${result.gridX} × ${result.gridY}）`}
          hint="每个格子是一块 patch 的最近邻距离（按当前图最大值归一化到 0~1），越红越异常。"
        >
          <svg
            viewBox={`0 0 ${result.gridX} ${result.gridY}`}
            className="w-full rounded-lg border border-slate-200 dark:border-slate-700"
            shapeRendering="crispEdges"
            role="img"
            aria-label="异常热图"
          >
            {heatCells}
            {result.distances.map((row, rowIndex) =>
              row.map((value, columnIndex) =>
                value >= threshold ? (
                  <rect
                    key={`ring-${rowIndex}-${columnIndex}`}
                    x={columnIndex}
                    y={rowIndex}
                    width={1}
                    height={1}
                    fill="none"
                    stroke="rgba(15,23,42,0.65)"
                    strokeWidth={0.12}
                  />
                ) : null,
              ),
            )}
          </svg>
          <div className="mt-2 grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            <Stat label="图像级分数" value={result.score.toFixed(2)} />
            <Stat label="异常块占比" value={`${(result.anomalyRatio * 100).toFixed(1)}%`} />
            <Stat label="判定" value={result.decision === "anomaly" ? "异常" : "正常"} />
            <Stat label="记忆库块数" value={`${bank.features.length}/${bank.totalTiles}`} />
          </div>
        </LabPanel>
      </div>

      <LabPanel title="控制参数">
        <div className="grid gap-2.5 sm:grid-cols-3">
          <SliderRow
            label="patch 尺寸"
            value={patch}
            min={6}
            max={16}
            step={1}
            onChange={setPatch}
            suffix=" px"
            hint={`当前 ${result.gridX}×${result.gridY} 块；块越大越看局部统计，越小对细小缺陷越敏感、也越容易受噪声干扰。`}
          />
          <SliderRow
            label="记忆库采样比例"
            value={sampleRatio}
            min={0.2}
            max={1}
            step={0.1}
            onChange={setSampleRatio}
            hint={`从正常图的 ${bank.totalTiles} 个块里按固定种子抽出 ${bank.features.length} 个；比例越低越快，但正常变化覆盖不全。`}
          />
          <SliderRow
            label="判定阈值"
            value={threshold}
            min={1}
            max={8}
            step={0.2}
            onChange={setThreshold}
            hint="阈值直接作用在标准化后的最近邻距离上；调低会更敏感、误报更多。"
          />
        </div>
      </LabPanel>

      <LabPanel title="PatchCore 的三步与本页对应关系">
        <div className="space-y-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">1. 提特征：</span>
            真实 PatchCore 用 ImageNet 预训练的 WideResNet 中间层特征，再做局部邻域聚合；本页用 3 维手工特征
            [块内均值, 块内标准差, 平均梯度能量] 代替，维度低但同样描述「这块纹理长什么样」。
          </p>
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">2. 建记忆库：</span>
            只在正常图上取块特征，用贪心 coreset 选代表块；本页改用「固定种子定额子采样」近似
            （当前 {bank.features.length} / {bank.totalTiles} 块），并把每维标准化，避免均值维淹没纹理维。
          </p>
          <p>
            <span className="font-semibold text-slate-700 dark:text-slate-200">3. 打分：</span>
            测试块到记忆库的最近邻距离即异常分数，图像级取最大距离。判定结果{" "}
            {result.decision === "anomaly" ? "异常" : "正常"}（分数 {result.score.toFixed(2)}，阈值 {threshold.toFixed(1)}）。
            注意「正常图判为正常」并不是恒等匹配：正常测试图与记忆库用了不同纹理种子。
          </p>
          <p className="rounded-lg bg-violet-50/70 px-3 py-2 text-violet-800 dark:bg-violet-900/20 dark:text-violet-200">
            WinCLIP 一类零样本方法走的是另一条路：不建记忆库，而是把「正常 / 异常」的文本提示（如 “a photo of a normal metal surface”“a photo of a scratch”）
            编码成文本向量，与图像块特征算相似度得到异常图。好处是换产品只需改提示词、无需正常样本训练；
            代价是依赖大规模图文预训练模型，对细小的划痕、反光变化仍不如有监督/记忆库方法稳定。本页只做文字说明，未实现该模型。
          </p>
        </div>
      </LabPanel>
    </CaseFrame>
  );
}
