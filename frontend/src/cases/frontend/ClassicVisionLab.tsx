/**
 * 经典视觉算法实验室：Hough 直线检测与二值形态学。
 * 覆盖案例：hough_transform、morphology_ops，用 meta.id 决定默认专题。
 * 全部在浏览器 Canvas + TypedArray 内计算，展示累加器、中间二值图与逐步结果。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import { drawSyntheticImage, imageToGrayscale, loadImageFile } from "./shared/imageUtil";
import { canny } from "./edge/edgeAlgorithms";
import {
  applyMorphology,
  artifactSummary,
  binaryFromGray,
  houghLines,
  runClassicPipeline,
  structuringElement,
  type MorphOp,
  type StructShape,
} from "./classic/classicAlgorithms";

type ClassicMode = "hough" | "morph";
type HoughView = "image" | "edges" | "accum" | "lines";

const SRC_W = 320;
const SRC_H = 240;
const WORK_W = 240;
const WORK_H = 180;

const MODE_DEFAULT: Record<string, ClassicMode> = {
  hough_transform: "hough",
  morphology_ops: "morph",
};

const LINE_COLORS = ["#ef4444", "#0ea5e9", "#10b981", "#f59e0b", "#a855f7", "#ec4899", "#14b8a6", "#84cc16"];

function paintLineScene(canvas: HTMLCanvasElement): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, w, h);
  ctx.lineCap = "round";
  const lines: Array<[number, number, number, number, number]> = [
    [0.06, 0.22, 0.94, 0.36, 3],
    [0.1, 0.82, 0.9, 0.62, 3],
    [0.18, 0.08, 0.36, 0.94, 3],
    [0.64, 0.1, 0.76, 0.92, 2],
    [0.04, 0.5, 0.96, 0.5, 2],
  ];
  for (const [x1, y1, x2, y2, width] of lines) {
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1 * w, y1 * h);
    ctx.lineTo(x2 * w, y2 * h);
    ctx.stroke();
  }
  ctx.fillStyle = "#f59e0b";
  ctx.beginPath();
  ctx.arc(w * 0.5, h * 0.5, w * 0.12, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function paintMorphScene(canvas: HTMLCanvasElement): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  drawSyntheticImage(canvas, "shapes");
  ctx.fillStyle = "#0f172a";
  // 细小突出与孔洞，便于观察开闭运算
  ctx.fillRect(w * 0.08, h * 0.42, w * 0.28, 3);
  ctx.fillRect(w * 0.62, h * 0.58, 3, h * 0.2);
  ctx.clearRect(w * 0.7, h * 0.72, 10, 10);
  // 孤立噪点
  for (const [x, y] of [[0.48, 0.2], [0.86, 0.18], [0.16, 0.7], [0.52, 0.88]]) {
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(w * x, h * y, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

export default function ClassicVisionLab({ meta }: { meta: CaseMeta }) {
  const sourceRef = useRef<HTMLCanvasElement | null>(null);
  const viewRef = useRef<HTMLCanvasElement | null>(null);
  const binaryRef = useRef<HTMLCanvasElement | null>(null);
  const middleRef = useRef<HTMLCanvasElement | null>(null);
  const resultRef = useRef<HTMLCanvasElement | null>(null);

  const mode = MODE_DEFAULT[meta.id] ?? "hough";
  const [houghView, setHoughView] = useState<HoughView>("lines");
  const [lowRatio, setLowRatio] = useState(0.35);
  const [highRatio, setHighRatio] = useState(0.7);
  const [sigma, setSigma] = useState(1.2);
  const [minVoteRatio, setMinVoteRatio] = useState(0.35);
  const [peakCount, setPeakCount] = useState(8);
  const [suppressRho, setSuppressRho] = useState(8);
  const [suppressTheta, setSuppressTheta] = useState(4);

  const [threshold, setThreshold] = useState(150);
  const [invert, setInvert] = useState(true);
  const [morphOp, setMorphOp] = useState<MorphOp>("open");
  const [shape, setShape] = useState<StructShape>("rect");
  const [structSize, setStructSize] = useState(3);
  const [iterations, setIterations] = useState(1);

  const [imageVersion, setImageVersion] = useState(0);
  const [imageName, setImageName] = useState("合成示例");

  const paintSource = () => {
    const canvas = sourceRef.current;
    if (!canvas) return;
    if (mode === "hough") paintLineScene(canvas);
    else paintMorphScene(canvas);
    setImageVersion((value) => value + 1);
  };

  useEffect(() => {
    paintSource();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onUpload = async (file: File) => {
    try {
      const img = await loadImageFile(file);
      const canvas = sourceRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.fillStyle = "#eef2ff";
      ctx.fillRect(0, 0, SRC_W, SRC_H);
      const scale = Math.min(SRC_W / img.width, SRC_H / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      ctx.drawImage(img, (SRC_W - dw) / 2, (SRC_H - dh) / 2, dw, dh);
      setImageName(file.name);
      setImageVersion((value) => value + 1);
    } catch {
      setImageName("图片加载失败");
    }
  };

  const gray = useMemo(() => {
    const source = sourceRef.current;
    if (!source || imageVersion === 0) return null;
    const work = document.createElement("canvas");
    work.width = WORK_W;
    work.height = WORK_H;
    const ctx = work.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(source, 0, 0, SRC_W, SRC_H, 0, 0, WORK_W, WORK_H);
    return imageToGrayscale(ctx.getImageData(0, 0, WORK_W, WORK_H));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageVersion]);

  const cannyResult = useMemo(() => (
    gray && mode === "hough"
      ? canny(gray.data, WORK_W, WORK_H, sigma, lowRatio, highRatio)
      : null
  ), [gray, mode, sigma, lowRatio, highRatio]);

  const hough = useMemo(() => (
    cannyResult
      ? houghLines(cannyResult.final, WORK_W, WORK_H, {
        peakCount,
        minVoteRatio,
        suppressRho,
        suppressTheta,
      })
      : null
  ), [cannyResult, peakCount, minVoteRatio, suppressRho, suppressTheta]);

  const binary = useMemo(() => (
    gray && mode === "morph" ? binaryFromGray(gray.data, WORK_W, WORK_H, threshold, invert) : null
  ), [gray, mode, threshold, invert]);

  const element = useMemo(() => structuringElement(shape, structSize), [shape, structSize]);

  const morph = useMemo(() => (
    binary ? applyMorphology(binary, WORK_W, WORK_H, morphOp, element, iterations) : null
  ), [binary, morphOp, element, iterations]);

  const pipeline = useMemo(() => (
    gray
      ? runClassicPipeline(gray.data, WORK_W, WORK_H, {
        sigma, lowRatio, highRatio, morphOp, element, iterations,
      })
      : null
  ), [gray, sigma, lowRatio, highRatio, morphOp, element, iterations]);

  const drawBinary = (canvas: HTMLCanvasElement | null, data: Uint8Array | null) => {
    if (!canvas || !data) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const image = ctx.createImageData(WORK_W, WORK_H);
    for (let i = 0; i < data.length; i += 1) {
      const value = data[i] ? 24 : 248;
      image.data[i * 4] = value;
      image.data[i * 4 + 1] = value;
      image.data[i * 4 + 2] = value;
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  };

  // Hough 主视图
  useEffect(() => {
    const canvas = viewRef.current;
    const source = sourceRef.current;
    if (!canvas || !source || mode !== "hough" || !gray) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const sx = canvas.width / WORK_W;
    const sy = canvas.height / WORK_H;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (houghView === "image") {
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      return;
    }

    if (houghView === "edges" && cannyResult) {
      const off = document.createElement("canvas");
      off.width = WORK_W;
      off.height = WORK_H;
      drawBinary(off, cannyResult.final);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
      return;
    }

    if (houghView === "accum" && hough) {
      const rows = hough.accum.length / hough.thetaBins;
      const off = document.createElement("canvas");
      off.width = hough.thetaBins;
      off.height = rows;
      const offCtx = off.getContext("2d");
      if (!offCtx) return;
      const image = offCtx.createImageData(hough.thetaBins, rows);
      for (let row = 0; row < rows; row += 1) {
        for (let t = 0; t < hough.thetaBins; t += 1) {
          const value = hough.maxVotes > 0 ? hough.accum[row * hough.thetaBins + t] / hough.maxVotes : 0;
          const intensity = Math.round(Math.sqrt(value) * 255);
          const index = (row * hough.thetaBins + t) * 4;
          image.data[index] = intensity;
          image.data[index + 1] = Math.round(intensity * 0.55);
          image.data[index + 2] = 255 - intensity;
          image.data[index + 3] = 255;
        }
      }
      offCtx.putImageData(image, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, hough.thetaBins, rows, 0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "10px ui-monospace, monospace";
      ctx.fillText("θ →", canvas.width - 22, canvas.height - 4);
      ctx.fillText("ρ", 4, 12);
      return;
    }

    // 直线回投
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    if (cannyResult) {
      ctx.globalAlpha = 0.35;
      const off = document.createElement("canvas");
      off.width = WORK_W;
      off.height = WORK_H;
      drawBinary(off, cannyResult.final);
      ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 1;
    }
    hough?.peaks.forEach((line, index) => {
      ctx.strokeStyle = LINE_COLORS[index % LINE_COLORS.length];
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(line.x1 * sx, line.y1 * sy);
      ctx.lineTo(line.x2 * sx, line.y2 * sy);
      ctx.stroke();
    });
  }, [mode, houghView, gray, cannyResult, hough, imageVersion]);

  // 形态学三阶段视图
  useEffect(() => {
    if (mode !== "morph" || !morph) return;
    const stages = morph.stages;
    drawBinary(binaryRef.current, stages[0]?.data ?? null);
    drawBinary(middleRef.current, stages[1]?.data ?? null);
    drawBinary(resultRef.current, stages[stages.length - 1]?.data ?? null);
  }, [mode, morph]);

  const stageCounts = morph?.stages.map((stage) => stage.count) ?? [];
  const inputCount = stageCounts[0] ?? 0;
  const outputCount = stageCounts[stageCounts.length - 1] ?? 0;
  const elementCount = element.data.reduce((sum, value) => sum + value, 0);

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <div className="space-y-3">
          <LabPanel title={mode === "hough" ? "Hough 参数" : "形态学参数"}>
            {mode === "hough" ? (
              <div className="space-y-2.5">
                <SliderRow label="高斯 σ" value={sigma} min={0.5} max={3} step={0.1} onChange={setSigma} />
                <SliderRow label="低阈值比例" value={lowRatio} min={0.05} max={0.5} step={0.05} onChange={setLowRatio} hint="低阈值 = 低比例 × 高阈值" />
                <SliderRow label="高阈值比例" value={highRatio} min={0.3} max={0.95} step={0.05} onChange={setHighRatio} hint="相对 Canny 梯度最大值" />
                <SliderRow label="峰值最小投票比例" value={minVoteRatio} min={0.05} max={0.8} step={0.05} onChange={setMinVoteRatio} />
                <SliderRow label="保留直线数" value={peakCount} min={2} max={16} onChange={setPeakCount} />
                <SliderRow label="ρ 抑制半径" value={suppressRho} min={1} max={20} onChange={setSuppressRho} />
                <SliderRow label="θ 抑制半径" value={suppressTheta} min={1} max={12} onChange={setSuppressTheta} />
                <Segmented<HoughView>
                  label="Hough 视图"
                  value={houghView}
                  onChange={setHoughView}
                  options={[
                    { value: "image", label: "原图" },
                    { value: "edges", label: "边缘" },
                    { value: "accum", label: "累加器" },
                    { value: "lines", label: "直线回投" },
                  ]}
                />
              </div>
            ) : (
              <div className="space-y-2.5">
                <SliderRow label="二值阈值" value={threshold} min={0} max={255} onChange={setThreshold} />
                <label className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                  <input type="checkbox" checked={invert} onChange={(event) => setInvert(event.target.checked)} className="h-3 w-3" />
                  暗目标为前景（反相）
                </label>
                <Segmented<MorphOp>
                  label="形态学运算"
                  value={morphOp}
                  onChange={setMorphOp}
                  options={[
                    { value: "erode", label: "腐蚀" },
                    { value: "dilate", label: "膨胀" },
                    { value: "open", label: "开运算" },
                    { value: "close", label: "闭运算" },
                  ]}
                />
                <Segmented<StructShape>
                  label="结构元素"
                  value={shape}
                  onChange={setShape}
                  options={[
                    { value: "rect", label: "矩形" },
                    { value: "ellipse", label: "椭圆" },
                    { value: "cross", label: "十字" },
                  ]}
                />
                <SliderRow label="结构元素尺寸" value={structSize} min={1} max={15} step={2} onChange={setStructSize} hint="只取奇数尺寸，锚点位于中心" />
                <SliderRow label="迭代次数" value={iterations} min={1} max={3} onChange={setIterations} />
              </div>
            )}
          </LabPanel>

          <LabPanel title="图像">
            <p className="mb-2 text-[10px] text-slate-400">{imageName}</p>
            <div className="flex gap-2">
              <label className="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 hover:text-brand-700 dark:border-slate-700 dark:text-slate-300">
                上传图片
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) void onUpload(file);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
              <button type="button" onClick={paintSource} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                重置示例
              </button>
            </div>
          </LabPanel>

          <LabPanel title="统计">
            {mode === "hough" ? (
              <div className="grid grid-cols-2 gap-2">
                <Stat label="边缘像素" value={hough?.edgeCount ?? 0} />
                <Stat label="保留直线" value={hough?.peaks.length ?? 0} />
                <Stat label="最大投票" value={hough?.maxVotes ?? 0} />
                <Stat label="累加器尺寸" value={hough ? `${hough.thetaBins}×${hough.accum.length / hough.thetaBins}` : "—"} />
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                <Stat label="输入前景" value={inputCount} />
                <Stat label="输出前景" value={outputCount} />
                <Stat label="前景变化" value={inputCount === 0 ? "—" : `${(((outputCount - inputCount) / inputCount) * 100).toFixed(1)}%`} />
                <Stat label="结构元素点" value={elementCount} />
              </div>
            )}
          </LabPanel>
        </div>

        <div className="min-w-0 space-y-3">
          {mode === "hough" ? (
            <>
              <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                <canvas
                  ref={viewRef}
                  width={WORK_W}
                  height={WORK_H}
                  aria-label="Hough 变换视图：原图、边缘、参数空间累加器与直线回投"
                  className="block h-auto w-full"
                  style={{ aspectRatio: `${WORK_W}/${WORK_H}` }}
                />
              </div>
              <LabPanel title="检测到的直线" hint="按投票数从高到低排序；θ 为法线方向，ρ 为原点到直线的有符号距离">
                {hough && hough.peaks.length > 0 ? (
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[280px] text-left text-[11px]">
                      <thead className="text-slate-400">
                        <tr>
                          <th className="py-1 pr-2 font-medium">#</th>
                          <th className="py-1 pr-2 font-medium">θ (°)</th>
                          <th className="py-1 pr-2 font-medium">ρ (px)</th>
                          <th className="py-1 font-medium">投票</th>
                        </tr>
                      </thead>
                      <tbody className="font-mono text-slate-600 dark:text-slate-300">
                        {hough.peaks.map((line, index) => (
                          <tr key={`${line.rho}-${line.theta}`} className="border-t border-slate-100 dark:border-slate-800">
                            <td className="py-1 pr-2">
                              <span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: LINE_COLORS[index % LINE_COLORS.length] }} />
                            </td>
                            <td className="py-1 pr-2">{line.theta.toFixed(1)}</td>
                            <td className="py-1 pr-2">{line.rho.toFixed(1)}</td>
                            <td className="py-1">{line.votes}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="text-[11px] text-slate-400">当前阈值下没有达到投票要求的峰值，可降低高阈值比例或峰值投票比例。</p>
                )}
              </LabPanel>
            </>
          ) : (
            <div className="grid gap-2 sm:grid-cols-3">
              {[
                { ref: binaryRef, title: "二值输入", caption: `前景 ${inputCount} 像素` },
                { ref: middleRef, title: "中间结果", caption: morph?.stages[1]?.title ?? "—" },
                { ref: resultRef, title: "最终结果", caption: morph?.stages[morph.stages.length - 1]?.title ?? "—" },
              ].map((item) => (
                <div key={item.title} className="min-w-0 overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                  <canvas
                    ref={item.ref}
                    width={WORK_W}
                    height={WORK_H}
                    aria-label={`${item.title}二值图`}
                    className="block h-auto w-full"
                    style={{ aspectRatio: `${WORK_W}/${WORK_H}` }}
                  />
                  <div className="border-t border-slate-100 px-2 py-1.5 dark:border-slate-800">
                    <p className="text-[11px] font-medium text-slate-600 dark:text-slate-300">{item.title}</p>
                    <p className="text-[10px] text-slate-400">{item.caption}</p>
                  </div>
                </div>
              ))}
            </div>
          )}

          <LabPanel title="原理">
            {mode === "hough" ? (
              <>
                <Formula latex="\rho = x\cos\theta + y\sin\theta,\quad A(\rho,\theta) \mathrel{+}= 1" fallback="ρ = x cosθ + y sinθ，累加器投票" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  每个边缘点在参数空间中为所有可能方向投票，共线点会在同一 (ρ, θ) 单元累积高票；峰值抑制去掉相邻重复峰后，再将 (ρ, θ) 反投影回图像得到直线段。
                </p>
              </>
            ) : (
              <>
                <Formula latex="(A\ominus B)(z)=\min_{b\in B} A(z+b),\quad (A\oplus B)(z)=\max_{b\in B} A(z-b)" fallback="腐蚀取邻域最小值，膨胀取邻域最大值" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  腐蚀让前景收缩、膨胀让前景扩张；开运算先腐蚀后膨胀，用于去除孤立噪点；闭运算先膨胀后腐蚀，用于填补小孔洞。边界外按背景处理，因此贴边目标会被相应裁剪。
                </p>
              </>
            )}
            <p className="mt-2 text-[10px] leading-relaxed text-slate-400">
              本实验为浏览器内教学实现，和 OpenCV 的位运算细节与插值策略可能不同，指标只用于对比参数趋势。
            </p>
          </LabPanel>

          <LabPanel
            title="可解释流水线"
            hint="每一步声明输入/输出类型，链式校验通过后才执行；类型不匹配会立即停止并提示。"
          >
            {pipeline ? (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-1 text-[10px]">
                  <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-600 dark:bg-slate-800 dark:text-slate-300">image 输入</span>
                  {pipeline.stages.map((stage) => (
                    <span key={stage.step.id} className="flex items-center gap-1">
                      <span className="text-slate-400">→</span>
                      <span className="rounded-md bg-brand-50 px-2 py-1 font-mono text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">
                        {stage.artifact.label} · {stage.artifact.kind}
                      </span>
                    </span>
                  ))}
                </div>
                <ol className="space-y-1.5">
                  {pipeline.stages.map((stage, index) => (
                    <li key={stage.step.id} className="rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800/70">
                      <div className="flex items-center justify-between gap-2">
                        <p className="text-[11px] font-medium text-slate-600 dark:text-slate-300">
                          {index + 1}. {stage.step.title}
                        </p>
                        <span className="font-mono text-[10px] text-slate-400">
                          {stage.step.accepts.join("/")} → {stage.step.produces}
                        </span>
                      </div>
                      <p className="mt-0.5 text-[10px] leading-relaxed text-slate-400">
                        {stage.step.note} · {artifactSummary(stage.artifact)}
                      </p>
                    </li>
                  ))}
                </ol>
                {pipeline.errors.length > 0 ? (
                  <p role="alert" className="text-[10px] text-rose-600">{pipeline.errors.join("；")}</p>
                ) : (
                  <p className="text-[10px] text-emerald-600 dark:text-emerald-400">类型校验通过：四步均为合法输入，未出现 image / binary 混用。</p>
                )}
              </div>
            ) : (
              <p className="text-[11px] text-slate-400">等待图像加载。</p>
            )}
          </LabPanel>
        </div>
      </div>
      <canvas ref={sourceRef} width={SRC_W} height={SRC_H} className="hidden" />
    </CaseFrame>
  );
}
