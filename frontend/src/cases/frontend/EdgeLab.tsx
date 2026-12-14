/**
 * 边缘检测实时实验室：Canny 五步流水线 + 四算子对比。
 * 覆盖案例：canny_steps、lab4-canny-steps、lab2-edge-operators。
 *
 * 交互参考 CVClass 的 SIFT 流水线：点击流程卡片即把画布动画相位归零并自动重播该步，
 * 动画由常驻 requestAnimationFrame 时钟驱动，所有绘制都是相位 phase∈[0,1) 的纯函数。
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { FlowCards } from "./shared/FlowCards";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import { drawSyntheticImage, imageToGrayscale, loadImageFile } from "./shared/imageUtil";
import { canny, computeOperators } from "./edge/edgeAlgorithms";
import { clamp01, easeInOut, mixRgb, revealCount, stageProgress } from "./edge/cannyPhase";

type EdgeMethod = "canny" | "operators";

const SRC_W = 320;
const SRC_H = 240;
const WORK_W = 240;
const WORK_H = 180;

const METHOD_DEFAULT: Record<string, EdgeMethod> = {
  canny_steps: "canny",
  "lab4-canny-steps": "canny",
  "lab2-edge-operators": "operators",
};

const CANNY_STEPS = [
  { title: "原图", hint: "逐像素读取灰度值" },
  { title: "高斯平滑", hint: "高斯核卷积去噪" },
  { title: "梯度幅值", hint: "Sobel 幅值与方向" },
  { title: "非极大值抑制", hint: "沿梯度方向细化" },
  { title: "双阈值", hint: "强边缘 / 弱边缘" },
  { title: "滞后连接", hint: "弱边缘连通生长" },
];

/** 每步一圈的时长（毫秒），滞后连接过程更长，便于观察扩散。 */
const STEP_DURATION = [2000, 2600, 2600, 2800, 2600, 3400];

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(query.matches);
    const listener = (event: MediaQueryListEvent) => setReduced(event.matches);
    query.addEventListener("change", listener);
    return () => query.removeEventListener("change", listener);
  }, []);
  return reduced;
}

export default function EdgeLab({ meta }: { meta: CaseMeta }) {
  const sourceRef = useRef<HTMLCanvasElement | null>(null);
  const viewRef = useRef<HTMLCanvasElement | null>(null);
  const bufferRef = useRef<HTMLCanvasElement | null>(null);
  const opRefs = {
    roberts: useRef<HTMLCanvasElement | null>(null),
    prewitt: useRef<HTMLCanvasElement | null>(null),
    sobel: useRef<HTMLCanvasElement | null>(null),
    laplacian: useRef<HTMLCanvasElement | null>(null),
  };

  const [method, setMethod] = useState<EdgeMethod>(() => METHOD_DEFAULT[meta.id] ?? "canny");
  const [sigma, setSigma] = useState(1.2);
  const [lowRatio, setLowRatio] = useState(0.35);
  const [highRatio, setHighRatio] = useState(0.7);
  const [step, setStep] = useState(5);
  const [imageVersion, setImageVersion] = useState(0);
  const [imageName, setImageName] = useState("合成示例");

  const reduced = usePrefersReducedMotion();
  const phaseRef = useRef(0);
  const playingRef = useRef(true);
  const [playing, setPlaying] = useState(true);
  const [progress, setProgress] = useState(1);
  const [previewVersion, setPreviewVersion] = useState(0);

  const paintSource = () => {
    const c = sourceRef.current;
    if (!c) return;
    drawSyntheticImage(c, "shapes");
    setImageVersion((v) => v + 1);
  };
  useEffect(() => {
    paintSource();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onUpload = async (file: File) => {
    try {
      const img = await loadImageFile(file);
      const c = sourceRef.current;
      if (!c) return;
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.fillStyle = "#eef2ff";
      ctx.fillRect(0, 0, SRC_W, SRC_H);
      const scale = Math.min(SRC_W / img.width, SRC_H / img.height);
      ctx.drawImage(img, (SRC_W - img.width * scale) / 2, (SRC_H - img.height * scale) / 2, img.width * scale, img.height * scale);
      setImageName(file.name);
      setImageVersion((v) => v + 1);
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
    const wctx = work.getContext("2d");
    if (!wctx) return null;
    wctx.drawImage(source, 0, 0, SRC_W, SRC_H, 0, 0, WORK_W, WORK_H);
    return imageToGrayscale(wctx.getImageData(0, 0, WORK_W, WORK_H));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageVersion]);

  const cannyResult = useMemo(() => (gray && method === "canny" ? canny(gray.data, gray.width, gray.height, sigma, lowRatio, highRatio) : null), [gray, method, sigma, lowRatio, highRatio]);
  const operators = useMemo(() => (gray && method === "operators" ? computeOperators(gray.data, gray.width, gray.height) : null), [gray, method]);

  /** 按相位把一个 Canny 步骤画到工作分辨率画布上（0~5 步）。 */
  const paintStage = useCallback(
    (target: HTMLCanvasElement, stepIndex: number, phase: number) => {
      const ctx = target.getContext("2d");
      const source = sourceRef.current;
      if (!ctx) return;
      const w = WORK_W;
      const h = WORK_H;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = "#f1f5f9";
      ctx.fillRect(0, 0, w, h);
      if (!source) return;

      const result = cannyResult;
      if (!result) {
        ctx.drawImage(source, 0, 0, w, h);
        return;
      }

      const p = stageProgress(phase);
      const scanColor = "rgba(37,99,235,0.9)";

      if (stepIndex === 0) {
        // 原图：扫描线从左到右揭开像素
        ctx.drawImage(source, 0, 0, w, h);
        const scanned = Math.round(p * w);
        if (scanned < w) {
          ctx.fillStyle = "rgba(241,245,249,0.94)";
          ctx.fillRect(scanned, 0, w - scanned, h);
        }
        ctx.fillStyle = scanColor;
        ctx.fillRect(Math.max(0, scanned - 1), 0, 2, h);
        return;
      }

      if (stepIndex === 1) {
        // 高斯平滑：平滑结果随扫描线覆盖原图
        ctx.drawImage(source, 0, 0, w, h);
        if (!bufferRef.current) {
          const buffer = document.createElement("canvas");
          buffer.width = w;
          buffer.height = h;
          bufferRef.current = buffer;
        }
        const buffer = bufferRef.current;
        const bctx = buffer.getContext("2d");
        if (bctx) {
          const img = bctx.createImageData(w, h);
          const scanned = Math.round(p * w);
          for (let y = 0; y < h; y += 1) {
            for (let x = 0; x < w; x += 1) {
              const i = y * w + x;
              if (x > scanned) continue;
              const v = Math.min(255, result.smooth[i]);
              img.data[i * 4] = v;
              img.data[i * 4 + 1] = v;
              img.data[i * 4 + 2] = v;
              img.data[i * 4 + 3] = 255;
            }
          }
          bctx.putImageData(img, 0, 0);
          ctx.drawImage(buffer, 0, 0);
        }
        ctx.fillStyle = scanColor;
        ctx.fillRect(Math.max(0, Math.round(p * w) - 1), 0, 2, h);
        return;
      }

      if (stepIndex === 2) {
        // 梯度幅值：按行逐行浮现，未扫描区域保留暗淡平滑图
        const rows = Math.round(p * h);
        const img = ctx.createImageData(w, h);
        for (let y = 0; y < h; y += 1) {
          for (let x = 0; x < w; x += 1) {
            const i = y * w + x;
            const v = y < rows
              ? Math.min(255, (result.mag[i] / result.maxMag) * 255)
              : Math.min(255, result.smooth[i] * 0.22);
            img.data[i * 4] = v;
            img.data[i * 4 + 1] = v;
            img.data[i * 4 + 2] = v;
            img.data[i * 4 + 3] = 255;
          }
        }
        ctx.putImageData(img, 0, 0);
        ctx.fillStyle = scanColor;
        ctx.fillRect(0, Math.max(0, rows - 1), w, 2);
        return;
      }

      if (stepIndex === 3) {
        // 非极大值抑制：细边缘按行优先逐像素长出
        const limit = revealCount(p, w * h);
        const img = ctx.createImageData(w, h);
        for (let i = 0; i < w * h; i += 1) {
          const v = i < limit
            ? Math.min(255, (result.nms[i] / result.maxMag) * 255)
            : Math.min(255, (result.mag[i] / result.maxMag) * 255 * 0.2);
          img.data[i * 4] = v;
          img.data[i * 4 + 1] = v;
          img.data[i * 4 + 2] = v;
          img.data[i * 4 + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
        const row = Math.min(h - 1, Math.floor(limit / w));
        ctx.fillStyle = scanColor;
        ctx.fillRect(0, Math.max(0, row), w, 2);
        return;
      }

      // 第 4、5 步使用深色底：红 = 强边缘，黄 = 弱边缘，白 = 最终保留
      let strongTotal = 0;
      let weakTotal = 0;
      let finalTotal = 0;
      for (let i = 0; i < w * h; i += 1) {
        const t = result.thresholded[i];
        if (t === 2) strongTotal += 1;
        else if (t === 1) weakTotal += 1;
        if (result.final[i]) finalTotal += 1;
      }

      if (stepIndex === 4) {
        const strongLimit = revealCount(p / 0.55, strongTotal);
        const weakLimit = revealCount(clamp01((p - 0.42) / 0.5), weakTotal);
        const img = ctx.createImageData(w, h);
        let strongSeen = 0;
        let weakSeen = 0;
        for (let i = 0; i < w * h; i += 1) {
          const t = result.thresholded[i];
          // 未越阈的 NMS 像素作为暗淡底图，保留形状轮廓
          const bg = 18 + Math.min(1, result.nms[i] / result.maxMag) * 70;
          let color: [number, number, number] = [bg, bg + 4, bg + 12];
          if (t === 2) {
            if (strongSeen < strongLimit) color = [239, 68, 68];
            strongSeen += 1;
          } else if (t === 1) {
            if (weakSeen < weakLimit) color = [251, 191, 36];
            weakSeen += 1;
          }
          img.data[i * 4] = color[0];
          img.data[i * 4 + 1] = color[1];
          img.data[i * 4 + 2] = color[2];
          img.data[i * 4 + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
        return;
      }

      const weakLimit = revealCount(clamp01(p / 0.3), weakTotal);
      const finalLimit = revealCount(clamp01((p - 0.25) / 0.62), finalTotal);
      const fadeIsolated = clamp01((p - 0.7) / 0.28);
      const img = ctx.createImageData(w, h);
      let weakSeen = 0;
      let finalSeen = 0;
      for (let i = 0; i < w * h; i += 1) {
        const t = result.thresholded[i];
        const bg = 18 + Math.min(1, result.nms[i] / result.maxMag) * 70;
        let color: [number, number, number] = [bg, bg + 4, bg + 12];
        if (result.final[i] && finalSeen < finalLimit) {
          color = [248, 250, 252];
          finalSeen += 1;
        } else if (t === 2) {
          color = [239, 68, 68];
          if (result.final[i]) finalSeen += 1;
        } else if (t === 1) {
          if (weakSeen < weakLimit) color = mixRgb([251, 191, 36], [Math.round(bg), Math.round(bg + 4), Math.round(bg + 12)], fadeIsolated);
          weakSeen += 1;
          if (result.final[i]) finalSeen += 1;
        } else if (result.final[i]) {
          finalSeen += 1;
        }
        img.data[i * 4] = color[0];
        img.data[i * 4 + 1] = color[1];
        img.data[i * 4 + 2] = color[2];
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    },
    [cannyResult],
  );

  /** 把工作分辨率结果按 cover 方式缩放到任意目标画布（主画布与卡片缩略图共用）。 */
  const drawStage = useCallback(
    (canvas: HTMLCanvasElement, stepIndex: number, phase: number) => {
      if (canvas.width === WORK_W && canvas.height === WORK_H) {
        paintStage(canvas, stepIndex, phase);
        return;
      }
      const temp = document.createElement("canvas");
      temp.width = WORK_W;
      temp.height = WORK_H;
      paintStage(temp, stepIndex, phase);
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const scale = Math.max(canvas.width / WORK_W, canvas.height / WORK_H);
      const drawW = WORK_W * scale;
      const drawH = WORK_H * scale;
      ctx.drawImage(temp, (canvas.width - drawW) / 2, (canvas.height - drawH) / 2, drawW, drawH);
    },
    [paintStage],
  );

  const drawRef = useRef(drawStage);
  drawRef.current = drawStage;

  // 步骤 / 降级 / 模式切换：相位归零并立刻重绘（点击卡片后的“自动重播”从这里开始）
  useEffect(() => {
    phaseRef.current = reduced ? 1 : 0;
    setProgress(reduced ? 1 : 0);
    if (method !== "canny") return;
    const canvas = viewRef.current;
    if (canvas) drawRef.current(canvas, step, phaseRef.current);
  }, [step, reduced, method]);

  // 数据变化（上传、σ、阈值）：保持当前相位重绘，并按新结果刷新卡片缩略图
  useEffect(() => {
    if (method !== "canny") return;
    const canvas = viewRef.current;
    if (canvas) drawRef.current(canvas, step, reduced ? 1 : phaseRef.current);
    setPreviewVersion((v) => v + 1);
  }, [drawStage, method, step, reduced, imageVersion]);

  // 常驻动画时钟：每帧推进相位并重绘当前步骤
  useEffect(() => {
    if (reduced) {
      playingRef.current = false;
      setPlaying(false);
      return;
    }
    let raf = 0;
    let last = 0;
    let uiAccum = 0;
    const tick = (time: number) => {
      const delta = last ? Math.min(80, time - last) : 16;
      last = time;
      if (playingRef.current && method === "canny") {
        phaseRef.current = (phaseRef.current + delta / STEP_DURATION[step]) % 1;
        const canvas = viewRef.current;
        if (canvas) drawRef.current(canvas, step, phaseRef.current);
        uiAccum += delta;
        if (uiAccum >= 90) {
          uiAccum = 0;
          setProgress(stageProgress(phaseRef.current));
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [step, reduced, method]);

  // 算子对比视图
  useEffect(() => {
    if (method !== "operators" || !operators) return;
    const draw = (ref: React.RefObject<HTMLCanvasElement | null>, arr: Float32Array, label: string) => {
      const canvas = ref.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const img = ctx.createImageData(operators.width, operators.height);
      for (let i = 0; i < operators.width * operators.height; i += 1) {
        const v = Math.min(255, (arr[i] / operators.max) * 255);
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v;
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.font = "bold 12px sans-serif";
      ctx.fillText(label, 6, 16);
    };
    draw(opRefs.roberts, operators.roberts, "Roberts");
    draw(opRefs.prewitt, operators.prewitt, "Prewitt");
    draw(opRefs.sobel, operators.sobel, "Sobel");
    draw(opRefs.laplacian, operators.laplacian, "Laplacian");
  }, [method, operators]);

  const renderPreview = useCallback(
    (index: number, canvas: HTMLCanvasElement) => drawStage(canvas, index, 1),
    [drawStage],
  );
  const selectStep = (index: number) => {
    setStep(index);
    if (!reduced) {
      playingRef.current = true;
      setPlaying(true);
    }
  };

  const togglePlay = () => {
    if (reduced) return;
    const next = !playingRef.current;
    playingRef.current = next;
    setPlaying(next);
  };

  const replay = () => {
    phaseRef.current = reduced ? 1 : 0;
    setProgress(reduced ? 1 : 0);
    const canvas = viewRef.current;
    if (canvas && method === "canny") drawRef.current(canvas, step, phaseRef.current);
    if (!reduced) {
      playingRef.current = true;
      setPlaying(true);
    }
  };

  const caption = useMemo(() => {
    const percent = Math.round(easeInOut(progress) * 100);
    const rows = Math.min(WORK_H, Math.round(progress * WORK_H));
    switch (step) {
      case 0:
        return `扫描线逐像素读取灰度值 ${percent}%`;
      case 1:
        return `高斯核 σ=${sigma.toFixed(1)} 扫描平滑 ${percent}%`;
      case 2:
        return `梯度幅值扫描第 ${rows}/${WORK_H} 行`;
      case 3:
        return `非极大值抑制已处理 ${percent}% 像素`;
      case 4:
        return `强边缘/弱边缘着色 ${percent}%`;
      default:
        return `滞后连接扩散 ${percent}%`;
    }
  }, [step, progress, sigma]);

  const edgeCount = cannyResult ? cannyResult.final.reduce((a, b) => a + b, 0) : 0;

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <div className="space-y-3">
          <LabPanel title="模式">
            <Segmented<EdgeMethod>
              value={method}
              onChange={(m) => {
                setMethod(m);
                setStep(5);
                phaseRef.current = reduced ? 1 : 0;
              }}
              options={[
                { value: "canny", label: "Canny 五步" },
                { value: "operators", label: "四算子对比" },
              ]}
            />
          </LabPanel>
          {method === "canny" && (
            <LabPanel title="Canny 参数">
              <div className="space-y-2.5">
                <SliderRow label="高斯 σ" value={sigma} min={0.5} max={3} step={0.1} onChange={setSigma} hint="越大平滑越强，细节越少" />
                <SliderRow label="高阈值（最大幅值比例）" value={highRatio} min={0.2} max={1} step={0.05} onChange={setHighRatio} hint="高于此值为强边缘（红色）" />
                <SliderRow label="低阈值（相对高阈值）" value={lowRatio} min={0.1} max={0.8} step={0.05} onChange={setLowRatio} hint="高于此值但低于高阈值为弱边缘（黄色），仅当连通到强边缘时保留" />
              </div>
            </LabPanel>
          )}
          {method === "operators" && (
            <LabPanel title="四算子">
              <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                Roberts（2×2，对角差）、Prewitt（3×3 平均差）、Sobel（Prewitt 的中心加权版）、Laplacian（二阶导，对噪声敏感）。
              </p>
            </LabPanel>
          )}
          <LabPanel title="图像">
            <p className="mb-2 text-[10px] text-slate-400">{imageName}</p>
            <div className="flex gap-2">
              <label className="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 hover:text-brand-700 dark:border-slate-700 dark:text-slate-300">
                上传图片
                <input type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) void onUpload(f); }} />
              </label>
              <button type="button" onClick={paintSource} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">重置示例</button>
            </div>
          </LabPanel>
          {method === "canny" && (
            <LabPanel title="统计">
              <div className="grid grid-cols-2 gap-2">
                <Stat label="最终边缘像素" value={edgeCount} />
                <Stat label="最大梯度" value={cannyResult?.maxMag.toFixed(1) ?? "-"} />
              </div>
            </LabPanel>
          )}
        </div>

        <div className="min-w-0 space-y-3">
          {method === "canny" ? (
            <>
              <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900">
                <button
                  type="button"
                  onClick={togglePlay}
                  disabled={reduced}
                  title={reduced ? "系统已开启减少动效，仅显示终态" : undefined}
                  className="rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {playing ? "暂停" : "播放"}
                </button>
                <button
                  type="button"
                  onClick={replay}
                  className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
                >
                  重播本步
                </button>
                <span className="rounded-full bg-brand-50 px-2 py-0.5 text-[10px] font-semibold text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">
                  第 {step + 1}/{CANNY_STEPS.length} 步 · {CANNY_STEPS[step].title}
                </span>
                <span className="text-[10px] text-slate-400">{caption}</span>
                <div className="ml-auto h-1 w-24 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-brand-500 to-violet-500"
                    style={{ width: `${Math.round(clamp01(progress) * 100)}%` }}
                  />
                </div>
              </div>
              <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                <canvas ref={viewRef} width={WORK_W} height={WORK_H} className="w-full" style={{ aspectRatio: `${WORK_W}/${WORK_H}` }} />
              </div>
              <FlowCards
                steps={CANNY_STEPS}
                active={step}
                onSelect={selectStep}
                renderPreview={cannyResult ? renderPreview : undefined}
                previewVersion={previewVersion}
                label="Canny 计算流程"
              />
              <LabPanel title={`第 ${step + 1} 步：${CANNY_STEPS[step].title}`}>
                {step === 0 && <p className="text-[11px] text-slate-500 dark:text-slate-400">输入灰度图像：扫描线经过的像素即被读取。</p>}
                {step === 1 && <Formula latex="I_s = I * G_\\sigma" fallback="高斯平滑去噪" />}
                {step === 2 && <Formula latex="M = \\sqrt{I_x^2 + I_y^2},\\ \\theta = \\arctan(I_y/I_x)" fallback="Sobel 梯度幅值与方向" />}
                {step === 3 && <Formula latex="N(x,y) = M(x,y) \\text{ 若沿 } \\theta \\text{ 为局部最大，否则 } 0" fallback="沿梯度方向非极大值抑制，边缘变细" />}
                {step === 4 && <p className="text-[11px] text-slate-500 dark:text-slate-400"><span className="text-rose-500 font-semibold">红</span> = 强边缘（≥高阈值），<span className="text-amber-500 font-semibold">黄</span> = 弱边缘，暗色 = 非边缘。强边缘先亮起，弱边缘随后补上。</p>}
                {step === 5 && <Formula latex="\\text{弱边缘保留} \\iff \\text{8 邻域存在强边缘（连通）}" fallback="滞后连接：只保留与强边缘连通的弱边缘" />}
              </LabPanel>
            </>
          ) : (
            <div className="grid grid-cols-2 gap-2">
              {(["roberts", "prewitt", "sobel", "laplacian"] as const).map((name) => (
                <div key={name} className="overflow-hidden rounded-lg border border-slate-200 dark:border-slate-700">
                  <canvas ref={opRefs[name]} width={WORK_W} height={WORK_H} className="w-full" style={{ aspectRatio: `${WORK_W}/${WORK_H}` }} />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
      {/* 隐藏的源画布：合成图与上传图都画在这里，缺失会导致所有视图空白 */}
      <canvas ref={sourceRef} width={SRC_W} height={SRC_H} className="hidden" />
    </CaseFrame>
  );
}
