import { useMemo, useRef, useEffect, useState } from "react";

import {
  maskPostprocessTrace,
  maskStridePlan,
  type MaskRoi,
  type PrototypeTensor,
} from "./segAlgorithms";

const GRID = 20;

/** 合成原型：4 个通道的高斯斑块，模拟 YOLO11n-seg 的共享原型掩码。 */
function buildPrototype(): PrototypeTensor {
  const channels = 4;
  const data = new Float32Array(channels * GRID * GRID);
  const centers = [
    [0.35, 0.35],
    [0.7, 0.3],
    [0.5, 0.72],
    [0.2, 0.75],
  ];
  for (let channel = 0; channel < channels; channel += 1) {
    const [cx, cy] = centers[channel];
    for (let y = 0; y < GRID; y += 1) {
      for (let x = 0; x < GRID; x += 1) {
        const dx = x / GRID - cx;
        const dy = y / GRID - cy;
        data[channel * GRID * GRID + y * GRID + x] = Math.exp(-(dx * dx + dy * dy) / 0.02) - 0.45;
      }
    }
  }
  return { data, channels, height: GRID, width: GRID, layout: "chw" };
}

const COEFFS = new Float32Array([2.4, -1.6, 1.9, 0.8]);

function paintHeatmap(
  canvas: HTMLCanvasElement | null,
  values: Float32Array | Uint8Array,
  mode: "logit" | "prob" | "binary",
  roi: MaskRoi,
) {
  if (!canvas) return;
  const size = GRID;
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const image = ctx.createImageData(size, size);
  let min = Infinity;
  let max = -Infinity;
  values.forEach((value) => {
    if (value < min) min = value;
    if (value > max) max = value;
  });
  const span = Math.max(1e-6, max - min);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const index = y * size + x;
      const offset = index * 4;
      const inRoi = x >= roi.x1 && x < roi.x2 && y >= roi.y1 && y < roi.y2;
      let r = 15;
      let g = 23;
      let b = 42;
      if (mode === "binary") {
        if (values[index] > 0.5) {
          r = 34;
          g = 211;
          b = 238;
        }
      } else {
        const ratio = mode === "logit" ? (values[index] - min) / span : values[index];
        r = Math.round(15 + ratio * 220);
        g = Math.round(23 + ratio * 140);
        b = Math.round(42 + (1 - ratio) * 180);
      }
      if (!inRoi) {
        r = Math.round(r * 0.35);
        g = Math.round(g * 0.35);
        b = Math.round(b * 0.35);
      }
      image.data[offset] = r;
      image.data[offset + 1] = g;
      image.data[offset + 2] = b;
      image.data[offset + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}

const STEP_TEXT = [
  {
    title: "① gemm：系数 × 原型",
    formula: "logit(y, x) = Σ_k c_k · proto_k(y, x)",
    note: "每个实例只有 32 个系数，却要和 32×160×160 的共享原型做矩阵乘；这一步决定掩码的粗形状。",
  },
  {
    title: "② sigmoid：转成概率",
    formula: "p = 1 / (1 + e^(−logit))",
    note: "原型输出是未归一化的 logit，必须逐元素 sigmoid 才是 0~1 的掩码概率。",
  },
  {
    title: "③ 阈值 + ROI：裁剪到 bbox",
    formula: "mask = 1[p ≥ t] ∧ (x, y) ∈ bbox",
    note: "先按检测框裁 ROI 再做阈值，ROI 之外直接丢弃，既省算力也避免框外泄漏。",
  },
];

export default function MaskPostprocessPanel() {
  const [threshold, setThreshold] = useState(0.5);
  const [step, setStep] = useState(0);
  const logitRef = useRef<HTMLCanvasElement | null>(null);
  const probRef = useRef<HTMLCanvasElement | null>(null);
  const binaryRef = useRef<HTMLCanvasElement | null>(null);

  const roi = useMemo<MaskRoi>(() => ({ x1: 3, y1: 3, x2: 17, y2: 17 }), []);
  const trace = useMemo(
    () => maskPostprocessTrace(COEFFS, buildPrototype(), { threshold, roi, inputSize: 640 }),
    [threshold, roi],
  );

  useEffect(() => {
    paintHeatmap(logitRef.current, trace.logits, "logit", roi);
    paintHeatmap(probRef.current, trace.probabilities, "prob", roi);
    paintHeatmap(binaryRef.current, trace.binary, "binary", roi);
  }, [trace, roi]);

  const plans = [640, 700, 720].map((size) => ({ size, ...maskStridePlan(size) }));
  const current = STEP_TEXT[step];
  const maskArea = trace.keptPixels;
  const ratio = trace.roiPixels > 0 ? maskArea / trace.roiPixels : 0;

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-700 dark:bg-slate-900">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h4 className="text-sm font-bold text-slate-900 dark:text-white">掩码后处理分解（合成原型）</h4>
          <p className="mt-1 max-w-2xl text-xs leading-relaxed text-slate-500 dark:text-slate-400">
            YOLO11n-seg 的真实原型是 32×160×160，这里用 4×20×20 的合成斑块演示同一套流程：
            gemm → sigmoid → 阈值/ROI。数值只用于讲解步骤，不对应任何真实模型输出。
          </p>
        </div>
        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">
          合成数据 · 非模型结果
        </span>
      </div>

      <div className="mt-3 grid gap-3 sm:grid-cols-3">
        {[
          { ref: logitRef, title: "gemm logits", caption: `范围 ${trace.logitsRange[0].toFixed(2)} ~ ${trace.logitsRange[1].toFixed(2)}` },
          { ref: probRef, title: "sigmoid 概率", caption: "0~1，越亮越接近前景" },
          { ref: binaryRef, title: "阈值 + ROI 掩码", caption: `保留 ${maskArea}/${trace.roiPixels} 像素` },
        ].map((item) => (
          <figure key={item.title} className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
            <canvas
              ref={item.ref}
              className="block aspect-square w-full"
              style={{ imageRendering: "pixelated" }}
              aria-label={item.title}
            />
            <figcaption className="border-t border-slate-100 px-2 py-1.5 text-[11px] dark:border-slate-800">
              <b className="text-slate-600 dark:text-slate-300">{item.title}</b>
              <span className="ml-1 text-slate-400">{item.caption}</span>
            </figcaption>
          </figure>
        ))}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <div className="flex gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800">
          {STEP_TEXT.map((item, index) => (
            <button
              key={item.title}
              type="button"
              onClick={() => setStep(index)}
              className={`rounded-md px-2 py-1 text-[11px] transition-colors ${step === index ? "bg-white font-semibold text-brand-600 shadow-sm dark:bg-slate-900 dark:text-brand-300" : "text-slate-500 dark:text-slate-400"}`}
            >
              {index + 1}
            </button>
          ))}
        </div>
        <label className="flex flex-1 items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
          掩码阈值 <b className="font-mono text-slate-700 dark:text-slate-200">{threshold.toFixed(2)}</b>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={threshold}
            onChange={(event) => setThreshold(Number(event.target.value))}
            className="w-full max-w-48"
          />
        </label>
        <span className="rounded-full bg-brand-50 px-2 py-0.5 text-[11px] text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">
          掩码/ROI {Math.round(ratio * 100)}%
        </span>
      </div>

      <div className="mt-3 rounded-xl bg-slate-50 px-3 py-2 dark:bg-slate-800/50">
        <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">{current.title}</p>
        <p className="mt-0.5 font-mono text-[11px] text-brand-700 dark:text-brand-300">{current.formula}</p>
        <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{current.note}</p>
      </div>

      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <div className="rounded-xl border border-slate-200 p-2.5 text-[11px] dark:border-slate-700">
          <p className="font-semibold text-slate-600 dark:text-slate-300">对齐规则 divStride(32)</p>
          <p className="mt-1 leading-relaxed text-slate-500 dark:text-slate-400">
            余数 ≥ 16 时向上取整，否则向下取整；原型掩码分辨率总等于对齐边长的 1/4。
          </p>
          <ul className="mt-1.5 space-y-0.5 font-mono text-slate-500 dark:text-slate-400">
            {plans.map((plan) => (
              <li key={plan.size}>
                输入 {plan.size} → 对齐 {plan.paddedSize} · 掩码 {plan.maskSize}×{plan.maskSize}
              </li>
            ))}
          </ul>
        </div>
        <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-2.5 text-[11px] leading-relaxed text-amber-800 dark:border-amber-900/60 dark:bg-amber-900/15 dark:text-amber-200">
          常见误区：把 sigmoid 之后的概率当 logit 再比较阈值；忘记把掩码从 1/4 分辨率放大回原图；
          在 ROI 之外做阈值导致框外出现孤立像素；对齐边长与原型尺寸不成 4 倍关系时坐标整体偏移。
        </div>
      </div>
    </section>
  );
}
