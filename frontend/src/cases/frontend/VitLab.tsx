import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";

import type { CaseMeta } from "../../api/types";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import CaseFrame from "../CaseFrame";

const IMG_SIZE = 224;

type LayerMode = "patch" | "token" | "attention";
type HeadMode = "head1" | "head2" | "head3" | "average";

interface SamplePreset {
  id: string;
  label: string;
  url: string;
}

const SAMPLES: SamplePreset[] = [
  { id: "street", label: "城市街道", url: "/models/segformer_samples/bangkok_traffic.jpg" },
  { id: "classroom", label: "课堂场景", url: "/models/segformer_samples/classroom_students.jpg" },
  { id: "equipment", label: "器材特写", url: "/models/segformer_samples/classroom_equipment.jpg" },
  { id: "crosswalk", label: "人行横道", url: "/models/yolo/crosswalk_people.jpg" },
];

interface PatchFeature {
  row: number;
  col: number;
  r: number;
  g: number;
  b: number;
  lum: number;
}

interface LoadedImage {
  data: ImageData;
  displayUrl: string;
  label: string;
  source: "sample" | "upload" | "fallback";
}

interface LabStep {
  title: string;
  description: string;
  formula: string;
  layer: LayerMode;
}

const STEPS: LabStep[] = [
  {
    title: "输入图像",
    description: "把 RGB 图像缩放到 224×224×3 的张量，作为后续所有计算的像素来源。",
    formula: "x ∈ R^(224×224×3)",
    layer: "patch",
  },
  {
    title: "切分 Patch",
    description: "按 P×P 的非重叠网格切块，每个格子就是一个待编码的图像块，网格越细 Token 越多。",
    formula: "N = (224 / P) × (224 / P)",
    layer: "patch",
  },
  {
    title: "线性投影成 Token",
    description: "每个 Patch 展平后乘以共享的投影矩阵，得到长度为 d 的 Token，并在序列最前方插入 CLS。",
    formula: "z_i = W · flatten(patch_i),  z = [CLS; z_1; …; z_N]",
    layer: "token",
  },
  {
    title: "加入位置编码",
    description: "Transformer 本身不感知顺序，需要把二维位置编码加到 Token 上，补回 patch 的空间位置。",
    formula: "z_i ← z_i + pos_embed(row_i, col_i)",
    layer: "token",
  },
  {
    title: "多头自注意力",
    description: "以选中 Token 为 query，计算它与全部 Token 的相似度并 softmax，得到可解释的注意力分布。",
    formula: "Attention(Q,K,V) = softmax(QKᵀ / √d) V",
    layer: "attention",
  },
  {
    title: "CLS 输出分类",
    description: "CLS Token 汇聚全图信息后接分类头（这里用颜色原型相似度示意），输出类别分数。",
    formula: "y = softmax(W_cls · z_CLS)",
    layer: "attention",
  },
];

const HEAD_LABEL: Record<HeadMode, string> = {
  head1: "第 1 头 · 局部邻域",
  head2: "第 2 头 · 目标相似",
  head3: "第 3 头 · 全局上下文",
  average: "多头平均",
};

const HEAD_DESC: Record<HeadMode, string> = {
  head1: "偏重邻近 patch，模拟浅层注意力关注局部边缘。",
  head2: "偏重颜色相近的 patch，模拟关注同一物体的分散区域。",
  head3: "偏重与全图平均色接近的区域，模拟背景与上下文聚合。",
  average: "三个头概率取平均，兼顾局部、目标与上下文。",
};

const PROTOTYPES: { label: string; color: [number, number, number] }[] = [
  { label: "天空 / 水面", color: [0.42, 0.64, 0.9] },
  { label: "植被 / 草地", color: [0.3, 0.58, 0.28] },
  { label: "建筑 / 道路", color: [0.55, 0.55, 0.55] },
  { label: "人物 / 暖色主体", color: [0.82, 0.6, 0.45] },
  { label: "车辆 / 深色物体", color: [0.16, 0.18, 0.22] },
  { label: "器材 / 高饱和物体", color: [0.86, 0.4, 0.3] },
];

function softmax(values: number[]): number[] {
  const max = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - max));
  const sum = exps.reduce((acc, value) => acc + value, 0) || 1;
  return exps.map((value) => value / sum);
}

function colorDistance(a: PatchFeature, b: PatchFeature): number {
  return Math.hypot(a.r - b.r, a.g - b.g, a.b - b.b);
}

function heatColor(weight: number): string {
  const clamped = Math.max(0, Math.min(1, weight));
  const hue = 220 - 220 * clamped;
  return `hsla(${hue.toFixed(0)}, 92%, 58%, ${(0.1 + 0.72 * clamped).toFixed(3)})`;
}

function tokenColor(feature: PatchFeature): string {
  return `rgb(${Math.round(feature.r * 255)}, ${Math.round(feature.g * 255)}, ${Math.round(feature.b * 255)})`;
}

/** 等比铺满裁切到正方形，避免像素采样时拉伸变形。 */
function drawCover(ctx: CanvasRenderingContext2D, image: HTMLImageElement): void {
  const scale = Math.max(IMG_SIZE / image.naturalWidth, IMG_SIZE / image.naturalHeight);
  const width = image.naturalWidth * scale;
  const height = image.naturalHeight * scale;
  ctx.drawImage(image, (IMG_SIZE - width) / 2, (IMG_SIZE - height) / 2, width, height);
}

/** 图片加载失败或跨域取像素失败时的兜底示意图，保证演示仍可交互。 */
function drawFallbackScene(ctx: CanvasRenderingContext2D): void {
  const sky = ctx.createLinearGradient(0, 0, 0, IMG_SIZE);
  sky.addColorStop(0, "#172554");
  sky.addColorStop(0.55, "#3b82f6");
  sky.addColorStop(1, "#fbbf24");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);

  ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
  const buildings: [number, number, number, number][] = [
    [10, 62, 52, 110],
    [68, 40, 44, 132],
    [118, 74, 38, 98],
    [162, 50, 52, 122],
  ];
  buildings.forEach(([x, y, w, h]) => ctx.fillRect(x, y, w, h));

  ctx.fillStyle = "rgba(250, 204, 21, 0.75)";
  for (let row = 0; row < 7; row += 1) {
    for (let col = 0; col < 5; col += 1) {
      if ((row + col) % 3 === 0) continue;
      ctx.fillRect(18 + col * 42, 74 + row * 14, 14, 6);
    }
  }

  ctx.fillStyle = "#1f2937";
  ctx.fillRect(0, 170, IMG_SIZE, 54);
  ctx.strokeStyle = "rgba(248, 250, 252, 0.75)";
  ctx.lineWidth = 3;
  ctx.setLineDash([14, 12]);
  ctx.beginPath();
  ctx.moveTo(0, 197);
  ctx.lineTo(IMG_SIZE, 197);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#ef4444";
  ctx.fillRect(40, 175, 58, 20);
  ctx.fillRect(74, 160, 26, 18);
  ctx.fillStyle = "#0f172a";
  ctx.beginPath();
  ctx.arc(56, 198, 6, 0, Math.PI * 2);
  ctx.arc(86, 198, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#10b981";
  ctx.beginPath();
  ctx.arc(176, 160, 18, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#78350f";
  ctx.fillRect(172, 160, 8, 24);
}

function patchPositionLabel(index: number, cols: number): string {
  const row = Math.floor(index / cols);
  const col = index % cols;
  return `第 ${row + 1} 行 · 第 ${col + 1} 列`;
}

export default function VitLab({ meta }: { meta: CaseMeta }) {
  const [sampleIndex, setSampleIndex] = useState(0);
  const [uploadUrl, setUploadUrl] = useState<string | null>(null);
  const [patchSize, setPatchSize] = useState<8 | 16 | 32>(16);
  const [head, setHead] = useState<HeadMode>("average");
  const [layer, setLayer] = useState<LayerMode>("patch");
  const [opacity, setOpacity] = useState(0.6);
  const [selected, setSelected] = useState(0);
  const [stepIndex, setStepIndex] = useState(0);
  const [image, setImage] = useState<LoadedImage | null>(null);
  const [imageMessage, setImageMessage] = useState("");

  const objectUrlRef = useRef<string | null>(null);
  const heatRef = useRef<HTMLCanvasElement | null>(null);
  const positionRef = useRef<HTMLCanvasElement | null>(null);

  const sample = SAMPLES[sampleIndex];
  const source = uploadUrl ?? sample.url;
  const cols = IMG_SIZE / patchSize;

  useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  // 读取真实像素：同源图片可直接 getImageData；失败时绘制兜底示意图。
  useEffect(() => {
    let alive = true;
    const canvas = document.createElement("canvas");
    canvas.width = IMG_SIZE;
    canvas.height = IMG_SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      setImageMessage("当前浏览器无法创建 Canvas 2D 上下文。");
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous";

    const applyFallback = (message: string) => {
      drawFallbackScene(ctx);
      const data = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
      setImage({ data, displayUrl: canvas.toDataURL("image/png"), label: "程序生成示意图", source: "fallback" });
      setImageMessage(message);
    };

    img.onload = () => {
      if (!alive) return;
      try {
        if (!img.naturalWidth || !img.naturalHeight) {
          applyFallback("图片尺寸无效，已切换到程序生成的示意图像。");
          return;
        }
        drawCover(ctx, img);
        const data = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
        setImage({
          data,
          displayUrl: source,
          label: uploadUrl ? "上传图片" : sample.label,
          source: uploadUrl ? "upload" : "sample",
        });
        setImageMessage("");
      } catch {
        applyFallback("无法读取图片像素（可能受跨域限制），已切换到程序生成的示意图像。");
      }
    };
    img.onerror = () => {
      if (!alive) return;
      applyFallback("示例图加载失败，已切换到程序生成的示意图像，像素与注意力仍在本地真实计算。");
    };
    img.src = source;

    return () => {
      alive = false;
    };
  }, [source, uploadUrl, sample.label]);

  // 每个 patch 的真实平均颜色，是线性投影与注意力计算的特征来源。
  const features = useMemo<PatchFeature[]>(() => {
    if (!image) return [];
    const pixels = image.data.data;
    const result: PatchFeature[] = [];
    for (let row = 0; row < cols; row += 1) {
      for (let col = 0; col < cols; col += 1) {
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let count = 0;
        const y0 = row * patchSize;
        const x0 = col * patchSize;
        for (let y = y0; y < y0 + patchSize; y += 2) {
          for (let x = x0; x < x0 + patchSize; x += 2) {
            const offset = (y * IMG_SIZE + x) * 4;
            sumR += pixels[offset];
            sumG += pixels[offset + 1];
            sumB += pixels[offset + 2];
            count += 1;
          }
        }
        const r = sumR / count / 255;
        const g = sumG / count / 255;
        const b = sumB / count / 255;
        result.push({ row, col, r, g, b, lum: 0.299 * r + 0.587 * g + 0.114 * b });
      }
    }
    return result;
  }, [image, cols, patchSize]);

  const queryIndex = Math.min(selected, Math.max(features.length - 1, 0));
  const query = features[queryIndex];

  const globalMean = useMemo<PatchFeature | null>(() => {
    if (!features.length) return null;
    const total = features.reduce(
      (acc, item) => ({ r: acc.r + item.r, g: acc.g + item.g, b: acc.b + item.b }),
      { r: 0, g: 0, b: 0 },
    );
    const r = total.r / features.length;
    const g = total.g / features.length;
    const b = total.b / features.length;
    return { row: 0, col: 0, r, g, b, lum: 0.299 * r + 0.587 * g + 0.114 * b };
  }, [features]);

  // 以 patch 颜色与位置相似度构造三个“头”的示意注意力（非预训练权重）。
  const attention = useMemo<{ probs: number[]; heads: Record<"head1" | "head2" | "head3", number[]> } | null>(() => {
    if (!query || !globalMean || features.length === 0) return null;
    const raw: Record<"head1" | "head2" | "head3", number[]> = { head1: [], head2: [], head3: [] };
    features.forEach((item) => {
      const dx = (item.col - query.col) / cols;
      const dy = (item.row - query.row) / cols;
      const spatial = Math.hypot(dx, dy);
      const local = Math.exp(-(spatial * spatial) / (2 * 0.12 * 0.12));
      const broad = Math.exp(-(spatial * spatial) / (2 * 0.55 * 0.55));
      const similar = Math.exp(-(colorDistance(item, query) ** 2) / (2 * 0.3 * 0.3));
      const background = Math.exp(-(colorDistance(item, globalMean) ** 2) / (2 * 0.26 * 0.26));
      raw.head1.push(2.6 * local + 1.1 * similar);
      raw.head2.push(3.2 * similar + 0.7 * broad);
      raw.head3.push(2.1 * background + 1.2 * broad);
    });

    const heads = {
      head1: softmax(raw.head1),
      head2: softmax(raw.head2),
      head3: softmax(raw.head3),
    };
    if (head !== "average") return { probs: heads[head], heads };
    const probs = heads.head1.map((_, index) => (heads.head1[index] + heads.head2[index] + heads.head3[index]) / 3);
    return { probs, heads };
  }, [query, globalMean, features, cols, head]);

  const topAttention = useMemo(() => {
    if (!attention) return [];
    return attention.probs
      .map((weight, index) => ({ index, weight }))
      .filter((item) => item.index !== queryIndex)
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 5);
  }, [attention, queryIndex]);

  const clsScores = useMemo(() => {
    if (!features.length) return [];
    const mean = features.reduce(
      (acc, item) => ({ r: acc.r + item.r, g: acc.g + item.g, b: acc.b + item.b }),
      { r: 0, g: 0, b: 0 },
    );
    const vector: [number, number, number] = [
      mean.r / features.length,
      mean.g / features.length,
      mean.b / features.length,
    ];
    const raw = PROTOTYPES.map((item) =>
      Math.exp(-((vector[0] - item.color[0]) ** 2 + (vector[1] - item.color[1]) ** 2 + (vector[2] - item.color[2]) ** 2) / (2 * 0.26 * 0.26)),
    );
    const probs = softmax(raw);
    return PROTOTYPES.map((item, index) => ({ label: item.label, score: probs[index] })).sort((a, b) => b.score - a.score);
  }, [features]);

  useEffect(() => {
    setSelected(Math.floor((cols * cols) / 2));
  }, [image, cols]);

  useEffect(() => {
    setSelected((previous) => Math.min(previous, Math.max(features.length - 1, 0)));
  }, [features.length]);

  // 注意力热力图：按 patch 权重着色，透明度由滑块控制。
  useEffect(() => {
    const canvas = heatRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
    if (!attention) return;
    const maxWeight = Math.max(...attention.probs, 1e-9);
    attention.probs.forEach((weight, index) => {
      const row = Math.floor(index / cols);
      const col = index % cols;
      ctx.fillStyle = heatColor(weight / maxWeight);
      ctx.fillRect(col * patchSize, row * patchSize, patchSize, patchSize);
    });
  }, [attention, cols, patchSize]);

  // 固定的 sin/cos 位置编码示意（按行、列、通道生成，非学习参数）。
  useEffect(() => {
    const canvas = positionRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const cell = IMG_SIZE / cols;
    for (let row = 0; row < cols; row += 1) {
      for (let col = 0; col < cols; col += 1) {
        const r = 0.5 + 0.5 * Math.sin(((row + 1) / cols) * Math.PI * 2);
        const g = 0.5 + 0.5 * Math.cos(((col + 1) / cols) * Math.PI * 2);
        const b = 0.5 + 0.5 * Math.sin(((row + col + 2) / (cols * 2)) * Math.PI * 2);
        ctx.fillStyle = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
        ctx.fillRect(col * cell, row * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
  }, [cols, layer]);

  const handleStepChange = useCallback((_step: StepPlayerStep, index: number) => {
    setStepIndex(index);
    setLayer(STEPS[index]?.layer ?? "patch");
  }, []);

  const handleSampleChange = (value: string) => {
    setSampleIndex(Number(value));
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setUploadUrl(null);
  };

  const handleUpload = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setUploadUrl(url);
  };

  const resetUpload = () => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setUploadUrl(null);
  };

  const currentStep = STEPS[stepIndex] ?? STEPS[0];
  const tokenLimit = Math.min(features.length, 140);
  const tokenHidden = features.length - tokenLimit;

  return (
    <CaseFrame meta={meta}>
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-amber-200 bg-amber-50/80 px-4 py-3 dark:border-amber-900/50 dark:bg-amber-900/15">
        <span className="rounded-full bg-amber-100 px-2.5 py-1 text-xs font-bold text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">教学示意</span>
        <p className="text-xs leading-relaxed text-amber-800 dark:text-amber-200/80">
          注意力权重由前端根据 patch 颜色与位置相似度真实计算，用于解释 ViT 机制，并非预训练 ViT 的注意力权重；页面不会加载任何模型权重。
        </p>
      </div>

      <StepPlayer steps={STEPS} onStepChange={handleStepChange} showImages={false} />

      <div className="grid gap-4 xl:grid-cols-[250px_minmax(0,1fr)_290px]">
        <aside className="space-y-4">
          <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-4">
              <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">01 · 输入与参数</span>
              <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">图像、Patch 与注意力头</h4>
            </div>

            <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300">
              示例图像
              <select
                value={String(sampleIndex)}
                onChange={(event) => handleSampleChange(event.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              >
                {SAMPLES.map((item, index) => (
                  <option key={item.id} value={index}>{item.label}</option>
                ))}
              </select>
            </label>

            <div className="mt-3 grid grid-cols-2 gap-2">
              <label className="cursor-pointer rounded-lg border border-dashed border-brand-300 bg-brand-50/60 px-2 py-2 text-center text-[11px] font-semibold text-brand-700 transition-colors hover:bg-brand-100 dark:border-brand-800 dark:bg-brand-900/20 dark:text-brand-300 dark:hover:bg-brand-900/30">
                上传图片
                <input type="file" accept="image/*" onChange={handleUpload} className="hidden" />
              </label>
              <button
                type="button"
                onClick={resetUpload}
                disabled={!uploadUrl}
                className="rounded-lg border border-slate-200 px-2 py-2 text-[11px] font-semibold text-slate-600 transition-colors hover:border-brand-300 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
              >
                使用示例图
              </button>
            </div>

            <div className="mt-4">
              <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">Patch 尺寸</span>
              <div className="mt-1.5 grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800" role="group" aria-label="Patch 尺寸">
                {([8, 16, 32] as const).map((size) => (
                  <button
                    key={size}
                    type="button"
                    aria-pressed={patchSize === size}
                    onClick={() => setPatchSize(size)}
                    className={`rounded-md px-2 py-1.5 text-[11px] font-semibold transition-colors ${patchSize === size ? "bg-white text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300" : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300"}`}
                  >
                    {size}×{size}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4">
              <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">注意力头</span>
              <div className="mt-1.5 grid grid-cols-2 gap-1">
                {(Object.keys(HEAD_LABEL) as HeadMode[]).map((item) => (
                  <button
                    key={item}
                    type="button"
                    aria-pressed={head === item}
                    onClick={() => setHead(item)}
                    className={`rounded-md px-2 py-1.5 text-[11px] font-semibold transition-colors ${head === item ? "bg-brand-600 text-white shadow-sm" : "bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"}`}
                  >
                    {item === "average" ? "平均" : `第 ${item.slice(-1)} 头`}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4">
              <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">图层切换</span>
              <div className="mt-1.5 grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800" role="group" aria-label="图层切换">
                {([
                  ["patch", "Patch"],
                  ["token", "Token"],
                  ["attention", "Attention"],
                ] as [LayerMode, string][]).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={layer === mode}
                    onClick={() => setLayer(mode)}
                    className={`rounded-md px-1.5 py-1.5 text-[11px] font-semibold transition-colors ${layer === mode ? "bg-white text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300" : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300"}`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <label className="mt-4 block text-xs font-semibold text-slate-600 dark:text-slate-300">
              显示透明度
              <span className="ml-1 font-mono text-[11px] text-slate-400">{Math.round(opacity * 100)}%</span>
              <input
                type="range"
                min={0}
                max={100}
                value={Math.round(opacity * 100)}
                onChange={(event) => setOpacity(Number(event.target.value) / 100)}
                className="mt-2 w-full accent-brand-600"
                aria-label="注意力热力图透明度"
              />
            </label>

            <div className="mt-4 grid grid-cols-2 gap-2 text-center">
              <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
                <span className="block text-[10px] text-slate-400">网格</span>
                <strong className="mt-1 block font-mono text-sm text-slate-700 dark:text-slate-200">{cols}×{cols}</strong>
              </div>
              <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
                <span className="block text-[10px] text-slate-400">加 CLS</span>
                <strong className="mt-1 block font-mono text-sm text-slate-700 dark:text-slate-200">{features.length + 1}</strong>
              </div>
            </div>

            {imageMessage && (
              <p className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-[11px] leading-relaxed text-amber-800 dark:border-amber-900/50 dark:bg-amber-900/15 dark:text-amber-300">
                {imageMessage}
              </p>
            )}
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-4 text-[11px] leading-relaxed text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
            <strong className="block text-xs font-bold text-slate-700 dark:text-slate-200">如何阅读</strong>
            <p className="mt-2">点击网格中的编号格子或下方 Token，即可切换查询 Token；热力图和 Top-5 列表会立即更新。</p>
            <p className="mt-1.5">Patch 越小，Token 越多，注意力越细碎，计算量也按 N² 增长。</p>
          </section>
        </aside>

        <main className="min-w-0 space-y-4">
          <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3 dark:border-slate-800">
              <div>
                <span className="text-[11px] font-semibold text-brand-600 dark:text-brand-300">交互演示</span>
                <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">{image?.label ?? "读取图像"} · Patch 网格与注意力</h4>
              </div>
              <div className="flex flex-wrap gap-1.5 text-[10px]">
                <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-500 dark:bg-slate-800 dark:text-slate-300">224×224×3</span>
                <span className="rounded-md bg-brand-50 px-2 py-1 text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">{features.length} tokens</span>
                <span className="rounded-md bg-violet-50 px-2 py-1 text-violet-700 dark:bg-violet-900/30 dark:text-violet-300">{HEAD_LABEL[head]}</span>
              </div>
            </div>

            <div className="p-4">
              <div className="relative mx-auto aspect-square w-full max-w-[460px] overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-700">
                {image ? (
                  <img src={image.displayUrl} alt={`${image.label}的像素来源`} className="absolute inset-0 h-full w-full object-cover" />
                ) : (
                  <div className="flex h-full items-center justify-center text-xs text-slate-400">正在读取像素…</div>
                )}
                <canvas
                  ref={heatRef}
                  width={IMG_SIZE}
                  height={IMG_SIZE}
                  className="pointer-events-none absolute inset-0 h-full w-full"
                  style={{ opacity }}
                  aria-hidden="true"
                />
                <div
                  className="absolute inset-0 grid"
                  style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
                  role="group"
                  aria-label="Patch 网格"
                >
                  {features.map((feature, index) => {
                    const active = index === queryIndex;
                    return (
                      <button
                        key={`${feature.row}-${feature.col}`}
                        type="button"
                        onClick={() => setSelected(index)}
                        aria-label={`选择 ${patchPositionLabel(index, cols)}，编号 ${index}`}
                        aria-pressed={active}
                        title={`${patchPositionLabel(index, cols)} · #${index}`}
                        className={`relative flex items-start justify-start border-[0.5px] border-white/30 text-left transition-colors ${active ? "z-10 bg-amber-400/40 ring-2 ring-amber-300" : "hover:bg-white/15"}`}
                      >
                        <span
                          className="select-none pl-[1px] font-mono leading-none text-white/80"
                          style={{ fontSize: cols > 18 ? 5 : cols > 10 ? 7 : 9 }}
                        >
                          {index}
                        </span>
                      </button>
                    );
                  })}
                </div>
                <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-between bg-slate-950/60 px-2 py-1 text-[10px] text-white/80 backdrop-blur-sm">
                  <span>P={patchSize} · {cols}×{cols} 网格</span>
                  <span>选中 #{queryIndex}</span>
                </div>
              </div>

              {query && (
                <div className="mt-4 grid gap-3 md:grid-cols-3">
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-950/60">
                    <span className="text-[10px] font-semibold text-slate-400">选中 PATCH</span>
                    <div className="mt-1 flex items-center gap-2">
                      <span className="h-7 w-7 rounded-md border border-white/40 shadow-sm" style={{ backgroundColor: tokenColor(query) }} />
                      <div>
                        <strong className="block text-xs text-slate-700 dark:text-slate-200">#{queryIndex}</strong>
                        <small className="block text-[10px] text-slate-400">{patchPositionLabel(queryIndex, cols)}</small>
                      </div>
                    </div>
                    <p className="mt-2 font-mono text-[10px] text-slate-500 dark:text-slate-400">
                      rgb({Math.round(query.r * 255)}, {Math.round(query.g * 255)}, {Math.round(query.b * 255)})
                    </p>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-950/60">
                    <span className="text-[10px] font-semibold text-slate-400">投影后特征（示意维度）</span>
                    <div className="mt-2 space-y-1.5">
                      {[
                        ["R", query.r, "#f87171"],
                        ["G", query.g, "#34d399"],
                        ["B", query.b, "#60a5fa"],
                        ["亮度", query.lum, "#fbbf24"],
                      ].map(([label, value, color]) => (
                        <div key={String(label)} className="flex items-center gap-2">
                          <span className="w-7 text-[10px] text-slate-400">{label}</span>
                          <span className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                            <span className="block h-full rounded-full" style={{ width: `${Number(value) * 100}%`, backgroundColor: String(color) }} />
                          </span>
                          <span className="w-8 text-right font-mono text-[10px] text-slate-500 dark:text-slate-400">{Number(value).toFixed(2)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-950/60">
                    <span className="text-[10px] font-semibold text-slate-400">形状摘要</span>
                    <p className="mt-2 font-mono text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">
                      N = ({IMG_SIZE}/{patchSize})² = {cols * cols}<br />
                      tokens = N + 1 = {features.length + 1}
                    </p>
                    <p className="mt-2 text-[10px] leading-relaxed text-slate-400">
                      {HEAD_DESC[head]}
                    </p>
                  </div>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-px border-t border-slate-100 bg-slate-100 dark:border-slate-800 dark:bg-slate-800 md:grid-cols-6" aria-label="ViT 步骤流程">
              {STEPS.map((step, index) => (
                <button
                  key={step.title}
                  type="button"
                  onClick={() => {
                    setStepIndex(index);
                    setLayer(step.layer);
                  }}
                  className={`bg-white p-2 text-left transition-colors dark:bg-slate-900 ${index === stepIndex ? "bg-brand-50 dark:bg-brand-900/20" : "hover:bg-slate-50 dark:hover:bg-slate-800/70"}`}
                >
                  <span className={`font-mono text-[10px] ${index <= stepIndex ? "text-brand-500" : "text-slate-400"}`}>{String(index + 1).padStart(2, "0")}</span>
                  <strong className={`mt-0.5 block text-[10px] ${index === stepIndex ? "text-brand-700 dark:text-brand-300" : "text-slate-600 dark:text-slate-300"}`}>{step.title}</strong>
                </button>
              ))}
            </div>
          </section>

          {layer === "token" && (
            <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-[11px] font-semibold text-violet-600 dark:text-violet-300">Token 序列</span>
                  <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">CLS + Patch Tokens + 位置编码</h4>
                </div>
                <span className="font-mono text-[10px] text-slate-400">显示 {tokenLimit}/{features.length}</span>
              </div>

              <div className="mt-3 max-h-40 overflow-y-auto rounded-xl bg-slate-50 p-2 dark:bg-slate-950/60">
                <div className="flex flex-wrap gap-1">
                  <button
                    type="button"
                    className="rounded-md border border-violet-400 bg-violet-600 px-2 py-1 font-mono text-[10px] font-bold text-white"
                    title="CLS Token 位于序列最前方，用于聚合全局信息"
                  >
                    CLS
                  </button>
                  {features.slice(0, tokenLimit).map((feature, index) => (
                    <button
                      key={`token-${index}`}
                      type="button"
                      onClick={() => setSelected(index)}
                      title={`${patchPositionLabel(index, cols)} · 位置 ${index}`}
                      className={`rounded-md border px-1.5 py-1 font-mono text-[10px] transition-transform hover:-translate-y-0.5 ${index === queryIndex ? "border-amber-400 ring-2 ring-amber-300" : "border-white/30 dark:border-slate-700"}`}
                      style={{
                        backgroundColor: tokenColor(feature),
                        color: feature.lum > 0.58 ? "#0f172a" : "#f8fafc",
                      }}
                    >
                      {index}
                    </button>
                  ))}
                  {tokenHidden > 0 && (
                    <span className="rounded-md border border-dashed border-slate-300 px-1.5 py-1 font-mono text-[10px] text-slate-400 dark:border-slate-600">
                      … 其余 {tokenHidden}
                    </span>
                  )}
                </div>
              </div>

              <div className="mt-4 grid gap-3 md:grid-cols-[160px_minmax(0,1fr)]">
                <div>
                  <span className="text-[10px] font-semibold text-slate-400">位置编码示意（sin/cos）</span>
                  <canvas
                    ref={positionRef}
                    width={IMG_SIZE}
                    height={IMG_SIZE}
                    className="mt-1.5 aspect-square w-full max-w-[160px] rounded-lg border border-slate-200 dark:border-slate-700"
                    aria-label="二维位置编码示意"
                  />
                  <p className="mt-1 text-[10px] leading-relaxed text-slate-400">固定三角函数编码，非学习参数；仅用于说明 Token 如何获得空间顺序。</p>
                </div>
                <div className="space-y-2">
                  <p className="rounded-lg bg-violet-50/70 p-3 text-[11px] leading-relaxed text-slate-600 dark:bg-violet-900/15 dark:text-slate-300">
                    每个 patch 展平后经同一个线性层投影为 d 维 Token。序列顺序为 <span className="font-mono">[CLS, T0, T1, …]</span>，
                    因此 CLS 的下标是 0，第 i 个 patch 的下标是 i+1。
                  </p>
                  <div className="rounded-lg border border-slate-200 p-3 font-mono text-[10px] leading-relaxed text-slate-500 dark:border-slate-700 dark:text-slate-400">
                    z_0 = CLS<br />
                    z_&#123;i+1&#125; = W·flatten(patch_i) + pos(row_i, col_i)<br />
                    N = {features.length}, d = 768（ViT-B 的标准维度）
                  </div>
                </div>
              </div>
            </section>
          )}

          {layer === "attention" && (
            <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-[11px] font-semibold text-brand-600 dark:text-brand-300">Attention</span>
                  <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">查询 #{queryIndex} 的注意力分布</h4>
                </div>
                <span className="rounded-md bg-amber-50 px-2 py-1 text-[10px] text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">由颜色/位置相似度真实计算 · 示意</span>
              </div>
              <div className="mt-3 grid gap-2">
                {topAttention.map((item, rank) => {
                  const feature = features[item.index];
                  return (
                    <button
                      key={item.index}
                      type="button"
                      onClick={() => setSelected(item.index)}
                      className="flex items-center gap-2 rounded-lg border border-slate-200 px-2.5 py-1.5 text-left transition-colors hover:border-brand-300 dark:border-slate-700 dark:hover:border-brand-800"
                    >
                      <span className="font-mono text-[10px] text-slate-400">{rank + 1}</span>
                      <span className="h-4 w-4 rounded border border-white/40" style={{ backgroundColor: feature ? tokenColor(feature) : "#e2e8f0" }} />
                      <span className="min-w-0 flex-1 truncate text-[11px] text-slate-600 dark:text-slate-300">#{item.index} · {patchPositionLabel(item.index, cols)}</span>
                      <span className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                        <span className="block h-full rounded-full bg-gradient-to-r from-brand-500 to-accent-400" style={{ width: `${Math.min(100, item.weight * 100 * 12)}%` }} />
                      </span>
                      <span className="w-12 text-right font-mono text-[10px] text-slate-500 dark:text-slate-400">{item.weight.toFixed(4)}</span>
                    </button>
                  );
                })}
                {topAttention.length === 0 && <p className="text-[11px] text-slate-400">当前没有可显示的注意力条目。</p>}
              </div>
              <p className="mt-3 text-[10px] leading-relaxed text-slate-400">
                概率由 softmax 归一化，数值之和为 1；热力图按最大权重归一化着色，便于观察相对强弱。以上不包含任何预训练参数。
              </p>
            </section>
          )}
        </main>

        <aside className="space-y-4">
          <section className="rounded-2xl border border-brand-100 bg-gradient-to-br from-brand-50/80 to-violet-50/50 p-4 dark:border-brand-900/50 dark:from-brand-900/15 dark:to-slate-900">
            <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">当前步骤 {stepIndex + 1}/{STEPS.length}</span>
            <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">{currentStep.title}</h4>
            <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{currentStep.description}</p>
            <code className="mt-3 block rounded-lg bg-white/70 p-2 text-[10px] leading-relaxed text-brand-700 dark:bg-slate-950/60 dark:text-brand-300">
              {currentStep.formula}
            </code>
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between gap-2">
              <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">CLS 输出分类</h4>
              <span className="rounded-md bg-amber-50 px-2 py-1 text-[10px] text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">颜色原型示意</span>
            </div>
            <p className="mt-1 text-[10px] leading-relaxed text-slate-400">CLS 特征用全图平均颜色近似，与 6 个颜色原型计算相似度后 softmax；非真实分类头。</p>
            <div className="mt-3 space-y-2">
              {clsScores.slice(0, 4).map((item, index) => (
                <div key={item.label}>
                  <div className="flex items-center justify-between text-[11px]">
                    <span className={`${index === 0 ? "font-semibold text-brand-700 dark:text-brand-300" : "text-slate-600 dark:text-slate-300"}`}>{item.label}</span>
                    <span className="font-mono text-[10px] text-slate-400">{(item.score * 100).toFixed(1)}%</span>
                  </div>
                  <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className={`h-full rounded-full ${index === 0 ? "bg-gradient-to-r from-brand-500 to-violet-500" : "bg-slate-300 dark:bg-slate-600"}`}
                      style={{ width: `${Math.max(2, item.score * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <div className="mt-3 rounded-lg bg-slate-50 p-2.5 font-mono text-[10px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
              z_CLS ∈ R^768 → W_cls → softmax → 类别分数
            </div>
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">三个注意力头</h4>
            <div className="mt-2 space-y-2">
              {(Object.keys(HEAD_LABEL) as HeadMode[]).map((item) => (
                <button
                  key={item}
                  type="button"
                  onClick={() => setHead(item)}
                  className={`w-full rounded-lg border p-2 text-left transition-colors ${head === item ? "border-brand-400 bg-brand-50/70 dark:border-brand-700 dark:bg-brand-900/15" : "border-slate-200 hover:border-brand-200 dark:border-slate-700"}`}
                >
                  <strong className="block text-[11px] text-slate-700 dark:text-slate-200">{HEAD_LABEL[item]}</strong>
                  <span className="mt-0.5 block text-[10px] leading-relaxed text-slate-400">{HEAD_DESC[item]}</span>
                </button>
              ))}
            </div>
          </section>

          <section className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-4 text-[11px] leading-relaxed text-slate-500 dark:border-slate-700 dark:bg-slate-900/60 dark:text-slate-400">
            <strong className="block text-xs font-bold text-slate-700 dark:text-slate-200">说明</strong>
            <p className="mt-1.5">页面只读取图像像素并做前端数值计算：patch 平均色、颜色距离、softmax 与位置编码都是现场求得的，用于解释机制。</p>
            <p className="mt-1.5">它不会加载或调用任何预训练 ViT 权重，所以注意力图与真实模型的注意力并不等价。</p>
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}
