import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import { loadSegformerModel, runSegformer, type SegformerMeta, type SegformerResult } from "../../inference/segformer";
import {
  classCn,
  loadSegformerSamples,
  type ModelLoadInfo,
  type SegformerSample,
} from "../../inference/segformerConfig";
import CaseFrame from "../CaseFrame";
import "../segformerLab.css";

type Source = "model" | "preset" | "fcn";

interface MaskClass {
  id: number;
  name: string;
  color: string;
}

interface DistributionItem {
  id: number;
  name: string;
  count: number;
  ratio: number;
}

interface MaskData {
  width: number;
  height: number;
  classMap: Uint16Array;
  scoreMap?: Float32Array;
  classes: MaskClass[];
  distribution: DistributionItem[];
  source: Source;
  meta?: SegformerMeta;
  note?: string;
}

interface Probe {
  x: number;
  y: number;
  classId: number;
  name: string;
  color: string;
  score: number;
  share: number;
  rgb: string;
}

const STEPS = [
  {
    key: "image",
    title: "输入图像",
    en: "Image",
    formula: "x ∈ ℝ^(H×W×3)",
    desc: "任意尺寸 RGB 图像进入流程；模型并不直接食用原图，而是先做尺寸与数值标准化。",
  },
  {
    key: "preprocess",
    title: "预处理",
    en: "Preprocess",
    formula: "x' = (x/255 − μ) / σ",
    desc: "等比缩放到 512×512，按 ImageNet 均值 μ 与标准差 σ 逐通道归一化，并转为 NCHW 张量。",
  },
  {
    key: "encoder",
    title: "MiT 编码器",
    en: "Encoder",
    formula: "F = Encoder(x')",
    desc: "SegFormer 用四阶段层次化 Transformer 提取 1/4、1/8、1/16、1/32 的多尺度特征，全程不使用位置编码。",
  },
  {
    key: "logits",
    title: "解码器输出",
    en: "Logits",
    formula: "logits ∈ ℝ^(150×128×128)",
    desc: "All-MLP 解码头把四个尺度上采样融合，输出每个位置对 150 个 ADE20K 类别的打分。",
  },
  {
    key: "upsample",
    title: "上采样",
    en: "Upsample",
    formula: "M_hi = Resize(M_lo)",
    desc: "把 128×128 的低分辨率预测双线性放大回原图尺寸，得到逐像素类别概率图。",
  },
  {
    key: "argmax",
    title: "逐像素 argmax",
    en: "Argmax",
    formula: "label(p) = argmax_c logits[c, p]",
    desc: "每个像素在 150 个类别中取最大得分，得到单通道类别索引图。",
  },
  {
    key: "mask",
    title: "着色掩码",
    en: "Mask",
    formula: "RGB(p) = Palette[label(p)]",
    desc: "按调色板把类别索引映射为颜色，再以可调透明度叠加到原图；边界线标出类别突变位置。",
  },
  {
    key: "metric",
    title: "mIoU 评估",
    en: "mIoU",
    formula: "mIoU = (1/N) Σ TP / (TP+FP+FN)",
    desc: "逐类别统计交并比后取平均；ADE20K 验证集上 SegFormer-B0 约为 37.4 mIoU。",
  },
] as const;

const PHASE_ALPHA = [0, 0, 0, 0.12, 0.35, 0.62, 1, 1];
const MAX_SIDE = 1280;

function parseColor(color: string): [number, number, number] {
  const value = color.trim();
  if (value.startsWith("#")) {
    const hex = value.length === 4 ? value.slice(1).split("").map((c) => c + c).join("") : value.slice(1);
    const num = Number.parseInt(hex, 16);
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }
  const match = value.match(/hsl\(\s*([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s*\)/i);
  if (match) {
    const [h, s, l] = [Number(match[1]), Number(match[2]) / 100, Number(match[3]) / 100];
    const c = (1 - Math.abs(2 * l - 1)) * s;
    const hp = h / 60;
    const x = c * (1 - Math.abs((hp % 2) - 1));
    const [r1, g1, b1] =
      hp < 1 ? [c, x, 0] : hp < 2 ? [x, c, 0] : hp < 3 ? [0, c, x] : hp < 4 ? [0, x, c] : hp < 5 ? [x, 0, c] : [c, 0, x];
    const m = l - c / 2;
    return [Math.round((r1 + m) * 255), Math.round((g1 + m) * 255), Math.round((b1 + m) * 255)];
  }
  return [148, 163, 184];
}

function summarize(classMap: Uint16Array, classes: MaskClass[]): DistributionItem[] {
  const counts = new Map<number, number>();
  for (let index = 0; index < classMap.length; index += 1) {
    const id = classMap[index];
    counts.set(id, (counts.get(id) ?? 0) + 1);
  }
  const total = classMap.length || 1;
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([id, count]) => ({
      id,
      name: classes.find((item) => item.id === id)?.name ?? `class_${id}`,
      count,
      ratio: count / total,
    }));
}

/** 把示例 JSON 中的多边形栅格化为类别索引图，作为预设掩膜 / FCN 演示的输入。 */
function rasterizeSample(sample: SegformerSample): MaskData {
  const scale = Math.min(1, MAX_SIDE / Math.max(sample.width, sample.height));
  const width = Math.max(1, Math.round(sample.width * scale));
  const height = Math.max(1, Math.round(sample.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("当前浏览器不支持 Canvas 2D");

  const classes: MaskClass[] = sample.classes.map((item) => ({
    id: item.id,
    name: item.name,
    color: item.color,
  }));
  const nameToClass = new Map(sample.classes.map((item) => [item.name, item]));
  ctx.fillStyle = sample.classes[0]?.color ?? "#94a3b8";
  ctx.fillRect(0, 0, width, height);

  sample.regions.forEach((region) => {
    const info = nameToClass.get(region.class);
    if (!info || region.polygon.length < 3) return;
    ctx.beginPath();
    region.polygon.forEach(([x, y], index) => {
      const px = x * scale;
      const py = y * scale;
      if (index === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fillStyle = info.color;
    ctx.fill();
  });

  const rgba = ctx.getImageData(0, 0, width, height).data;
  const classMap = new Uint16Array(width * height);
  const anchors = classes.map((item) => ({ id: item.id, rgb: parseColor(item.color) }));
  const lookup = new Map<number, number>();
  anchors.forEach((anchor) => {
    lookup.set((anchor.rgb[0] << 16) | (anchor.rgb[1] << 8) | anchor.rgb[2], anchor.id);
  });

  for (let index = 0; index < classMap.length; index += 1) {
    const src = index * 4;
    const key = (rgba[src] << 16) | (rgba[src + 1] << 8) | rgba[src + 2];
    const exact = lookup.get(key);
    if (exact !== undefined) {
      classMap[index] = exact;
      continue;
    }
    let bestId = anchors[0]?.id ?? 0;
    let bestDistance = Infinity;
    anchors.forEach((anchor) => {
      const dr = rgba[src] - anchor.rgb[0];
      const dg = rgba[src + 1] - anchor.rgb[1];
      const db = rgba[src + 2] - anchor.rgb[2];
      const distance = dr * dr + dg * dg + db * db;
      if (distance < bestDistance) {
        bestDistance = distance;
        bestId = anchor.id;
      }
    });
    classMap[index] = bestId;
  }

  return {
    width,
    height,
    classMap,
    classes,
    distribution: summarize(classMap, classes),
    source: "preset",
    note: `预设掩膜由示例多边形栅格化：${classes.length} 类，${width}×${height}`,
  };
}

/** 把预设掩膜降采样到 ≈1/16 再最近邻放大，模拟 FCN 低分辨率 logits 的细节丢失。 */
function blockify(mask: MaskData): MaskData {
  const factor = 16;
  const lowWidth = Math.max(1, Math.round(mask.width / factor));
  const lowHeight = Math.max(1, Math.round(mask.height / factor));
  const low = new Uint16Array(lowWidth * lowHeight);
  for (let y = 0; y < lowHeight; y += 1) {
    const sy = Math.min(mask.height - 1, Math.round((y + 0.5) * (mask.height / lowHeight)));
    for (let x = 0; x < lowWidth; x += 1) {
      const sx = Math.min(mask.width - 1, Math.round((x + 0.5) * (mask.width / lowWidth)));
      low[y * lowWidth + x] = mask.classMap[sy * mask.width + sx];
    }
  }
  const classMap = new Uint16Array(mask.width * mask.height);
  for (let y = 0; y < mask.height; y += 1) {
    const ly = Math.min(lowHeight - 1, Math.floor((y / mask.height) * lowHeight));
    for (let x = 0; x < mask.width; x += 1) {
      const lx = Math.min(lowWidth - 1, Math.floor((x / mask.width) * lowWidth));
      classMap[y * mask.width + x] = low[ly * lowWidth + lx];
    }
  }
  return {
    width: mask.width,
    height: mask.height,
    classMap,
    classes: mask.classes,
    distribution: summarize(classMap, mask.classes),
    source: "fcn",
    note: `低分辨率网格 ${lowWidth}×${lowHeight} → 最近邻放大 ×${factor}，边缘呈块状`,
  };
}

function toMaskData(result: SegformerResult): MaskData {
  return {
    width: result.width,
    height: result.height,
    classMap: result.classMap,
    scoreMap: result.scoreMap,
    classes: result.classes.map((item) => ({ ...item, color: item.color })),
    distribution: result.distribution,
    source: "model",
    meta: result.meta,
    note: `${result.meta.modelName} · ${result.meta.backend.toUpperCase()}`,
  };
}

async function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("图片加载失败"));
    image.src = url;
  });
}

function drawMask(
  canvas: HTMLCanvasElement,
  image: HTMLImageElement | null,
  mask: MaskData,
  opacity: number,
  boundaries: boolean,
  hidden: Set<number>,
  phaseAlpha: number,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.width = mask.width;
  canvas.height = mask.height;
  ctx.clearRect(0, 0, mask.width, mask.height);
  if (image) ctx.drawImage(image, 0, 0, mask.width, mask.height);

  const overlay = document.createElement("canvas");
  overlay.width = mask.width;
  overlay.height = mask.height;
  const overlayCtx = overlay.getContext("2d");
  if (!overlayCtx) return;
  const data = overlayCtx.createImageData(mask.width, mask.height);
  const alpha = Math.round(Math.max(0, Math.min(1, opacity * phaseAlpha)) * 255);
  const cache = new Map<number, [number, number, number]>();
  const colorOf = (id: number): [number, number, number] => {
    const cached = cache.get(id);
    if (cached) return cached;
    const rgb = parseColor(mask.classes.find((item) => item.id === id)?.color ?? "#94a3b8");
    cache.set(id, rgb);
    return rgb;
  };

  for (let index = 0; index < mask.classMap.length; index += 1) {
    const classId = mask.classMap[index];
    if (hidden.has(classId)) continue;
    const [r, g, b] = colorOf(classId);
    const dst = index * 4;
    data.data[dst] = r;
    data.data[dst + 1] = g;
    data.data[dst + 2] = b;
    data.data[dst + 3] = alpha;
  }

  if (boundaries && alpha > 0) {
    for (let y = 0; y < mask.height; y += 1) {
      for (let x = 0; x < mask.width; x += 1) {
        const index = y * mask.width + x;
        const current = mask.classMap[index];
        const right = x + 1 < mask.width ? mask.classMap[index + 1] : current;
        const down = y + 1 < mask.height ? mask.classMap[index + mask.width] : current;
        if (current !== right || current !== down) {
          const dst = index * 4;
          data.data[dst] = 255;
          data.data[dst + 1] = 255;
          data.data[dst + 2] = 255;
          data.data[dst + 3] = 210;
        }
      }
    }
  }

  overlayCtx.putImageData(data, 0, 0);
  ctx.drawImage(overlay, 0, 0);
}

export default function SegformerLab({ meta }: { meta: CaseMeta }) {
  const [samples, setSamples] = useState<SegformerSample[]>([]);
  const [sampleId, setSampleId] = useState<string>("");
  const [uploadUrl, setUploadUrl] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState<string>("");
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [preset, setPreset] = useState<MaskData | null>(null);
  const [modelMask, setModelMask] = useState<MaskData | null>(null);
  const [source, setSource] = useState<Source>("model");
  const [opacity, setOpacity] = useState(0.68);
  const [boundaries, setBoundaries] = useState(true);
  const [hidden, setHidden] = useState<Set<number>>(new Set());
  const [modelInfo, setModelInfo] = useState<ModelLoadInfo | null>(null);
  const [modelState, setModelState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [inferState, setInferState] = useState<"idle" | "running" | "done" | "error">("idle");
  const [error, setError] = useState<string | null>(null);
  const [phase, setPhase] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [probe, setProbe] = useState<Probe | null>(null);
  const [iouOffset, setIouOffset] = useState(28);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const uploadRef = useRef<string | null>(null);
  const modelRef = useRef<"idle" | "loading" | "ready" | "error">("idle");

  const sample = useMemo(() => samples.find((item) => item.id === sampleId) ?? null, [samples, sampleId]);
  const fcnMask = useMemo(() => (preset ? blockify(preset) : null), [preset]);
  const activeMask = source === "model" ? modelMask : source === "preset" ? preset : fcnMask;
  const step = STEPS[Math.min(phase, STEPS.length - 1)];

  const iou = useMemo(() => {
    const offset = Math.max(0, Math.min(100, iouOffset));
    const inter = (100 - offset) * 100;
    const union = 2 * 100 * 100 - inter;
    return inter / union;
  }, [iouOffset]);

  // 载入示例清单与默认图
  useEffect(() => {
    let cancelled = false;
    loadSegformerSamples()
      .then((items) => {
        if (cancelled) return;
        setSamples(items);
        const initial = items.find((item) => item.id === "crosswalk_people") ?? items[0];
        if (initial) {
          setSampleId(initial.id);
          setImageUrl(initial.image);
          setPreset(rasterizeSample(initial));
        }
      })
      .catch((loadError) => {
        if (!cancelled) setError(loadError instanceof Error ? loadError.message : "示例数据加载失败");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // 后台加载 SegFormer 权重
  useEffect(() => {
    if (modelRef.current !== "idle") return;
    modelRef.current = "loading";
    setModelState("loading");
    loadSegformerModel()
      .then((info) => {
        setModelInfo(info);
        setModelState("ready");
        modelRef.current = "ready";
      })
      .catch((loadError) => {
        setModelState("error");
        modelRef.current = "error";
        setError(loadError instanceof Error ? loadError.message : "SegFormer 模型加载失败");
        setSource("preset");
      });
  }, []);

  const runModel = useCallback(async (url: string) => {
    if (modelRef.current !== "ready") return;
    setInferState("running");
    setError(null);
    try {
      const blob = await fetch(url).then((response) => response.blob());
      const bitmap = await createImageBitmap(blob);
      const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
      const resized =
        scale < 1
          ? await createImageBitmap(bitmap, {
              resizeWidth: Math.round(bitmap.width * scale),
              resizeHeight: Math.round(bitmap.height * scale),
              resizeQuality: "high",
            })
          : bitmap;
      if (scale < 1) bitmap.close();
      const result = await runSegformer(resized);
      setModelMask(toMaskData(result));
      setInferState("done");
      setSource("model");
      setPhase(6);
    } catch (inferError) {
      setInferState("error");
      setError(inferError instanceof Error ? inferError.message : "推理失败");
      setSource("preset");
    }
  }, []);

  // 切换图片：更新 HTMLImage，并在模型就绪时自动推理
  useEffect(() => {
    if (!imageUrl) return;
    let cancelled = false;
    loadImage(imageUrl)
      .then((loaded) => {
        if (cancelled) return;
        setImage(loaded);
        if (modelRef.current === "ready") void runModel(imageUrl);
      })
      .catch(() => setError("示例图片加载失败"));
    return () => {
      cancelled = true;
    };
  }, [imageUrl, runModel]);

  // 重绘画布
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !activeMask) return;
    drawMask(canvas, image, activeMask, opacity, boundaries, hidden, PHASE_ALPHA[Math.min(phase, 7)] ?? 1);
  }, [activeMask, image, opacity, boundaries, hidden, phase]);

  // 自动播放步骤
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setPhase((current) => {
        if (current >= STEPS.length - 1) {
          setPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 2100);
    return () => window.clearInterval(timer);
  }, [playing]);

  useEffect(
    () => () => {
      if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
    },
    [],
  );

  const onUpload = (file: File | null) => {
    if (!file) return;
    if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
    const url = URL.createObjectURL(file);
    uploadRef.current = url;
    setUploadUrl(url);
    setImageUrl(url);
    setPreset(null);
    setSource("model");
  };

  const pickSample = (item: SegformerSample) => {
    setSampleId(item.id);
    setImageUrl(item.image);
    setPreset(rasterizeSample(item));
    setHidden(new Set());
    setSource("model");
    setPhase(0);
    setProbe(null);
  };

  const onProbe = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || !activeMask) return;
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor(((event.clientX - rect.left) / rect.width) * activeMask.width);
    const y = Math.floor(((event.clientY - rect.top) / rect.height) * activeMask.height);
    if (x < 0 || y < 0 || x >= activeMask.width || y >= activeMask.height) return;
    const index = y * activeMask.width + x;
    const classId = activeMask.classMap[index];
    const info = activeMask.classes.find((item) => item.id === classId);
    const share = activeMask.distribution.find((item) => item.id === classId)?.ratio ?? 0;
    const rgb = parseColor(info?.color ?? "#94a3b8");
    setProbe({
      x,
      y,
      classId,
      name: info?.name ?? `class_${classId}`,
      color: info?.color ?? "#94a3b8",
      score: activeMask.scoreMap ? activeMask.scoreMap[index] : 0,
      share,
      rgb: `rgb(${rgb.join(", ")})`,
    });
  };

  const toggleClass = (id: number) => {
    setHidden((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const toggleAll = () => {
    setHidden((current) => (current.size > 0 ? new Set() : new Set((activeMask?.distribution ?? []).map((item) => item.id))));
  };

  const statusItems = [
    { label: "来源", value: source === "model" ? "实时 ONNX" : source === "preset" ? "预设掩膜" : "FCN 演示" },
    { label: "后端", value: modelInfo?.backend?.toUpperCase() ?? (modelState === "loading" ? "加载中" : "—") },
    { label: "输入", value: "512 × 512" },
    { label: "推理", value: modelMask?.meta ? `${Math.round(modelMask.meta.inferenceTime)} ms` : "—" },
    { label: "低分辨率掩码", value: modelMask?.meta?.lowResMaskSize ?? "128 × 128" },
    { label: "类别", value: `${activeMask?.distribution.length ?? 0} / 150` },
  ];

  const topClasses = (activeMask?.distribution ?? []).slice(0, 10);
  const legend = (activeMask?.distribution ?? []).slice(0, 12);

  return (
    <CaseFrame meta={meta}>
      <div className="sem-lab">
        <aside className="sem-col sem-col--left">
          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Samples</span>
                <h4>示例选择</h4>
              </div>
              <small>{samples.length} 张</small>
            </header>
            <div className="sem-samples">
              {samples.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => pickSample(item)}
                  className={`sem-sample${item.id === sampleId && !uploadUrl ? " is-active" : ""}`}
                >
                  <img src={item.image} alt={item.name} loading="lazy" />
                  <span>{item.name}</span>
                  <em>mIoU {(item.miou * 100).toFixed(1)}</em>
                </button>
              ))}
            </div>
            <label className="sem-upload">
              上传自己的图片
              <input type="file" accept="image/*" onChange={(event) => onUpload(event.target.files?.[0] ?? null)} />
            </label>
          </section>

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Source</span>
                <h4>掩膜来源</h4>
              </div>
            </header>
            <div className="sem-segment">
              {(
                [
                  ["model", "模型推理"],
                  ["preset", "预设掩膜"],
                  ["fcn", "FCN 原理"],
                ] as [Source, string][]
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={source === key ? "is-active" : ""}
                  onClick={() => setSource(key)}
                  disabled={key === "model" && !modelMask}
                >
                  {label}
                </button>
              ))}
            </div>
            {inferState === "running" && <p className="sem-hint">正在浏览器内执行 SegFormer 前向…</p>}
            {modelState === "error" && <p className="sem-hint sem-hint--warn">模型不可用，已切换到预设掩膜。</p>}
          </section>

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Render</span>
                <h4>渲染设置</h4>
              </div>
              <small>{Math.round(opacity * 100)}%</small>
            </header>
            <label className="sem-range">
              <span>掩膜透明度</span>
              <input
                type="range"
                min={0}
                max={100}
                value={Math.round(opacity * 100)}
                onChange={(event) => setOpacity(Number(event.target.value) / 100)}
              />
            </label>
            <label className="sem-switch">
              <input type="checkbox" checked={boundaries} onChange={(event) => setBoundaries(event.target.checked)} />
              <span>显示类别边界</span>
            </label>
            <label className="sem-range">
              <span>FCN 上采样误差（IoU 演示）</span>
              <input
                type="range"
                min={0}
                max={100}
                value={iouOffset}
                onChange={(event) => setIouOffset(Number(event.target.value))}
              />
            </label>
          </section>

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Filter</span>
                <h4>类别过滤</h4>
              </div>
              <button type="button" className="sem-link" onClick={toggleAll}>
                {hidden.size > 0 ? "全部显示" : "全部隐藏"}
              </button>
            </header>
            <div className="sem-chips">
              {topClasses.map((item) => {
                const info = activeMask?.classes.find((entry) => entry.id === item.id);
                const off = hidden.has(item.id);
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`sem-chip${off ? " is-off" : ""}`}
                    onClick={() => toggleClass(item.id)}
                  >
                    <i style={{ background: info?.color ?? "#94a3b8" }} />
                    <span>{classCn(item.name)}</span>
                    <em>{(item.ratio * 100).toFixed(1)}%</em>
                  </button>
                );
              })}
              {topClasses.length === 0 && <p className="sem-hint">暂无类别统计</p>}
            </div>
          </section>

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Model</span>
                <h4>模型状态</h4>
              </div>
              <small className={`sem-status sem-status--${modelState}`}>
                {modelState === "ready" ? "就绪" : modelState === "loading" ? "加载中" : modelState === "error" ? "失败" : "待命"}
              </small>
            </header>
            <dl className="sem-kv">
              <div>
                <dt>网络</dt>
                <dd>SegFormer-B0</dd>
              </div>
              <div>
                <dt>数据集</dt>
                <dd>ADE20K 150 类</dd>
              </div>
              <div>
                <dt>输入</dt>
                <dd>1 × 3 × 512 × 512</dd>
              </div>
              <div>
                <dt>输出</dt>
                <dd>{modelMask?.meta?.rawOutputShape?.join(" × ") ?? "1 × 150 × 128 × 128"}</dd>
              </div>
              <div>
                <dt>权重</dt>
                <dd>{modelInfo?.backend === "webgpu" ? "fp16 (4.2 MB)" : "INT8 (3.9 MB)"}</dd>
              </div>
            </dl>
          </section>
        </aside>

        <main className="sem-col sem-col--stage">
          <section className="sem-stage-card">
            <header className="sem-stage-head">
              <div>
                <span className="sem-eyebrow">Semantic Segmentation · ADE20K</span>
                <h3>SegFormer-B0 语义分割实验室</h3>
              </div>
              <div className="sem-stage-badges">
                <b className={`sem-badge sem-badge--${source}`}>
                  {source === "model" ? "实时推理" : source === "preset" ? "预设掩膜" : "FCN 演示"}
                </b>
                <b className="sem-badge">150 classes</b>
                <b className="sem-badge">512²</b>
              </div>
            </header>

            <div className="sem-statusbar">
              {statusItems.map((item) => (
                <div key={item.label}>
                  <span>{item.label}</span>
                  <strong>{item.value}</strong>
                </div>
              ))}
            </div>

            <div className="sem-filmstrip">
              {STEPS.map((item, index) => (
                <button
                  key={item.key}
                  type="button"
                  className={`sem-film${index === phase ? " is-active" : ""}${index < phase ? " is-done" : ""}`}
                  onClick={() => {
                    setPhase(index);
                    setPlaying(false);
                  }}
                >
                  <span>{String(index + 1).padStart(2, "0")}</span>
                  <strong>{item.title}</strong>
                  <em>{item.en}</em>
                </button>
              ))}
            </div>

            <div className="sem-stage">
              <div className="sem-canvas-wrap">
                <canvas ref={canvasRef} onMouseMove={onProbe} onMouseLeave={() => setProbe(null)} />
                {!image && <p className="sem-hint">正在载入图片…</p>}
                {probe && activeMask && (
                  <div
                    className="sem-probe"
                    style={{
                      left: `${Math.min(78, (probe.x / activeMask.width) * 100)}%`,
                      top: `${Math.min(80, (probe.y / activeMask.height) * 100)}%`,
                    }}
                  >
                    <i style={{ background: probe.color }} />
                    <div>
                      <strong>
                        {classCn(probe.name)}
                        <small>{probe.name}</small>
                      </strong>
                      <span>
                        ({probe.x}, {probe.y}) · 类别 {probe.classId}
                      </span>
                      <span>
                        占比 {(probe.share * 100).toFixed(2)}% · {probe.rgb}
                      </span>
                    </div>
                  </div>
                )}
                <div className="sem-stage-tools">
                  <button
                    type="button"
                    className="sem-run"
                    disabled={modelState !== "ready" || inferState === "running"}
                    onClick={() => void runModel(imageUrl)}
                  >
                    {inferState === "running" ? "推理中…" : "重新推理"}
                  </button>
                  <span>
                    {modelMask?.meta
                      ? `预处理 ${Math.round(modelMask.meta.preprocessTime)} ms · 前向 ${Math.round(modelMask.meta.inferenceTime)} ms · 后处理 ${Math.round(modelMask.meta.postprocessTime)} ms`
                      : sample
                        ? `参考 mIoU ${(sample.miou * 100).toFixed(1)} · ${sample.width}×${sample.height}`
                        : ""}
                  </span>
                </div>
              </div>

              <aside className="sem-notes">
                <div className="sem-note-head">
                  <span>
                    Step {String(phase + 1).padStart(2, "0")} / {STEPS.length}
                  </span>
                  <h4>{step.title}</h4>
                </div>
                <p className="sem-formula">{step.formula}</p>
                <p className="sem-desc">{step.desc}</p>
                <div className="sem-note-actions">
                  <button type="button" onClick={() => setPhase((value) => Math.max(0, value - 1))}>
                    上一步
                  </button>
                  <button type="button" onClick={() => setPlaying((value) => !value)}>
                    {playing ? "暂停演示" : "自动演示"}
                  </button>
                  <button type="button" onClick={() => setPhase((value) => Math.min(STEPS.length - 1, value + 1))}>
                    下一步
                  </button>
                </div>
                <div className="sem-tensor">
                  {[
                    ["输入张量", "1×3×512×512"],
                    ["解码 logits", "1×150×128×128"],
                    ["低层掩码", "128×128"],
                    ["还原掩码", `${activeMask?.width ?? 0}×${activeMask?.height ?? 0}`],
                  ].map(([label, value]) => (
                    <div key={label}>
                      <span>{label}</span>
                      <strong>{value}</strong>
                    </div>
                  ))}
                </div>

                <div className="sem-iou">
                  <div className="sem-iou-head">
                    <span>IoU 小实验</span>
                    <strong>{(iou * 100).toFixed(1)}%</strong>
                  </div>
                  <div className="sem-iou-plot">
                    <i className="sem-iou-gt" />
                    <i className="sem-iou-pred" style={{ transform: `translate(${iouOffset}px, ${iouOffset}px)` }} />
                  </div>
                  <p>
                    并集 = 20000 − 交集，交集 = {(100 - iouOffset) * 100}，偏移 {iouOffset}px。
                  </p>
                </div>
              </aside>
            </div>

            <div className="sem-legend">
              <header>
                <span className="sem-eyebrow">Legend</span>
                <h4>类别图例与像素占比</h4>
                <button type="button" className="sem-link" onClick={toggleAll}>
                  {hidden.size > 0 ? "全部显示" : "全部隐藏"}
                </button>
              </header>
              <div className="sem-legend-grid">
                {legend.map((item) => {
                  const info = activeMask?.classes.find((entry) => entry.id === item.id);
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`sem-legend-item${hidden.has(item.id) ? " is-off" : ""}`}
                      onClick={() => toggleClass(item.id)}
                    >
                      <i style={{ background: info?.color ?? "#94a3b8" }} />
                      <span>
                        {classCn(item.name)}
                        <small>{item.name}</small>
                      </span>
                      <b>{(item.ratio * 100).toFixed(1)}%</b>
                    </button>
                  );
                })}
              </div>
            </div>

            {fcnMask && (
              <div className="sem-fcn">
                <header>
                  <span className="sem-eyebrow">FCN Pipeline</span>
                  <h4>低分辨率 logits → argmax → 上采样</h4>
                  <p>同一张图在“有跳连 / 无跳连”两种上采样方式下的边界差异。</p>
                </header>
                <div className="sem-fcn-flow">
                  {["图像 512²", "编码器 1/32", "logits 16²", "argmax", "上采样", "掩码 512²"].map((label, index) => (
                    <div key={label} className={index === 4 ? "is-em" : ""}>
                      <span>{label}</span>
                      {index < 5 && <i />}
                    </div>
                  ))}
                </div>
                <div className="sem-fcn-visuals">
                  <figure>
                    <FcnPreview mask={fcnMask} smooth={false} />
                    <figcaption>
                      <strong>最近邻 + 无跳连</strong>
                      <span>边缘块状，细节丢失</span>
                    </figcaption>
                  </figure>
                  <figure>
                    <FcnPreview mask={fcnMask} smooth />
                    <figcaption>
                      <strong>双线性 + 跳连特征</strong>
                      <span>边界平滑，细节恢复</span>
                    </figcaption>
                  </figure>
                  <div className="sem-fcn-bars">
                    <strong>解码器通道分布</strong>
                    {topClasses.slice(0, 6).map((item) => {
                      const info = activeMask?.classes.find((entry) => entry.id === item.id);
                      return (
                        <div key={item.id} className="sem-bar">
                          <span>{classCn(item.name)}</span>
                          <i>
                            <b style={{ width: `${Math.max(4, item.ratio * 100)}%`, background: info?.color ?? "#94a3b8" }} />
                          </i>
                          <em>{(item.ratio * 100).toFixed(1)}%</em>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            {error && <p className="sem-error">{error}</p>}
          </section>
        </main>

        <aside className="sem-col sem-col--right">
          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Principle</span>
                <h4>为什么是 SegFormer</h4>
              </div>
            </header>
            <ul className="sem-points">
              <li>
                <b>无位置编码</b>
                <span>层次化 Transformer 用重叠卷积式 patch embedding 隐式编码位置，免去插值适配。</span>
              </li>
              <li>
                <b>All-MLP 解码器</b>
                <span>四尺度特征统一通道后直接上采样融合，解码器参数量不足编码器的 5%。</span>
              </li>
              <li>
                <b>轻量 B0</b>
                <span>3.7M 参数、8.4 GFLOPs，可以在浏览器内实时跑到 100 ms 级。</span>
              </li>
              <li>
                <b>强泛化</b>
                <span>ADE20K 上 37.4 mIoU，超过同量级 CNN 分割网络约 3 个点。</span>
              </li>
            </ul>
          </section>

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Probe</span>
                <h4>像素探针</h4>
              </div>
            </header>
            {probe ? (
              <div className="sem-probe-card">
                <span className="sem-swatch" style={{ background: probe.color }} />
                <div>
                  <strong>{classCn(probe.name)}</strong>
                  <small>{probe.name}</small>
                </div>
                <dl className="sem-kv">
                  <div>
                    <dt>坐标</dt>
                    <dd>
                      x {probe.x} · y {probe.y}
                    </dd>
                  </div>
                  <div>
                    <dt>类别索引</dt>
                    <dd>{probe.classId}</dd>
                  </div>
                  <div>
                    <dt>logit</dt>
                    <dd>{probe.score ? probe.score.toFixed(3) : "—"}</dd>
                  </div>
                  <div>
                    <dt>全图占比</dt>
                    <dd>{(probe.share * 100).toFixed(2)}%</dd>
                  </div>
                  <div>
                    <dt>原图颜色</dt>
                    <dd>{probe.rgb}</dd>
                  </div>
                </dl>
              </div>
            ) : (
              <p className="sem-hint">把鼠标移到左侧图像上，查看该像素的类别、logit 与原始 RGB。</p>
            )}
          </section>

          <section className="sem-card sem-card--accent">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Training</span>
                <h4>配套训练模块</h4>
              </div>
            </header>
            <p>
              页面下方模型列表中的 <b>SegFormer-B0 轻量分割（可训练）</b> 使用
              <code> synth_shapes_seg </code> 数据集，从零训练 MiT 风格编码器 + All-MLP
              解码器，逐轮推送像素准确率与 mIoU。
            </p>
            <p className="sem-hint">
              训练输入 128×128、5 类、约 200 张合成图，CPU 上数分钟即可收敛；推理页展示的是真正的
              ADE20K 150 类权重。
            </p>
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}

function FcnPreview({ mask, smooth }: { mask: MaskData; smooth: boolean }) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const scale = 96 / Math.max(mask.width, mask.height);
    const width = Math.max(1, Math.round(mask.width * scale));
    const height = Math.max(1, Math.round(mask.height * scale));
    canvas.width = width;
    canvas.height = height;
    const lowWidth = Math.max(1, Math.round(mask.width / 16));
    const lowHeight = Math.max(1, Math.round(mask.height / 16));
    const low = document.createElement("canvas");
    low.width = lowWidth;
    low.height = lowHeight;
    const lowCtx = low.getContext("2d");
    if (!lowCtx) return;
    const data = lowCtx.createImageData(lowWidth, lowHeight);
    for (let y = 0; y < lowHeight; y += 1) {
      const sy = Math.min(mask.height - 1, Math.round((y / lowHeight) * mask.height));
      for (let x = 0; x < lowWidth; x += 1) {
        const sx = Math.min(mask.width - 1, Math.round((x / lowWidth) * mask.width));
        const id = mask.classMap[sy * mask.width + sx];
        const rgb = parseColor(mask.classes.find((item) => item.id === id)?.color ?? "#94a3b8");
        const dst = (y * lowWidth + x) * 4;
        data.data[dst] = rgb[0];
        data.data[dst + 1] = rgb[1];
        data.data[dst + 2] = rgb[2];
        data.data[dst + 3] = 255;
      }
    }
    lowCtx.putImageData(data, 0, 0);
    ctx.imageSmoothingEnabled = smooth;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(low, 0, 0, width, height);
  }, [mask, smooth]);

  return <canvas ref={ref} className="sem-fcn-canvas" />;
}
