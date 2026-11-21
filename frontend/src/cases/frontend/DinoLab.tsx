import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { EChartsOption } from "echarts";

import type { CaseMeta } from "../../api/types";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import ThemedChart from "../../viz/ThemedChart";
import CaseFrame from "../CaseFrame";

const IMG_SIZE = 224;
const HEAT_GRID = 28;
const PROTOTYPE_COUNT = 8;
const TRAIN_STEPS = 36;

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

interface CropRect {
  id: string;
  label: string;
  type: "global" | "local";
  x: number;
  y: number;
  w: number;
  h: number;
}

const GLOBAL_RECTS = [
  { x: 0.04, y: 0.04, w: 0.92, h: 0.92 },
  { x: 0.12, y: 0.08, w: 0.82, h: 0.82 },
  { x: 0.08, y: 0.14, w: 0.84, h: 0.78 },
  { x: 0.14, y: 0.06, w: 0.8, h: 0.88 },
];

const LOCAL_RECTS = [
  { x: 0.34, y: 0.2, w: 0.34, h: 0.34 },
  { x: 0.16, y: 0.4, w: 0.3, h: 0.3 },
  { x: 0.54, y: 0.46, w: 0.28, h: 0.28 },
  { x: 0.1, y: 0.6, w: 0.3, h: 0.3 },
  { x: 0.6, y: 0.12, w: 0.28, h: 0.28 },
  { x: 0.4, y: 0.64, w: 0.3, h: 0.3 },
];

interface CropFeature {
  crop: CropRect;
  vector: number[];
  rgb: [number, number, number];
}

interface LoadedImage {
  data: ImageData;
  displayUrl: string;
  label: string;
  source: "sample" | "fallback";
}

interface TrainResult {
  history: number[];
  teacher: number[];
  teacherNoCenter: number[];
  student: number[];
  initialLoss: number;
  finalLoss: number;
}

interface LabStep {
  title: string;
  description: string;
  formula: string;
}

const STEPS: LabStep[] = [
  {
    title: "多视图裁剪",
    description: "同一张无标签图像被裁成 2 个全局视图与若干局部视图；全局视图覆盖主体，局部视图只保留一部分区域。",
    formula: "views = {global_crops, local_crops}",
  },
  {
    title: "Student 前向",
    description: "Student 接收全部视图，经 ViT 编码与投影头得到每个视图的原型分布，并用较低温度平滑输出。",
    formula: "p_s = softmax(g_s(v) / τ_s)",
  },
  {
    title: "Teacher 动量前向",
    description: "Teacher 只接收全局视图，参数由 Student 的指数移动平均得到，不直接反向传播。",
    formula: "p_t = softmax(g_t(v_global) / τ_t)",
  },
  {
    title: "中心化 / 锐化",
    description: "Teacher 输出先减去运行均值（中心化）防止某个原型独占，再用更低温度锐化，形成更尖锐的软目标。",
    formula: "p_t = softmax((g_t(v) − c) / τ_t)",
  },
  {
    title: "自蒸馏损失",
    description: "对 Student 的每个视图计算与 Teacher 软目标的交叉熵，取平均作为自监督损失，不使用任何人工标签。",
    formula: "L = −Σ p_t · log(p_s)",
  },
  {
    title: "EMA 更新",
    description: "Student 通过梯度下降更新，Teacher 用动量 m 缓慢跟随 Student，从而提供稳定目标并避免表征坍塌。",
    formula: "θ_t ← m·θ_t + (1−m)·θ_s",
  },
];

function mulberry32(seed: number): () => number {
  let value = seed >>> 0;
  return () => {
    value += 0x6d2b79f5;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function softmax(values: number[]): number[] {
  const max = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - max));
  const sum = exps.reduce((acc, value) => acc + value, 0) || 1;
  return exps.map((value) => value / sum);
}

function crossEntropy(target: number[], probs: number[]): number {
  let loss = 0;
  for (let index = 0; index < target.length; index += 1) {
    loss -= target[index] * Math.log(Math.max(probs[index], 1e-9));
  }
  return loss;
}

function dot(a: number[], b: number[]): number {
  let sum = 0;
  for (let index = 0; index < a.length; index += 1) sum += a[index] * b[index];
  return sum;
}

function buildCrops(globalCount: number, localCount: number): CropRect[] {
  const globals: CropRect[] = GLOBAL_RECTS.slice(0, globalCount).map((rect, index) => ({
    id: `G${index + 1}`,
    label: `全局视图 ${index + 1}`,
    type: "global",
    ...rect,
  }));
  const locals: CropRect[] = LOCAL_RECTS.slice(0, localCount).map((rect, index) => ({
    id: `L${index + 1}`,
    label: `局部裁剪 ${index + 1}`,
    type: "local",
    ...rect,
  }));
  return [...globals, ...locals];
}

/** 从裁剪区域内采样真实像素，得到 9 维颜色 / 纹理 / 位置特征。 */
function extractCropFeature(pixels: Uint8ClampedArray, crop: CropRect): CropFeature {
  const x0 = Math.max(0, Math.round(crop.x * IMG_SIZE));
  const y0 = Math.max(0, Math.round(crop.y * IMG_SIZE));
  const x1 = Math.min(IMG_SIZE, Math.round((crop.x + crop.w) * IMG_SIZE));
  const y1 = Math.min(IMG_SIZE, Math.round((crop.y + crop.h) * IMG_SIZE));
  const stepX = Math.max(1, Math.floor((x1 - x0) / 28));
  const stepY = Math.max(1, Math.floor((y1 - y0) / 28));

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumR2 = 0;
  let sumG2 = 0;
  let sumB2 = 0;
  let sumLum = 0;
  let centroidX = 0;
  let centroidY = 0;
  let weightSum = 0;
  let count = 0;

  for (let y = y0; y < Math.max(y0 + 1, y1); y += stepY) {
    for (let x = x0; x < Math.max(x0 + 1, x1); x += stepX) {
      const offset = (y * IMG_SIZE + x) * 4;
      const r = pixels[offset] / 255;
      const g = pixels[offset + 1] / 255;
      const b = pixels[offset + 2] / 255;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumR += r;
      sumG += g;
      sumB += b;
      sumR2 += r * r;
      sumG2 += g * g;
      sumB2 += b * b;
      sumLum += lum;
      centroidX += lum * ((x - x0) / Math.max(1, x1 - x0));
      centroidY += lum * ((y - y0) / Math.max(1, y1 - y0));
      weightSum += lum + 0.02;
      count += 1;
    }
  }

  const n = Math.max(count, 1);
  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const stdR = Math.sqrt(Math.max(0, sumR2 / n - meanR * meanR));
  const stdG = Math.sqrt(Math.max(0, sumG2 / n - meanG * meanG));
  const stdB = Math.sqrt(Math.max(0, sumB2 / n - meanB * meanB));
  const meanLum = sumLum / n;
  const cX = centroidX / Math.max(weightSum, 1e-6);
  const cY = centroidY / Math.max(weightSum, 1e-6);

  return {
    crop,
    vector: [meanR, meanG, meanB, stdR, stdG, stdB, meanLum, cX, cY],
    rgb: [Math.round(meanR * 255), Math.round(meanG * 255), Math.round(meanB * 255)],
  };
}

/**
 * 真实执行的前端 DINO 自蒸馏模拟：
 * 线性投影头 + 温度 softmax + Teacher 中心化 + 交叉熵 + Student SGD + Teacher EMA。
 * 数据来自图像像素特征，损失曲线为逐步计算所得，不是硬编码。
 */
function trainDino(
  studentVectors: number[][],
  teacherVectors: number[][],
  tauStudent: number,
  tauTeacher: number,
): TrainResult | null {
  if (!studentVectors.length || !teacherVectors.length) return null;
  const K = PROTOTYPE_COUNT;
  const D = studentVectors[0].length;
  const random = mulberry32(20261121);

  const studentWeight: number[][] = Array.from({ length: K }, () =>
    Array.from({ length: D }, () => (random() - 0.5) * 0.5),
  );
  const studentBias: number[] = Array.from({ length: K }, () => (random() - 0.5) * 0.1);
  const teacherWeight: number[][] = studentWeight.map((row) => row.slice());
  const teacherBias: number[] = studentBias.slice();

  const center: number[] = Array.from({ length: K }, () => 0);
  const history: number[] = [];
  const momentum = 0.99;
  const learningRate = 0.02;
  const innerRounds = 2;

  let teacher = softmax(Array.from({ length: K }, () => 0));
  let teacherNoCenter = teacher;

  // 用初始 Teacher 的全局视图均值初始化中心项，让教学曲线的起点稳定。
  {
    const initialLogits = Array.from({ length: K }, () => 0);
    teacherVectors.forEach((vector) => {
      for (let k = 0; k < K; k += 1) initialLogits[k] += dot(teacherWeight[k], vector) + teacherBias[k];
    });
    for (let k = 0; k < K; k += 1) center[k] = initialLogits[k] / teacherVectors.length;
  }

  for (let step = 0; step < TRAIN_STEPS; step += 1) {
    // Teacher 前向：全局视图 logits 的均值，用于中心化统计。
    const meanLogits = Array.from({ length: K }, () => 0);
    teacherVectors.forEach((vector) => {
      for (let k = 0; k < K; k += 1) meanLogits[k] += dot(teacherWeight[k], vector) + teacherBias[k];
    });
    for (let k = 0; k < K; k += 1) meanLogits[k] /= teacherVectors.length;

    for (let k = 0; k < K; k += 1) {
      center[k] = momentum * center[k] + (1 - momentum) * meanLogits[k];
    }
    teacherNoCenter = softmax(meanLogits.map((value) => value / tauTeacher));
    teacher = softmax(meanLogits.map((value, k) => (value - center[k]) / tauTeacher));

    // 每个“训练步”内执行两次 Student 更新，梯度裁剪避免低温度下的数值震荡。
    for (let round = 0; round < innerRounds; round += 1) {
      const gradWeight: number[][] = Array.from({ length: K }, () => Array.from({ length: D }, () => 0));
      const gradBias: number[] = Array.from({ length: K }, () => 0);

      studentVectors.forEach((vector) => {
        const logits = Array.from({ length: K }, (_, k) => dot(studentWeight[k], vector) + studentBias[k]);
        const probs = softmax(logits.map((value) => value / tauStudent));
        for (let k = 0; k < K; k += 1) {
          const gradient = Math.max(-0.5, Math.min(0.5, (probs[k] - teacher[k]) / tauStudent));
          gradBias[k] += gradient;
          for (let d = 0; d < D; d += 1) gradWeight[k][d] += gradient * vector[d];
        }
      });

      const scale = 1 / studentVectors.length;
      for (let k = 0; k < K; k += 1) {
        studentBias[k] -= learningRate * scale * gradBias[k];
        for (let d = 0; d < D; d += 1) {
          studentWeight[k][d] -= learningRate * scale * gradWeight[k][d];
        }
      }
    }

    // 记录更新后的真实交叉熵：每个视图与 Teacher 软目标计算损失后取平均。
    let lossSum = 0;
    studentVectors.forEach((vector) => {
      const probs = softmax(
        Array.from({ length: K }, (_, k) => (dot(studentWeight[k], vector) + studentBias[k]) / tauStudent),
      );
      lossSum += crossEntropy(teacher, probs);
    });

    // Teacher 通过 EMA 跟随 Student，不接收梯度。
    for (let k = 0; k < K; k += 1) {
      for (let d = 0; d < D; d += 1) {
        teacherWeight[k][d] = momentum * teacherWeight[k][d] + (1 - momentum) * studentWeight[k][d];
      }
      teacherBias[k] = momentum * teacherBias[k] + (1 - momentum) * studentBias[k];
    }

    history.push(lossSum / studentVectors.length);
  }

  const student = Array.from({ length: K }, () => 0);
  studentVectors.forEach((vector) => {
    const probs = softmax(
      Array.from({ length: K }, (_, k) => (dot(studentWeight[k], vector) + studentBias[k]) / tauStudent),
    );
    for (let k = 0; k < K; k += 1) student[k] += probs[k];
  });
  for (let k = 0; k < K; k += 1) student[k] /= studentVectors.length;

  return {
    history,
    teacher,
    teacherNoCenter,
    student,
    initialLoss: history[0] ?? 0,
    finalLoss: history[history.length - 1] ?? 0,
  };
}

function drawCover(ctx: CanvasRenderingContext2D, image: HTMLImageElement): void {
  const scale = Math.max(IMG_SIZE / image.naturalWidth, IMG_SIZE / image.naturalHeight);
  const width = image.naturalWidth * scale;
  const height = image.naturalHeight * scale;
  ctx.drawImage(image, (IMG_SIZE - width) / 2, (IMG_SIZE - height) / 2, width, height);
}

/** 图片加载失败时的兜底示意图，保证裁剪与自蒸馏演示仍可运行。 */
function drawFallbackScene(ctx: CanvasRenderingContext2D): void {
  const sky = ctx.createLinearGradient(0, 0, 0, IMG_SIZE);
  sky.addColorStop(0, "#0f172a");
  sky.addColorStop(0.5, "#2563eb");
  sky.addColorStop(1, "#f59e0b");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);

  ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
  const buildings: [number, number, number, number][] = [
    [8, 70, 50, 100],
    [64, 44, 46, 126],
    [116, 78, 40, 92],
    [160, 54, 54, 116],
  ];
  buildings.forEach(([x, y, w, h]) => ctx.fillRect(x, y, w, h));

  ctx.fillStyle = "rgba(253, 224, 71, 0.8)";
  for (let row = 0; row < 6; row += 1) {
    for (let col = 0; col < 5; col += 1) {
      if ((row * 2 + col) % 4 === 0) continue;
      ctx.fillRect(16 + col * 42, 82 + row * 14, 15, 6);
    }
  }

  ctx.fillStyle = "#1f2937";
  ctx.fillRect(0, 168, IMG_SIZE, 56);
  ctx.strokeStyle = "rgba(248, 250, 252, 0.72)";
  ctx.lineWidth = 3;
  ctx.setLineDash([16, 12]);
  ctx.beginPath();
  ctx.moveTo(0, 196);
  ctx.lineTo(IMG_SIZE, 196);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#f97316";
  ctx.fillRect(118, 172, 60, 22);
  ctx.fillRect(132, 158, 28, 18);
  ctx.fillStyle = "#0f172a";
  ctx.beginPath();
  ctx.arc(134, 196, 6, 0, Math.PI * 2);
  ctx.arc(164, 196, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#22c55e";
  ctx.beginPath();
  ctx.arc(42, 154, 20, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#78350f";
  ctx.fillRect(38, 154, 8, 28);
}

function heatColor(weight: number): string {
  const clamped = Math.max(0, Math.min(1, weight));
  const hue = 220 - 220 * clamped;
  return `hsla(${hue.toFixed(0)}, 92%, 58%, ${(0.08 + 0.72 * clamped).toFixed(3)})`;
}

function prototypeLabel(index: number): string {
  return `原型 ${String(index + 1).padStart(2, "0")}`;
}

function DistributionBars({ values, tone }: { values: number[]; tone: "teacher" | "student" }) {
  return (
    <div className="space-y-1.5">
      {values.map((value, index) => (
        <div key={index} className="flex items-center gap-2">
          <span className="w-12 shrink-0 text-[10px] text-slate-400">{prototypeLabel(index)}</span>
          <span className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
            <span
              className={`block h-full rounded-full transition-all duration-300 ${tone === "teacher" ? "bg-emerald-500" : "bg-brand-500"}`}
              style={{ width: `${Math.max(1, value * 100)}%` }}
            />
          </span>
          <span className="w-10 text-right font-mono text-[10px] text-slate-500 dark:text-slate-400">{(value * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
}

interface CropOverlayProps {
  crops: CropRect[];
  selectedId: string;
  onSelect: (id: string) => void;
}

function CropOverlay({ crops, selectedId, onSelect }: CropOverlayProps) {
  return (
    <div className="absolute inset-0">
      {crops.map((crop) => {
        const active = crop.id === selectedId;
        const color = crop.type === "global" ? "#34d399" : "#fbbf24";
        return (
          <button
            key={crop.id}
            type="button"
            onClick={() => onSelect(crop.id)}
            aria-label={`${crop.label}，点击查看注意力`}
            aria-pressed={active}
            className={`absolute rounded-md border-2 transition-all duration-200 ${active ? "z-20 shadow-lg" : "z-10 opacity-70 hover:opacity-100"}`}
            style={{
              left: `${crop.x * 100}%`,
              top: `${crop.y * 100}%`,
              width: `${crop.w * 100}%`,
              height: `${crop.h * 100}%`,
              borderColor: color,
              backgroundColor: active ? `${color}33` : `${color}10`,
              boxShadow: active ? `0 0 0 2px rgba(255,255,255,0.8), 0 0 18px ${color}66` : undefined,
            }}
          >
            <span
              className="absolute left-0 top-0 rounded-br-md px-1 py-0.5 font-mono text-[9px] font-bold text-slate-950"
              style={{ backgroundColor: color }}
            >
              {crop.id}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export default function DinoLab({ meta }: { meta: CaseMeta }) {
  const [sampleIndex, setSampleIndex] = useState(0);
  const [globalCount, setGlobalCount] = useState(2);
  const [localCount, setLocalCount] = useState(4);
  const [studentTemp, setStudentTemp] = useState(0.1);
  const [teacherTemp, setTeacherTemp] = useState(0.04);
  const [centerOnly, setCenterOnly] = useState(false);
  const [selectedCropId, setSelectedCropId] = useState("G1");
  const [stepIndex, setStepIndex] = useState(0);
  const [image, setImage] = useState<LoadedImage | null>(null);
  const [imageMessage, setImageMessage] = useState("");

  const attentionRef = useRef<HTMLCanvasElement | null>(null);

  const sample = SAMPLES[sampleIndex];
  const source = sample.url;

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
        setImage({ data, displayUrl: source, label: sample.label, source: "sample" });
        setImageMessage("");
      } catch {
        applyFallback("无法读取图片像素（可能受跨域限制），已切换到程序生成的示意图像。");
      }
    };
    img.onerror = () => {
      if (!alive) return;
      applyFallback("示例图加载失败，已切换到程序生成的示意图像；裁剪特征与损失仍由本地像素真实计算。");
    };
    img.src = source;

    return () => {
      alive = false;
    };
  }, [source, sample.label]);

  const crops = useMemo(() => buildCrops(globalCount, localCount), [globalCount, localCount]);
  const visibleCrops = useMemo(() => (centerOnly ? crops.filter((crop) => crop.id === "G1") : crops), [crops, centerOnly]);

  const cropFeatures = useMemo<CropFeature[]>(() => {
    if (!image) return [];
    const pixels = image.data.data;
    return visibleCrops.map((crop) => extractCropFeature(pixels, crop));
  }, [image, visibleCrops]);

  const selectedFeature = cropFeatures.find((item) => item.crop.id === selectedCropId) ?? cropFeatures[0] ?? null;

  const training = useMemo<TrainResult | null>(() => {
    if (!cropFeatures.length) return null;
    const studentVectors = cropFeatures.map((item) => item.vector);
    const teacherVectors = cropFeatures.filter((item) => item.crop.type === "global").map((item) => item.vector);
    return trainDino(studentVectors, teacherVectors, studentTemp, teacherTemp);
  }, [cropFeatures, studentTemp, teacherTemp]);

  // 以选中裁剪的平均颜色为 query，用全图 patch 颜色相似度构造示意注意力。
  const heat = useMemo<number[] | null>(() => {
    if (!image || !selectedFeature) return null;
    const pixels = image.data.data;
    const cell = IMG_SIZE / HEAT_GRID;
    const query = selectedFeature.rgb.map((value) => value / 255);
    const queryX = selectedFeature.crop.x + selectedFeature.crop.w / 2;
    const queryY = selectedFeature.crop.y + selectedFeature.crop.h / 2;
    const sigma = Math.max(0.16, Math.max(selectedFeature.crop.w, selectedFeature.crop.h) * 0.62);
    const raw: number[] = [];

    for (let gy = 0; gy < HEAT_GRID; gy += 1) {
      for (let gx = 0; gx < HEAT_GRID; gx += 1) {
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let count = 0;
        const startX = Math.floor(gx * cell);
        const startY = Math.floor(gy * cell);
        for (let dy = 1; dy < cell; dy += 4) {
          for (let dx = 1; dx < cell; dx += 4) {
            const x = Math.min(IMG_SIZE - 1, startX + dx);
            const y = Math.min(IMG_SIZE - 1, startY + dy);
            const offset = (y * IMG_SIZE + x) * 4;
            sumR += pixels[offset] / 255;
            sumG += pixels[offset + 1] / 255;
            sumB += pixels[offset + 2] / 255;
            count += 1;
          }
        }
        const n = Math.max(count, 1);
        const dr = sumR / n - query[0];
        const dg = sumG / n - query[1];
        const db = sumB / n - query[2];
        const colorSim = Math.exp(-(dr * dr + dg * dg + db * db) / (2 * 0.28 * 0.28));
        const cx = (gx + 0.5) / HEAT_GRID;
        const cy = (gy + 0.5) / HEAT_GRID;
        const spatial = Math.exp(-(((cx - queryX) ** 2 + (cy - queryY) ** 2) / (2 * sigma * sigma)));
        raw.push(0.62 * colorSim + 0.38 * spatial);
      }
    }

    const max = Math.max(...raw, 1e-9);
    return raw.map((value) => value / max);
  }, [image, selectedFeature]);

  useEffect(() => {
    const canvas = attentionRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
    if (!heat) return;
    const cell = IMG_SIZE / HEAT_GRID;
    heat.forEach((weight, index) => {
      const row = Math.floor(index / HEAT_GRID);
      const col = index % HEAT_GRID;
      ctx.fillStyle = heatColor(weight);
      ctx.fillRect(col * cell, row * cell, Math.ceil(cell), Math.ceil(cell));
    });
  }, [heat]);

  useEffect(() => {
    if (!cropFeatures.some((item) => item.crop.id === selectedCropId)) {
      setSelectedCropId(cropFeatures[0]?.crop.id ?? "G1");
    }
  }, [cropFeatures, selectedCropId]);

  const handleStepChange = useCallback((_step: StepPlayerStep, index: number) => {
    setStepIndex(index);
  }, []);

  const chartOption = useMemo<EChartsOption>(() => {
    const history = training?.history ?? [];
    return {
      grid: { left: 42, right: 14, top: 24, bottom: 30 },
      tooltip: { trigger: "axis" },
      xAxis: {
        type: "category",
        data: history.map((_, index) => index + 1),
        name: "step",
        nameLocation: "middle",
        nameGap: 20,
      },
      yAxis: { type: "value", name: "loss", min: 0 },
      series: [
        {
          name: "自蒸馏损失",
          type: "line",
          smooth: true,
          showSymbol: false,
          data: history.map((value) => Number(value.toFixed(4))),
          lineStyle: { width: 2 },
          areaStyle: { opacity: 0.12 },
        },
      ],
    };
  }, [training]);

  const currentStep = STEPS[stepIndex] ?? STEPS[0];
  const globalVisible = visibleCrops.filter((crop) => crop.type === "global").length;
  const localVisible = visibleCrops.length - globalVisible;
  const teacherMax = training ? Math.max(...training.teacher) : 0;
  const beforeMax = training ? Math.max(...training.teacherNoCenter) : 0;

  const stepRing = (index: number): string =>
    stepIndex === index ? "ring-2 ring-brand-400 ring-offset-2 ring-offset-white dark:ring-offset-slate-900" : "";

  return (
    <CaseFrame meta={meta}>
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-amber-200 bg-amber-50/80 px-4 py-3 dark:border-amber-900/50 dark:bg-amber-900/15">
        <span className="rounded-full bg-amber-100 px-2.5 py-1 text-xs font-bold text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">教学示意</span>
        <p className="text-xs leading-relaxed text-amber-800 dark:text-amber-200/80">
          Student / Teacher 由前端线性投影头模拟，损失、softmax 与注意力均由图像像素现场计算；不加载预训练 DINO 权重，也不代表真实训练结果。
        </p>
      </div>

      <StepPlayer steps={STEPS} onStepChange={handleStepChange} showImages={false} />

      <div className="grid gap-4 xl:grid-cols-[250px_minmax(0,1fr)_290px]">
        <aside className="space-y-4">
          <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-4">
              <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">01 · 输入与参数</span>
              <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">多裁剪、温度与显示</h4>
            </div>

            <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300">
              示例图像
              <select
                value={String(sampleIndex)}
                onChange={(event) => setSampleIndex(Number(event.target.value))}
                className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              >
                {SAMPLES.map((item, index) => (
                  <option key={item.id} value={index}>{item.label}</option>
                ))}
              </select>
            </label>

            <div className="mt-4">
              <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">全局裁剪数量</span>
              <div className="mt-1.5 grid grid-cols-2 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800" role="group" aria-label="全局裁剪数量">
                {[2, 4].map((count) => (
                  <button
                    key={count}
                    type="button"
                    aria-pressed={globalCount === count}
                    onClick={() => setGlobalCount(count)}
                    className={`rounded-md px-2 py-1.5 text-[11px] font-semibold transition-colors ${globalCount === count ? "bg-white text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300" : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300"}`}
                  >
                    {count} 个
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-3">
              <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">局部裁剪数量</span>
              <div className="mt-1.5 grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800" role="group" aria-label="局部裁剪数量">
                {[2, 4, 6].map((count) => (
                  <button
                    key={count}
                    type="button"
                    aria-pressed={localCount === count}
                    onClick={() => setLocalCount(count)}
                    className={`rounded-md px-1.5 py-1.5 text-[11px] font-semibold transition-colors ${localCount === count ? "bg-white text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300" : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300"}`}
                  >
                    {count} 个
                  </button>
                ))}
              </div>
            </div>

            <label className="mt-4 block text-xs font-semibold text-slate-600 dark:text-slate-300">
              Student 温度 τ_s
              <span className="ml-1 font-mono text-[11px] text-brand-600 dark:text-brand-300">{studentTemp.toFixed(2)}</span>
              <input
                type="range"
                min={2}
                max={20}
                value={Math.round(studentTemp * 100)}
                onChange={(event) => setStudentTemp(Number(event.target.value) / 100)}
                className="mt-2 w-full accent-brand-600"
                aria-label="Student 温度"
              />
            </label>

            <label className="mt-3 block text-xs font-semibold text-slate-600 dark:text-slate-300">
              Teacher 温度 τ_t
              <span className="ml-1 font-mono text-[11px] text-emerald-600 dark:text-emerald-300">{teacherTemp.toFixed(2)}</span>
              <input
                type="range"
                min={2}
                max={20}
                value={Math.round(teacherTemp * 100)}
                onChange={(event) => setTeacherTemp(Number(event.target.value) / 100)}
                className="mt-2 w-full accent-emerald-600"
                aria-label="Teacher 温度"
              />
            </label>

            <label className="mt-4 flex items-center gap-2 rounded-lg border border-slate-200 px-2.5 py-2 text-xs font-semibold text-slate-600 dark:border-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={centerOnly}
                onChange={(event) => setCenterOnly(event.target.checked)}
                className="h-3.5 w-3.5 accent-brand-600"
              />
              只看中心裁剪（G1）
            </label>

            <div className="mt-4 grid grid-cols-2 gap-2 text-center">
              <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
                <span className="block text-[10px] text-slate-400">全局 / 局部</span>
                <strong className="mt-1 block font-mono text-sm text-slate-700 dark:text-slate-200">{globalVisible} / {localVisible}</strong>
              </div>
              <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
                <span className="block text-[10px] text-slate-400">训练步数</span>
                <strong className="mt-1 block font-mono text-sm text-slate-700 dark:text-slate-200">{TRAIN_STEPS}</strong>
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
            <p className="mt-2">全局视图进入 Teacher，全部视图进入 Student；两路分布越接近，交叉熵损失越低。</p>
            <p className="mt-1.5">降低 Teacher 温度会让软目标更尖锐，中心化则防止所有视图塌缩到同一个原型。</p>
          </section>
        </aside>

        <main className="min-w-0 space-y-4">
          <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3 dark:border-slate-800">
              <div>
                <span className="text-[11px] font-semibold text-brand-600 dark:text-brand-300">交互演示</span>
                <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">{image?.label ?? "读取图像"} · 多尺度裁剪</h4>
              </div>
              <div className="flex flex-wrap gap-1.5 text-[10px]">
                <span className="rounded-md bg-emerald-50 px-2 py-1 text-emerald-700 dark:bg-emerald-900/25 dark:text-emerald-300">{globalVisible} 全局</span>
                <span className="rounded-md bg-amber-50 px-2 py-1 text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">{localVisible} 局部</span>
                <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-500 dark:bg-slate-800 dark:text-slate-300">无标签</span>
              </div>
            </div>

            <div className="p-4">
              <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,0.85fr)]">
                <div>
                  <div className="relative mx-auto aspect-square w-full max-w-[420px] overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-700">
                    {image ? (
                      <img src={image.displayUrl} alt={`${image.label}的多尺度裁剪`} className="absolute inset-0 h-full w-full object-cover" />
                    ) : (
                      <div className="flex h-full items-center justify-center text-xs text-slate-400">正在读取像素…</div>
                    )}
                    <CropOverlay crops={visibleCrops} selectedId={selectedFeature?.crop.id ?? selectedCropId} onSelect={setSelectedCropId} />
                    <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-between bg-slate-950/60 px-2 py-1 text-[10px] text-white/80 backdrop-blur-sm">
                      <span>点击裁剪框选择注意力 query</span>
                      <span>{centerOnly ? "仅中心裁剪" : "多裁剪"}</span>
                    </div>
                  </div>

                  <div className="mt-3 flex gap-2 overflow-x-auto pb-1">
                    {cropFeatures.map((item) => {
                      const active = item.crop.id === selectedFeature?.crop.id;
                      return (
                        <button
                          key={item.crop.id}
                          type="button"
                          onClick={() => setSelectedCropId(item.crop.id)}
                          className={`shrink-0 rounded-lg border px-2 py-1.5 text-left transition-colors ${active ? "border-brand-400 bg-brand-50/70 dark:border-brand-700 dark:bg-brand-900/15" : "border-slate-200 hover:border-brand-200 dark:border-slate-700"}`}
                        >
                          <span className="flex items-center gap-1">
                            <i className={`h-2 w-2 rounded-full ${item.crop.type === "global" ? "bg-emerald-400" : "bg-amber-400"}`} />
                            <strong className="font-mono text-[10px] text-slate-700 dark:text-slate-200">{item.crop.id}</strong>
                            <span className="h-3 w-3 rounded-sm border border-white/40" style={{ backgroundColor: `rgb(${item.rgb[0]}, ${item.rgb[1]}, ${item.rgb[2]})` }} />
                          </span>
                          <small className="mt-0.5 block text-[9px] text-slate-400">{item.crop.type === "global" ? "Teacher / Student" : "仅 Student"}</small>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="space-y-3">
                  <div className={`rounded-xl border border-emerald-200 bg-emerald-50/50 p-3 transition-shadow dark:border-emerald-900/50 dark:bg-emerald-900/10 ${stepRing(2)}`}>
                    <div className="flex items-center justify-between gap-2">
                      <strong className="text-xs text-emerald-700 dark:text-emerald-300">Teacher 软目标</strong>
                      <span className="font-mono text-[10px] text-slate-400">τ_t = {teacherTemp.toFixed(2)}</span>
                    </div>
                    <div className="mt-2">
                      {training ? <DistributionBars values={training.teacher} tone="teacher" /> : <p className="text-[11px] text-slate-400">等待图像…</p>}
                    </div>
                  </div>

                  <div className={`rounded-xl border border-brand-200 bg-brand-50/50 p-3 transition-shadow dark:border-brand-900/50 dark:bg-brand-900/10 ${stepRing(1)}`}>
                    <div className="flex items-center justify-between gap-2">
                      <strong className="text-xs text-brand-700 dark:text-brand-300">Student 输出</strong>
                      <span className="font-mono text-[10px] text-slate-400">τ_s = {studentTemp.toFixed(2)}</span>
                    </div>
                    <div className="mt-2">
                      {training ? <DistributionBars values={training.student} tone="student" /> : <p className="text-[11px] text-slate-400">等待图像…</p>}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </section>

          <section className={`rounded-2xl border border-slate-200 bg-white p-4 transition-shadow dark:border-slate-800 dark:bg-slate-900 ${stepRing(4)}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-[11px] font-semibold text-violet-600 dark:text-violet-300">自蒸馏损失</span>
                <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">逐步计算 {TRAIN_STEPS} 步的交叉熵</h4>
              </div>
              <div className="flex flex-wrap gap-1.5 text-[10px]">
                <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-500 dark:bg-slate-800 dark:text-slate-300">
                  {training ? training.initialLoss.toFixed(3) : "-"} → {training ? training.finalLoss.toFixed(3) : "-"}
                </span>
                <span className="rounded-md bg-amber-50 px-2 py-1 text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">非硬编码曲线</span>
              </div>
            </div>
            <div className="mt-2">
              <ThemedChart option={chartOption} height={190} />
            </div>
            <div className="mt-2 grid gap-2 sm:grid-cols-3">
              <div className="rounded-lg bg-slate-50 px-3 py-2 font-mono text-[10px] text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">L = −Σ p_t log p_s</div>
              <div className="rounded-lg bg-slate-50 px-3 py-2 font-mono text-[10px] text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">p_s = softmax(z_s / τ_s)</div>
              <div className="rounded-lg bg-slate-50 px-3 py-2 font-mono text-[10px] text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">z_s = W_s·f + b_s</div>
            </div>
          </section>

          <section className={`rounded-2xl border border-slate-200 bg-white p-4 transition-shadow dark:border-slate-800 dark:bg-slate-900 ${stepRing(3)}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-[11px] font-semibold text-emerald-600 dark:text-emerald-300">中心化 / 锐化</span>
                <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">Teacher 目标的前后对比</h4>
              </div>
              <span className="rounded-md bg-emerald-50 px-2 py-1 text-[10px] text-emerald-700 dark:bg-emerald-900/25 dark:text-emerald-300">
                峰值 {beforeMax.toFixed(2)} → {teacherMax.toFixed(2)}
              </span>
            </div>
            <div className="mt-3 grid gap-3 md:grid-cols-2">
              <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700">
                <span className="text-[10px] font-semibold text-slate-400">未中心化：softmax(z / τ_t)</span>
                <div className="mt-2">
                  {training ? <DistributionBars values={training.teacherNoCenter} tone="teacher" /> : <p className="text-[11px] text-slate-400">等待图像…</p>}
                </div>
              </div>
              <div className="rounded-xl border border-emerald-200 p-3 dark:border-emerald-900/50">
                <span className="text-[10px] font-semibold text-emerald-600 dark:text-emerald-300">中心化 + 锐化：softmax((z − c) / τ_t)</span>
                <div className="mt-2">
                  {training ? <DistributionBars values={training.teacher} tone="teacher" /> : <p className="text-[11px] text-slate-400">等待图像…</p>}
                </div>
              </div>
            </div>
            <p className="mt-3 text-[10px] leading-relaxed text-slate-400">
              中心项 c 由 Teacher 全局视图 logits 的运行均值更新；锐化由更低的 τ_t 实现。峰值越高代表软目标越接近 one-hot。
            </p>
          </section>
        </main>

        <aside className="space-y-4">
          <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between gap-2">
              <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">注意力图</h4>
              <span className="rounded-md bg-amber-50 px-2 py-1 text-[10px] text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">示意</span>
            </div>
            <div className="relative mt-2 aspect-square w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-700">
              {image ? (
                <img src={image.displayUrl} alt="注意力图底图" className="absolute inset-0 h-full w-full object-cover" />
              ) : (
                <div className="flex h-full items-center justify-center text-xs text-slate-400">等待图像…</div>
              )}
              <canvas
                ref={attentionRef}
                width={IMG_SIZE}
                height={IMG_SIZE}
                className="pointer-events-none absolute inset-0 h-full w-full"
                style={{ opacity: 0.8 }}
                aria-hidden="true"
              />
            </div>
            <p className="mt-2 rounded-lg bg-amber-50/70 px-3 py-2 text-[10px] leading-relaxed text-amber-800 dark:bg-amber-900/15 dark:text-amber-300">
              当前 query：{selectedFeature?.crop.label ?? "中心裁剪"}。热区由 patch 颜色与空间距离相似度构造，是教学示意，非预训练 DINO 注意力。
            </p>
          </section>

          <section className="rounded-2xl border border-brand-100 bg-gradient-to-br from-brand-50/80 to-violet-50/50 p-4 dark:border-brand-900/50 dark:from-brand-900/15 dark:to-slate-900">
            <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">当前步骤 {stepIndex + 1}/{STEPS.length}</span>
            <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">{currentStep.title}</h4>
            <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{currentStep.description}</p>
            <code className="mt-3 block rounded-lg bg-white/70 p-2 text-[10px] leading-relaxed text-brand-700 dark:bg-slate-950/60 dark:text-brand-300">
              {currentStep.formula}
            </code>
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">Student / Teacher</h4>
            <div className={`mt-2 rounded-xl border border-brand-200 p-2.5 dark:border-brand-900/50 ${stepRing(1)}`}>
              <strong className="block text-[11px] text-brand-700 dark:text-brand-300">Student</strong>
              <span className="mt-0.5 block text-[10px] leading-relaxed text-slate-400">接收全局 + 局部视图，梯度更新；输出较平滑（τ_s 较大）。</span>
            </div>
            <div className="my-1 text-center text-xs text-slate-300 dark:text-slate-600">↓ 交叉熵 / 自蒸馏</div>
            <div className={`rounded-xl border border-emerald-200 p-2.5 dark:border-emerald-900/50 ${stepRing(2)}`}>
              <strong className="block text-[11px] text-emerald-700 dark:text-emerald-300">Teacher</strong>
              <span className="mt-0.5 block text-[10px] leading-relaxed text-slate-400">只接收全局视图，EMA 更新；输出更尖锐（τ_t 较小）。</span>
            </div>
            <div className={`mt-2 rounded-xl border border-violet-200 p-2.5 text-center dark:border-violet-900/50 ${stepRing(5)}`}>
              <span className="font-mono text-[10px] text-violet-700 dark:text-violet-300">θ_t ← 0.99·θ_t + 0.01·θ_s</span>
            </div>
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">本次计算摘要</h4>
            <div className="mt-2 space-y-1.5 text-[11px]">
              <div className="flex justify-between gap-2"><span className="text-slate-400">可见视图</span><strong className="font-mono text-slate-700 dark:text-slate-200">{visibleCrops.length}</strong></div>
              <div className="flex justify-between gap-2"><span className="text-slate-400">Teacher 视图</span><strong className="font-mono text-slate-700 dark:text-slate-200">{globalVisible}</strong></div>
              <div className="flex justify-between gap-2"><span className="text-slate-400">Student 视图</span><strong className="font-mono text-slate-700 dark:text-slate-200">{visibleCrops.length}</strong></div>
              <div className="flex justify-between gap-2"><span className="text-slate-400">初始损失</span><strong className="font-mono text-slate-700 dark:text-slate-200">{training ? training.initialLoss.toFixed(3) : "-"}</strong></div>
              <div className="flex justify-between gap-2"><span className="text-slate-400">末步损失</span><strong className="font-mono text-emerald-600 dark:text-emerald-300">{training ? training.finalLoss.toFixed(3) : "-"}</strong></div>
            </div>
          </section>

          <section className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-4 text-[11px] leading-relaxed text-slate-500 dark:border-slate-700 dark:bg-slate-900/60 dark:text-slate-400">
            <strong className="block text-xs font-bold text-slate-700 dark:text-slate-200">说明</strong>
            <p className="mt-1.5">这里用可解释的线性投影头代替真实 ViT 主干，仅演示 DINO 的自蒸馏目标、中心化、锐化与 EMA 机制。</p>
            <p className="mt-1.5">所有概率、交叉熵与注意力数值都由前端对图像像素现场计算，不包含任何预训练 DINO 参数。</p>
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}
