import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import {
  INSTANCE_SEG,
  colorForInstance,
  loadInstanceSegModel,
  refineInstanceSegmentation,
  runInstanceSegmentation,
  type InstanceBBox,
  type InstanceDetection,
  type InstanceModelInfo,
  type InstanceObject,
  type InstanceSegOptions,
  type InstanceSegResult,
} from "../../inference/instanceSeg";
import { COCO_CLASSES, classCn } from "../../inference/yoloConfig";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import CaseFrame from "../CaseFrame";

type ViewMode = "instances" | "semantic" | "focus";
type ModelState = "loading" | "ready" | "error";
type InferState = "idle" | "running" | "refining" | "done" | "error";

interface PresetBox {
  id: number;
  className: string;
  score: number;
  bbox: InstanceBBox;
}

interface PresetSample {
  id: string;
  name: string;
  image: string;
  width: number;
  height: number;
  boxes: PresetBox[];
}

const MAX_SIDE = 1280;
const DEFAULT_OPTIONS: InstanceSegOptions = { confidence: 0.35, iou: 0.5, maskThreshold: 0.5 };
const yoloImage = (name: string) => `${import.meta.env.BASE_URL}models/yolo/${name}.jpg`;

// 与 models/yolo/samples.json 对应的教学预设；掩膜为近似椭圆，并非模型输出或人工真值。
const SAMPLES: PresetSample[] = [
  {
    id: "bangkok_traffic",
    name: "曼谷交通",
    image: yoloImage("bangkok_traffic"),
    width: 355,
    height: 355,
    boxes: [
      { id: 1, className: "car", score: 0.94, bbox: [132, 225, 212, 309] },
      { id: 2, className: "car", score: 0.77, bbox: [139, 230, 215, 306] },
      { id: 3, className: "bus", score: 0.91, bbox: [0, 226, 108, 355] },
      { id: 4, className: "truck", score: 0.86, bbox: [247, 136, 334, 230] },
      { id: 5, className: "truck", score: 0.62, bbox: [253, 142, 340, 236] },
      { id: 6, className: "car", score: 0.82, bbox: [190, 192, 265, 260] },
      { id: 7, className: "car", score: 0.71, bbox: [92, 180, 150, 238] },
      { id: 8, className: "motorcycle", score: 0.74, bbox: [103, 120, 145, 188] },
      { id: 9, className: "traffic light", score: 0.46, bbox: [315, 70, 348, 125] },
      { id: 10, className: "car", score: 0.22, bbox: [218, 152, 275, 205] },
      { id: 11, className: "bus", score: 0.64, bbox: [142, 82, 205, 145] },
    ],
  },
  {
    id: "crosswalk_people",
    name: "斑马线行人",
    image: yoloImage("crosswalk_people"),
    width: 640,
    height: 427,
    boxes: [
      { id: 1, className: "person", score: 0.93, bbox: [28, 174, 105, 417] },
      { id: 2, className: "person", score: 0.78, bbox: [34, 182, 108, 412] },
      { id: 3, className: "person", score: 0.89, bbox: [122, 148, 188, 413] },
      { id: 4, className: "person", score: 0.86, bbox: [265, 168, 343, 420] },
      { id: 5, className: "person", score: 0.42, bbox: [270, 176, 348, 415] },
      { id: 6, className: "car", score: 0.82, bbox: [520, 118, 636, 272] },
      { id: 7, className: "bus", score: 0.75, bbox: [390, 60, 566, 208] },
      { id: 8, className: "traffic light", score: 0.95, bbox: [26, 48, 71, 128] },
      { id: 9, className: "bicycle", score: 0.58, bbox: [8, 293, 112, 424] },
    ],
  },
  {
    id: "classroom_students",
    name: "课堂学生",
    image: yoloImage("classroom_students"),
    width: 1200,
    height: 800,
    boxes: [
      { id: 1, className: "person", score: 0.94, bbox: [545, 255, 610, 410] },
      { id: 2, className: "person", score: 0.91, bbox: [1020, 372, 1120, 672] },
      { id: 3, className: "person", score: 0.89, bbox: [210, 492, 365, 790] },
      { id: 4, className: "screen", score: 0.87, bbox: [0, 163, 128, 322] },
      { id: 5, className: "desk", score: 0.82, bbox: [370, 550, 705, 785] },
      { id: 6, className: "chair", score: 0.73, bbox: [960, 505, 1128, 785] },
      { id: 7, className: "bag", score: 0.44, bbox: [64, 582, 142, 790] },
    ],
  },
];

const REPLAY_STEPS: StepPlayerStep[] = [
  {
    title: "预处理 · Letterbox",
    formula: "s = min(640/W, 640/H)，输入 = 1×3×640×640",
    description: "等比缩放并居中填充灰边，不拉伸目标；记录缩放比与 padding，便于把框和掩膜逆映射回原图。",
  },
  {
    title: "输出解析",
    formula: "boxes = [1,116,8400]，prototypes = [1,32,160,160]",
    description: "每个候选包含框、80 类得分和 32 维掩膜系数；保留达到置信度阈值的候选，原型特征图由所有实例共享。",
  },
  {
    title: "NMS 抑制",
    formula: "同类 IoU(A,B) ≥ t_iou ⇒ 抑制低分框",
    description: "按类别与置信度执行非极大值抑制。实线为保留实例，红色虚线为重复候选；NMS 只处理框，不合并掩膜。",
  },
  {
    title: "Mask 组装",
    formula: "M_i = sigmoid(c_i · P)，M_i ← crop(M_i, box_i)",
    description: "每个实例用独立系数组合 32 张原型，经 sigmoid、阈值化、框裁剪和逆 letterbox 得到原图尺寸的单实例掩膜。",
  },
  {
    title: "叠加与对照",
    formula: "I_out = (1−α)·I + α·Color(M_i)",
    description: "实例视图逐 ID 着色；语义合并视图让同类共享颜色；聚焦视图只突出选中实例。透明度只影响显示，不改变推理结果。",
  },
];

function letterboxOf(width: number, height: number) {
  const size = INSTANCE_SEG.input;
  const scale = Math.min(size / width, size / height);
  const resizedWidth = Math.max(1, Math.round(width * scale));
  const resizedHeight = Math.max(1, Math.round(height * scale));
  return {
    size,
    scale,
    padX: Math.floor((size - resizedWidth) / 2),
    padY: Math.floor((size - resizedHeight) / 2),
    resizedWidth,
    resizedHeight,
  };
}

function areaOf(box: InstanceBBox): number {
  return Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
}

function iouOf(a: InstanceBBox, b: InstanceBBox): number {
  const width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const intersection = width * height;
  const union = areaOf(a) + areaOf(b) - intersection;
  return union > 0 ? intersection / union : 0;
}

function detectionOf(box: PresetBox): InstanceDetection {
  return {
    classId: COCO_CLASSES.indexOf(box.className),
    className: box.className,
    score: box.score,
    bbox: box.bbox,
  };
}

function presetInstance(
  box: PresetBox,
  index: number,
  width: number,
  height: number,
  maskThreshold: number,
): InstanceObject {
  const [x1, y1, x2, y2] = box.bbox;
  const data = new Uint8Array(width * height);
  const centerX = (x1 + x2) / 2;
  const centerY = (y1 + y2) / 2;
  const radiusX = Math.max(1, (x2 - x1) / 2);
  const radiusY = Math.max(1, (y2 - y1) / 2);
  let maskArea = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = Math.max(0, y1); y < Math.min(height, y2); y += 1) {
    for (let x = Math.max(0, x1); x < Math.min(width, x2); x += 1) {
      const nx = (x + 0.5 - centerX) / radiusX;
      const ny = (y + 0.5 - centerY) / radiusY;
      const field = 1 - nx * nx - ny * ny;
      if (field < maskThreshold) continue;
      data[y * width + x] = 1;
      maskArea += 1;
      sumX += x;
      sumY += y;
    }
  }
  const boxArea = areaOf(box.bbox);
  return {
    ...detectionOf(box),
    id: index + 1,
    color: colorForInstance(index),
    mask: { width, height, data },
    maskArea,
    boxArea,
    maskBoxRatio: boxArea > 0 ? maskArea / boxArea : 0,
    center: maskArea > 0
      ? [Math.round(sumX / maskArea), Math.round(sumY / maskArea)]
      : [Math.round(centerX), Math.round(centerY)],
    maskDecodeFailed: maskArea === 0,
  };
}

function buildPresetResult(sample: PresetSample, options: InstanceSegOptions): InstanceSegResult {
  const filtered = sample.boxes
    .filter((box) => box.score >= options.confidence)
    .sort((a, b) => b.score - a.score);
  const kept: PresetBox[] = [];
  const suppressed: InstanceDetection[] = [];
  filtered.forEach((box) => {
    let bestIou = 0;
    let blocked = false;
    kept.forEach((other) => {
      if (other.className !== box.className) return;
      const overlap = iouOf(other.bbox, box.bbox);
      bestIou = Math.max(bestIou, overlap);
      if (overlap >= options.iou) blocked = true;
    });
    if (blocked) suppressed.push({ ...detectionOf(box), bestIou });
    else kept.push(box);
    if (kept.length >= INSTANCE_SEG.maxInstances) return;
  });

  return {
    source: "preset",
    modelName: "内置预设（非模型输出）",
    backend: "preset",
    width: sample.width,
    height: sample.height,
    letterbox: letterboxOf(sample.width, sample.height),
    instances: kept.map((box, index) =>
      presetInstance(box, index, sample.width, sample.height, options.maskThreshold),
    ),
    candidates: filtered.map(detectionOf),
    suppressed,
    rawCount: sample.boxes.length,
    decodedCount: sample.boxes.length,
    filteredCount: filtered.length,
    predictionShape: [1, 116, 8400],
    prototypeShape: [1, 32, 160, 160],
    timings: { preprocess: 0, inference: 0, postprocess: 0, total: 0 },
    loadMs: 0,
  };
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("图片加载失败，请更换示例或图片文件"));
    image.src = url;
  });
}

function classLabel(name: string): string {
  const extra: Record<string, string> = { screen: "屏幕", desk: "课桌", bag: "包" };
  return extra[name] ? `${extra[name]} ${name}` : classCn(name);
}

function semanticColor(instance: InstanceObject): string {
  if (instance.classId >= 0) return colorForInstance(instance.classId);
  let hash = 0;
  for (let index = 0; index < instance.className.length; index += 1) {
    hash = (hash * 31 + instance.className.charCodeAt(index)) | 0;
  }
  return colorForInstance(Math.abs(hash));
}

function rgbOf(hex: string): [number, number, number] {
  const normalized = hex.replace("#", "");
  const value = Number.parseInt(normalized, 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

function roundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
): void {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

function drawTag(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string): void {
  ctx.save();
  ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
  const width = ctx.measureText(text).width + 10;
  const height = 18;
  const left = Math.max(2, Math.min(x, ctx.canvas.width - width - 2));
  const top = y - height < 2 ? y + 2 : y - height;
  ctx.fillStyle = color;
  roundedRect(ctx, left, top, width, height, 4);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.textBaseline = "middle";
  ctx.fillText(text, left + 5, top + height / 2 + 0.5);
  ctx.restore();
}

function drawBox(
  ctx: CanvasRenderingContext2D,
  bbox: InstanceBBox,
  color: string,
  options: { alpha?: number; width?: number; dash?: number[]; tag?: string } = {},
): void {
  const [x1, y1, x2, y2] = bbox;
  ctx.save();
  ctx.globalAlpha = options.alpha ?? 1;
  ctx.strokeStyle = color;
  ctx.lineWidth = options.width ?? 1.8;
  ctx.setLineDash(options.dash ?? []);
  ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
  if (options.tag) drawTag(ctx, options.tag, x1, y1, color);
  ctx.restore();
}

function drawMasks(
  ctx: CanvasRenderingContext2D,
  instances: InstanceObject[],
  view: ViewMode,
  opacity: number,
  selectedId: number | null,
): void {
  if (instances.length === 0) return;
  const overlay = document.createElement("canvas");
  overlay.width = ctx.canvas.width;
  overlay.height = ctx.canvas.height;
  const overlayCtx = overlay.getContext("2d");
  if (!overlayCtx) return;
  const imageData = overlayCtx.createImageData(overlay.width, overlay.height);

  instances.forEach((instance) => {
    const selected = view !== "focus" || instance.id === selectedId;
    const alpha = Math.round(255 * opacity * (view === "focus" && !selected ? 0.08 : 1));
    const [r, g, b] = rgbOf(view === "semantic" ? semanticColor(instance) : instance.color);
    const [x1, y1, x2, y2] = instance.bbox;
    for (let y = Math.max(0, y1); y < Math.min(instance.mask.height, y2); y += 1) {
      for (let x = Math.max(0, x1); x < Math.min(instance.mask.width, x2); x += 1) {
        const index = y * instance.mask.width + x;
        if (instance.mask.data[index] === 0) continue;
        const target = index * 4;
        imageData.data[target] = r;
        imageData.data[target + 1] = g;
        imageData.data[target + 2] = b;
        imageData.data[target + 3] = alpha;
      }
    }
  });
  overlayCtx.putImageData(imageData, 0, 0);
  ctx.drawImage(overlay, 0, 0);
}

export default function InstanceSegLab({ meta }: { meta: CaseMeta }) {
  const [sampleId, setSampleId] = useState<string | null>(SAMPLES[0].id);
  const [imageUrl, setImageUrl] = useState(SAMPLES[0].image);
  const [uploadUrl, setUploadUrl] = useState<string | null>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [confidence, setConfidence] = useState(DEFAULT_OPTIONS.confidence);
  const [iou, setIou] = useState(DEFAULT_OPTIONS.iou);
  const [maskThreshold, setMaskThreshold] = useState(DEFAULT_OPTIONS.maskThreshold);
  const [opacity, setOpacity] = useState(0.58);
  const [view, setView] = useState<ViewMode>("instances");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [modelResult, setModelResultState] = useState<InstanceSegResult | null>(null);
  const [modelInfo, setModelInfo] = useState<InstanceModelInfo | null>(null);
  const [modelState, setModelState] = useState<ModelState>("loading");
  const [inferState, setInferState] = useState<InferState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [replayStep, setReplayStep] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const uploadRef = useRef<string | null>(null);
  const modelRef = useRef<ModelState>("loading");
  const modelResultRef = useRef<InstanceSegResult | null>(null);
  const requestSeq = useRef(0);
  const optionsRef = useRef<InstanceSegOptions>(DEFAULT_OPTIONS);
  optionsRef.current = { confidence, iou, maskThreshold };

  const activeSample = useMemo(
    () => SAMPLES.find((sample) => sample.id === sampleId) ?? null,
    [sampleId],
  );
  const presetResult = useMemo(
    () => activeSample && !modelResult
      ? buildPresetResult(activeSample, { confidence, iou, maskThreshold })
      : null,
    [activeSample, modelResult, confidence, iou, maskThreshold],
  );
  const result = modelResult ?? presetResult;
  const busy = inferState === "running" || inferState === "refining";
  const effectiveSelectedId = selectedId ?? result?.instances[0]?.id ?? null;

  const updateModelResult = useCallback((value: InstanceSegResult | null) => {
    modelResultRef.current = value;
    setModelResultState(value);
  }, []);

  const classStats = useMemo(() => {
    const stats = new Map<string, { name: string; count: number; area: number; color: string }>();
    (result?.instances ?? []).forEach((instance) => {
      const current = stats.get(instance.className) ?? {
        name: instance.className,
        count: 0,
        area: 0,
        color: semanticColor(instance),
      };
      current.count += 1;
      current.area += instance.maskArea;
      stats.set(instance.className, current);
    });
    return [...stats.values()].sort((a, b) => b.count - a.count || b.area - a.area);
  }, [result]);

  useEffect(() => {
    let active = true;
    loadInstanceSegModel()
      .then((info) => {
        if (!active) return;
        modelRef.current = "ready";
        setModelInfo(info);
        setModelState("ready");
      })
      .catch((loadError: unknown) => {
        if (!active) return;
        modelRef.current = "error";
        setModelState("error");
        setError(`模型加载失败：${loadError instanceof Error ? loadError.message : "未知错误"}；内置样例已切换为预设回放。`);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    setImage(null);
    loadImage(imageUrl)
      .then((loaded) => {
        if (active) setImage(loaded);
      })
      .catch((loadError: unknown) => {
        if (!active) return;
        setError(loadError instanceof Error ? loadError.message : "图片加载失败");
      });
    return () => {
      active = false;
    };
  }, [imageUrl]);

  const runModel = useCallback(async (url: string) => {
    if (modelRef.current !== "ready" || !url) return;
    const sequence = ++requestSeq.current;
    updateModelResult(null);
    setSelectedId(null);
    setInferState("running");
    setError(null);
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error("图片读取失败");
      const blob = await response.blob();
      let bitmap = await createImageBitmap(blob);
      if (sequence !== requestSeq.current) {
        bitmap.close();
        return;
      }
      const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
      if (scale < 1) {
        const resized = await createImageBitmap(bitmap, {
          resizeWidth: Math.round(bitmap.width * scale),
          resizeHeight: Math.round(bitmap.height * scale),
          resizeQuality: "high",
        });
        bitmap.close();
        bitmap = resized;
      }
      const output = await runInstanceSegmentation(bitmap, optionsRef.current);
      if (sequence !== requestSeq.current) return;
      updateModelResult(output);
      setInferState("done");
    } catch (inferError: unknown) {
      if (sequence !== requestSeq.current) return;
      updateModelResult(null);
      setInferState("error");
      setError(`实例分割推理失败：${inferError instanceof Error ? inferError.message : "未知错误"}；内置样例已回退到预设回放。`);
    }
  }, [updateModelResult]);

  useEffect(() => {
    if (modelState !== "ready" || !imageUrl) return;
    void runModel(imageUrl);
  }, [modelState, imageUrl, runModel]);

  // 模型结果只重放后处理；预设结果由 useMemo 在本地同步更新，不请求 Worker。
  useEffect(() => {
    const current = modelResultRef.current;
    if (!current || current.source !== "model" || modelRef.current !== "ready") return;
    const sequence = ++requestSeq.current;
    setInferState("refining");
    refineInstanceSegmentation({ confidence, iou, maskThreshold })
      .then((output) => {
        if (sequence !== requestSeq.current) return;
        updateModelResult(output);
        setInferState("done");
      })
      .catch((refineError: unknown) => {
        if (sequence !== requestSeq.current) return;
        updateModelResult(null);
        setInferState("error");
        setError(`阈值回放失败：${refineError instanceof Error ? refineError.message : "未知错误"}；已使用预设回放。`);
      });
  }, [confidence, iou, maskThreshold, imageUrl, modelResult?.source, updateModelResult]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (!image) {
      canvas.width = 640;
      canvas.height = 360;
      const context = canvas.getContext("2d");
      if (context) {
        context.fillStyle = "#0f172a";
        context.fillRect(0, 0, canvas.width, canvas.height);
      }
      return;
    }

    if (replayStep === 0) {
      const letterbox = result?.letterbox ?? letterboxOf(image.naturalWidth, image.naturalHeight);
      canvas.width = INSTANCE_SEG.input;
      canvas.height = INSTANCE_SEG.input;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.fillStyle = "#727272";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(
        image,
        letterbox.padX,
        letterbox.padY,
        letterbox.resizedWidth,
        letterbox.resizedHeight,
      );
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.setLineDash([7, 5]);
      ctx.strokeRect(letterbox.padX, letterbox.padY, letterbox.resizedWidth, letterbox.resizedHeight);
      ctx.setLineDash([]);
      drawTag(
        ctx,
        `s=${letterbox.scale.toFixed(3)} · pad=(${letterbox.padX}, ${letterbox.padY})`,
        10,
        28,
        "#0e7490",
      );
      return;
    }

    const scale = Math.min(1, MAX_SIDE / Math.max(image.naturalWidth, image.naturalHeight));
    canvas.width = result?.width ?? Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = result?.height ?? Math.max(1, Math.round(image.naturalHeight * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    if (!result) return;

    if (replayStep === 1) {
      result.candidates.slice(0, 100).forEach((candidate) => {
        drawBox(ctx, candidate.bbox, "#38bdf8", { alpha: 0.72, width: 1.1 });
      });
      return;
    }

    if (replayStep === 2) {
      result.suppressed.forEach((candidate) => {
        drawBox(ctx, candidate.bbox, "#ef4444", {
          alpha: 0.75,
          width: 1.4,
          dash: [6, 4],
          tag: `${candidate.className} ${candidate.score.toFixed(2)}`,
        });
      });
      result.instances.forEach((instance) => {
        drawBox(ctx, instance.bbox, instance.color, {
          width: 2,
          tag: `#${instance.id} ${instance.className}`,
        });
      });
      return;
    }

    const renderView = replayStep === 3 ? "instances" : view;
    drawMasks(ctx, result.instances, renderView, opacity, effectiveSelectedId);
    if (renderView === "semantic") {
      const labeled = new Set<string>();
      result.instances.forEach((instance) => {
        if (labeled.has(instance.className)) return;
        labeled.add(instance.className);
        drawTag(ctx, classLabel(instance.className), instance.center[0], instance.center[1], semanticColor(instance));
      });
    } else {
      result.instances.forEach((instance) => {
        const selected = renderView !== "focus" || instance.id === effectiveSelectedId;
        drawBox(ctx, instance.bbox, instance.color, {
          alpha: selected ? 1 : 0.16,
          width: renderView === "focus" && selected ? 3.2 : 1.8,
          tag: replayStep === 4 && selected
            ? `#${instance.id} ${classLabel(instance.className)} ${instance.score.toFixed(2)}`
            : undefined,
        });
      });
    }
  }, [image, result, replayStep, view, opacity, effectiveSelectedId]);

  useEffect(() => () => {
    requestSeq.current += 1;
    if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
  }, []);

  const handleReplayStep = useCallback((_step: StepPlayerStep, index: number) => {
    setReplayStep(index);
  }, []);

  const selectSample = (sample: PresetSample) => {
    if (sample.id === sampleId && !uploadUrl) return;
    requestSeq.current += 1;
    if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
    uploadRef.current = null;
    setUploadUrl(null);
    setSampleId(sample.id);
    setImageUrl(sample.image);
    updateModelResult(null);
    setSelectedId(null);
    setView("instances");
    setReplayStep(0);
    setInferState("idle");
    if (modelRef.current !== "error") setError(null);
  };

  const onUpload = (file: File | null) => {
    if (!file) return;
    requestSeq.current += 1;
    if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
    const url = URL.createObjectURL(file);
    uploadRef.current = url;
    setUploadUrl(url);
    setSampleId(null);
    setImageUrl(url);
    updateModelResult(null);
    setSelectedId(null);
    setView("instances");
    setReplayStep(0);
    setInferState("idle");
    if (modelRef.current !== "error") setError(null);
  };

  const selectInstance = (id: number) => {
    setSelectedId(id);
    setView("focus");
  };

  const activeStep = REPLAY_STEPS[Math.min(replayStep, REPLAY_STEPS.length - 1)];
  const modelTime = result?.source === "model" ? result.timings : null;
  const presetReason = modelState === "error"
    ? "模型不可用"
    : inferState === "error"
      ? "本次推理不可用"
      : "模型准备或推理中";

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[240px_minmax(0,1fr)] xl:grid-cols-[240px_minmax(0,1fr)_300px]">
        <aside className="space-y-4">
          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">示例图片</h4>
              <span className="text-xs text-slate-400">3 张</span>
            </div>
            <div className="space-y-2">
              {SAMPLES.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => selectSample(sample)}
                  className={`flex w-full items-center gap-2 rounded-lg border p-2 text-left transition-colors ${
                    sample.id === sampleId && !uploadUrl
                      ? "border-brand-400 bg-brand-50 dark:border-brand-600 dark:bg-brand-900/25"
                      : "border-slate-200 hover:border-brand-300 dark:border-slate-700 dark:hover:border-brand-700"
                  }`}
                >
                  <img src={sample.image} alt={sample.name} className="h-12 w-16 rounded-md object-cover" loading="lazy" />
                  <span className="min-w-0">
                    <span className="block truncate text-xs font-semibold text-slate-700 dark:text-slate-200">{sample.name}</span>
                    <span className="mt-1 block text-[10px] text-slate-400">{sample.width} × {sample.height}</span>
                  </span>
                </button>
              ))}
            </div>
            <label className="mt-3 block cursor-pointer rounded-lg border border-dashed border-slate-300 px-3 py-2 text-center text-xs font-semibold text-slate-600 transition-colors hover:border-brand-400 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300 dark:hover:border-brand-600">
              上传图片
              <input className="sr-only" type="file" accept="image/*" onChange={(event) => onUpload(event.target.files?.[0] ?? null)} />
            </label>
            {uploadUrl && <p className="mt-2 text-[11px] text-slate-400">当前来源：本地上传</p>}
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="mb-4 text-sm font-bold text-slate-900 dark:text-white">后处理参数</h4>
            <label className="block text-xs text-slate-600 dark:text-slate-300">
              <span className="mb-2 flex justify-between">置信度阈值 <b className="tabular-nums text-brand-600 dark:text-brand-300">{confidence.toFixed(2)}</b></span>
              <input className="w-full accent-brand-500" type="range" min={0.05} max={0.95} step={0.01} value={confidence} onChange={(event) => setConfidence(Number(event.target.value))} />
            </label>
            <label className="mt-4 block text-xs text-slate-600 dark:text-slate-300">
              <span className="mb-2 flex justify-between">NMS IoU <b className="tabular-nums text-brand-600 dark:text-brand-300">{iou.toFixed(2)}</b></span>
              <input className="w-full accent-brand-500" type="range" min={0.1} max={0.9} step={0.01} value={iou} onChange={(event) => setIou(Number(event.target.value))} />
            </label>
            <label className="mt-4 block text-xs text-slate-600 dark:text-slate-300">
              <span className="mb-2 flex justify-between">Mask 阈值 <b className="tabular-nums text-brand-600 dark:text-brand-300">{maskThreshold.toFixed(2)}</b></span>
              <input className="w-full accent-brand-500" type="range" min={0.1} max={0.9} step={0.01} value={maskThreshold} onChange={(event) => setMaskThreshold(Number(event.target.value))} />
            </label>
            <label className="mt-4 block text-xs text-slate-600 dark:text-slate-300">
              <span className="mb-2 flex justify-between">叠加透明度 <b className="tabular-nums text-brand-600 dark:text-brand-300">{Math.round(opacity * 100)}%</b></span>
              <input className="w-full accent-brand-500" type="range" min={0} max={1} step={0.01} value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} />
            </label>
            <p className="mt-3 text-[11px] leading-relaxed text-slate-400">模型结果调整前三项时仅重放 NMS 与掩膜后处理，不重复前向。</p>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">模型状态</h4>
              <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                modelState === "ready"
                  ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                  : modelState === "error"
                    ? "bg-rose-100 text-rose-700 dark:bg-rose-900/40 dark:text-rose-300"
                    : "bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300"
              }`}>
                {modelState === "ready" ? "已就绪" : modelState === "error" ? "不可用" : "加载中"}
              </span>
            </div>
            <dl className="space-y-2 text-[11px]">
              {[
                ["网络", "YOLO11n-seg"],
                ["后端", modelInfo?.backend.toUpperCase() ?? "WASM"],
                ["输入", "1 × 3 × 640 × 640"],
                ["加载", modelInfo ? `${modelInfo.loadMs} ms` : "—"],
                ["前向", modelTime ? `${modelTime.inference} ms` : "—"],
                ["后处理", modelTime ? `${modelTime.postprocess} ms` : "—"],
              ].map(([label, value]) => (
                <div key={label} className="flex justify-between gap-2">
                  <dt className="text-slate-400">{label}</dt>
                  <dd className="text-right font-medium text-slate-700 dark:text-slate-200">{value}</dd>
                </div>
              ))}
            </dl>
          </section>
        </aside>

        <main className="min-w-0 space-y-4">
          <section className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 p-4 dark:border-slate-800">
              <div>
                <p className="text-[10px] font-bold uppercase tracking-widest text-brand-500">YOLO11n-seg · COCO 80</p>
                <h4 className="mt-1 text-base font-bold text-slate-900 dark:text-white">实例分割实验室</h4>
              </div>
              <div className="flex flex-wrap gap-2">
                <span className={`rounded-md px-2 py-1 text-[10px] font-bold ${
                  result?.source === "model"
                    ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                    : "bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300"
                }`}>
                  {result?.source === "model" ? "ONNX 实时推理" : "预设回放"}
                </span>
                <span className="rounded-md bg-slate-100 px-2 py-1 text-[10px] font-semibold text-slate-500 dark:bg-slate-800 dark:text-slate-300">{result?.instances.length ?? 0} 个实例</span>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-px bg-slate-100 dark:bg-slate-800 sm:grid-cols-5">
              {[
                ["原始候选", result?.rawCount ?? 0],
                ["解码候选", result?.decodedCount ?? 0],
                ["过阈值", result?.filteredCount ?? 0],
                ["NMS 保留", result?.instances.length ?? 0],
                ["NMS 抑制", result?.suppressed.length ?? 0],
              ].map(([label, value]) => (
                <div key={label} className="bg-slate-50 px-2 py-3 text-center dark:bg-slate-900">
                  <p className="text-[10px] text-slate-400">{label}</p>
                  <p className="mt-1 text-lg font-bold tabular-nums text-slate-800 dark:text-slate-100">{value}</p>
                </div>
              ))}
            </div>

            <div className="p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex rounded-lg bg-slate-100 p-1 dark:bg-slate-800">
                  {([
                    ["instances", "实例分割"],
                    ["semantic", "语义合并"],
                    ["focus", "单实例聚焦"],
                  ] as [ViewMode, string][]).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setView(key)}
                      className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                        view === key
                          ? "bg-white text-brand-600 shadow-sm dark:bg-slate-700 dark:text-brand-300"
                          : "text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  disabled={modelState !== "ready" || busy || !image}
                  onClick={() => void runModel(imageUrl)}
                  className="rounded-lg bg-gradient-to-r from-brand-500 to-violet-500 px-3 py-1.5 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {inferState === "running" ? "推理中…" : inferState === "refining" ? "更新掩码…" : "重新推理"}
                </button>
              </div>

              <div className="relative overflow-hidden rounded-xl bg-slate-950 p-2">
                <canvas ref={canvasRef} className="mx-auto block h-auto max-h-[620px] w-full object-contain" role="img" aria-label={`${activeStep.title ?? "实例分割"}可视化`} />
                {!image && <p className="absolute inset-0 flex items-center justify-center text-sm text-slate-400">正在载入图片…</p>}
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                <span>
                  {view === "instances" && "每个实例独立颜色、ID、类别与置信度"}
                  {view === "semantic" && "同类实例合并为同色，不显示实例框与 ID"}
                  {view === "focus" && `聚焦 #${effectiveSelectedId ?? "—"}，其他实例淡化`}
                  {replayStep < 3 && " · 切换至 Mask/叠加步骤查看"}
                </span>
                <span>{result ? `${result.width} × ${result.height}` : "等待可用结果"}</span>
              </div>

              {result?.source === "preset" && (
                <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800 dark:border-amber-800/60 dark:bg-amber-900/20 dark:text-amber-200">
                  <b>预设回放：</b>{presetReason}，当前使用内置检测框与近似椭圆掩膜，不是本张图片的实时模型输出，也不作为分割真值。
                </div>
              )}
              {!result && modelState === "error" && (
                <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:border-amber-800/60 dark:bg-amber-900/20 dark:text-amber-200">
                  上传图片没有对应的内置预设；可换用左侧示例查看预设回放，不会伪造上传图的分割结果。
                </div>
              )}
              {error && <p role="alert" className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs leading-relaxed text-rose-700 dark:bg-rose-900/20 dark:text-rose-300">{error}</p>}
            </div>
          </section>

          <StepPlayer key={imageUrl} steps={REPLAY_STEPS} showImages={false} interval={1600} onStepChange={handleReplayStep} />

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">实例列表</h4>
                <p className="mt-1 text-[11px] text-slate-400">点击行进入单实例聚焦；面积为阈值化掩膜像素数。</p>
              </div>
              <span className="text-xs text-slate-400">共 {result?.instances.length ?? 0} 个</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[610px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-400 dark:border-slate-700">
                    <th className="px-2 py-2">ID</th>
                    <th className="px-2 py-2">类别</th>
                    <th className="px-2 py-2">置信度</th>
                    <th className="px-2 py-2">面积 / px²</th>
                    <th className="px-2 py-2">框 [x₁, y₁, x₂, y₂]</th>
                  </tr>
                </thead>
                <tbody>
                  {(result?.instances ?? []).map((instance) => (
                    <tr
                      key={instance.id}
                      onClick={() => selectInstance(instance.id)}
                      className={`cursor-pointer border-b border-slate-100 transition-colors last:border-0 dark:border-slate-800 ${
                        view === "focus" && instance.id === effectiveSelectedId
                          ? "bg-brand-50 dark:bg-brand-900/20"
                          : "hover:bg-slate-50 dark:hover:bg-slate-800/50"
                      }`}
                    >
                      <td className="px-2 py-2.5">
                        <button type="button" className="flex items-center gap-2 font-bold text-slate-700 dark:text-slate-200" onClick={() => selectInstance(instance.id)}>
                          <i className="h-2.5 w-2.5 rounded-full" style={{ background: instance.color }} />#{instance.id}
                        </button>
                      </td>
                      <td className="px-2 py-2.5 text-slate-600 dark:text-slate-300">{classLabel(instance.className)}{instance.maskDecodeFailed && <span className="ml-1 text-rose-500">（空掩码）</span>}</td>
                      <td className="px-2 py-2.5 font-mono tabular-nums text-slate-700 dark:text-slate-200">{instance.score.toFixed(3)}</td>
                      <td className="px-2 py-2.5 tabular-nums text-slate-500 dark:text-slate-400">{instance.maskArea.toLocaleString("zh-CN")}</td>
                      <td className="px-2 py-2.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">[{instance.bbox.map((value) => Math.round(value)).join(", ")}]</td>
                    </tr>
                  ))}
                  {(result?.instances.length ?? 0) === 0 && (
                    <tr><td colSpan={5} className="px-3 py-8 text-center text-slate-400">当前没有可展示实例；可降低置信度阈值，或等待模型就绪。</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </main>

        <aside className="space-y-4 lg:col-span-2 xl:col-span-1">
          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-4 flex items-center justify-between">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">类别统计</h4>
              <span className="text-xs text-slate-400">{classStats.length} 类</span>
            </div>
            <div className="space-y-3">
              {classStats.map((stat) => (
                <div key={stat.name}>
                  <div className="mb-1 flex items-center justify-between gap-2 text-xs">
                    <span className="flex min-w-0 items-center gap-2 text-slate-600 dark:text-slate-300">
                      <i className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: stat.color }} />
                      <span className="truncate">{classLabel(stat.name)}</span>
                    </span>
                    <b className="tabular-nums text-slate-700 dark:text-slate-200">{stat.count}</b>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div className="h-full rounded-full" style={{ width: `${(stat.count / Math.max(1, classStats[0]?.count ?? 1)) * 100}%`, background: stat.color }} />
                  </div>
                </div>
              ))}
              {classStats.length === 0 && <p className="py-4 text-center text-xs text-slate-400">暂无类别统计</p>}
            </div>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">输出与张量</h4>
            <dl className="mt-3 space-y-2 text-[11px]">
              {[
                ["检测输出", result ? `[${result.predictionShape.join(", ")}]` : "[1, 116, 8400]"],
                ["原型输出", result ? `[${result.prototypeShape.join(", ")}]` : "[1, 32, 160, 160]"],
                ["缩放比例", result ? result.letterbox.scale.toFixed(3) : "—"],
                ["填充 X / Y", result ? `${result.letterbox.padX} / ${result.letterbox.padY}` : "—"],
                ["总耗时", modelTime ? `${modelTime.total} ms` : "预设不计时"],
              ].map(([label, value]) => (
                <div key={label} className="flex items-start justify-between gap-3">
                  <dt className="shrink-0 text-slate-400">{label}</dt>
                  <dd className="break-all text-right font-mono text-slate-600 dark:text-slate-300">{value}</dd>
                </div>
              ))}
            </dl>
          </section>

          <section className="rounded-xl border border-brand-100 bg-gradient-to-br from-brand-50 to-violet-50 p-4 dark:border-brand-900/50 dark:from-brand-900/20 dark:to-violet-900/10">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">语义 vs 实例</h4>
            <ul className="mt-3 space-y-3 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              <li><b className="block text-brand-700 dark:text-brand-300">语义分割</b>只回答“这个像素属于哪一类”，同一类别的多个人或车共享标签。</li>
              <li><b className="block text-violet-700 dark:text-violet-300">实例分割</b>还回答“属于哪一个对象”，因此每个目标拥有独立 ID、框和掩膜。</li>
            </ul>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">统计口径</h4>
            <p className="mt-2 text-xs leading-relaxed text-slate-500 dark:text-slate-400">当前没有像素级真值标注，仅统计实例数、类别数、置信度、框和掩膜面积，不计算或展示 AP、mAP 等精度指标。预设回放同样不能用于评价模型精度。</p>
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}
