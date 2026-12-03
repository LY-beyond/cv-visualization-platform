/// <reference lib="webworker" />

/**
 * YOLO11n-seg Worker：letterbox → ONNX 双输出解码 → NMS → prototype mask。
 * 候选框与原型缓存在 Worker，阈值变化无需再次执行网络前向。
 */
import * as ort from "onnxruntime-web/wasm";

import {
  INSTANCE_SEG,
  colorForInstance,
  type InstanceBBox,
  type InstanceDetection,
  type InstanceModelInfo,
  type InstanceObject,
  type InstanceSegOptions,
  type InstanceSegResult,
  type LetterboxInfo,
} from "./instanceSeg";

type Request =
  | {
      id: number;
      type: "load";
      wasmDir: string;
      modelUrl: string;
      labelsUrl: string;
      configUrl: string;
    }
  | { id: number; type: "infer"; bitmap: ImageBitmap; options: InstanceSegOptions }
  | { id: number; type: "postprocess"; options: InstanceSegOptions };

interface ModelConfig {
  confidenceThreshold?: number;
  iouThreshold?: number;
  maskThreshold?: number;
}

interface Candidate {
  classId: number;
  className: string;
  score: number;
  bbox: InstanceBBox;
  coeffs: Float32Array;
}

interface InferenceFrame {
  width: number;
  height: number;
  letterbox: LetterboxInfo;
  candidates: Candidate[];
  rawCount: number;
  predictionShape: number[];
  prototypeShape: number[];
  prototype: { data: Float32Array; dims: number[] };
  timings: { preprocess: number; inference: number };
}

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<Request>) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

let session: ort.InferenceSession | null = null;
let labels: string[] = [];
let config: ModelConfig = {};
let loadInfo: InstanceModelInfo | null = null;
let loading: Promise<InstanceModelInfo> | null = null;
let ortReady: Promise<void> | null = null;
let lastFrame: InferenceFrame | null = null;
let inferring = false;
let canvas: OffscreenCanvas | null = null;
let tensorBuffer: Float32Array | null = null;

function configureOrt(wasmDir: string): Promise<void> {
  if (ortReady) return ortReady;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  ortReady = fetch(`${wasmDir}ort-wasm-simd-threaded.wasm`).then(async (response) => {
    if (!response.ok) throw new Error("WASM 运行时缺失：models/ort/ort-wasm-simd-threaded.wasm");
    ort.env.wasm.wasmBinary = new Uint8Array(await response.arrayBuffer());
  });
  return ortReady;
}

async function fetchJson<T>(url: string, label: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${label}加载失败，请确认本地模型资产`);
  return (await response.json()) as T;
}

async function load(request: Extract<Request, { type: "load" }>): Promise<InstanceModelInfo> {
  if (loadInfo) return loadInfo;
  if (loading) return loading;
  const promise = (async (): Promise<InstanceModelInfo> => {
    const started = performance.now();
    await configureOrt(request.wasmDir);
    const [labelData, configData, response] = await Promise.all([
      fetchJson<string[]>(request.labelsUrl, "COCO 标签"),
      fetchJson<ModelConfig>(request.configUrl, "模型配置"),
      fetch(request.modelUrl),
    ]);
    if (!response.ok) throw new Error("YOLO11n-seg 模型文件加载失败");
    labels = labelData;
    config = configData;
    const bytes = await response.arrayBuffer();
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const info: InstanceModelInfo = {
      backend: "wasm",
      loadMs: Math.round(performance.now() - started),
      file: "yolo11n-seg.onnx",
      modelName: "YOLO11n-seg",
      inputSize: INSTANCE_SEG.input,
      classCount: labels.length,
      inputNames: [...session.inputNames],
      outputNames: [...session.outputNames],
    };
    loadInfo = info;
    return info;
  })();
  loading = promise;
  return promise;
}

function preprocess(bitmap: ImageBitmap): { tensor: Float32Array; letterbox: LetterboxInfo } {
  const size = INSTANCE_SEG.input;
  const scale = Math.min(size / bitmap.width, size / bitmap.height);
  const resizedWidth = Math.max(1, Math.round(bitmap.width * scale));
  const resizedHeight = Math.max(1, Math.round(bitmap.height * scale));
  const padX = Math.floor((size - resizedWidth) / 2);
  const padY = Math.floor((size - resizedHeight) / 2);
  // 复用画布与张量缓冲：调阈值重放与连续推理都不再重复分配
  canvas ??= new OffscreenCanvas(size, size);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("无法创建实例分割预处理画布");
  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(bitmap, padX, padY, resizedWidth, resizedHeight);

  const rgba = ctx.getImageData(0, 0, size, size).data;
  const pixels = size * size;
  if (!tensorBuffer || tensorBuffer.length !== pixels * 3) tensorBuffer = new Float32Array(pixels * 3);
  const tensor = tensorBuffer;
  for (let index = 0; index < pixels; index += 1) {
    const src = index * 4;
    tensor[index] = rgba[src] / 255;
    tensor[pixels + index] = rgba[src + 1] / 255;
    tensor[pixels * 2 + index] = rgba[src + 2] / 255;
  }
  return {
    tensor,
    letterbox: { size, scale, padX, padY, resizedWidth, resizedHeight },
  };
}

function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-value));
}

function scoreValue(value: number): number {
  return value < 0 || value > 1 ? sigmoid(value) : value;
}

function boxArea(box: InstanceBBox): number {
  return Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
}

function boxIou(a: InstanceBBox, b: InstanceBBox): number {
  const width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const intersection = width * height;
  const union = boxArea(a) + boxArea(b) - intersection;
  return union > 0 ? intersection / union : 0;
}

function modelBox(cx: number, cy: number, width: number, height: number): InstanceBBox {
  const normalized = [cx, cy, width, height].every(
    (value) => Number.isFinite(value) && Math.abs(value) <= 2,
  );
  const scale = normalized ? INSTANCE_SEG.input : 1;
  const x1 = Math.max(0, Math.min(INSTANCE_SEG.input, (cx - width / 2) * scale));
  const y1 = Math.max(0, Math.min(INSTANCE_SEG.input, (cy - height / 2) * scale));
  const x2 = Math.max(0, Math.min(INSTANCE_SEG.input, (cx + width / 2) * scale));
  const y2 = Math.max(0, Math.min(INSTANCE_SEG.input, (cy + height / 2) * scale));
  return [x1, y1, x2, y2];
}

/** 判定两个输出：[1,116,8400] 预测头与 [1,32,160,160] 原型；兼容通道后置布局。 */
function identifyOutputs(outputs: ort.InferenceSession.OnnxValueMapType) {
  const entries = Object.entries(outputs);
  const prototypes = entries
    .filter(([, tensor]) => {
      const dims = tensor.dims;
      return dims.length === 4 && (dims[1] <= 64 || dims[3] <= 64);
    })
    .sort((left, right) => {
      const volume = (dims: readonly number[]) => dims.slice(1).reduce((total, value) => total * value, 1);
      return volume(right[1].dims) - volume(left[1].dims);
    });
  const predictions = entries
    .filter(([name, tensor]) => name !== prototypes[0]?.[0] && tensor.dims.length === 3)
    .sort((left, right) => Math.max(...right[1].dims) - Math.max(...left[1].dims));
  const prediction = predictions[0];
  const prototype = prototypes[0];
  if (!prediction || !prototype) {
    throw new Error(`YOLO11n-seg 输出格式不匹配：${entries.map(([, item]) => `[${item.dims.join(",")}]`).join(" / ")}`);
  }
  return { prediction: prediction[1], prototype: prototype[1] };
}

function decodePrediction(tensor: ort.Tensor): { candidates: Candidate[]; anchors: number } {
  const dims = tensor.dims.map(Number);
  const data = tensor.data as Float32Array;
  if (dims.length !== 3 || dims[0] !== 1) throw new Error("检测头输出应为 [1,116,8400] 或等价布局");
  const rowMajor = dims[1] > dims[2];
  const anchors = rowMajor ? dims[1] : dims[2];
  const channels = rowMajor ? dims[2] : dims[1];
  const classCount = labels.length || INSTANCE_SEG.numClasses;
  const coeffCount = channels - 4 - classCount;
  if (coeffCount <= 0) throw new Error("检测头输出缺少 32 维 mask 系数");
  const read = (anchor: number, channel: number) =>
    rowMajor ? data[anchor * channels + channel] : data[channel * anchors + anchor];

  const candidates: Candidate[] = [];
  for (let anchor = 0; anchor < anchors; anchor += 1) {
    let classId = 0;
    let score = -Infinity;
    for (let label = 0; label < classCount; label += 1) {
      const value = scoreValue(read(anchor, 4 + label));
      if (value > score) {
        score = value;
        classId = label;
      }
    }
    if (score < INSTANCE_SEG.confFloor) continue;
    const bbox = modelBox(read(anchor, 0), read(anchor, 1), read(anchor, 2), read(anchor, 3));
    if (boxArea(bbox) <= 4) continue;
    const coeffs = new Float32Array(coeffCount);
    for (let index = 0; index < coeffCount; index += 1) {
      coeffs[index] = read(anchor, 4 + classCount + index);
    }
    candidates.push({
      classId,
      className: labels[classId] ?? `class_${classId}`,
      score,
      bbox,
      coeffs,
    });
  }
  candidates.sort((a, b) => b.score - a.score);
  return { candidates: candidates.slice(0, INSTANCE_SEG.maxCandidates), anchors };
}

function originalBox(box: InstanceBBox, frame: InferenceFrame): InstanceBBox {
  const { padX, padY, scale } = frame.letterbox;
  return [
    Math.max(0, Math.min(frame.width, Math.round((box[0] - padX) / scale))),
    Math.max(0, Math.min(frame.height, Math.round((box[1] - padY) / scale))),
    Math.max(0, Math.min(frame.width, Math.round((box[2] - padX) / scale))),
    Math.max(0, Math.min(frame.height, Math.round((box[3] - padY) / scale))),
  ];
}

function detectionOf(candidate: Candidate, frame: InferenceFrame, bestIou?: number): InstanceDetection {
  return {
    classId: candidate.classId,
    className: candidate.className,
    score: candidate.score,
    bbox: originalBox(candidate.bbox, frame),
    ...(bestIou === undefined ? {} : { bestIou }),
  };
}

function prototypeMeta(dims: number[]) {
  const nchw = dims[1] <= 64;
  return nchw
    ? { nchw, coefficients: dims[1], height: dims[2], width: dims[3] }
    : { nchw, coefficients: dims[3], height: dims[1], width: dims[2] };
}

function bilinearSample(values: Float32Array, width: number, height: number, x: number, y: number): number {
  const px = Math.max(0, Math.min(width - 1, x));
  const py = Math.max(0, Math.min(height - 1, y));
  const x0 = Math.floor(px);
  const y0 = Math.floor(py);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const dx = px - x0;
  const dy = py - y0;
  const top = values[y0 * width + x0] * (1 - dx) + values[y0 * width + x1] * dx;
  const bottom = values[y1 * width + x0] * (1 - dx) + values[y1 * width + x1] * dx;
  return top * (1 - dy) + bottom * dy;
}

/** 每个实例使用独立系数组合共享原型，再裁剪到 bbox 并双线性映射回原图。 */
function makeInstance(
  candidate: Candidate,
  index: number,
  frame: InferenceFrame,
  maskThreshold: number,
): InstanceObject {
  const bbox = originalBox(candidate.bbox, frame);
  const proto = prototypeMeta(frame.prototype.dims);
  const low = new Float32Array(proto.width * proto.height);
  const coefficientCount = Math.min(candidate.coeffs.length, proto.coefficients);
  for (let y = 0; y < proto.height; y += 1) {
    for (let x = 0; x < proto.width; x += 1) {
      let sum = 0;
      for (let k = 0; k < coefficientCount; k += 1) {
        const protoIndex = proto.nchw
          ? (k * proto.height + y) * proto.width + x
          : (y * proto.width + x) * proto.coefficients + k;
        sum += candidate.coeffs[k] * frame.prototype.data[protoIndex];
      }
      low[y * proto.width + x] = sigmoid(sum);
    }
  }

  const mask = new Uint8Array(frame.width * frame.height);
  const [x1, y1, x2, y2] = bbox;
  let maskArea = 0;
  let xSum = 0;
  let ySum = 0;
  for (let y = Math.max(0, y1); y < Math.min(frame.height, y2); y += 1) {
    for (let x = Math.max(0, x1); x < Math.min(frame.width, x2); x += 1) {
      const letterboxX = (x + 0.5) * frame.letterbox.scale + frame.letterbox.padX;
      const letterboxY = (y + 0.5) * frame.letterbox.scale + frame.letterbox.padY;
      const px = (letterboxX / INSTANCE_SEG.input) * proto.width - 0.5;
      const py = (letterboxY / INSTANCE_SEG.input) * proto.height - 0.5;
      if (bilinearSample(low, proto.width, proto.height, px, py) < maskThreshold) continue;
      mask[y * frame.width + x] = 1;
      maskArea += 1;
      xSum += x;
      ySum += y;
    }
  }
  const area = boxArea(bbox);
  return {
    id: index + 1,
    classId: candidate.classId,
    className: candidate.className,
    score: candidate.score,
    bbox,
    color: colorForInstance(index),
    mask: { width: frame.width, height: frame.height, data: mask },
    maskArea,
    boxArea: area,
    maskBoxRatio: area > 0 ? maskArea / area : 0,
    center: maskArea > 0
      ? [Math.round(xSum / maskArea), Math.round(ySum / maskArea)]
      : [Math.round((x1 + x2) / 2), Math.round((y1 + y2) / 2)],
    maskDecodeFailed: maskArea === 0,
  };
}

function optionsWithDefaults(options: InstanceSegOptions): InstanceSegOptions {
  return {
    confidence: options.confidence ?? config.confidenceThreshold ?? 0.35,
    iou: options.iou ?? config.iouThreshold ?? 0.5,
    maskThreshold: options.maskThreshold ?? config.maskThreshold ?? 0.5,
  };
}

function postprocess(frame: InferenceFrame, requested: InstanceSegOptions): InstanceSegResult {
  const started = performance.now();
  const options = optionsWithDefaults(requested);
  const filtered = frame.candidates.filter((item) => item.score >= options.confidence);
  const kept: Candidate[] = [];
  const suppressed: { candidate: Candidate; bestIou: number }[] = [];
  for (const candidate of filtered) {
    let bestIou = 0;
    let blocked = false;
    for (const other of kept) {
      if (other.classId !== candidate.classId) continue;
      const overlap = boxIou(other.bbox, candidate.bbox);
      bestIou = Math.max(bestIou, overlap);
      if (overlap >= options.iou) blocked = true;
    }
    if (blocked) suppressed.push({ candidate, bestIou });
    else kept.push(candidate);
    if (kept.length >= INSTANCE_SEG.maxInstances) break;
  }

  const instances = kept.map((candidate, index) =>
    makeInstance(candidate, index, frame, options.maskThreshold),
  );
  const postprocessMs = performance.now() - started;
  return {
    source: "model",
    modelName: "YOLO11n-seg",
    backend: "wasm",
    width: frame.width,
    height: frame.height,
    letterbox: frame.letterbox,
    instances,
    candidates: filtered.map((candidate) => detectionOf(candidate, frame)),
    suppressed: suppressed.map((item) => detectionOf(item.candidate, frame, item.bestIou)),
    rawCount: frame.rawCount,
    decodedCount: frame.candidates.length,
    filteredCount: filtered.length,
    predictionShape: frame.predictionShape,
    prototypeShape: frame.prototypeShape,
    timings: {
      preprocess: Math.round(frame.timings.preprocess),
      inference: Math.round(frame.timings.inference),
      postprocess: Math.round(postprocessMs),
      total: Math.round(frame.timings.preprocess + frame.timings.inference + postprocessMs),
    },
    loadMs: loadInfo?.loadMs ?? 0,
  };
}

async function infer(request: Extract<Request, { type: "infer" }>): Promise<InstanceSegResult> {
  if (!session) throw new Error("YOLO11n-seg 模型尚未就绪");
  const preprocessStarted = performance.now();
  const pre = preprocess(request.bitmap);
  const preprocessMs = performance.now() - preprocessStarted;
  const input = new ort.Tensor("float32", pre.tensor, [1, 3, INSTANCE_SEG.input, INSTANCE_SEG.input]);
  const inferenceStarted = performance.now();
  const outputs = await session.run({ [session.inputNames[0]]: input });
  const inferenceMs = performance.now() - inferenceStarted;
  const identified = identifyOutputs(outputs);
  const decoded = decodePrediction(identified.prediction);
  const prototypeData = identified.prototype.data as Float32Array;
  lastFrame = {
    width: request.bitmap.width,
    height: request.bitmap.height,
    letterbox: pre.letterbox,
    candidates: decoded.candidates,
    rawCount: decoded.anchors,
    predictionShape: identified.prediction.dims.map(Number),
    prototypeShape: identified.prototype.dims.map(Number),
    prototype: { data: prototypeData, dims: identified.prototype.dims.map(Number) },
    timings: { preprocess: preprocessMs, inference: inferenceMs },
  };
  return postprocess(lastFrame, request.options);
}

scope.onmessage = async (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    if (request.type === "load") {
      scope.postMessage({ id: request.id, ok: true, result: await load(request) });
      return;
    }
    if (inferring) {
      if (request.type === "infer") request.bitmap.close();
      scope.postMessage({ id: request.id, ok: false, code: "BUSY", error: "实例分割推理仍在进行中，本请求已丢弃" });
      return;
    }
    if (request.type === "infer") {
      inferring = true;
      try {
        const result = await infer(request);
        request.bitmap.close();
        const transfer = result.instances.map((item) => item.mask.data.buffer);
        scope.postMessage({ id: request.id, ok: true, result }, transfer);
      } finally {
        inferring = false;
      }
      return;
    }
    const result = postprocess(lastFrame ?? (() => { throw new Error("请先执行一次实例分割前向"); })(), request.options);
    const transfer = result.instances.map((item) => item.mask.data.buffer);
    scope.postMessage({ id: request.id, ok: true, result }, transfer);
  } catch (error) {
    if (request.type === "infer") request.bitmap.close();
    scope.postMessage({
      id: request.id,
      ok: false,
      error: error instanceof Error ? error.message : "实例分割推理失败",
    });
  }
};
