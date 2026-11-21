/// <reference lib="webworker" />

/**
 * 通用图像分类 Worker：
 * 中心裁剪 → 224×224 双线性缩放 → ImageNet 归一化 → ONNX 前向 → softmax → Top-K。
 * 会话按模型 key 缓存，切换模型后再次切回可直接复用，无需重新下载权重。
 */
import * as ort from "onnxruntime-web/wasm";

import type {
  ClassModelKey,
  ClassificationBackend,
  ClassificationModelInfo,
  ClassificationResult,
  ClassPrediction,
} from "./classification";

type LoadRequest = {
  id: number;
  type: "load";
  key: ClassModelKey;
  wasmDir: string;
  modelUrl: string;
  labelsUrl: string;
  inputSize: number;
  mean: [number, number, number];
  std: [number, number, number];
};

type InferRequest = {
  id: number;
  type: "infer";
  key: ClassModelKey;
  bitmap: ImageBitmap;
};

type Request = LoadRequest | InferRequest;

interface LoadedModel {
  session: ort.InferenceSession;
  labels: string[];
  inputSize: number;
  mean: [number, number, number];
  std: [number, number, number];
  backend: ClassificationBackend;
  info: ClassificationModelInfo;
}

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<Request>) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

const models = new Map<ClassModelKey, LoadedModel>();

let ortReady: Promise<void> | null = null;

/**
 * 直接预取 .wasm 二进制交给运行时，避免 wasmPaths 触发 jsep glue 的动态导入。
 * 与 instanceSeg.worker.ts 保持一致，保证断网静态托管可用。
 */
function configureOrt(wasmDir: string): Promise<void> {
  if (ortReady) return ortReady;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  ortReady = fetch(`${wasmDir}ort-wasm-simd-threaded.wasm`).then(async (response) => {
    if (!response.ok) throw new Error("WASM 运行时缺失：models/ort/ort-wasm-simd-threaded.wasm");
    ort.env.wasm.wasmBinary = new Uint8Array(await response.arrayBuffer());
  }).catch((error: unknown) => {
    ortReady = null;
    throw error;
  });
  return ortReady;
}

async function fetchJson<T>(url: string, label: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${label}加载失败，请确认本地模型资产`);
  return (await response.json()) as T;
}

async function createSession(bytes: ArrayBuffer): Promise<{ session: ort.InferenceSession; backend: ClassificationBackend }> {
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { session, backend: "wasm" };
}

async function load(request: LoadRequest): Promise<ClassificationModelInfo> {
  const cached = models.get(request.key);
  if (cached) return cached.info;

  const started = performance.now();
  await configureOrt(request.wasmDir);
  const [labels, response] = await Promise.all([
    fetchJson<string[]>(request.labelsUrl, "分类标签"),
    fetch(request.modelUrl),
  ]);
  if (!response.ok) throw new Error(`模型文件加载失败：${request.modelUrl.split("/").pop() ?? ""}`);
  const bytes = await response.arrayBuffer();
  const { session, backend } = await createSession(bytes);

  const info: ClassificationModelInfo = {
    key: request.key,
    modelName: request.modelUrl.split("/").pop() ?? request.key,
    backend,
    loadMs: Math.round(performance.now() - started),
    file: request.modelUrl.split("/").pop() ?? "",
    inputSize: request.inputSize,
    classCount: labels.length,
    inputName: session.inputNames[0] ?? "input",
    outputName: session.outputNames[0] ?? "output",
    inputDims: [1, 3, request.inputSize, request.inputSize],
    outputDims: [1, labels.length],
  };
  models.set(request.key, {
    session,
    labels,
    inputSize: request.inputSize,
    mean: request.mean,
    std: request.std,
    backend,
    info,
  });
  return info;
}

/** 中心裁剪正方形 + 双线性缩放，再按通道归一化并排成 NCHW。 */
function preprocess(bitmap: ImageBitmap, model: LoadedModel): Float32Array {
  const size = model.inputSize;
  const crop = Math.min(bitmap.width, bitmap.height);
  const sx = Math.max(0, Math.round((bitmap.width - crop) / 2));
  const sy = Math.max(0, Math.round((bitmap.height - crop) / 2));

  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("无法创建分类预处理画布");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, sx, sy, crop, crop, 0, 0, size, size);

  const rgba = ctx.getImageData(0, 0, size, size).data;
  const pixels = size * size;
  const tensor = new Float32Array(pixels * 3);
  for (let index = 0; index < pixels; index += 1) {
    const offset = index * 4;
    tensor[index] = (rgba[offset] / 255 - model.mean[0]) / model.std[0];
    tensor[pixels + index] = (rgba[offset + 1] / 255 - model.mean[1]) / model.std[1];
    tensor[pixels * 2 + index] = (rgba[offset + 2] / 255 - model.mean[2]) / model.std[2];
  }
  return tensor;
}

function softmaxTopK(values: Float32Array, count: number, topK: number): ClassPrediction[] {
  const length = Math.max(1, Math.min(count, values.length));
  let maxValue = -Infinity;
  for (let index = 0; index < length; index += 1) {
    if (values[index] > maxValue) maxValue = values[index];
  }
  const expValues = new Float32Array(length);
  let total = 0;
  for (let index = 0; index < length; index += 1) {
    const value = Math.exp(values[index] - maxValue);
    expValues[index] = value;
    total += value;
  }
  const denominator = total || 1;
  const predictions: ClassPrediction[] = [];
  for (let index = 0; index < length; index += 1) {
    predictions.push({ classId: index, label: "", score: expValues[index] / denominator, logit: values[index] });
  }
  predictions.sort((a, b) => b.score - a.score);
  return predictions.slice(0, topK);
}

async function infer(request: InferRequest): Promise<ClassificationResult> {
  const model = models.get(request.key);
  if (!model) throw new Error("分类模型尚未加载，请稍后重试");

  const preprocessStarted = performance.now();
  const tensor = preprocess(request.bitmap, model);
  const preprocessMs = performance.now() - preprocessStarted;

  const input = new ort.Tensor("float32", tensor, [1, 3, model.inputSize, model.inputSize]);
  const inferenceStarted = performance.now();
  const outputs = await model.session.run({ [model.session.inputNames[0] ?? "input"]: input });
  const inferenceMs = performance.now() - inferenceStarted;

  const postStarted = performance.now();
  const output = outputs[model.session.outputNames[0] ?? "output"];
  const data = output.data as Float32Array;
  const dims = output.dims.map(Number);
  const classCount = dims.length > 0 ? dims[dims.length - 1] : model.labels.length;
  const top = softmaxTopK(data, classCount, 16).map((item) => ({
    ...item,
    label: model.labels[item.classId] ?? `class_${item.classId}`,
  }));
  const postprocessMs = performance.now() - postStarted;

  request.bitmap.close();
  return {
    source: "model",
    modelKey: request.key,
    modelName: model.info.modelName,
    backend: model.backend,
    inputSize: model.inputSize,
    classCount: model.labels.length,
    top,
    timings: {
      preprocess: Math.round(preprocessMs),
      inference: Math.round(inferenceMs),
      postprocess: Math.round(postprocessMs),
      total: Math.round(preprocessMs + inferenceMs + postprocessMs),
    },
    loadMs: model.info.loadMs,
    inputName: model.info.inputName,
    outputName: model.info.outputName,
    inputDims: [1, 3, model.inputSize, model.inputSize],
    outputDims: dims,
    message: "ONNX session.run 完成，Top-K 由 softmax 概率排序。",
  };
}

scope.onmessage = async (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    if (request.type === "load") {
      scope.postMessage({ id: request.id, ok: true, result: await load(request) });
      return;
    }
    const result = await infer(request);
    scope.postMessage({ id: request.id, ok: true, result });
  } catch (error) {
    if (request.type === "infer") request.bitmap.close();
    scope.postMessage({
      id: request.id,
      ok: false,
      error: error instanceof Error ? error.message : "图像分类推理失败",
    });
  }
};
