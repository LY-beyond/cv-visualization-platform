/// <reference lib="webworker" />

/**
 * SegFormer-B0 语义分割 Worker：加载 ONNX、预处理、前向、argmax 与上采样。
 * 使用 WASM 后端与量化权重，全部资源本地托管。
 */

// 使用 wasm-only 内置胶水包，并通过 wasmBinary 直接喂二进制：
// Vite 会把 ORT 的动态 import 改写为带 ?import 的模块请求，而 public 目录下的 .mjs
// 不允许作为模块导入，因此这里彻底避开运行时加载 .mjs 胶水文件。
import * as ort from "onnxruntime-web/wasm";

import { SEGFORMER, colorForClass } from "./segformerConfig";

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

interface WorkerRequest {
  id: number;
  type: "load" | "run";
  wasmPaths: string;
  baseUrl: string;
  payload?: { image?: ImageBitmap };
}

interface ClassEntry {
  id: number;
  name: string;
  color: string;
}

let session: ort.InferenceSession | null = null;
let activeBackend: "webgpu" | "wasm" = "wasm";
let ortReady: Promise<void> | null = null;
let modelConfig: { id2label?: Record<string, string> } | null = null;
let preprocessorConfig: {
  size?: { width?: number; height?: number; shortest_edge?: number };
  image_mean?: number[];
  image_std?: number[];
} | null = null;
let baseUrl = "";

function inputSize(): { width: number; height: number } {
  const size = preprocessorConfig?.size ?? {};
  const fallback = SEGFORMER.input;
  return {
    width: Number(size.width || size.shortest_edge || fallback),
    height: Number(size.height || size.shortest_edge || fallback),
  };
}

async function fetchJson(url: string): Promise<Record<string, unknown>> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`模型文件缺失：${url.split("/").pop()}`);
  return (await response.json()) as Record<string, unknown>;
}

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`模型权重缺失：${url.split("/").pop()}`);
  return response.arrayBuffer();
}

async function createSession(bytes: ArrayBuffer, backend: "webgpu" | "wasm"): Promise<ort.InferenceSession> {
  return ort.InferenceSession.create(bytes, {
    executionProviders: [backend],
    graphOptimizationLevel: "all",
  });
}

/**
 * 预取 WASM 运行时并内联二进制，让 ORT 直接使用打包进 bundle 的胶水代码，
 * 避免在 Vite dev 下动态 import public 目录里的 .mjs。
 */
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

async function loadModel(request: WorkerRequest) {
  await configureOrt(request.wasmPaths);
  baseUrl = request.baseUrl;
  modelConfig = (await fetchJson(`${baseUrl}config.json`)) as typeof modelConfig;
  preprocessorConfig = (await fetchJson(`${baseUrl}preprocessor_config.json`)) as typeof preprocessorConfig;

  // 量化权重在 CPU WASM 上最快；个别算子不支持时退回 fp16 权重
  const primaryBytes = await fetchBytes(`${baseUrl}model_quantized.onnx`);
  try {
    session = await createSession(primaryBytes, "wasm");
  } catch {
    const bytes = await fetchBytes(`${baseUrl}model_fp16.onnx`);
    session = await createSession(bytes, "wasm");
  }
  activeBackend = "wasm";

  return {
    backend: activeBackend,
    inputNames: session.inputNames,
    outputNames: session.outputNames,
    inputSize: inputSize(),
    classCount: Object.keys(modelConfig?.id2label ?? {}).length,
    modelName: "SegFormer-B0 Semantic Segmentation",
  };
}

function preprocessImage(image: ImageBitmap, startedAt: number) {
  const size = inputSize();
  const mean = preprocessorConfig?.image_mean ?? [...SEGFORMER.mean];
  const std = preprocessorConfig?.image_std ?? [...SEGFORMER.std];
  const canvas = new OffscreenCanvas(size.width, size.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("OffscreenCanvas 不可用");
  ctx.drawImage(image, 0, 0, size.width, size.height);
  const rgba = ctx.getImageData(0, 0, size.width, size.height).data;
  const area = size.width * size.height;
  const tensor = new Float32Array(3 * area);

  for (let index = 0; index < area; index += 1) {
    const src = index * 4;
    tensor[index] = (rgba[src] / 255 - mean[0]) / std[0];
    tensor[area + index] = (rgba[src + 1] / 255 - mean[1]) / std[1];
    tensor[area * 2 + index] = (rgba[src + 2] / 255 - mean[2]) / std[2];
  }

  return {
    tensor,
    dims: [1, 3, size.height, size.width],
    preprocessTime: performance.now() - startedAt,
    inputSize: size,
    originalWidth: image.width,
    originalHeight: image.height,
  };
}

function classInfo(id: number): ClassEntry {
  const name = modelConfig?.id2label?.[String(id)] ?? `class_${id}`;
  return { id, name, color: colorForClass(id) };
}

function argmaxLogits(output: { data: Float32Array; dims: readonly number[] }) {
  const dims = Array.from(output.dims);
  const data = output.data;
  let classCount: number;
  let height: number;
  let width: number;
  let valueAt: (channel: number, y: number, x: number) => number;

  if (dims.length === 4 && dims[1] > 1) {
    [, classCount, height, width] = dims;
    valueAt = (channel, y, x) => data[(channel * height + y) * width + x];
  } else if (dims.length === 4) {
    [, height, width, classCount] = dims;
    valueAt = (channel, y, x) => data[(y * width + x) * classCount + channel];
  } else if (dims.length === 3) {
    [classCount, height, width] = dims;
    valueAt = (channel, y, x) => data[(channel * height + y) * width + x];
  } else {
    throw new Error("SegFormer 输出维度不符合预期");
  }

  const classMap = new Uint16Array(width * height);
  const scoreMap = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let bestClass = 0;
      let bestScore = -Infinity;
      for (let channel = 0; channel < classCount; channel += 1) {
        const score = valueAt(channel, y, x);
        if (score > bestScore) {
          bestScore = score;
          bestClass = channel;
        }
      }
      const index = y * width + x;
      classMap[index] = bestClass;
      scoreMap[index] = Number.isFinite(bestScore) ? bestScore : 0;
    }
  }

  return { classMap, scoreMap, height, width, classCount, rawShape: dims };
}

function upsample(
  low: { classMap: Uint16Array; scoreMap: Float32Array; height: number; width: number },
  width: number,
  height: number,
) {
  const classMap = new Uint16Array(width * height);
  const scoreMap = new Float32Array(width * height);
  const counts = new Map<number, number>();

  for (let y = 0; y < height; y += 1) {
    const sourceY = Math.min(low.height - 1, Math.floor((y / height) * low.height));
    for (let x = 0; x < width; x += 1) {
      const sourceX = Math.min(low.width - 1, Math.floor((x / width) * low.width));
      const src = sourceY * low.width + sourceX;
      const dst = y * width + x;
      const classId = low.classMap[src];
      classMap[dst] = classId;
      scoreMap[dst] = low.scoreMap[src];
      counts.set(classId, (counts.get(classId) ?? 0) + 1);
    }
  }

  const total = width * height;
  const distribution = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([id, count]) => ({
      id,
      name: classInfo(id).name,
      count,
      ratio: total > 0 ? count / total : 0,
    }));
  return { classMap, scoreMap, distribution, classes: distribution.map((item) => classInfo(item.id)) };
}

async function runModel(request: WorkerRequest) {
  if (!session) throw new Error("模型尚未加载");
  const image = request.payload?.image;
  if (!image) throw new Error("缺少输入图片");

  const startedAt = performance.now();
  const pre = preprocessImage(image, startedAt);
  const input = new ort.Tensor("float32", pre.tensor, pre.dims);
  const inferenceStarted = performance.now();
  const outputs = await session.run({ [session.inputNames[0]]: input });
  const inferenceTime = performance.now() - inferenceStarted;

  const raw = Object.values(outputs).find((tensor) => tensor?.dims) as
    | { data: Float32Array; dims: readonly number[]; location?: string; getData?: () => Promise<Float32Array> }
    | undefined;
  if (!raw) throw new Error("模型输出为空");

  let output = raw;
  if (raw.location === "gpu-buffer" || typeof raw.getData === "function") {
    try {
      const cpuData = await raw.getData!();
      output = { data: cpuData, dims: raw.dims };
    } catch {
      // 已经是 CPU 张量时忽略
    }
  }

  const postStarted = performance.now();
  const logits = argmaxLogits({ data: output.data as Float32Array, dims: output.dims });
  const mask = upsample(logits, pre.originalWidth, pre.originalHeight);
  const postprocessTime = performance.now() - postStarted;

  return {
    source: "model",
    width: pre.originalWidth,
    height: pre.originalHeight,
    classMap: mask.classMap,
    scoreMap: mask.scoreMap,
    classes: mask.classes,
    distribution: mask.distribution,
    meta: {
      modelName: "SegFormer-B0 ADE20K",
      backend: activeBackend,
      inputSize: `${pre.inputSize.width} × ${pre.inputSize.height}`,
      rawOutputShape: logits.rawShape,
      lowResMaskSize: `${logits.width} × ${logits.height}`,
      classCount: logits.classCount,
      preprocessTime: pre.preprocessTime,
      inferenceTime,
      postprocessTime,
      totalTime: performance.now() - startedAt,
    },
  };
}

scope.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  try {
    if (request.type === "load") {
      const info = await loadModel(request);
      scope.postMessage({ id: request.id, type: "loaded", payload: info });
      return;
    }
    if (request.type === "run") {
      const result = await runModel(request);
      scope.postMessage(
        { id: request.id, type: "result", payload: result },
        [result.classMap.buffer, result.scoreMap.buffer],
      );
      return;
    }
    throw new Error(`未知 SegFormer 任务：${request.type}`);
  } catch (error) {
    scope.postMessage({
      id: request.id,
      type: "error",
      error: { message: error instanceof Error ? error.message : "SegFormer 推理失败" },
    });
  }
};
