/// <reference lib="webworker" />

/**
 * YOLO11n 检测 Worker：letterbox 预处理 → ONNX 前向 → 解码 → 候选框。
 * 使用 wasm-only 内置胶水包 + wasmBinary，规避 Vite dev 对 public 目录 .mjs 的模块请求限制。
 */
import * as ort from "onnxruntime-web/wasm";

import { COCO_CLASSES, YOLO } from "./yoloConfig";
import type { DecodeRow, ModelLoadInfo, YoloBox, YoloResult } from "./yoloConfig";

type Request =
  | { id: number; type: "load"; wasmDir: string; modelUrl: string }
  | { id: number; type: "infer"; bitmap: ImageBitmap; confFloor: number };

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<Request>) => void) | null;
  postMessage: (message: unknown) => void;
};

let session: ort.InferenceSession | null = null;
let loadInfo: ModelLoadInfo | null = null;
let loading: Promise<ModelLoadInfo> | null = null;
let ortReady: Promise<void> | null = null;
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

function preprocess(bitmap: ImageBitmap) {
  const size = YOLO.input;
  const scale = Math.min(size / bitmap.width, size / bitmap.height);
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const padX = Math.floor((size - width) / 2);
  const padY = Math.floor((size - height) / 2);

  // 复用画布与输入缓冲：连续推理时避免每帧重新分配 1.2 MB 的 Float32Array
  canvas ??= new OffscreenCanvas(size, size);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("无法创建预处理画布");
  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(bitmap, padX, padY, width, height);

  const rgba = ctx.getImageData(0, 0, size, size).data;
  const pixels = size * size;
  if (!tensorBuffer || tensorBuffer.length !== 3 * pixels) tensorBuffer = new Float32Array(3 * pixels);
  const tensor = tensorBuffer;
  for (let index = 0; index < pixels; index += 1) {
    const offset = index * 4;
    tensor[index] = rgba[offset] / 255;
    tensor[pixels + index] = rgba[offset + 1] / 255;
    tensor[pixels * 2 + index] = rgba[offset + 2] / 255;
  }
  return { tensor, scale, padX, padY, size };
}

/**
 * 输出布局判别：优先匹配 [1, 84, 8400]，也兼容 [1, 8400, 84] 与自定义类别数。
 * 判定依据是「通道数落在 4+类别数 附近」且「anchor 数远大于通道数」，不再只认单一等式。
 */
function readLayout(dims: readonly number[]) {
  const expected = 4 + YOLO.numClasses;
  const [, a, b] = dims;
  const candidates = [
    { channelFirst: true, channels: a, anchors: b },
    { channelFirst: false, channels: b, anchors: a },
  ];
  const ranked = candidates
    .map((item) => {
      const channelScore = item.channels === expected
        ? 2
        : item.channels > 4 && item.channels <= expected
          ? 1
          : 0;
      const anchorScore = item.anchors > item.channels ? 1 : 0;
      return { ...item, score: channelScore + anchorScore };
    })
    .sort((left, right) => right.score - left.score);
  const best = ranked[0];
  return {
    channels: best.channels,
    anchors: best.anchors,
    channelFirst: best.channelFirst,
    exact: best.channels === expected,
  };
}

function decode(
  data: Float32Array,
  dims: readonly number[],
  letterbox: { scale: number; padX: number; padY: number },
  confFloor: number,
) {
  const { channels, anchors, channelFirst } = readLayout(dims);
  if (dims.length !== 3 || !(anchors > 0) || !(channels > 4)) {
    throw new Error(`YOLO 输出维度无法解析：[${dims.join(",")}]`);
  }
  const numLabels = Math.min(YOLO.numClasses, channels - 4);
  const read = (anchor: number, channel: number) =>
    channelFirst ? data[channel * anchors + anchor] : data[anchor * channels + channel];

  const candidates: YoloBox[] = [];
  const rows: DecodeRow[] = [];

  for (let anchor = 0; anchor < anchors; anchor += 1) {
    let score = 0;
    let classId = 0;
    for (let label = 0; label < numLabels; label += 1) {
      const value = read(anchor, 4 + label);
      if (value > score) {
        score = value;
        classId = label;
      }
    }
    if (score < confFloor) continue;

    // 参考站 ONNX 的 box 输出已归一化到 0–1（相对 640×640 letterbox）
    const cx = read(anchor, 0) * YOLO.input;
    const cy = read(anchor, 1) * YOLO.input;
    const w = read(anchor, 2) * YOLO.input;
    const h = read(anchor, 3) * YOLO.input;
    const x1 = Math.max(0, (cx - w / 2 - letterbox.padX) / letterbox.scale);
    const y1 = Math.max(0, (cy - h / 2 - letterbox.padY) / letterbox.scale);
    const x2 = (cx + w / 2 - letterbox.padX) / letterbox.scale;
    const y2 = (cy + h / 2 - letterbox.padY) / letterbox.scale;
    if (x2 <= x1 || y2 <= y1) continue;

    candidates.push({
      x1,
      y1,
      x2,
      y2,
      score,
      classId,
      label: COCO_CLASSES[classId] ?? `class ${classId}`,
    });
    rows.push({ cx, cy, w, h, score, classId });
  }

  candidates.sort((a, b) => b.score - a.score);
  const limited = candidates.slice(0, YOLO.maxCandidates);
  rows.sort((a, b) => b.score - a.score);

  const counts = new Map<number, number>();
  limited.forEach((box) => counts.set(box.classId, (counts.get(box.classId) ?? 0) + 1));
  const distribution = [...counts.entries()]
    .map(([classId, count]) => ({
      classId,
      label: COCO_CLASSES[classId] ?? `class ${classId}`,
      count,
    }))
    .sort((a, b) => b.count - a.count);

  const confidenceBuckets = new Array(10).fill(0) as number[];
  limited.forEach((box) => {
    const bucket = Math.min(9, Math.max(0, Math.floor((box.score - confFloor) / (1 - confFloor) * 10)));
    confidenceBuckets[bucket] += 1;
  });

  return { candidates: limited, rows, distribution, confidenceBuckets, anchors };
}

async function load(request: Extract<Request, { type: "load" }>): Promise<ModelLoadInfo> {
  if (loadInfo) return loadInfo;
  if (loading) return loading;
  loading = (async () => {
    const start = performance.now();
    await configureOrt(request.wasmDir);
    const response = await fetch(request.modelUrl);
    if (!response.ok) throw new Error("YOLO 模型文件加载失败，请确认本地模型路径");
    const bytes = await response.arrayBuffer();
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    loadInfo = {
      backend: "wasm",
      loadMs: Math.round(performance.now() - start),
      file: "yolo_detection.onnx",
    };
    return loadInfo;
  })();
  return loading;
}

async function infer(request: Extract<Request, { type: "infer" }>): Promise<YoloResult> {
  if (!session) throw new Error("YOLO 模型尚未就绪");

  const preStart = performance.now();
  const pre = preprocess(request.bitmap);
  const preprocessMs = performance.now() - preStart;

  const input = new ort.Tensor("float32", pre.tensor, [1, 3, pre.size, pre.size]);
  const inferenceStart = performance.now();
  const outputs = await session.run({ [session.inputNames[0]]: input });
  const inferenceMs = performance.now() - inferenceStart;

  const output = outputs[session.outputNames[0]];
  const decodeStart = performance.now();
  const decoded = decode(
    output.data as Float32Array,
    output.dims as readonly number[],
    { scale: pre.scale, padX: pre.padX, padY: pre.padY },
    request.confFloor,
  );
  const decodeMs = performance.now() - decodeStart;

  return {
    width: request.bitmap.width,
    height: request.bitmap.height,
    letterbox: { size: pre.size, scale: pre.scale, padX: pre.padX, padY: pre.padY },
    boxes: decoded.candidates,
    candidates: decoded.candidates,
    rawCount: decoded.anchors,
    aboveFloor: decoded.candidates.length,
    distribution: decoded.distribution,
    confidenceBuckets: decoded.confidenceBuckets,
    decodeRows: decoded.rows,
    timings: {
      preprocess: Math.round(preprocessMs),
      inference: Math.round(inferenceMs),
      decode: Math.round(decodeMs),
    },
    loadMs: loadInfo?.loadMs ?? 0,
  };
}

scope.onmessage = async (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    if (request.type === "load") {
      const info = await load(request);
      scope.postMessage({ id: request.id, ok: true, result: info });
      return;
    }
    // 单帧在途：上一帧未返回时直接丢弃本帧，避免多帧同时占用 WASM 线程
    if (inferring) {
      request.bitmap.close();
      scope.postMessage({ id: request.id, ok: false, code: "BUSY", error: "YOLO 推理仍在进行中，本帧已丢弃" });
      return;
    }
    inferring = true;
    try {
      const result = await infer(request);
      request.bitmap.close();
      scope.postMessage({ id: request.id, ok: true, result });
    } finally {
      inferring = false;
    }
  } catch (error) {
    if (request.type === "infer") request.bitmap.close();
    scope.postMessage({
      id: request.id,
      ok: false,
      error: error instanceof Error ? error.message : "YOLO 推理失败",
    });
  }
};
