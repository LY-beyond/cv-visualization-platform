/// <reference lib="webworker" />

/**
 * SAM ViT-B Mask Decoder Worker：Decoder ONNX + 离线 fp16 Image Embedding → 3 个候选 mask + IoU 分数。
 * 架构与 YOLO Worker 一致：onnxruntime-web/wasm + wasmBinary 预取。
 */
import * as ort from "onnxruntime-web/wasm";

import { SAM, encodePrompt, sigmoid } from "./samConfig";
import type { SamCandidate, SamDecoderInfo, SamInferenceResult, SamPrompt, SamResultMeta } from "./samConfig";

type LoadRequest = { id: number; type: "load"; wasmDir: string; modelUrl: string };
type SetEmbeddingRequest = { id: number; type: "setEmbedding"; embeddingUrl: string; shape: number[]; dtype: string; imageSize: [number, number]; sampleId: string };
type PredictRequest = { id: number; type: "predict"; prompt: SamPrompt; imageSize: [number, number] };
type Request = LoadRequest | SetEmbeddingRequest | PredictRequest;

type SessionCache = { session: ort.InferenceSession; decoderInfo: SamDecoderInfo };
type EmbeddingCache = { sampleId: string; imageSize: [number, number]; data: Float32Array; shape: number[] };

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<Request>) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

let sessionCache: SessionCache | null = null;
let loadingDecoder: Promise<SessionCache> | null = null;
let ortReady: Promise<void> | null = null;
let embedding: EmbeddingCache | null = null;

function configureOrt(wasmDir: string): Promise<void> {
  if (ortReady) return ortReady;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  ortReady = fetch(`${wasmDir}ort-wasm-simd-threaded.wasm`).then(async (response) => {
    if (!response.ok) throw new Error("WASM 运行时缺失");
    ort.env.wasm.wasmBinary = new Uint8Array(await response.arrayBuffer());
  });
  return ortReady;
}

function float16ToFloat32(buf: ArrayBuffer): Float32Array {
  const view = new DataView(buf);
  const out = new Float32Array(buf.byteLength / 2);
  for (let i = 0; i < out.length; i += 1) {
    const v = view.getUint16(i * 2, true);
    const sign = (v & 0x8000) ? -1 : 1;
    const exp = (v >> 10) & 0x1f;
    const frac = v & 0x03ff;
    if (exp === 0) out[i] = sign * (frac / 0x400) * 2 ** -14;
    else if (exp === 0x1f) out[i] = frac ? NaN : sign * Infinity;
    else out[i] = sign * (1 + frac / 0x400) * 2 ** (exp - 15);
  }
  return out;
}

async function loadDecoder(request: LoadRequest): Promise<SessionCache> {
  if (sessionCache) return sessionCache;
  if (loadingDecoder) return loadingDecoder;
  loadingDecoder = (async () => {
    await configureOrt(request.wasmDir);
    const response = await fetch(request.modelUrl);
    if (!response.ok) throw new Error(`SAM Decoder ONNX 加载失败: ${response.status}`);
    const bytes = await response.arrayBuffer();
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const inputNames: string[] = [...session.inputNames];
    const outputNames: string[] = [...session.outputNames];
    sessionCache = {
      session,
      decoderInfo: {
        backend: "wasm",
        modelName: "SAM ViT-B Mask Decoder",
        inputNames,
        outputNames,
        manifestVersion: "",
      },
    };
    return sessionCache as SessionCache;
  })();
  return loadingDecoder;
}

async function setEmbedding(request: SetEmbeddingRequest): Promise<EmbeddingCache> {
  const decoder = await loadDecoder({ id: -1, type: "load", wasmDir: "", modelUrl: "" });
  if (!decoder) throw new Error("Decoder session 尚未就绪");

  const response = await fetch(request.embeddingUrl);
  if (!response.ok) throw new Error(`Embedding 加载失败: ${response.status}`);
  const buf = await response.arrayBuffer();

  const expected = request.shape.reduce((a, b) => a * b, 1);
  let data: Float32Array;
  if (request.dtype === "float32") {
    data = new Float32Array(buf);
  } else {
    data = float16ToFloat32(buf);
  }
  if (data.length !== expected) {
    throw new Error(`Embedding shape 不匹配：${data.length} != ${expected}`);
  }
  embedding = {
    sampleId: request.sampleId,
    imageSize: request.imageSize,
    data,
    shape: request.shape,
  };
  return embedding;
}

function resampleMask(
  lowResData: Float32Array,
  lowResShape: readonly number[],
  candidateIndex: number,
  targetWidth: number,
  targetHeight: number,
  threshold: number,
): { mask: Uint8Array; area: number; bbox: [number, number, number, number]; contour: number } {
  const lowH = lowResShape[lowResShape.length - 2];
  const lowW = lowResShape[lowResShape.length - 1];
  const base = candidateIndex * lowH * lowW;
  const totalLow = lowH * lowW;

  const mask = new Uint8Array(targetWidth * targetHeight);
  let area = 0;
  let x1 = targetWidth, y1 = targetHeight, x2 = 0, y2 = 0;
  for (let y = 0; y < targetHeight; y += 1) {
    const sy = Math.max(0, Math.min(lowH - 1, Math.floor(((y + 0.5) / targetHeight) * lowH)));
    for (let x = 0; x < targetWidth; x += 1) {
      const sx = Math.max(0, Math.min(lowW - 1, Math.floor(((x + 0.5) / targetWidth) * lowW)));
      const raw = lowResData[base + sy * lowW + sx];
      const value = sigmoid(raw);
      if (value >= threshold) {
        const idx = y * targetWidth + x;
        mask[idx] = 1;
        area += 1;
        x1 = Math.min(x1, x); y1 = Math.min(y1, y);
        x2 = Math.max(x2, x); y2 = Math.max(y2, y);
      }
    }
  }
  const bbox: [number, number, number, number] = area > 0 ? [x1, y1, x2 + 1, y2 + 1] : [0, 0, 0, 0];

  // 轮廓长度：统计 mask 边界像素数
  let contour = 0;
  for (let y = 0; y < targetHeight; y += 1) {
    for (let x = 0; x < targetWidth; x += 1) {
      const idx = y * targetWidth + x;
      if (!mask[idx]) continue;
      if (x === 0 || !mask[idx - 1]) contour += 1;
      if (x === targetWidth - 1 || !mask[idx + 1]) contour += 1;
      if (y === 0 || !mask[idx - targetWidth]) contour += 1;
      if (y === targetHeight - 1 || !mask[idx + targetWidth]) contour += 1;
    }
  }
  void totalLow;
  return { mask, area, bbox, contour };
}

function buildFeed(
  session: ort.InferenceSession,
  emb: EmbeddingCache,
  prompt: SamPrompt,
  imageSize: [number, number],
): Record<string, ort.Tensor> {
  const [imgW, imgH] = imageSize;
  const encoded = encodePrompt(prompt, imgW, imgH);
  const coordsTensor = new ort.Tensor("float32", encoded.coords, [1, encoded.count, 2]);
  const labelsTensor = new ort.Tensor("float32", encoded.labels, [1, encoded.count]);
  const embTensor = new ort.Tensor("float32", emb.data, emb.shape);
  const maskInput = new Float32Array(SAM.maskInputShape.reduce((a: number, b: number) => a * b, 1));
  const maskTensor = new ort.Tensor("float32", maskInput, SAM.maskInputShape as unknown as number[]);
  const hasMask = new ort.Tensor("float32", new Float32Array([0]), [1]);
  const origSize = new ort.Tensor("float32", new Float32Array([imgH, imgW]), [2]);
  void encoded;

  const feed: Record<string, ort.Tensor> = {};
  session.inputNames.forEach((name) => {
    if (name.includes("image_embedding")) feed[name] = embTensor;
    else if (name.includes("point_coords")) feed[name] = coordsTensor;
    else if (name.includes("point_labels") || name.includes("labels")) feed[name] = labelsTensor;
    else if (name.includes("mask_input")) feed[name] = maskTensor;
    else if (name.includes("has_mask_input")) feed[name] = hasMask;
    else if (name.includes("orig_im_size") || name.includes("original_image_size")) feed[name] = origSize;
  });
  return feed;
}

function extractCandidateMask(
  masksTensor: ort.Tensor,
  candidateIndex: number,
  width: number,
  height: number,
  threshold: number,
): { mask: Uint8Array; area: number; bbox: [number, number, number, number]; contour: number } {
  const dims = masksTensor.dims;
  const data = masksTensor.data as Float32Array;
  const numCandidates = dims[0];
  if (candidateIndex >= numCandidates) {
    return { mask: new Uint8Array(width * height), area: 0, bbox: [0, 0, 0, 0], contour: 0 };
  }
  const lowResShape = dims.slice(1);
  return resampleMask(data, lowResShape, candidateIndex, width, height, threshold);
}

async function predict(request: PredictRequest): Promise<SamInferenceResult> {
  if (!sessionCache || !embedding) throw new Error("请先加载 Decoder 和 Image Embedding");

  const [imgW, imgH] = request.imageSize;
  const { session, decoderInfo } = sessionCache;

  const feed = buildFeed(session, embedding, request.prompt, request.imageSize);
  const start = performance.now();
  const outputs = await session.run(feed);
  const inferenceMs = Math.round(performance.now() - start);

  // 找到 mask 输出和 IoU 输出
  let masksTensor: ort.Tensor | null = null;
  let iouTensor: ort.Tensor | null = null;
  for (const [name, tensor] of Object.entries(outputs)) {
    if (masksTensor === null) {
      const dims = tensor.dims;
      if (dims.length >= 3 && (dims[2] > 32 || dims.length >= 4 && dims[3] > 32)) {
        // masks 输出通常是 [3, H, W] 或 [1, 3, H, W]，H 和 W 较大
        if (dims.length === 3 || (dims.length === 4 && dims[1] <= 16)) {
          masksTensor = tensor;
          continue;
        }
      }
    }
    if (iouTensor === null) {
      const dims = tensor.dims;
      if (dims.length <= 2) {
        iouTensor = tensor;
      }
    }
    void name;
  }
  if (!masksTensor) throw new Error("Decoder 未返回 mask 输出");

  const maskDims = masksTensor.dims;
  const numCandidates = maskDims.length === 4 ? maskDims[1] : maskDims[0];
  const count = Math.min(SAM.numCandidates, numCandidates || 1);

  let iouScores: number[] = [];
  if (iouTensor) {
    const iouData = iouTensor.data as Float32Array;
    iouScores = Array.from(iouData).map((v) => {
      if (v > 1 || v < 0) return sigmoid(v);
      return v;
    });
  }

  const threshold = request.prompt.threshold;
  const candidates: SamCandidate[] = [];
  for (let i = 0; i < count; i += 1) {
    const { mask, area, bbox, contour } = extractCandidateMask(masksTensor, i, imgW, imgH, threshold);
    const score = iouScores[i] ?? 0;
    candidates.push({
      id: `decoder_mask_${i + 1}`,
      name: `候选 Mask ${i + 1}`,
      source: "onnx_decoder",
      score: Math.round(score * 1000) / 1000,
      stability: Math.max(0.3, Math.min(0.95, score - 0.1)),
      area,
      areaRatio: Math.round((area / Math.max(imgW * imgH, 1)) * 1000) / 1000,
      contourLength: contour,
      bbox,
      polygon: area > 0 ? [
        [bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]],
      ] : [[0, 0], [0, 0], [0, 0]],
      mask: { width: imgW, height: imgH, data: mask },
    });
  }

  candidates.sort((a, b) => b.score - a.score);

  const meta: SamResultMeta = {
    backend: decoderInfo.backend,
    inputNames: decoderInfo.inputNames,
    outputNames: decoderInfo.outputNames,
    outputShape: Array.from(maskDims),
    inferenceTime: inferenceMs,
    embeddingShape: embedding.shape,
    embeddingDtype: SAM.embeddingDtype,
  };

  void maskDims;
  return {
    source: "onnx_decoder",
    sampleId: embedding.sampleId,
    width: imgW,
    height: imgH,
    threshold,
    promptCount: request.prompt.positivePoints.length + request.prompt.negativePoints.length + (request.prompt.box ? 1 : 0),
    candidates,
    meta,
  };
}

scope.onmessage = async (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    if (request.type === "load") {
      const info = await loadDecoder(request);
      scope.postMessage({ id: request.id, ok: true, result: info.decoderInfo });
      return;
    }
    if (request.type === "setEmbedding") {
      const info = await setEmbedding(request);
      scope.postMessage({
        id: request.id,
        ok: true,
        result: {
          sampleId: info.sampleId,
          shape: info.shape,
          imageSize: info.imageSize,
        },
      });
      return;
    }
    if (request.type === "predict") {
      const result = await predict(request);
      const transfer: Transferable[] = [];
      result.candidates.forEach((c) => {
        if (c.mask?.data?.buffer) transfer.push(c.mask.data.buffer);
      });
      scope.postMessage({ id: request.id, ok: true, result }, transfer);
      return;
    }
    // 穷尽性检查：Request 联合类型已覆盖全部 case
    const neverHit: never = request;
    throw new Error(`未知消息类型: ${(neverHit as unknown as { type: string }).type ?? ""}`);
  } catch (error) {
    scope.postMessage({
      id: request.id,
      ok: false,
      error: error instanceof Error ? error.message : "SAM 推理失败",
    });
  }
};
