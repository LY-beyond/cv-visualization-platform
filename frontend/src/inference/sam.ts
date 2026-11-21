/**
 * SAM ViT-B Mask Decoder 推理客户端：单例 Worker，负责 Decoder 加载、Embedding 预热与预测复用。
 */

import type { SamDecoderInfo, SamInferenceResult, SamPrompt } from "./samConfig";
import { DECODER_URL, assetsRoot } from "./samConfig";

interface Pending {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, Pending>();
let loadPromise: Promise<SamDecoderInfo> | null = null;
let embeddingPromise: Promise<unknown> | null = null;

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./sam.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<{ id: number; ok: boolean; result?: unknown; error?: string }>) => {
    const entry = pending.get(event.data.id);
    if (!entry) return;
    pending.delete(event.data.id);
    if (event.data.ok) entry.resolve(event.data.result);
    else entry.reject(new Error(event.data.error ?? "SAM 推理失败"));
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || "SAM Worker 运行失败");
    pending.forEach((entry) => entry.reject(error));
    pending.clear();
    worker?.terminate();
    worker = null;
    loadPromise = null;
    embeddingPromise = null;
  };
  return worker;
}

function call<T>(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
  const id = nextId;
  nextId += 1;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: resolve as (value: unknown) => void, reject });
    getWorker().postMessage({ id, ...payload }, transfer);
  });
}

export function loadSamDecoder(): Promise<SamDecoderInfo> {
  if (loadPromise) return loadPromise;
  loadPromise = call<SamDecoderInfo>({
    type: "load",
    wasmDir: `${import.meta.env.BASE_URL}models/ort/`,
    modelUrl: DECODER_URL,
  }).catch((error: Error) => {
    loadPromise = null;
    throw error;
  });
  return loadPromise;
}

export function setSamEmbedding(args: {
  embeddingUrl: string;
  shape: number[];
  dtype: string;
  imageSize: [number, number];
  sampleId: string;
}): Promise<unknown> {
  const key = args.embeddingUrl;
  if (embeddingPromise) return embeddingPromise;
  embeddingPromise = (async () => {
    await loadSamDecoder();
    return call({ type: "setEmbedding", ...args });
  })().catch((error) => {
    embeddingPromise = null;
    throw error;
  });
  void key;
  return embeddingPromise;
}

export async function runSamPrompt(
  prompt: SamPrompt,
  imageSize: [number, number],
): Promise<SamInferenceResult> {
  if (!embeddingPromise) throw new Error("请先调用 setSamEmbedding 预热样例");
  await embeddingPromise;
  return call<SamInferenceResult>({ type: "predict", prompt, imageSize });
}

export function disposeSamWorker(): void {
  worker?.terminate();
  worker = null;
  loadPromise = null;
  embeddingPromise = null;
  pending.clear();
}

/** 构造样例 embedding 的完整 URL（拼接 assetsRoot）。 */
export function buildEmbeddingUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) return path;
  return `${assetsRoot}${path.startsWith("/") ? path : `/${path}`}`;
}
