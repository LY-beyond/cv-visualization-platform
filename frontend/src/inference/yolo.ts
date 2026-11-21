/**
 * YOLO11n 推理客户端：单例 Worker，负责模型加载与请求复用。
 */

import type { ModelLoadInfo, YoloResult } from "./yoloConfig";
import { YOLO, assetsRoot } from "./yoloConfig";

interface Pending {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, Pending>();
let loadPromise: Promise<ModelLoadInfo> | null = null;

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./yolo.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<{ id: number; ok: boolean; result?: unknown; error?: string }>) => {
    const entry = pending.get(event.data.id);
    if (!entry) return;
    pending.delete(event.data.id);
    if (event.data.ok) entry.resolve(event.data.result);
    else entry.reject(new Error(event.data.error ?? "YOLO 推理失败"));
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || "YOLO Worker 运行失败");
    pending.forEach((entry) => entry.reject(error));
    pending.clear();
    worker?.terminate();
    worker = null;
    loadPromise = null;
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

export function loadYoloModel(): Promise<ModelLoadInfo> {
  if (loadPromise) return loadPromise;
  loadPromise = call<ModelLoadInfo>({
    type: "load",
    wasmDir: `${import.meta.env.BASE_URL}models/ort/`,
    modelUrl: `${assetsRoot}/yolo_detection.onnx`,
  }).catch((error: Error) => {
    loadPromise = null;
    throw error;
  });
  return loadPromise;
}

export async function runYolo(bitmap: ImageBitmap): Promise<YoloResult> {
  await loadYoloModel();
  return call<YoloResult>(
    { type: "infer", bitmap, confFloor: YOLO.confFloor },
    [bitmap],
  );
}

export function disposeYoloWorker(): void {
  worker?.terminate();
  worker = null;
  loadPromise = null;
  pending.clear();
}
